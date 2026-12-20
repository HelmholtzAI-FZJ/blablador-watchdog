import asyncio
import base64
import json
import os
import threading
import time
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import httpx
from openai import OpenAI
from dotenv import load_dotenv
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.widgets import Static

from embedding_models import EMBEDDING_MODELS
from metrics import record_metric

load_dotenv()

# Retry configuration
MAX_RETRIES = 3
INITIAL_DELAY = 1.0  # seconds
MAX_DELAY = 10.0  # seconds
BACKOFF_FACTOR = 2.0
DEFAULT_MODEL_TIMEOUT = 70.0
SLOW_REASONING_MODEL_TIMEOUT = 200.0

# Failure reasons are printed in the report and stored in the metrics DB, so a
# model that answers with a base64 data URL must not be able to dump megabytes
# into either. Measured: FLUX aliases answered the chat probe with an 868 KB
# data:image/jpeg payload.
MAX_ERROR_REASON_CHARS = 200

# Failure log: one JSON line per failed probe, with the detected model type,
# endpoint and a reason far longer than the report's 200 chars, so a run's
# failures can be handed to someone (or Claude) to debug.
# `python3 main.py --failures` prints the latest run's entries.
DEFAULT_FAILURE_LOG_PATH = os.path.expanduser("~/.blablador_watchdog/failures.jsonl")
FAILURE_LOG_PATH = os.environ.get("BLABLADOR_FAILURE_LOG", DEFAULT_FAILURE_LOG_PATH)
MAX_FAILURE_LOG_DETAIL_CHARS = 4000
RUN_ID = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
_failure_log_lock = threading.Lock()
_DATA_URL_RE = re.compile(r"(data:[\w/+.-]+;base64,)([A-Za-z0-9+/=]{64,})")

# At most this many probes in flight. Starting all ~80 at once made the
# gateway drop TLS handshakes and stall healthy models past their budget
# (measured 2026-11-30: 6 of 10 failures passed when re-probed alone).
MAX_CONCURRENT_PROBES = 100
MAX_TRACE_EVENTS = 40


class ProbeTrace:
    """What one probe got from the gateway, so a timeout says where it stalled."""

    def __init__(self) -> None:
        self.start = time.monotonic()
        self.events: List[str] = []
        self.chunks = 0
        self.first_chunk_s: Optional[float] = None
        self.last_chunk_s: Optional[float] = None
        self.content = ""
        self.reasoning_chars = 0
        self._lock = threading.Lock()

    def _now(self) -> float:
        return time.monotonic() - self.start

    def event(self, message: str) -> None:
        with self._lock:
            if len(self.events) < MAX_TRACE_EVENTS:
                self.events.append(f"+{self._now():.1f}s {message}")

    def chunk(self, content: Optional[str], reasoning: Optional[str]) -> None:
        with self._lock:
            now = self._now()
            self.chunks += 1
            if self.first_chunk_s is None:
                self.first_chunk_s = now
            self.last_chunk_s = now
            if content and len(self.content) < 200:
                self.content += content
            if reasoning:
                self.reasoning_chars += len(reasoning)

    def stall_summary(self) -> str:
        """One line on where a probe that ran out of time had got to."""
        with self._lock:
            if self.chunks == 0:
                if any("headers received" in e for e in self.events):
                    return "headers received, but no stream chunk ever arrived"
                if self.events:
                    return f"no response from the gateway; last step: {self.events[-1]}"
                return "no request was recorded (probe stuck before sending)"
            return (
                f"stream stalled after {self.chunks} chunk(s): first at "
                f"{self.first_chunk_s:.1f}s, last at {self.last_chunk_s:.1f}s, "
                f"content so far {self.content[:80]!r}, {self.reasoning_chars} reasoning chars"
            )

    def as_dict(self) -> Dict:
        with self._lock:
            return {
                "events": list(self.events),
                "chunks": self.chunks,
                "first_chunk_s": None if self.first_chunk_s is None else round(self.first_chunk_s, 2),
                "last_chunk_s": None if self.last_chunk_s is None else round(self.last_chunk_s, 2),
                "content_so_far": self.content[:200],
                "reasoning_chars": self.reasoning_chars,
            }


# The probe thread writes its trace through a thread-local; the event loop
# finds the same trace by (model, endpoint_id) when the probe times out.
_current_trace = threading.local()
_probe_traces: Dict[Tuple[str, int], ProbeTrace] = {}


def trace_event(message: str) -> None:
    trace = getattr(_current_trace, "trace", None)
    if trace is not None:
        trace.event(message)


def trace_chunk(content: Optional[str], reasoning: Optional[str]) -> None:
    trace = getattr(_current_trace, "trace", None)
    if trace is not None:
        trace.chunk(content, reasoning)


def timeout_failure(model: str, endpoint_id: int, timeout: float, elapsed: float) -> str:
    """Log a timed-out probe with its trace and return the report reason."""
    trace = _probe_traces.pop((model, endpoint_id), None)
    where = trace.stall_summary() if trace else "probe never started"
    reason = f"Timeout after {timeout:g}s: {where}"
    log_failure(model, endpoint_id, reason, elapsed, trace=trace)
    return reason

# Model list from the previous run, so a model that disappears from the
# gateway catalog can be reported.
DEFAULT_MODEL_STATE_PATH = os.path.expanduser("~/.blablador_watchdog/last_models.json")


def model_timeout(model: str) -> float:
    normalized = model.lower()
    if "kimi-k3" in normalized or "kimi_k3" in normalized:
        return SLOW_REASONING_MODEL_TIMEOUT
    if "deepseek-v4.1-flash" in normalized or "deepseek-v41-flash" in normalized:
        # V4.1 emits a reasoning trace before its final answer.  The health
        # probe may need its 512-token truncation retry, which can exceed 70s
        # on the distributed Booster deployment even when it is healthy.
        return SLOW_REASONING_MODEL_TIMEOUT
    if "muse-spark" in normalized:
        # Muse defaults to reasoning_effort=xhigh (512 thinking tokens) and its
        # 512-token retry can take 20-60s on its own. See MUSE_REASONING_EFFORT.
        return SLOW_REASONING_MODEL_TIMEOUT
    if needs_low_reasoning(model):
        # Thinking models spend tokens before answering; 70s is too tight.
        return SLOW_REASONING_MODEL_TIMEOUT
    return DEFAULT_MODEL_TIMEOUT


# Models that always think: they reject enable_thinking=False, so ask for
# "low" reasoning effort instead and let them spend the tokens.
LOW_REASONING_ONLY = (
    "qwen3.8",       # 2.4T + variants; enable_thinking not supported
    "qwen 3.8",      # Human-readable served names use a space
    "qwen38-27b",    # Undotted aliases (alias-qwen38-27b) drop dot and space
    "alias-qwen-trillion",  # alias to the 2.4T
    "alias-qwen-huge",
    "alias-huge",
    "muse-spark",    # both the served name and alias-muse-spark
)


# Muse's chat template starts at reasoning_effort=xhigh, i.e. 512 thinking
# tokens before the answer. Measured 2026-12-03 on alias-muse-spark at
# max_tokens=30: ~270 reasoning tokens behind 5-8 concurrent requests, so the
# probe's 30-token attempt was always truncated and the 512-token retry needed
# 20-60s on top of it - past the old 70s budget, which is why it reported
# "stream stalled after 27 chunk(s)" although the engine answered 200 every
# time. Asking for "low" (8 thinking tokens) drops the same answer to 36
# completion tokens in 4-7s. The reasoning_effort key must be nested in
# chat_template_kwargs: it is silently ignored at the top level of the request,
# and Muse accepts enable_thinking=false without honouring it.
MUSE_REASONING_EFFORT = "low"


def needs_low_reasoning(model: str) -> bool:
    normalized = model.lower()
    return any(marker in normalized for marker in LOW_REASONING_ONLY)


def is_retriable_error(error: Exception) -> Tuple[bool, Optional[float]]:
    """Determine if an error is retriable. Returns (is_retriable, retry_after_seconds)."""
    error_str = str(error).lower()
    retry_after = None
    
    # Try to extract Retry-After from the error response
    # OpenAI SDK wraps the response in the exception
    if hasattr(error, 'response') and error.response is not None:
        response = error.response
        if hasattr(response, 'headers'):
            retry_after_header = response.headers.get('Retry-After')
            if retry_after_header:
                try:
                    retry_after = float(retry_after_header)
                except ValueError:
                    pass
    
    # Rate limit errors
    if "rate_limit" in error_str or "rate limit" in error_str:
        return True, retry_after
    if "429" in error_str:
        return True, retry_after
    
    # Server errors (5xx)
    if "500" in error_str or "502" in error_str or "503" in error_str or "504" in error_str:
        return True, retry_after
    if "internal server error" in error_str:
        return True, retry_after
    if "bad gateway" in error_str:
        return True, retry_after
    if "service unavailable" in error_str:
        return True, retry_after
    if "gateway timeout" in error_str:
        return True, retry_after
    
    # Network errors
    if "connection" in error_str:
        return True, retry_after
    if "timeout" in error_str:
        return True, retry_after
    if "reset" in error_str or "refused" in error_str:
        return True, retry_after
    
    # CUDA errors (can be transient)
    if "cuda" in error_str:
        return True, retry_after
    
    return False, None


def retry_with_exponential_backoff(func):
    """Decorator to retry a function with exponential backoff."""
    def wrapper(*args, **kwargs):
        last_exception = None
        delay = INITIAL_DELAY
        
        for attempt in range(MAX_RETRIES + 1):
            trace_event(f"{getattr(func, '__name__', 'probe')} attempt {attempt + 1}")
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                trace_event(f"attempt {attempt + 1} raised {type(e).__name__}: {str(e)[:200]}")
                
                if attempt == MAX_RETRIES:
                    # Last attempt failed, don't retry
                    break
                
                is_retriable, retry_after = is_retriable_error(e)
                if not is_retriable:
                    # Non-retriable error, don't retry
                    break
                
                # Use Retry-After header if provided (for rate limits), otherwise use backoff
                if retry_after is not None and retry_after > 0:
                    sleep_time = min(retry_after, MAX_DELAY)
                    print(f"  Retry {attempt + 1}/{MAX_RETRIES} after {sleep_time:.1f}s "
                          f"(from Retry-After header) due to: {type(e).__name__}: {str(e)[:100]}", flush=True)
                else:
                    # Add jitter to avoid thundering herd
                    jitter = random.uniform(0, 0.5)
                    sleep_time = min(delay + jitter, MAX_DELAY)
                    
                    print(f"  Retry {attempt + 1}/{MAX_RETRIES} after {sleep_time:.1f}s "
                          f"due to: {type(e).__name__}: {str(e)[:100]}", flush=True)
                    
                    # Only increase delay if we didn't use Retry-After
                    if retry_after is None:
                        delay *= BACKOFF_FACTOR
                
                time.sleep(sleep_time)
        
        # All retries exhausted, raise the last exception
        raise last_exception
    
    return wrapper


def to_daemon_thread(func, *args):
    """Run blocking probe work on a daemon thread and await the result.

    asyncio.wait_for() cannot interrupt a thread that is already blocked in
    a socket read: when the budget expires the thread is simply abandoned.
    That is safe here only because daemon threads are never joined —
    asyncio.to_thread() instead parks work on a non-daemon executor thread,
    and both asyncio.Runner (300 s, "The executor did not finishing joining
    its threads") and concurrent.futures at interpreter exit join those
    threads indefinitely. Measured: ./run.sh printed its report and then
    froze at exit because gateway probes outlived their 70 s budget inside
    the SDK's own 600 s default timeout.
    """
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    name = getattr(func, "__name__", "probe")

    def run() -> None:
        try:
            result = func(*args)
            error = None
        except BaseException as exception:  # noqa: BLE001 - delivered to the awaiter
            result, error = None, exception

        def deliver() -> None:
            if future.done():
                # Ancestor await was abandoned by wait_for(); the probe
                # result is obsolete and nobody will read it.
                return
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(result)

        try:
            loop.call_soon_threadsafe(deliver)
        except RuntimeError:
            pass  # event loop already closed; nobody is waiting

    threading.Thread(
        target=run,
        name=f"to-daemon-thread-{name}",
        daemon=True,
    ).start()
    return future

# Multi-endpoint support
def get_endpoints() -> List[Dict]:
    """Parse multiple endpoints from environment variables."""
    endpoints = []
    
    # Support both old single URL and new multi-URL format
    base_urls_str = os.getenv("OPENAI_BASE_URLS") or os.getenv("OPENAI_BASE_URL")
    if not base_urls_str:
        return endpoints
    
    # Split by comma for multiple endpoints
    base_urls = [url.strip() for url in base_urls_str.split(",")]
    
    # Get API keys (can be single or comma-separated)
    api_keys_str = os.getenv("API_KEYS") or os.getenv("API_KEY")
    if api_keys_str:
        api_keys = [k.strip() for k in api_keys_str.split(",")]
    else:
        api_keys = []
    
    # Get embedding-specific keys/URLs
    embeddings_api_keys_str = os.getenv("EMBEDDINGS_API_KEYS") or os.getenv("EMBEDDINGS_API_KEY")
    if embeddings_api_keys_str:
        embeddings_api_keys = [k.strip() for k in embeddings_api_keys_str.split(",")]
    else:
        embeddings_api_keys = []
    
    embeddings_base_urls_str = os.getenv("OPENAI_EMBEDDINGS_BASE_URLS") or os.getenv("OPENAI_EMBEDDINGS_BASE_URL")
    if embeddings_base_urls_str:
        embeddings_base_urls = [url.strip() for url in embeddings_base_urls_str.split(",")]
    else:
        embeddings_base_urls = []
    
    # Create endpoint configurations
    for idx, base_url in enumerate(base_urls):
        if not base_url:
            continue
            
        # Use corresponding API key or fall back to first/any
        api_key = api_keys[idx] if idx < len(api_keys) else (api_keys[0] if api_keys else os.getenv("API_KEY"))
        
        # Use corresponding embedding config or fall back to main endpoint
        emb_api_key = embeddings_api_keys[idx] if idx < len(embeddings_api_keys) else (embeddings_api_keys[0] if embeddings_api_keys else api_key)
        emb_base_url = embeddings_base_urls[idx] if idx < len(embeddings_base_urls) else base_url
        
        endpoints.append({
            "id": idx,
            "name": f"Endpoint-{idx+1}",
            "base_url": base_url,
            "api_key": api_key,
            "embedding_api_key": emb_api_key,
            "embedding_base_url": emb_base_url,
            "client": OpenAI(api_key=api_key, base_url=base_url),
            "embedding_client": OpenAI(api_key=emb_api_key, base_url=emb_base_url),
            "models": [],
            "model_metadata": {},
        })
    
    return endpoints

# Global endpoint registry
ENDPOINTS = get_endpoints()
client = ENDPOINTS[0]["client"] if ENDPOINTS else None
embedding_client = ENDPOINTS[0]["embedding_client"] if ENDPOINTS else None
_registry_client = client
_registry_embedding_client = embedding_client


def get_available_models() -> List[str]:
    """Compatibility wrapper for the original single-endpoint API."""
    if client is not None and client is not _registry_client:
        models = client.models.list(timeout=DEFAULT_MODEL_TIMEOUT)
        return [model.id for model in models.data]
    if ENDPOINTS:
        return [model for model, _endpoint_id in get_all_models_from_endpoints()]
    if client is None:
        return []
    models = client.models.list(timeout=DEFAULT_MODEL_TIMEOUT)
    return [model.id for model in models.data]


def get_endpoint_clients(endpoint_id: int = 0):
    """Get client and embedding_client for a specific endpoint."""
    patched_client = client is not None and client is not _registry_client
    patched_embedding = (
        embedding_client is not None
        and embedding_client is not _registry_embedding_client
    )
    if endpoint_id == 0 and (patched_client or patched_embedding):
        active_client = client if patched_client else _registry_client
        active_embedding_client = (
            embedding_client if patched_embedding else _registry_embedding_client
        )
        return active_client, active_embedding_client or active_client
    if not ENDPOINTS and endpoint_id == 0 and client is not None:
        return client, embedding_client or client
    if endpoint_id >= len(ENDPOINTS):
        raise ValueError(f"Endpoint {endpoint_id} not found")
    ep = ENDPOINTS[endpoint_id]
    return ep["client"], ep["embedding_client"]


# Models that answer /v1/responses with molecular_job objects and refuse the
# chat probe outright (400 "Use non-streaming molecular actions"). The gateway
# advertises capabilities.molecular_jobs, but the catalog has been served
# without metadata before, so the aliases are listed here as well.
MOLECULAR_MODELS = frozenset({
    "alias-esmfold2",
    "alias-bioemu2",
    "alias-rfdiffusion3",
    "alias-bindcraft",
    "alias-proteina-complexa",
})

# VGGT answers /v1/chat/completions, but only to its own commands (queue, step,
# finish, download, status). A prompt gets "unknown command 'give'" with 400.
COMMAND_MODELS = frozenset({"vggt-omega-1b", "alias-visual-geometry"})
GEOMETRY_QUEUE_COMMAND = "queue"

# CellGemma (Google DeepMind) predicts single-cell perturbation responses: any
# prompt is answered with signed gene symbols ("+MAP2K4 -RPLP1 ..."), never
# words, so the potato check can never pass. 512 tokens are all genes.
CELL_MARKER = "cellgemma"
CELL_PROBE_MAX_TOKENS = 32
CELL_MIN_GENES = 3
CELL_GENE_TOKEN = re.compile(r"^[+-][A-Z0-9][A-Za-z0-9.\-]*$")


def is_embedding_model(model):
    if "embedding" in model.lower():
        return True
    return model in EMBEDDING_MODELS


def is_reranking_model(model) -> bool:
    return "rerank" in model.lower()


def model_metadata(model: str, endpoint_id: int = 0) -> Dict:
    if endpoint_id >= len(ENDPOINTS):
        return {}
    return ENDPOINTS[endpoint_id].get("model_metadata", {}).get(model, {})


def output_modalities(metadata: Dict) -> List:
    modalities = metadata.get("modalities")
    if isinstance(modalities, dict):
        return modalities.get("output") or []
    return []


def is_molecular_model(model: str, endpoint_id: int = 0) -> bool:
    """A molecular job queue: /v1/responses takes actions, not prompts."""
    if model in MOLECULAR_MODELS:
        return True
    capabilities = model_metadata(model, endpoint_id).get("capabilities")
    return isinstance(capabilities, dict) and bool(capabilities.get("molecular_jobs"))


def is_command_model(model: str, endpoint_id: int = 0) -> bool:
    """VGGT: answers chat completions, but only with one of its commands."""
    if model in COMMAND_MODELS:
        return True
    metadata = model_metadata(model, endpoint_id)
    if str(metadata.get("owned_by") or "").lower() == "vggt":
        return True
    capabilities = metadata.get("capabilities")
    return isinstance(capabilities, dict) and bool(capabilities.get("commands"))


def detect_model_type(model: str, endpoint_id: int = 0) -> str:
    """Return the API capability to probe for a discovered model."""
    metadata = model_metadata(model, endpoint_id)
    model_lower = model.lower()
    task_type = str(metadata.get("task_type") or "").lower()
    pipeline = " ".join(
        str(metadata.get(key) or "").lower()
        for key in ("pipeline_name", "pipeline_class")
    )

    if is_embedding_model(model):
        return "embedding"
    if is_reranking_model(model):
        return "rerank"
    # Molecular queues and command-driven geometry models reject text entirely,
    # so they must be recognised before any prompt-based route.
    if is_molecular_model(model, endpoint_id):
        return "molecular"
    if is_command_model(model, endpoint_id):
        return "commands"
    if CELL_MARKER in model_lower.replace(" ", ""):
        return "cell"
    # alias-clef answers no chat route; the catalog only advertises its own
    # decision route (capabilities ["systemone"], decision_endpoint).
    # The gateway sometimes serves the catalog without that metadata, so the
    # name is the fallback.
    capabilities = [str(c).lower() for c in metadata.get("capabilities") or []]
    if (
        metadata.get("decision_endpoint")
        or "systemone" in capabilities
        or "clef" in model_lower
    ):
        return "decision"
    # Voice models (alias-voice-drama3) synthesise on /audio/speech; the gateway
    # gives no task_type for them, so the name is all we have.
    if (
        "voice" in model_lower
        or "drama" in model_lower
        or "text-to-speech" in task_type
    ):
        return "speech"
    if (
        "qwen-image" in model_lower
        or model_lower == "alias-image"
        or "flux" in model_lower
        or "image generator" in model_lower
        or "image" in task_type
        or "image" in pipeline
    ):
        return "image"
    if (
        "whisper" in model_lower
        or "transcription" in task_type
        or "speech-to-text" in task_type
        or "automatic-speech-recognition" in task_type
    ):
        return "audio"
    if (
        any(marker in task_type for marker in ("ti2v", "t2v", "video"))
        or "video" in pipeline
        or "minimax-h3" in model_lower
        or model_lower == "alias-video"
        or "video" in [str(m).lower() for m in output_modalities(metadata)]
    ):
        return "video"
    if "image" in task_type or "image" in pipeline:
        return "image"
    return "chat"


def get_all_models_from_endpoints() -> List[Tuple[str, int]]:
    """Fetch models from all configured endpoints.
    Returns list of (model_id, endpoint_id) tuples.
    """
    all_models = []
    
    if not ENDPOINTS:
        print("DEBUG: No endpoints configured", flush=True)
        return all_models
    
    for ep in ENDPOINTS:
        try:
            client = ep["client"]
            base_url = ep["base_url"]
            print(f"DEBUG: Fetching models from {ep['name']} ({base_url})...", flush=True)
            models = client.models.list(timeout=DEFAULT_MODEL_TIMEOUT)
            model_list = [model.id for model in models.data]
            metadata = {}
            for model in models.data:
                if hasattr(model, "model_dump"):
                    metadata[model.id] = model.model_dump()
                else:
                    metadata[model.id] = dict(vars(model))
            msg = f"DEBUG: {ep['name']}: Found {len(model_list)} models: {model_list}"
            print(msg, flush=True)
            # Store models in endpoint registry
            ep["models"] = model_list
            ep["model_metadata"] = metadata
            # Add to all_models with endpoint ID
            for model_id in model_list:
                all_models.append((model_id, ep["id"]))
        except Exception as e:
            err_msg = f"DEBUG: {ep['name']}: Error fetching models: {type(e).__name__}: {str(e)}"
            print(err_msg, flush=True)
            import traceback
            traceback.print_exc()
            ep["models"] = []
            ep["model_metadata"] = {}
    
    return all_models


def model_tags(models_with_endpoints: List[Tuple[str, int]]) -> List[str]:
    """Stable identifiers for a discovered model list: "<endpoint_id>:<model>"."""
    return sorted(
        f"{endpoint_id}:{model}" for model, endpoint_id in models_with_endpoints
    )


def load_model_state(path: str = DEFAULT_MODEL_STATE_PATH) -> List[str]:
    """Model tags recorded by the previous run; empty when there is no state."""
    try:
        with open(path) as state_file:
            state = json.load(state_file)
    except (OSError, ValueError):
        return []
    tags = state.get("models") if isinstance(state, dict) else None
    if not isinstance(tags, list):
        return []
    return [str(tag) for tag in tags]


def save_model_state(
    models_with_endpoints: List[Tuple[str, int]],
    path: str = DEFAULT_MODEL_STATE_PATH,
) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w") as state_file:
        json.dump(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "models": model_tags(models_with_endpoints),
            },
            state_file,
            indent=2,
        )


def describe_model_tag(tag: str) -> str:
    endpoint_id, _, model = tag.partition(":")
    if endpoint_id.isdigit() and int(endpoint_id) < len(ENDPOINTS):
        endpoint_name = ENDPOINTS[int(endpoint_id)]["name"]
    elif endpoint_id.isdigit():
        endpoint_name = f"Endpoint-{int(endpoint_id) + 1}"
    else:
        endpoint_name = endpoint_id or "unknown"
    return f"[{endpoint_name}] {model}"


def model_list_change_report(previous: List[str], current: List[str]) -> List[str]:
    """Report models that vanished from (or appeared in) the gateway catalog."""
    previous_tags, current_tags = set(previous), set(current)
    if not current_tags:
        # A gateway failure must not be reported as "every model disappeared".
        return [
            f"Model list: no models discovered this run "
            f"(kept the previous list of {len(previous_tags)})"
        ]
    if not previous_tags:
        return [f"Model list: no previous run recorded, saved {len(current_tags)} models"]
    missing = sorted(previous_tags - current_tags)
    added = sorted(current_tags - previous_tags)
    lines = [f"Models missing since last run ({len(missing)}):"]
    lines.extend([f"  {describe_model_tag(tag)}" for tag in missing] or ["  - none"])
    lines.append(f"Models new since last run ({len(added)}):")
    lines.extend([f"  {describe_model_tag(tag)}" for tag in added] or ["  - none"])
    return lines


def extract_usage_tokens(response):
    usage = getattr(response, "usage", None)
    if not usage:
        return None
    total_tokens = getattr(usage, "total_tokens", None)
    if total_tokens is not None:
        return total_tokens
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    if prompt_tokens is not None or completion_tokens is not None:
        return (prompt_tokens or 0) + (completion_tokens or 0)
    return None


def consume_completion_stream(stream):
    # Keep compatibility with OpenAI-compatible gateways that ignore stream=True
    # and return a regular completion object.
    choices = getattr(stream, "choices", None)
    if choices:
        choice = choices[0]
        message = getattr(choice, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            reasoning = (
                getattr(message, "reasoning_content", None)
                or getattr(message, "reasoning", None)
            )
            return (
                content.strip() if isinstance(content, str) else "",
                reasoning.strip() if isinstance(reasoning, str) else "",
                getattr(choice, "finish_reason", None),
                extract_usage_tokens(stream),
            )

    content_parts = []
    reasoning_parts = []
    finish_reason = None
    tokens_used = None

    for chunk in stream:
        chunk_tokens = extract_usage_tokens(chunk)
        if chunk_tokens is not None:
            tokens_used = chunk_tokens

        choices = getattr(chunk, "choices", None)
        if not choices:
            continue

        choice = choices[0]
        finish_reason = getattr(choice, "finish_reason", None) or finish_reason
        delta = getattr(choice, "delta", None)
        if not delta:
            continue

        content = getattr(delta, "content", None)
        if isinstance(content, str):
            content_parts.append(content)

        reasoning = (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
        )
        if isinstance(reasoning, str):
            reasoning_parts.append(reasoning)
        trace_chunk(
            content if isinstance(content, str) else None,
            reasoning if isinstance(reasoning, str) else None,
        )

    return (
        "".join(content_parts).strip(),
        "".join(reasoning_parts).strip(),
        finish_reason,
        tokens_used,
    )


@retry_with_exponential_backoff
def get_llm_response(prompt, model, endpoint_id: int = 0):
    response = None
    try:
        client, _ = get_endpoint_clients(endpoint_id)
        
        def is_qwen3_model(m):
            """Check if model is Qwen3 family that supports enable_thinking parameter."""
            return (
                "qwen3" in m.lower()
                or "alias-code" in m.lower()  # Qwen3-Coder
                or "alias-large" in m.lower()  # Qwen3-based
                or m.lower() == "alias-mis"  # Qwen3 alias, not alias-mistral5-*
            )
            
        def supports_thinking_toggle(m):
            """Check if model supports the enable_thinking parameter.
            
            Only Qwen3 family models support this. Other models (MiniMax, etc.)
            will return None content if this parameter is sent.
            """
            return is_qwen3_model(m)

        def is_kimi_k3_model(m):
            normalized = m.lower()
            return "kimi-k3" in normalized or "kimi_k3" in normalized

        # Models that always think: handled via module-level LOW_REASONING_ONLY.

        def request_completion(max_tokens):
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "top_p": 0.8,
                "n": 1,
                "max_tokens": max_tokens,
                "stop": None,
                "stream": True,
                "stream_options": {"include_usage": True},
                "presence_penalty": 1.5,
                "frequency_penalty": 0,
                # Bounds the socket per request. A wedged gateway kept this
                # thread alive long after its asyncio budget was abandoned,
                # and shutdown joined it forever.
                "timeout": model_timeout(model),
            }
            if needs_low_reasoning(model):
                # Must be checked BEFORE supports_thinking_toggle: names like
                # "Qwen3.8-2.4T" contain "qwen3" but reject enable_thinking.
                # The Qwen family names the knob thinking_effort; Muse's chat
                # template names it reasoning_effort and ignores the Qwen key.
                effort_key = (
                    "reasoning_effort" if "muse-spark" in model.lower()
                    else "thinking_effort"
                )
                kwargs["extra_body"] = {
                    "chat_template_kwargs": {effort_key: MUSE_REASONING_EFFORT},
                }
            elif supports_thinking_toggle(model):
                kwargs["extra_body"] = {
                    "top_k": 20,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            if is_kimi_k3_model(model):
                kwargs["extra_body"] = {
                    "chat_template_kwargs": {"thinking_effort": "low"},
                }
            trace_event(f"chat request sent (max_tokens={max_tokens})")
            stream = client.chat.completions.create(**kwargs)
            trace_event("response headers received")
            return stream

        response = request_completion(30)
        content, reasoning, finish_reason, tokens_used = consume_completion_stream(response)
        if content and finish_reason != "length":
            return content, tokens_used
        if finish_reason == "length":
            # Thinking models spend the 30-token budget on reasoning before
            # writing the word, which truncates the answer to "pot". Retry with
            # room before judging it, so truncation is not read as wrong output.
            response = request_completion(512)
            content, reasoning_retry, finish_reason, tokens_used = consume_completion_stream(response)
            if content:
                if finish_reason == "length":
                    return (
                        f"An error occurred: Truncated output after 512 tokens: {content!r}",
                        tokens_used,
                    )
                return content, tokens_used
            if reasoning_retry:
                return reasoning_retry[:500], tokens_used
        # Some models (like alias-mis) only output to the reasoning field.
        if reasoning:
            return reasoning[:500], tokens_used
        return "An error occurred: Empty response content from LLM", None
    except UnboundLocalError:
        return "", None
    except Exception as e:
        extra = ""
        has_choices = (
            "response" in locals()
            and response
            and hasattr(response, "choices")
            and response.choices
        )
        if has_choices:
            try:
                first_choice = response.choices[0]
                message = getattr(first_choice, "message", None)
                content = getattr(message, "content", None)
                if message and isinstance(content, str):
                    extra = f" on {content}"
            except Exception:
                extra = ""
        return f"An error occurred: {str(e)}{extra}", None


@retry_with_exponential_backoff
def get_embedding_response(text, model, endpoint_id: int = 0):
    response = None
    try:
        _, embedding_client = get_endpoint_clients(endpoint_id)
        response = embedding_client.embeddings.create(
            model=model,
            input=text,
            timeout=model_timeout(model),
        )
        if response and hasattr(response, "data") and response.data:
            embedding = getattr(response.data[0], "embedding", None)
            if isinstance(embedding, list) and embedding:
                return embedding, extract_usage_tokens(response)
            return "An error occurred: Empty embedding response", None
        else:
            return "An error occurred: Invalid embedding response", None
    except UnboundLocalError:
        return "", None
    except Exception as e:
        return f"An error occurred: {str(e)}", None


def _endpoint_request_config(endpoint_id: int) -> Tuple[str, Dict[str, str]]:
    if endpoint_id >= len(ENDPOINTS):
        raise ValueError(f"Endpoint {endpoint_id} not found")
    endpoint = ENDPOINTS[endpoint_id]
    headers = {}
    if endpoint.get("api_key"):
        headers["Authorization"] = f"Bearer {endpoint['api_key']}"
    return endpoint["base_url"].rstrip("/"), headers


def _specialized_endpoint_candidates(model: str, endpoint_id: int):
    """Yield the requested endpoint, then alternate gateways advertising the model."""
    yield endpoint_id
    for candidate_id, endpoint in enumerate(ENDPOINTS):
        if candidate_id == endpoint_id:
            continue
        if model in endpoint.get("models", []):
            yield candidate_id


@retry_with_exponential_backoff
def get_audio_response(model: str, endpoint_id: int = 0):
    """Exercise an OpenAI-compatible transcription endpoint."""
    try:
        base_url, headers = _endpoint_request_config(endpoint_id)
        audio_path = Path(__file__).with_name("sample.wav")
        if not audio_path.exists():
            return f"An error occurred: Audio fixture not found: {audio_path}", None
        with audio_path.open("rb") as audio_file:
            response = httpx.post(
                f"{base_url}/audio/transcriptions",
                headers=headers,
                files={"file": (audio_path.name, audio_file, "audio/wav")},
                data={"model": model, "language": "en"},
                timeout=40.0,
            )
        response.raise_for_status()
        payload = response.json()
        text = payload.get("text")
        if isinstance(text, str):
            return text or "transcription endpoint responded", None
        return "An error occurred: Invalid transcription response", None
    except Exception as error:
        return f"An error occurred: {error}", None


@retry_with_exponential_backoff
def get_video_response(model: str, endpoint_id: int = 0):
    """Probe the video route without starting an expensive generation job."""
    try:
        last_response = None
        for candidate_id in _specialized_endpoint_candidates(model, endpoint_id):
            base_url, headers = _endpoint_request_config(candidate_id)
            response = httpx.post(
                f"{base_url}/videos",
                headers={**headers, "Content-Type": "application/json"},
                json={"model": model},
                timeout=20.0,
            )
            if response.status_code == 404 or "/videos/sync" in response.text:
                # alias-video only answers the synchronous route, which takes
                # multipart form data; a model-only form gets the backend's
                # "prompt is required" without rendering anything.
                response = httpx.post(
                    f"{base_url}/videos/sync",
                    headers=headers,
                    files={"model": (None, model)},
                    timeout=20.0,
                )
            last_response = response
            endpoint_name = ENDPOINTS[candidate_id].get("name", f"Endpoint-{candidate_id + 1}")
            if response.is_success:
                return f"video endpoint accepted request via {endpoint_name}", None
            # Missing-prompt validation proves routing and the video API are
            # alive without consuming GPUs for a watchdog artifact.
            body = response.text.lower()
            if response.status_code in (400, 422) and "prompt" in body:
                return f"video endpoint healthy via {endpoint_name}", None
            # A catalog gateway may expose the model but not its specialized
            # route. Only that case should fall through to another endpoint.
            if response.status_code != 404:
                response.raise_for_status()
        if last_response is not None:
            last_response.raise_for_status()
        return "An error occurred: Invalid video response", None
    except Exception as error:
        return f"An error occurred: {error}", None


IMAGE_PROMPT = "a potato"
SPEECH_INPUT = "potato"
# systemone takes typed questions, not a prompt: a "choice" question needs a
# criteria object, and only "potato" is right for this state.
DECISION_STATE = "The word is potato."
DECISION_QUESTION = {
    "type": "choice",
    "instructions": "Which word does the text say?",
    "criteria": {"potato": "the word potato", "quark": "the word quark"},
}
# Magic numbers of the formats the generators return; a 200 with anything else
# (an error page, an empty string) is not a rendered image or a voice clip.
IMAGE_SIGNATURES = (b"\x89PNG", b"\xff\xd8\xff", b"RIFF", b"GIF8")
AUDIO_SIGNATURES = (b"RIFF", b"ID3", b"\xff\xfb", b"\xff\xf3", b"OggS", b"fLaC")


@retry_with_exponential_backoff
def get_image_response(model: str, endpoint_id: int = 0):
    """Render one small image and check that real image bytes come back."""
    try:
        base_url, headers = _endpoint_request_config(endpoint_id)
        response = httpx.post(
            f"{base_url}/images/generations",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "model": model,
                "prompt": IMAGE_PROMPT,
                "n": 1,
                "size": "50x50",
                "num_inference_steps": 4,
                "response_format": "b64_json",
            },
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json().get("data") or []
        encoded = data[0].get("b64_json") if data and isinstance(data[0], dict) else None
        if not isinstance(encoded, str) or not encoded:
            return "An error occurred: Image response carries no b64_json", None
        image = base64.b64decode(encoded)
        if not image.startswith(IMAGE_SIGNATURES):
            return "An error occurred: Image response is not an image", None
        # Never return the payload itself: it would land in the report and DB.
        return f"image rendered ({len(image)} bytes)", None
    except Exception as error:
        return f"An error occurred: {error}", None


@retry_with_exponential_backoff
def get_speech_response(model: str, endpoint_id: int = 0):
    """Synthesise one word on /audio/speech and check that audio comes back."""
    try:
        base_url, headers = _endpoint_request_config(endpoint_id)
        response = httpx.post(
            f"{base_url}/audio/speech",
            headers={**headers, "Content-Type": "application/json"},
            json={"model": model, "input": SPEECH_INPUT},
            timeout=60.0,
        )
        response.raise_for_status()
        audio = response.content
        if not audio.startswith(AUDIO_SIGNATURES):
            return "An error occurred: Speech response is not audio", None
        return f"speech synthesised ({len(audio)} bytes)", None
    except Exception as error:
        return f"An error occurred: {error}", None


@retry_with_exponential_backoff
def get_decision_response(model: str, endpoint_id: int = 0):
    """Ask the advertised decision route a two-way choice with one right answer."""
    try:
        base_url, headers = _endpoint_request_config(endpoint_id)
        route = model_metadata(model, endpoint_id).get("decision_endpoint") or "/v1/systemone"
        # base_url already ends in /v1; the advertised route is root-relative.
        root = base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url
        response = httpx.post(
            f"{root}/{route.lstrip('/')}",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "model": model,
                "state": {"text": DECISION_STATE},
                "questions": {"word": DECISION_QUESTION},
            },
            timeout=60.0,
        )
        if response.status_code == 404:
            return f"An error occurred: Advertised route {route} is not served (404)", None
        response.raise_for_status()
        answer = (response.json().get("answers") or {}).get("word")
        if not isinstance(answer, dict) or "choice" not in answer:
            return "An error occurred: Invalid decision response", None
        summary = f"decision: {answer['choice']} (confidence {answer.get('confidence')})"
        if answer["choice"] == "potato":
            return summary, None
        return f"Wrong decision: {summary}", None
    except Exception as error:
        return f"An error occurred: {error}", None


RERANK_QUERY = "potato"
# A molecular action, not a prompt: {action: queue} reports the model's GPU
# workers without submitting, spending GPU time or creating a job.
MOLECULAR_PROBE_ACTION = {"action": "queue"}
# One document that must win for the query, and one that must not. A reranking
# model that cannot separate them is broken even when the route answers 200.
RERANK_DOCUMENTS = (
    "a potato is a starchy root vegetable",
    "quantum chromodynamics describes the gluon field",
)


@retry_with_exponential_backoff
def get_rerank_response(model: str, endpoint_id: int = 0):
    """Exercise an OpenAI-compatible rerank endpoint (Jina/Cohere style)."""
    try:
        base_url, headers = _endpoint_request_config(endpoint_id)
        response = httpx.post(
            f"{base_url}/rerank",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "model": model,
                "query": RERANK_QUERY,
                "documents": list(RERANK_DOCUMENTS),
            },
            timeout=40.0,
        )
        response.raise_for_status()
        payload = response.json()
        results = payload.get("results")
        if not isinstance(results, list) or len(results) < len(RERANK_DOCUMENTS):
            return "An error occurred: Invalid rerank response", None
        scores = {
            item.get("index"): item.get("relevance_score")
            for item in results
            if isinstance(item, dict)
        }
        relevant, irrelevant = scores.get(0), scores.get(1)
        if not isinstance(relevant, (int, float)) or not isinstance(
            irrelevant, (int, float)
        ):
            return "An error occurred: Invalid rerank response", None
        summary = f"rerank scores: relevant={relevant:.4f} irrelevant={irrelevant:.4f}"
        if relevant > irrelevant:
            return summary, None
        # The route works, but the ranking is wrong: report it like a model that
        # answered the wrong word.
        return f"Wrong ranking: {summary}", None
    except Exception as error:
        return f"An error occurred: {error}", None


MOLECULAR_PROBE_TIMEOUT = 30.0
GEOMETRY_PROBE_TIMEOUT = 30.0


def _root_url(base_url: str) -> str:
    """Drop the /v1 suffix: /v1/responses is advertised root-relative."""
    return base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url


@retry_with_exponential_backoff
def get_molecular_response(model: str, endpoint_id: int = 0):
    """Ask a molecular queue for its state instead of submitting GPU work.

    These models refuse prompts (400 on /v1/chat/completions) and answer only
    POST /v1/responses with `input` as a JSON *string* holding an action. The
    probe asks for the queue, which costs no GPU time and is answered in <1s,
    and the route is proven by a molecular.queue object coming back: a 200 from
    the router says nothing, because the router completes without the job.
    """
    try:
        base_url, headers = _endpoint_request_config(endpoint_id)
        response = httpx.post(
            f"{_root_url(base_url)}/v1/responses",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "model": model,
                "stream": False,
                "input": json.dumps(MOLECULAR_PROBE_ACTION),
            },
            timeout=MOLECULAR_PROBE_TIMEOUT,
        )
        if response.status_code == 404:
            return "An error occurred: Molecular queue route is not served (404)", None
        response.raise_for_status()
        job = (response.json() or {}).get("molecular_job")
        if not isinstance(job, dict) or job.get("object") != "molecular.queue":
            return "An error occurred: Not a molecular queue response", None
        summary = (
            f"molecular queue: {job.get('queued')} queued, {job.get('running')} running, "
            f"{job.get('model_workers_ready')} workers ready"
        )
        # Ready workers are what a submit needs. A reachable but unstaffed
        # queue is the molecular twin of a chat model answering 503.
        if job.get("model_workers_ready"):
            return summary, None
        return f"An error occurred: No worker is ready for this model ({summary})", None
    except Exception as error:
        return f"An error occurred: {error}", None


@retry_with_exponential_backoff
def get_geometry_response(model: str, endpoint_id: int = 0):
    """Ask VGGT for its queue state; it renders only from the commands route.

    vggt-omega-1b takes chat completions, but the message body is the command
    line: "queue" is answered with the session/GPU state in <1s, while any
    prose is rejected with 400 "unknown command 'give'". The probe never
    starts a reconstruction (that needs uploaded photos and a session).
    """
    try:
        base_url, headers = _endpoint_request_config(endpoint_id)
        response = httpx.post(
            f"{base_url}/chat/completions",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "model": model,
                "stream": False,
                "messages": [{"role": "user", "content": GEOMETRY_QUEUE_COMMAND}],
            },
            timeout=GEOMETRY_PROBE_TIMEOUT,
        )
        response.raise_for_status()
        choices = (response.json() or {}).get("choices") or []
        message = choices[0].get("message") if choices and isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        queue = geometry_queue(content)
        if queue is None:
            return "An error occurred: Not a geometry command response", None
        summary = (
            f"geometry queue: gpu_busy={queue.get('gpu_busy')}, "
            f"waiting={queue.get('waiting')} sessions"
        )
        # Busy or waiting is the model's own state, not a failure; only a reply
        # without the queue object means the command route is broken.
        return summary, None
    except Exception as error:
        return f"An error occurred: {error}", None


def get_cell_response(model: str, endpoint_id: int = 0):
    """CellGemma answers with signed gene symbols; a short run of them is health.

    Truncation is expected (it never stops on its own), so finish_reason is
    ignored and only the shape of the tokens is checked.
    """
    try:
        base_url, headers = _endpoint_request_config(endpoint_id)
        response = httpx.post(
            f"{base_url}/chat/completions",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "model": model,
                "stream": False,
                "max_tokens": CELL_PROBE_MAX_TOKENS,
                "messages": [{"role": "user", "content": "potato"}],
            },
            timeout=GEOMETRY_PROBE_TIMEOUT,
        )
        response.raise_for_status()
        body = response.json() or {}
        choices = body.get("choices") or []
        message = choices[0].get("message") if choices and isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        genes = [t for t in str(content or "").split() if CELL_GENE_TOKEN.match(t)]
        if len(genes) < CELL_MIN_GENES:
            return f"An error occurred: Not a gene list: {str(content)[:100]!r}", None
        tokens = (body.get("usage") or {}).get("completion_tokens")
        return f"gene list: {' '.join(genes[:3])} ... ({len(genes)} genes)", tokens
    except Exception as error:
        return f"An error occurred: {error}", None


def geometry_queue(content):
    """Pull the queue object out of a command reply ("{...}"), else None."""
    if not isinstance(content, str) or not content.strip():
        return None
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    queue = parsed.get("queue") if isinstance(parsed, dict) else None
    return queue if isinstance(queue, dict) else None


def shorten_error(reason: str, limit: int = MAX_ERROR_REASON_CHARS) -> str:
    """Cap a failure reason so a huge model payload never reaches a report."""
    text = str(reason)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}… [+{len(text) - limit} chars dropped]"


def _endpoint_label(endpoint_id: int) -> str:
    if endpoint_id < len(ENDPOINTS):
        return ENDPOINTS[endpoint_id].get("name", f"Endpoint-{endpoint_id}")
    return f"Endpoint-{endpoint_id}"


def log_failure(model, endpoint_id: int, reason, elapsed=None, model_type=None,
                trace: Optional[ProbeTrace] = None) -> None:
    """Append one failed probe to the failure log; never raise into the probe."""
    try:
        if model_type is None:
            model_type = detect_model_type(model, endpoint_id)
    except Exception as exc:  # detection itself failing is worth logging too
        model_type = f"unknown ({exc!r})"
    detail = _DATA_URL_RE.sub(lambda m: f"{m.group(1)}<{len(m.group(2))} chars>", str(reason))
    entry = {
        "run": RUN_ID,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "endpoint": _endpoint_label(endpoint_id),
        "model": model,
        "type": model_type,
        "elapsed_s": round(elapsed, 2) if elapsed is not None else None,
        "reason": shorten_error(detail, MAX_FAILURE_LOG_DETAIL_CHARS),
    }
    if trace is not None:
        entry["trace"] = trace.as_dict()
    try:
        path = Path(FAILURE_LOG_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _failure_log_lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def read_failure_log(run: Optional[str] = None, path: Optional[str] = None) -> List[dict]:
    """Entries of one run (default: the most recent run in the log)."""
    try:
        lines = Path(path or FAILURE_LOG_PATH).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    entries = []
    for line in lines:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not entries:
        return []
    run = run or entries[-1].get("run")
    return [e for e in entries if e.get("run") == run]


def check_model(model, word, prompt, endpoint_id: int = 0):
    """Probe a model, keeping the failure reason short enough to report.

    The full reason (up to MAX_FAILURE_LOG_DETAIL_CHARS) goes to the failure log.
    """
    start = time.monotonic()
    trace = ProbeTrace()
    _probe_traces[(model, endpoint_id)] = trace
    _current_trace.trace = trace
    try:
        ok, response, tokens_used = _probe_model(model, word, prompt, endpoint_id)
    except Exception as exc:
        import traceback
        if _probe_traces.pop((model, endpoint_id), None) is trace:
            log_failure(model, endpoint_id, f"Probe crashed: {exc!r}\n{traceback.format_exc()}",
                        time.monotonic() - start, trace=trace)
        raise
    finally:
        _current_trace.trace = None
    # A probe the event loop already gave up on was logged as a timeout;
    # it popped the trace, so do not log the same probe twice.
    owned = _probe_traces.get((model, endpoint_id)) is trace
    if owned:
        _probe_traces.pop((model, endpoint_id), None)
    if ok:
        return ok, response, tokens_used
    if owned:
        log_failure(model, endpoint_id, response, time.monotonic() - start, trace=trace)
    return False, shorten_error(str(response)), tokens_used


def _probe_model(model, word, prompt, endpoint_id: int = 0):
    model_type = detect_model_type(model, endpoint_id)
    if model_type == "embedding":
        response, tokens_used = get_embedding_response(word, model, endpoint_id)
        if response == "An error occurred: Empty embedding response":
            return False, response, tokens_used
        if response == "An error occurred: Invalid embedding response":
            return False, response, tokens_used
        if isinstance(response, list):
            return True, response, tokens_used
        if "CUDA error:" in response:
            return False, response, tokens_used
        if "Internal Server Error" in response:
            return False, response, tokens_used
        return False, response, tokens_used

    if model_type == "rerank":
        response, tokens_used = get_rerank_response(model, endpoint_id)
        return (
            not response.startswith(("An error occurred:", "Wrong ranking:")),
            response,
            tokens_used,
        )

    if model_type == "audio":
        response, tokens_used = get_audio_response(model, endpoint_id)
        return not response.startswith("An error occurred:"), response, tokens_used

    if model_type == "video":
        response, tokens_used = get_video_response(model, endpoint_id)
        return not response.startswith("An error occurred:"), response, tokens_used

    if model_type == "image":
        response, tokens_used = get_image_response(model, endpoint_id)
        return not response.startswith("An error occurred:"), response, tokens_used

    if model_type == "speech":
        response, tokens_used = get_speech_response(model, endpoint_id)
        return not response.startswith("An error occurred:"), response, tokens_used

    if model_type == "decision":
        response, tokens_used = get_decision_response(model, endpoint_id)
        return (
            not response.startswith(("An error occurred:", "Wrong decision:")),
            response,
            tokens_used,
        )

    if model_type == "molecular":
        response, tokens_used = get_molecular_response(model, endpoint_id)
        return not response.startswith("An error occurred:"), response, tokens_used

    if model_type == "commands":
        response, tokens_used = get_geometry_response(model, endpoint_id)
        return not response.startswith("An error occurred:"), response, tokens_used

    if model_type == "cell":
        response, tokens_used = get_cell_response(model, endpoint_id)
        return not response.startswith("An error occurred:"), response, tokens_used

    response, tokens_used = get_llm_response(prompt, model, endpoint_id)
    if response == "An error occurred: Empty response content from LLM":
        return False, response, tokens_used
    if response == "An error occurred: Invalid response from LLM":
        return False, response, tokens_used
    if word.lower() in response.lower():
        return True, response, tokens_used
    if "CUDA error:" in response:
        return False, response, tokens_used
    if "Internal Server Error" in response:
        return False, response, tokens_used
    if response.startswith("An error occurred:"):
        return False, response, tokens_used
    # Model answered, but not with the expected word. Show its actual output
    # as the failure reason instead of a bare FAIL.
    return False, f"Wrong output: {response}", tokens_used


class ModelStatus(Static):
    def __init__(self, model, endpoint_id=0):
        self.model = model
        self.endpoint_id = endpoint_id
        self.status = "PENDING"
        self.error = None
        self.elapsed = None
        self.thinking = needs_low_reasoning(model)
        super().__init__("", classes="thinking" if self.thinking else "pending")

    def render(self):
        max_width = 30
        if self.app:
            columns = 3
            gutter = 2
            grid_padding = 4
            cell_padding = 4
            border_width = 2
            available = self.app.size.width - grid_padding
            available -= (columns - 1) * gutter
            column_width = max(available // columns, 1)
            max_width = max(column_width - cell_padding - border_width, 4)

        def truncate_text(value: str) -> str:
            if len(value) <= max_width:
                return value
            if max_width <= 1:
                return "…"
            return f"{value[:max_width - 1]}…"

        model_text = truncate_text(self.model)
        if self.status == "FAIL" and self.error:
            # One line: model name, then the error. Color shows OK/FAIL.
            err = str(self.error).replace("\n", " ")
            return truncate_text(f"{model_text} {err}")
        return model_text

    def set_status(self, status, error=None):
        self.status = status
        self.error = error
        self.update(self.render())
        self.remove_class("pending", "ok", "fail", "thinking")
        if status == "OK":
            self.add_class("ok")
        elif status == "FAIL":
            self.add_class("fail")
        elif self.thinking:
            self.add_class("thinking")
        else:
            self.add_class("pending")

    def set_elapsed(self, elapsed):
        self.elapsed = elapsed
        if elapsed is None:
            self.border_title = ""
        else:
            self.border_title = f"{elapsed:.2f}s"
        self.refresh()


class WatchdogApp(App):
    CSS = """
    Screen {
        layout: vertical;
        background: #0f1217;
        color: #e6e6e6;
    }

    #title {
        height: 1;
        padding: 0 2;
        text-style: bold;
        background: #161b22;
    }

    #grid {
        layout: grid;
        grid-size: 3;
        grid-columns: 1fr 1fr 1fr;
        grid-gutter: 1 2;
        padding: 1 2;
    }

    #status {
        height: 1;
        padding: 0 2;
        color: #9aa4b2;
        background: #161b22;
    }

    ModelStatus {
        padding: 0 1;
        height: 1;
        text-align: left;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        min-width: 0;
        overflow: hidden hidden;
        content-align: left middle;
    }

    ModelStatus.pending {
        background: #1b1f2a;
        color: #9aa4b2;
    }

    ModelStatus.thinking {
        background: #332a10;
        color: #f5d76e;
    }

    ModelStatus.ok {
        background: #0f2b1a;
        color: #7de6b4;
    }

    ModelStatus.fail {
        background: #351315;
        color: #ff9a9a;
    }
    """

    def __init__(self):
        super().__init__()
        self.model_widgets = {}
        self.models = []
        self.previous_models = []
        self.current_models = []
        self.grid = None
        self.status_line = None

    def compose(self) -> ComposeResult:
        yield Static("Blablador Watchdog", id="title")
        self.grid = Container(id="grid")
        yield self.grid
        self.status_line = Static("Loading models...", id="status")
        yield self.status_line

    async def on_mount(self):
        await self.load_models()

    async def load_models(self):
        if self.status_line:
            self.status_line.update("Loading models...")
        discovered_models = await to_daemon_thread(get_all_models_from_endpoints)
        self.previous_models = load_model_state()
        if discovered_models:
            save_model_state(discovered_models)
        self.current_models = model_tags(discovered_models)
        models_with_endpoints = list(discovered_models)
        self.models_with_endpoints = models_with_endpoints
        self.model_widgets = {}

        if not models_with_endpoints:
            if self.status_line:
                self.status_line.update("No models available.")
            return

        # Group models by endpoint for display
        for model, endpoint_id in models_with_endpoints:
            endpoint_name = ENDPOINTS[endpoint_id]["name"] if endpoint_id < len(ENDPOINTS) else f"Endpoint-{endpoint_id}"
            widget = ModelStatus(model, endpoint_id)
            widget.model = model  # Store original model name
            widget.endpoint_id = endpoint_id  # Store endpoint ID
            self.model_widgets[(model, endpoint_id)] = widget
            if self.grid:
                self.grid.mount(widget)

        if self.status_line:
            self.status_line.update(f"Testing {len(models_with_endpoints)} model-endpoint pairs...")
        self.run_worker(self.run_checks(), exclusive=True)

    async def run_checks(self):
        word = "potato"
        prompt = (
            f"Give me ONLY a word. The word is {word}. Nothing else. "
            "No sentences, no explanations, no definitions. Just the word."
        )
        successes = []
        failures = []

        def format_tokens_per_s(value):
            if value is None:
                return "n/a"
            return f"{value:.1f} tok/s"

        def tokens_sort_key(tokens_per_s):
            if tokens_per_s is None:
                return -1
            return tokens_per_s

        limit = asyncio.Semaphore(MAX_CONCURRENT_PROBES)

        async def check_one(model: str, endpoint_id: int):
            async with limit:
                start = time.monotonic()
                timeout = model_timeout(model)
                try:
                    ok, response, tokens_used = await asyncio.wait_for(
                        to_daemon_thread(check_model, model, word, prompt, endpoint_id),
                        timeout=timeout,
                    )
                except asyncio.TimeoutError:
                    elapsed = time.monotonic() - start
                    reason = timeout_failure(model, endpoint_id, timeout, elapsed)
                    return model, endpoint_id, False, shorten_error(reason), elapsed, None
                elapsed = time.monotonic() - start
                return model, endpoint_id, ok, response, elapsed, tokens_used

        tasks = [asyncio.create_task(check_one(model, ep_id)) for model, ep_id in self.models_with_endpoints]
        total = len(tasks)
        for index, task in enumerate(asyncio.as_completed(tasks), start=1):
            result = await task
            if len(result) == 5:
                # Old format
                model, ok, response, elapsed, tokens_used = result
                endpoint_id = 0
            else:
                # New format with endpoint
                model, endpoint_id, ok, response, elapsed, tokens_used = result
            if self.status_line:
                endpoint_name = ENDPOINTS[endpoint_id]["name"] if endpoint_id < len(ENDPOINTS) else f"Endpoint-{endpoint_id}"
                self.status_line.update(f"Testing {index}/{total}: {model} [{endpoint_name}]")
            widget = self.model_widgets.get((model, endpoint_id))
            error_msg = None if ok else response
            if widget:
                widget.set_status("OK" if ok else "FAIL", error=error_msg)
                widget.set_elapsed(elapsed)
            tokens_per_s = None
            if tokens_used and elapsed and elapsed > 0:
                tokens_per_s = tokens_used / elapsed
            await record_metric(
                model, ok, elapsed, tokens_used, tokens_per_s, error_msg
            )
            if ok:
                successes.append((model, endpoint_id, elapsed, tokens_per_s))
            else:
                failures.append((model, endpoint_id, response, elapsed, tokens_per_s))

        successes.sort(key=lambda item: tokens_sort_key(item[3]), reverse=True)
        failures.sort(key=lambda item: tokens_sort_key(item[4]), reverse=True)

        report_lines = model_list_change_report(self.previous_models, self.current_models)
        report_lines.append("")
        report_lines.append(f"Successes ({len(successes)}):")
        if successes:
            for model, endpoint_id, elapsed, tokens_per_s in successes:
                endpoint_name = ENDPOINTS[endpoint_id]["name"] if endpoint_id < len(ENDPOINTS) else f"Endpoint-{endpoint_id}"
                tps_str = format_tokens_per_s(tokens_per_s)
                line = f"[{endpoint_name}] {model} :: {elapsed:.2f}s :: {tps_str}"
                report_lines.append(line)
        else:
            report_lines.append("- none")
        report_lines.extend(["", f"Failures ({len(failures)}):"])
        if failures:
            for model, endpoint_id, error, elapsed, tokens_per_s in failures:
                endpoint_name = ENDPOINTS[endpoint_id]["name"] if endpoint_id < len(ENDPOINTS) else f"Endpoint-{endpoint_id}"
                tps_str = format_tokens_per_s(tokens_per_s)
                line = f"[{endpoint_name}] {model} :: {error} :: {elapsed:.2f}s :: {tps_str}"
                report_lines.append(line)
        else:
            report_lines.append("- none")
        report = "\n".join(report_lines)
        self.exit(message=report)


async def run_quiet():
    has_api_key = bool(os.getenv("API_KEY"))
    print(f"DEBUG: API_KEY set: {has_api_key}", flush=True)
    
    # Print configured endpoints
    if ENDPOINTS:
        print(f"DEBUG: Configured {len(ENDPOINTS)} endpoint(s):", flush=True)
        for ep in ENDPOINTS:
            print(f"  - {ep['name']}: {ep['base_url']}", flush=True)
    else:
        print("DEBUG: No endpoints configured", flush=True)
        return
    
    word = "potato"
    prompt = (
        f"Give me ONLY a word. The word is {word}. Nothing else. "
        "No sentences, no explanations, no definitions. Just the word."
    )
    discovered_models = await to_daemon_thread(get_all_models_from_endpoints)
    previous_models = load_model_state()
    if discovered_models:
        save_model_state(discovered_models)
    current_models = model_tags(discovered_models)
    models_with_endpoints = list(discovered_models)
    if not models_with_endpoints:
        print("No models available.")
        print("\n".join(model_list_change_report(previous_models, current_models)))
        return

    limit = asyncio.Semaphore(MAX_CONCURRENT_PROBES)

    async def check_one(model: str, endpoint_id: int):
        endpoint_name = ENDPOINTS[endpoint_id]["name"] if endpoint_id < len(ENDPOINTS) else f"Endpoint-{endpoint_id}"
        async with limit:
            start = time.monotonic()
            timeout = model_timeout(model)
            try:
                ok, response, tokens_used = await asyncio.wait_for(
                    to_daemon_thread(check_model, model, word, prompt, endpoint_id),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                elapsed = time.monotonic() - start
                reason = timeout_failure(model, endpoint_id, timeout, elapsed)
                return model, endpoint_name, False, shorten_error(reason), elapsed, None
            elapsed = time.monotonic() - start
            return model, endpoint_name, ok, response, elapsed, tokens_used

    tasks = [asyncio.create_task(check_one(model, ep_id)) for model, ep_id in models_with_endpoints]
    successes = []
    failures = []

    for task in asyncio.as_completed(tasks):
        result = await task
        if len(result) == 5:
            # Old format (shouldn't happen now)
            model, ok, response, elapsed, tokens_used = result
            endpoint_name = "unknown"
        else:
            # New format with endpoint
            model, endpoint_name, ok, response, elapsed, tokens_used = result
        tokens_per_s = None
        if tokens_used and elapsed and elapsed > 0:
            tokens_per_s = tokens_used / elapsed
        error_msg = None if ok else response
        await record_metric(
            model, ok, elapsed, tokens_used, tokens_per_s, error_msg
        )
        if ok:
            successes.append((model, endpoint_name, elapsed, tokens_per_s))
        else:
            failures.append((model, endpoint_name, response, elapsed, tokens_per_s))

    successes.sort(key=lambda x: x[2] if x[2] else -1, reverse=True)
    failures.sort(key=lambda x: x[3] if x[3] else -1, reverse=True)

    def fmt_tps(val):
        return f"{val:.1f} tok/s" if val else "n/a"

    print("\n".join(model_list_change_report(previous_models, current_models)))
    print(f"\nSuccesses ({len(successes)}):")
    if successes:
        for model, endpoint_name, elapsed, tokens_per_s in successes:
            print(f"  [{endpoint_name}] {model} :: {elapsed:.2f}s :: {fmt_tps(tokens_per_s)}")
    else:
        print("  - none")

    print(f"\nFailures ({len(failures)}):")
    if failures:
        for model, endpoint_name, error, elapsed, tokens_per_s in failures:
            tps_str = fmt_tps(tokens_per_s)
            print(f"  [{endpoint_name}] {model} :: {error} :: {elapsed:.2f}s :: {tps_str}")
    else:
        print("  - none")


if __name__ == "__main__":
    import sys
    if "--failures" in sys.argv[1:]:
        entries = read_failure_log()
        if not entries:
            print(f"No failures logged in {FAILURE_LOG_PATH}")
        else:
            print(f"# Failures of run {entries[0]['run']} ({len(entries)}) from {FAILURE_LOG_PATH}")
            for entry in entries:
                print(json.dumps(entry, ensure_ascii=False))
    elif any(arg in ("--quiet", "-q") for arg in sys.argv[1:]):
        asyncio.run(run_quiet())
    else:
        WatchdogApp().run()
