import re
import io
import contextvars
import itertools
import csv
import json
import re
import time
import queue
import threading
import requests
import os
import uuid
import atexit
import hashlib
import hmac
import math
import sys
import sysconfig
from contextlib import contextmanager
from datetime import datetime, timezone
import traceback

from contextvars import ContextVar
from langchain_core.tracers.context import register_configure_hook

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage


# Context variable used to automatically attach TokenScope
# to LangChain and LangGraph executions.

_tracker_context = ContextVar(
    "tokenscope_tracker",
    default=None
)

register_configure_hook(
    _tracker_context,
    inheritable=True
)

# Application execution metadata
_metadata_context = ContextVar(
    "tokenscope_metadata",
    default={}
)


@contextmanager
def context(workflow=None, feature=None, user_id=None, session_id=None):
    """
    Attach application context to LLM calls.

    session_id identifies one conversation (for example a chat session) and
    can span many runs. Nested contexts inherit metadata from their parent.
    """

    current = _metadata_context.get()

    metadata = {
        **current,
        **{
            key: value
            for key, value in {
                "workflow": workflow,
                "feature": feature,
                "user_id": user_id,
                "session_id": session_id
            }.items()
            if value is not None
        }
    }

    token = _metadata_context.set(metadata)

    try:
        yield

    finally:
        _metadata_context.reset(token)


# ---------------------------------------------------------------------
# WORKFLOW RUN CONTEXT
# ---------------------------------------------------------------------
#
# trace_id   one LangChain callback tree (set by the SDK, unchanged).
# run_id     one workflow execution chosen by the application with
#            tokenscope.run(). It can span several graph.invoke() calls
#            and, unlike trace_id, is also available outside LangChain.
# session_id one conversation, set with context() or run(). It can span
#            many runs and is stored in the existing session_id column.

_run_context = ContextVar(
    "tokenscope_run_id",
    default=None
)


@contextmanager
def run(workflow=None, feature=None, user_id=None, run_id=None,
        session_id=None):
    """
    Group every LLM call made inside the block into one workflow run.

    Yields the run_id. Also applies the same workflow, feature, user_id and
    session_id metadata as context(). A nested run() starts a new, separate
    run.
    """

    new_run_id = run_id or str(uuid.uuid4())
    token = _run_context.set(new_run_id)

    try:
        with context(
            workflow=workflow,
            feature=feature,
            user_id=user_id,
            session_id=session_id
        ):
            yield new_run_id

    finally:
        _run_context.reset(token)


# ---------------------------------------------------------------------
# INPUT COMPOSITION PROFILING
# ---------------------------------------------------------------------
#
# Splits the input of an LLM call into components (system prompt, tool
# definitions, conversation history, retrieved context, current user
# message) so advice can say WHAT makes the input large.
#
# Components:
#   system     system messages
#   tools      tool definitions sent with the request AND tool results
#              returned to the model (item kinds tool_definitions and
#              tool_result stay distinguishable in the items)
#   history    earlier conversation messages
#   retrieved  messages tagged with section("retrieved_context")
#   user       the current (last) user message
#
# Privacy: only character counts, estimated token counts and keyed HMAC
# fingerprints are produced. No prompt text is ever stored or sent.
# Fingerprints are produced only when TOKENSCOPE_FINGERPRINT_KEY (or the
# fingerprint_key argument of TokenTracker) is set, so fingerprints made
# with different keys are never silently compared. Keep the key secret
# and stable: changing it makes old fingerprints incomparable.
#
# Token counts are ESTIMATES (characters / 4). When the provider reports
# complete input usage, components are scaled so they add up exactly to
# that figure (basis "scaled_to_input_total"). They are never added to the
# measured token totals.
#
# The profiler is framework-independent: build_profile() accepts plain
# items, and _langchain_items() is only one adapter that produces them.

PROFILE_BASIS_RAW = "raw_estimate"
PROFILE_BASIS_SCALED = "scaled_to_input_total"
PROFILE_COMPONENTS = ("system", "tools", "history", "retrieved", "user")
MAX_PROFILE_ITEMS = 30
MAX_PROFILE_HEAD = 10
CHARS_PER_TOKEN = 4

# Set additional_kwargs={"tokenscope_section": "retrieved_context"} on a
# message to have it counted as retrieved context.
SECTION_TAG_KEY = "tokenscope_section"

SECTION_KINDS = ("retrieved_context",)


class _SectionTagger:
    """Marks messages as belonging to a section. See section()."""

    def __init__(self, kind):
        self.kind = kind
        self._open = True

    def tag(self, messages):
        """
        Mark a message, or a list of messages, as this section.

        Returns the argument, so it can wrap a message inline. The tag is
        stored in the message's additional_kwargs, which the supported
        provider integrations do not send to the provider.
        """

        if not self._open:
            raise RuntimeError(
                "This section() block has ended; tag messages inside it."
            )

        batch = messages if isinstance(messages, (list, tuple)) else [messages]

        for message in batch:
            extra = getattr(message, "additional_kwargs", None)

            if isinstance(extra, dict):
                extra[SECTION_TAG_KEY] = self.kind

        return messages

    def message(self, content):
        """A new user message already marked as this section."""

        return self.tag(HumanMessage(content=content))


@contextmanager
def section(kind):
    """
    Mark messages as a named section of the input.

        with tokenscope.section("retrieved_context") as retrieved:
            docs = retrieved.message(joined_documents)
            llm.invoke([system, docs, question])

    LangChain messages carry no marker for retrieved text, and the SDK only
    sees the finished message list, so a bare block cannot know which
    messages were built inside it. The block therefore hands out a tagger;
    messages tagged inside it count as retrieved context instead of history
    or user input. Setting additional_kwargs={"tokenscope_section":
    "retrieved_context"} on a message by hand has the same effect.
    """

    if kind not in SECTION_KINDS:
        raise ValueError(
            f"Unsupported section: {kind!r}. "
            f"Supported: {', '.join(SECTION_KINDS)}"
        )

    tagger = _SectionTagger(kind)

    try:
        yield tagger

    finally:
        tagger._open = False


_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "ai": "assistant",
    "tool": "tool_result",
    "function": "tool_result",
}


def _resolve_fingerprint_key(explicit=None):
    key = (
        explicit
        if explicit is not None
        else os.getenv("TOKENSCOPE_FINGERPRINT_KEY", "")
    )

    if isinstance(key, str):
        key = key.encode("utf-8")

    return key or None


def fingerprint(text, key):
    """Keyed fingerprint of text, or None when no key or no text."""

    if not key or not text:
        return None

    return hmac.new(
        key,
        text.encode("utf-8", "replace"),
        hashlib.sha256
    ).hexdigest()[:32]


def estimate_tokens(chars):
    return int(math.ceil(chars / CHARS_PER_TOKEN)) if chars > 0 else 0


def _content_to_text(content):
    """Return (text, number_of_non_text_blocks) for message content."""

    if content is None:
        return "", 0

    if isinstance(content, str):
        return content, 0

    if isinstance(content, list):
        parts = []
        non_text = 0

        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                parts.append(block["text"])
            else:
                non_text += 1

        return "\n".join(parts), non_text

    return str(content), 0


def _langchain_items(messages):
    """Adapter: LangChain messages -> framework-independent items."""

    batch = messages or []

    if batch and isinstance(batch[0], (list, tuple)):
        batch = batch[0]

    items = []

    for message in batch:
        kind = _ROLE_MAP.get(getattr(message, "type", None), "other")

        text, non_text = _content_to_text(getattr(message, "content", None))

        tool_calls = getattr(message, "tool_calls", None)

        if tool_calls:
            try:
                text += "\n" + json.dumps(
                    tool_calls,
                    sort_keys=True,
                    default=str
                )
            except Exception:
                pass

        extra = getattr(message, "additional_kwargs", None)
        tag = (
            "retrieved"
            if isinstance(extra, dict)
            and extra.get(SECTION_TAG_KEY) == "retrieved_context"
            else None
        )

        items.append({
            "kind": kind,
            "text": text,
            "non_text_blocks": non_text,
            "tag": tag,
        })

    return items


def _tool_definition_item(invocation_params):
    """Tool schemas are sent with the request but are not messages."""

    if not isinstance(invocation_params, dict):
        return None

    tools = invocation_params.get("tools") or invocation_params.get("functions")

    if not tools:
        return None

    try:
        text = json.dumps(tools, sort_keys=True, default=str)
    except Exception:
        return None

    return {
        "kind": "tool_definitions",
        "text": text,
        "non_text_blocks": 0,
        "tag": None,
    }


def removable_chars(text):
    """
    Characters that could be dropped without changing meaning: JSON
    indentation, extra spaces and blank lines, and repeated long lines.
    Only this count leaves the process, never the text.
    """
    stripped = text.strip()

    if stripped[:1] in ("{", "[") and "\n" in stripped:
        try:
            compacted = json.dumps(
                json.loads(stripped), separators=(",", ":"), ensure_ascii=False
            )
            return max(0, len(text) - len(compacted))
        except (ValueError, RecursionError):
            pass

    kept, seen, blank = [], set(), False

    for line in text.split("\n"):
        line = line.rstrip()
        body = line.lstrip()

        if not body:
            if not blank:
                kept.append("")
            blank = True
            continue

        blank = False

        if len(body) >= 40:
            if body in seen:
                continue
            seen.add(body)

        # Leading indentation is kept: it can carry meaning.
        indent = line[:len(line) - len(body)]
        kept.append(indent + re.sub(r"[ \t]{2,}", " ", body))

    return max(0, len(text) - len("\n".join(kept)))


def build_profile(items, key=None):
    """
    Build the input-composition profile from framework-independent items.

    Each item: {"kind", "text", "non_text_blocks", "tag"}.
    Components: system, tools, history, retrieved, user. The last user
    message is "user"; every other conversation message is "history".
    """

    last_user = None

    for index, item in enumerate(items):
        if item["kind"] == "user" and not item.get("tag"):
            last_user = index

    sections = []
    components = {name: 0 for name in PROFILE_COMPONENTS}

    for index, item in enumerate(items):
        kind = item["kind"]

        if item.get("tag") == "retrieved":
            component = "retrieved"
        elif kind == "system":
            component = "system"
        elif kind in ("tool_definitions", "tool_result"):
            component = "tools"
        elif kind == "user" and index == last_user:
            component = "user"
        else:
            component = "history"

        text = item.get("text") or ""
        chars = len(text)
        estimated = estimate_tokens(chars)

        components[component] += estimated

        section = {
            "kind": kind,
            "component": component,
            "chars": chars,
            "est_tokens": estimated,
            "fingerprint": fingerprint(text, key),
        }

        # Tool schemas are serialised here, not by the application.
        save = 0 if kind == "tool_definitions" else removable_chars(text)

        if save:
            section["save_chars"] = save

        if item.get("non_text_blocks"):
            section["non_text_blocks"] = int(item["non_text_blocks"])

        sections.append(section)

    truncated = len(sections) > MAX_PROFILE_ITEMS

    if truncated:
        # Keep the start (system prompt, tool definitions) and the end
        # (current message). Merge the middle into one summary item PER
        # COMPONENT, so every item still belongs to exactly one component
        # and component totals remain the sum of their items. At most one
        # merged item per component fits: head + 5 + tail = MAX_PROFILE_ITEMS.
        head = MAX_PROFILE_HEAD
        tail = MAX_PROFILE_ITEMS - head - len(PROFILE_COMPONENTS)
        middle = sections[head:len(sections) - tail]

        merged = []

        for component in PROFILE_COMPONENTS:
            group = [s for s in middle if s["component"] == component]

            if not group:
                continue

            summary = {
                "kind": "other_truncated",
                "component": component,
                "chars": sum(s["chars"] for s in group),
                "est_tokens": sum(s["est_tokens"] for s in group),
                "fingerprint": None,
            }

            save = sum(s.get("save_chars", 0) for s in group)

            if save:
                summary["save_chars"] = save

            non_text = sum(s.get("non_text_blocks", 0) for s in group)

            if non_text:
                summary["non_text_blocks"] = non_text

            merged.append(summary)

        sections = sections[:head] + merged + sections[len(sections) - tail:]

    return {
        "basis": PROFILE_BASIS_RAW,
        "truncated": truncated,
        "items": sections,
        "components": components,
    }


def profile_messages(items, key=None):
    """Profile normalised message items without depending on LangChain.

    Each item is a mapping with ``kind`` and ``text`` fields, and optional
    ``tag`` and ``non_text_blocks`` fields. ``build_profile`` remains as a
    backwards-compatible alias for existing integrations.
    """
    return build_profile(items, key=key)


def _scale_counts(counts, target):
    """Scale integer counts to sum exactly to target (largest remainder)."""

    total = sum(counts.values())

    if total <= 0:
        return {name: 0 for name in counts}

    exact = {name: value * target / total for name, value in counts.items()}
    scaled = {name: int(math.floor(value)) for name, value in exact.items()}

    remainder = target - sum(scaled.values())

    for name in sorted(
        exact, key=lambda n: exact[n] - scaled[n], reverse=True
    )[:remainder]:
        scaled[name] += 1

    return scaled


def finalize_profile(profile, usage):
    """
    Reconcile estimates with the provider's reported input usage.

    Scaling is applied only when input usage is complete and the input has
    no non-text content (images and similar are not counted by the
    estimate, so scaling would mislabel them as text). Otherwise the raw
    estimates are kept and labelled as such.

    When scaled, sum(components) == sum(item estimates) == input_total.
    """

    if not isinstance(profile, dict):
        return None

    result = {
        "basis": profile["basis"],
        "truncated": profile["truncated"],
        "items": [dict(item) for item in profile["items"]],
        "components": dict(profile["components"]),
    }

    try:
        usage = usage or {}
        input_total = usage.get("input_total")
        estimated_total = sum(result["components"].values())

        scalable = (
            usage.get("usage_complete") is True
            and isinstance(input_total, int)
            and not isinstance(input_total, bool)
            and input_total > 0
            and estimated_total > 0
            and not any(item.get("non_text_blocks") for item in result["items"])
        )

        if scalable:
            # 1. Components add up exactly to the measured input.
            result["components"] = _scale_counts(
                result["components"],
                input_total
            )

            # 2. Each component's scaled total is shared among its own items
            #    with the same largest-remainder method, so the items add up
            #    to their component and therefore to the measured input too.
            for component, target in result["components"].items():
                members = [
                    index
                    for index, item in enumerate(result["items"])
                    if item["component"] == component
                ]

                if not members:
                    continue

                shares = _scale_counts(
                    {
                        index: result["items"][index]["est_tokens"]
                        for index in members
                    },
                    target
                )

                for index, value in shares.items():
                    result["items"][index]["est_tokens"] = value

            result["basis"] = PROFILE_BASIS_SCALED

    except Exception:
        pass

    return result


# ---------------------------------------------------------------------
# CALL-SITE CAPTURE
# ---------------------------------------------------------------------

def _normalize_path(path):
    return os.path.normcase(os.path.abspath(path))


_STDLIB_DIRS = tuple(
    _normalize_path(path)
    for path in {
        sysconfig.get_paths().get("stdlib"),
        sysconfig.get_paths().get("platstdlib"),
    }
    if path
)

_THIS_FILE = _normalize_path(__file__)


def _is_user_file(filename):
    """True for the application's own code (not libraries or the stdlib)."""

    if not filename or filename.startswith("<"):
        return False

    path = _normalize_path(filename)

    if path == _THIS_FILE:
        return False

    if "site-packages" in path or "dist-packages" in path:
        return False

    return not any(path.startswith(d + os.sep) for d in _STDLIB_DIRS)


def capture_call_site(max_frames=4, max_depth=200):
    """
    Locate the application code that made the LLM call.

    Returns (call_site, call_chain). call_site is the innermost
    application frame as "file.py:function"; call_chain lists up to
    max_frames application frames from outermost to innermost. Frames in
    libraries (LangChain, LangGraph, site-packages) and the stdlib are
    skipped. Returns (None, None) when no application frame is on the
    stack, for example when a callback runs in another thread.
    """

    frames = []
    frame = sys._getframe(1)
    depth = 0

    while (
        frame is not None
        and depth < max_depth
        and len(frames) < max_frames
    ):
        code = frame.f_code

        if _is_user_file(code.co_filename):
            name = f"{os.path.basename(code.co_filename)}:{code.co_name}"

            if not frames or frames[-1] != name:
                frames.append(name)

        frame = frame.f_back
        depth += 1

    if not frames:
        return None, None

    frames.reverse()

    return frames[-1][:255], " > ".join(frames)[-512:]


def normalize(provider, usage, api_format=None):
    """
    Normalize token usage across supported LLM providers.

    Returns a consistent token usage structure regardless
    of the provider's original response format.
    """

    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("Provider must be a non-empty string")

    provider = provider.strip().lower()

    if not isinstance(usage, dict):
        raise TypeError("Usage must be a dictionary")

    # Provider-specific usage mappings
    normalizers = {

        "openai": {
            "required": ["prompt_tokens", "completion_tokens"],
            "extract": lambda u: {
                "input_total": u.get("prompt_tokens", 0) or 0,
                "cache_read": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                "cache_write": 0,
                "output": u.get("completion_tokens", 0) or 0,
                "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
                "tool_use_input": 0,
            }
        },

        "groq": {
            "required": ["prompt_tokens", "completion_tokens"],
            "extract": lambda u: {
                "input_total": u.get("prompt_tokens", 0) or 0,
                "cache_read": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                "cache_write": 0,
                "output": u.get("completion_tokens", 0) or 0,
                "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
                "tool_use_input": 0,
            }
        },

        "anthropic": {
            "required": ["input_tokens", "output_tokens"],
            "extract": lambda u: {
                "input_total": (
                    (u.get("input_tokens", 0) or 0)
                    + (u.get("cache_read_input_tokens", 0) or 0)
                    + (u.get("cache_creation_input_tokens", 0) or 0)
                ),
                "cache_read": u.get("cache_read_input_tokens", 0) or 0,
                "cache_write": u.get("cache_creation_input_tokens", 0) or 0,
                "output": u.get("output_tokens", 0) or 0,
                "reasoning": 0,
                "tool_use_input": 0,
            }
        },

        "gemini": {
            "required": ["promptTokenCount", "candidatesTokenCount"],
            "extract": lambda u: {
                "input_total": u.get("promptTokenCount", 0) or 0,
                "cache_read": u.get("cachedContentTokenCount", 0) or 0,
                "cache_write": 0,
                "output": ((u.get("candidatesTokenCount", 0) or 0)
                           + (u.get("thoughtsTokenCount", 0) or 0)),
                "reasoning": u.get("thoughtsTokenCount", 0) or 0,
                "tool_use_input": u.get("toolUsePromptTokenCount", 0) or 0,
            }
        },


        "ibm": {
            "required": [
                "input_token_count",
                "generated_token_count"
            ],
            "extract": lambda u: {
                "input_total": u.get("input_token_count", 0) or 0,
                "cache_read": 0,
                "cache_write": 0,
                "output": u.get("generated_token_count", 0) or 0,
                "reasoning": 0,
                "tool_use_input": 0,
            }
        },


        "ollama": {
            "required": ["prompt_eval_count", "eval_count"],
            "extract": lambda u: {
                "input_total": u.get("prompt_eval_count", 0) or 0,
                "cache_read": u.get("prompt_eval_cached_count", 0) or 0,
                "cache_write": 0,
                "output": u.get("eval_count", 0) or 0,
                "reasoning": 0,
                "tool_use_input": 0,
            }
        },


        "azure": {
            "required": ["prompt_tokens", "completion_tokens"],
            "extract": lambda u: {
                "input_total": u.get("prompt_tokens", 0) or 0,
                "cache_read": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                "cache_write": 0,
                "output": u.get("completion_tokens", 0) or 0,
                "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
                "tool_use_input": 0,
            }
        },

    }
    

    # Handle standardized LangChain usage metadata
    if api_format == "langchain":
        required_fields = ["input_tokens", "output_tokens"]

        missing_fields = [
            field
            for field in required_fields
            if field not in usage or usage[field] is None
        ]

        input_details = usage.get("input_token_details") or {}
        output_details = usage.get("output_token_details") or {}

        normalized = {
            "input_total": usage.get("input_tokens", 0) or 0,
            "cache_read": input_details.get("cache_read", 0) or 0,
            "cache_write": input_details.get("cache_creation", 0) or 0,
            "output": usage.get("output_tokens", 0) or 0,
            "reasoning": output_details.get("reasoning", 0) or 0,
            "tool_use_input": input_details.get("tool_use", 0) or 0,
        }

        return {
            **normalized,
            "usage_complete": len(missing_fields) == 0,
            "missing_fields": missing_fields
        }

    # Select provider mapping
    config = normalizers.get(provider)

    if config is None:
        raise ValueError(f"Unsupported provider: {provider}")

    # Identify missing required fields
    missing_fields = [
        field
        for field in config["required"]
        if field not in usage or usage[field] is None
    ]

    # Extract standardized token metrics
    normalized = config["extract"](usage)

    return {
        **normalized,
        "usage_complete": len(missing_fields) == 0,
        "missing_fields": missing_fields
    }

def sanitize_usage(provider, usage, api_format=None):
    """Keep only recognised token-usage fields."""

    if not isinstance(usage, dict):
        return {}

    if api_format == "langchain":
        allowed = {
            "input_tokens",
            "output_tokens",
        }

        nested_allowed = {
            "input_token_details": {
                "cache_read",
                "cache_creation",
                "tool_use",
            },
            "output_token_details": {
                "reasoning",
            },
        }

    else:
        provider = (provider or "").strip().lower()

        allowed_fields = {
            "openai": {
                "prompt_tokens",
                "completion_tokens",
                "prompt_tokens_details",
                "completion_tokens_details",
            },
            "groq": {
                "prompt_tokens",
                "completion_tokens",
                "prompt_tokens_details",
                "completion_tokens_details",
            },
            "azure": {
                "prompt_tokens",
                "completion_tokens",
                "prompt_tokens_details",
                "completion_tokens_details",
            },
            "anthropic": {
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            },
            "gemini": {
                "promptTokenCount",
                "candidatesTokenCount",
                "cachedContentTokenCount",
                "thoughtsTokenCount",
                "toolUsePromptTokenCount",
            },
            "ibm": {
                "input_token_count",
                "generated_token_count",
            },
            "ollama": {
                "prompt_eval_count",
                "eval_count",
                "prompt_eval_cached_count",
            },
        }

        allowed = allowed_fields.get(provider, set())

        nested_allowed = {
            "prompt_tokens_details": {"cached_tokens"},
            "completion_tokens_details": {"reasoning_tokens"},
        }

    result = {
        key: value
        for key, value in usage.items()
        if key in allowed and not isinstance(value, (dict, list))
    }

    for key, permitted_keys in nested_allowed.items():
        nested = usage.get(key)

        if isinstance(nested, dict):
            result[key] = {
                nested_key: nested_value
                for nested_key, nested_value in nested.items()
                if nested_key in permitted_keys
                and not isinstance(nested_value, (dict, list))
            }

    return result

class SpanQueue:

    def __init__(self, maxsize=1000):
        self._queue = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self.enqueued = 0
        self._lock = threading.Lock()

    def enqueue(self, span):
        """Add a span. If full, remove the oldest span first."""

        with self._lock:
            try:
                self._queue.put_nowait(span)
                self.enqueued += 1
                return True

            except queue.Full:
                # Remove the oldest span to make room.
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                    self.dropped += 1

                except queue.Empty:
                    pass

                # Add the newest span.
                try:
                    self._queue.put_nowait(span)
                    self.enqueued += 1
                    return True

                except queue.Full:
                    self.dropped += 1
                    return False

    def size(self):
        return self._queue.qsize()

    
    def get_batch(self, max_items=100, timeout=2):
        """Collect spans until the batch is full or timeout expires."""

        batch = []

        try:
            # Wait for the first span, but not longer than timeout.
            first_span = self._queue.get(timeout=timeout)
            batch.append(first_span)

        except queue.Empty:
            return batch

        # Collect any additional available spans without waiting.
        while len(batch) < max_items:
            try:
                span = self._queue.get_nowait()
                batch.append(span)

            except queue.Empty:
                break

        return batch


class BackgroundSender:

    def __init__(
        self,
        span_queue,
        sink,
        batch_size=100,
        flush_interval=2,
        spool=None
    ):
        self.span_queue = span_queue
        self.sink = sink
        self.batch_size = batch_size
        self.flush_interval = flush_interval

        self.spool = spool or DiskSpool()

        self._thread = None
        self._running = False
        self._shutdown_registered = False
        self.sent_spans = 0
        self.failed_batches = 0
        self.failed_attempts = 0
        self._stats_lock = threading.Lock()

    def start(self):
        """Start the worker and register graceful shutdown."""

        if self._thread and self._thread.is_alive():
            return

        self._running = True

        self._thread = threading.Thread(
            target=self._worker,
            daemon=True
        )

        self._thread.start()

        if not self._shutdown_registered:
            atexit.register(self.stop)
            self._shutdown_registered = True
    
    def _worker(self):
        """Collect, deliver and preserve spans without affecting the host app."""

        while self._running:

            # Replay previously saved batches.
            try:
                replayed = self.spool.replay(self.sink)

                if replayed:
                    with self._stats_lock:
                        self.sent_spans += replayed

            except Exception:
                print("TokenScope: spool replay failed.")

            # Collect the next batch.
            try:
                batch = self.span_queue.get_batch(
                    max_items=self.batch_size,
                    timeout=self.flush_interval
                )

            except Exception:
                print("TokenScope: queue collection failed.")
                continue

            if not batch:
                continue

            # Deliver the batch.
            try:
                success = self._send_with_retry(batch)

                if success:
                    for _ in batch:
                        self.span_queue._queue.task_done()

                else:
                    saved = self._save_failed_batch(batch)

                    # Always release queue task accounting.
                    for _ in batch:
                        self.span_queue._queue.task_done()

            except Exception:
                print("TokenScope: background delivery failed.")

                # Avoid leaving queue task accounting unfinished.
                for _ in batch:
                    try:
                        self.span_queue._queue.task_done()
                    except Exception:
                        pass


    
    def _send_with_retry(self, batch, max_retries=3):
        """Retry failed batch deliveries with exponential backoff."""

        for attempt in range(max_retries + 1):
            try:
                result = self.sink.send(batch)

                with self._stats_lock:
                    self.sent_spans += len(batch)

                print(f"Successfully sent {len(batch)} spans")
                

                return True

            except Exception:
                with self._stats_lock:
                    self.failed_attempts += 1

                print(
                    f"TokenScope: delivery attempt {attempt + 1} failed."
                )

                if attempt == max_retries:
                    with self._stats_lock:
                        self.failed_batches += 1

                    print("All retry attempts exhausted.")
                    return False

                wait_time = 2 ** attempt

                print(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)

        return False


    
    def _save_failed_batch(self, batch, max_attempts=3):
        """Try a limited number of times to persist a failed batch."""

        for attempt in range(max_attempts):
            try:
                if self.spool.save(batch):
                    print("TokenScope: failed batch saved to disk.")
                    return True

            except Exception:
                pass

            print(
                f"TokenScope: spool save attempt {attempt + 1} failed."
            )

            if attempt < max_attempts - 1:
                time.sleep(2)

        print(
            "TokenScope: could not persist failed batch after retries. "
            "Batch will be dropped."
        )
        return False


    def stop(self):
        """Stop the worker and flush remaining spans safely."""

        if not self._running:
            return

        print("TokenScope: shutting down sender...")

        try:
            self._running = False

            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=10)

            try:
                self.flush()
            except Exception:
                print("TokenScope: shutdown flush failed.")

        except Exception:
            print("TokenScope: sender shutdown failed.")

        finally:
            print("TokenScope: sender shutdown complete.")


    def flush(self):
        """Process remaining spans without raising errors to the host app."""

        while self.span_queue.size() > 0:

            try:
                batch = self.span_queue.get_batch(
                    max_items=self.batch_size,
                    timeout=0
                )

                if not batch:
                    break

                success = self._send_with_retry(batch)

                if not success:
                    self._save_failed_batch(batch)

            except Exception:
                print("TokenScope: flush operation failed.")
                break

            finally:
                if 'batch' in locals():
                    for _ in batch:
                        try:
                            self.span_queue._queue.task_done()
                        except Exception:
                            pass

                    del batch

    def stats(self):
        """Return current TokenScope sender statistics."""

        with self._stats_lock:
            sent = self.sent_spans
            failed_batches = self.failed_batches
            failed_attempts = self.failed_attempts

        with self.span_queue._lock:
            enqueued = self.span_queue.enqueued
            dropped = self.span_queue.dropped

        return {
            "captured_spans": enqueued,
            "delivered_spans": sent,
            "failed_batches": failed_batches,
            "failed_attempts": failed_attempts,
            "dropped_spans": dropped,
            "queued_spans": self.span_queue.size(),
            "spooled_spans": self.spool.count_spans()
        }

class HttpSink:

    def __init__(self, server_url, api_key, timeout=5):
        self.url = server_url.rstrip("/") + "/v1/ingest"
        self.api_key = api_key
        self.timeout = timeout

    def send(self, batch):
        """Send a batch of spans to the TokenScope tracker."""

        if not batch:
            return None

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        response = requests.post(
            self.url,
            json=batch,
            headers=headers,
            timeout=self.timeout
        )

        response.raise_for_status()

        return response.json()


class LocalSink:

    def __init__(self, file_path="tokenscope_spans.jsonl"):
        self.file_path = file_path

    def send(self, batch):

        if not batch:
            return {"status": "success", "received": 0}

        try:
            with open(self.file_path, "a", encoding="utf-8") as file:

                for span in batch:
                    file.write(json.dumps(span, default=str) + "\n")

            return {
                "status": "success",
                "received": len(batch)
            }

        except Exception:
            raise RuntimeError(
                "Local span delivery failed."
            ) from None


class DiskSpool:

    def __init__(self, directory="tokenscope_spool"):
        self.directory = directory
        os.makedirs(self.directory, exist_ok=True)

    def save(self, batch):
        """Save a failed batch to a JSON file."""

        filename = f"{uuid.uuid4().hex}.json"
        file_path = os.path.join(self.directory, filename)
        temp_path = file_path + ".tmp"

        try:
            with open(temp_path, "w", encoding="utf-8") as file:
                json.dump(batch, file)

            # Rename only after the write completes.
            os.replace(temp_path, file_path)

            print(f"Saved failed batch: {filename}")
            return True

        except Exception:
            print("TokenScope: could not save failed batch to disk.")

            if os.path.exists(temp_path):
                os.remove(temp_path)

            return False

    
    def replay(self, sink):
        """Replay saved batches and return the number of delivered spans."""

        delivered = 0

        for filename in sorted(os.listdir(self.directory)):

            if not filename.endswith(".json"):
                continue

            file_path = os.path.join(self.directory, filename)

            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    batch = json.load(file)

                sink.send(batch)

                os.remove(file_path)

                delivered += len(batch)

                print(f"Successfully replayed: {filename}")

            except Exception:
                print(f"TokenScope: replay failed for spool file {filename}.")
                break

        return delivered


    def count_spans(self):
        """Count spans currently stored in spool files."""

        total = 0

        for filename in os.listdir(self.directory):
            if not filename.endswith(".json"):
                continue

            file_path = os.path.join(self.directory, filename)

            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    batch = json.load(file)

                total += len(batch)

            except (OSError, json.JSONDecodeError, TypeError):
                continue

        return total


_TOOL_NAME = re.compile(r"[A-Za-z0-9_.:\-]{1,128}")


def _clean_tool_names(names):
    """Names only: never schemas, arguments or results."""
    return sorted({
        n for n in names if isinstance(n, str) and _TOOL_NAME.fullmatch(n)
    })[:128]


def _sent_tool_names(invocation_params):
    params = invocation_params if isinstance(invocation_params, dict) else {}
    names = []
    for tool in params.get("tools") or params.get("functions") or []:
        if not isinstance(tool, dict):
            continue
        if tool.get("function_declarations"):
            names += [d.get("name") for d in tool["function_declarations"]
                      if isinstance(d, dict)]
        else:
            names.append((tool.get("function") or tool).get("name"))
    return _clean_tool_names(names)


def _called_tool_names(response):
    names = []
    for group in getattr(response, "generations", None) or []:
        for generation in group:
            message = getattr(generation, "message", None)
            for call in getattr(message, "tool_calls", None) or []:
                names.append(call.get("name"))
    return _clean_tool_names(names)


_saved = contextvars.ContextVar("tokenscope_compact", default=(0, 0))


def _take_compaction():
    before, after = _saved.get()
    _saved.set((0, 0))
    return before, after


def compact(data, format="json"):
    """compact_data(), plus a before/after size estimate for the next call."""
    if format == "log":
        original = str(data)
        lines = []
        for line, group in itertools.groupby(original.split("\n")):
            n = len(list(group))
            merged = f"{line} (x{n})"
            lines += [merged] if n > 1 and len(merged) < n * (len(line) + 1) - 1 else [line] * n
        result = "\n".join(lines)
    else:
        result = compact_data(data, format)
        original = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    before, after = _saved.get()
    _saved.set((before + estimate_tokens(len(original)),
                after + estimate_tokens(len(result))))
    return result


def compact_data(data, format="json"):
    """
    Shrink structured data before you put it in a prompt. You call this
    yourself; TokenScope never changes a request.

    format="json": removes whitespace between JSON tokens. A JSON string is
    edited as text, so numbers and keys stay exactly as written. A string
    that is not JSON is returned unchanged.

    format="csv": for a list of flat records with identical keys. Falls back
    to compact JSON when CSV would lose structure or would not be shorter.
    CSV has no types, so check that your prompt does not depend on them.
    """
    if format not in ("json", "csv"):
        raise ValueError('format must be "json" or "csv"')

    if isinstance(data, str):
        try:
            parsed = json.loads(data)
        except ValueError:
            return data
        small = re.sub(r'("(?:\\.|[^"\\])*")|\s+',
                       lambda m: m.group(1) or "", data)
    else:
        parsed = data
        small = json.dumps(data, separators=(",", ":"), ensure_ascii=False)

    if format == "csv" and _is_flat_table(parsed):
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer, fieldnames=list(parsed[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(parsed)
        table = buffer.getvalue().rstrip("\n")
        if len(table) < len(small):
            return table

    return small


def _is_flat_table(rows):
    if not isinstance(rows, list) or len(rows) < 2:
        return False
    if not all(isinstance(r, dict) and r for r in rows):
        return False
    keys = set(rows[0])
    if any(set(r) != keys for r in rows):
        return False
    for key in keys:
        types = {type(r[key]) for r in rows}
        # One scalar type per column; no nulls, booleans, nesting or blanks.
        if len(types) != 1 or types.pop() not in (str, int, float):
            return False
        if any(r[key] == "" for r in rows):
            return False
    return True


class TokenTracker(BaseCallbackHandler):

    def __init__(self, sender, app=None, env=None, fingerprint_key=None):
        self.active_calls = {}
        self.run_contexts = {}
        self.sender = sender
        self.app = app
        self.env = env
        self._fingerprint_key = fingerprint_key

    def _profile_call(self, messages, kwargs):
        """
        Profile the call input and locate the calling code.

        Never raises: a failure here must not affect the host application
        or stop the span from being recorded.
        """

        profile = None
        call_site = None
        call_chain = None

        try:
            items = _langchain_items(messages)

            tool_item = _tool_definition_item(
                kwargs.get("invocation_params")
            )

            if tool_item is not None:
                items.insert(0, tool_item)

            profile = profile_messages(
                items,
                _resolve_fingerprint_key(self._fingerprint_key)
            )

        except Exception:
            profile = None

        try:
            call_site, call_chain = capture_call_site()
        except Exception:
            call_site, call_chain = None, None

        return profile, call_site, call_chain

    @staticmethod
    def _call_metadata(call, normalized_usage):
        """Session, run, call-site and input-composition fields for a span."""

        try:
            sections = finalize_profile(
                call.get("profile"),
                normalized_usage
            )
        except Exception:
            sections = None

        return {
            "session_id": call.get("session_id"),
            "run_id": call.get("run_id"),
            "call_site": call.get("call_site"),
            "call_chain": call.get("call_chain"),
            "sections": sections,
        }

    
    def _emit_span(self, span):
        """Send a completed span to the background sender."""

        if os.getenv("TOKENSCOPE_DISABLED", "").strip() == "1":
            return

        try:
            accepted = self.sender.span_queue.enqueue(span)

            if accepted:
                # Start the worker when the first span arrives.
                self.sender.start()
            else:
                print("TokenScope: span could not be queued.")

        except Exception:
            # Monitoring must not break the host application.
            print("TokenScope: Span delivery error")


    def submit_capture(self, span):
        """Submit a completed privacy-safe capture from any adapter."""
        if not isinstance(span, dict):
            return False
        self._emit_span(span)
        return True


    def on_chain_start(
        self,
        serialized,
        inputs,
        *,
        run_id,
        parent_run_id=None,
        **kwargs
    ):
        """
        Track the hierarchy of LangChain and LangGraph runs.
        """

        try:
            run_id = str(run_id)

            if parent_run_id:
                parent_id = str(parent_run_id)

                # Inherit the parent's trace ID.
                trace_id = self.run_contexts.get(parent_id, parent_id)

            else:
                # A root run starts a new trace.
                trace_id = run_id

            self.run_contexts[run_id] = trace_id

        except Exception:
            print("TokenScope: Chain start error.")

    def on_chain_end(
        self,
        outputs,
        *,
        run_id,
        parent_run_id=None,
        **kwargs
    ):
        try:
            self.run_contexts.pop(str(run_id), None)
        except Exception:
            print("TokenScope: chain end callback failed.")


    def on_chain_error(
        self,
        error,
        *,
        run_id,
        parent_run_id=None,
        **kwargs
    ):
        try:
            self.run_contexts.pop(str(run_id), None)
        except Exception:
            print("TokenScope: chain error callback failed.")

    def on_chat_model_start(
        self,
        serialized,
        messages,
        *,
        run_id,
        parent_run_id=None,
        tags=None,
        metadata=None,
        **kwargs
    ):
        """
        Called when a chat model starts processing a request.
        """

        try:
            model_details = serialized.get("kwargs") or {}
            metadata = metadata or {}

            model = (
                model_details.get("model")
                or model_details.get("model_name")
                or metadata.get("ls_model_name")
                or metadata.get("model_name")
                or "unknown"
            )

            provider = "unknown"

            class_path = serialized.get("id", [])

            if isinstance(class_path, list):
                class_path = ".".join(str(item) for item in class_path)

            class_path = str(class_path).lower()

            provider = "unknown"

            if "groq" in class_path:
                provider = "groq"
            elif "anthropic" in class_path:
                provider = "anthropic"
            elif "google_genai" in class_path or "gemini" in class_path:
                provider = "gemini"
            elif "watsonx" in class_path:
                provider = "ibm"
            elif "ollama" in class_path:
                provider = "ollama"
            elif "azure" in class_path:
                provider = "azure"
            elif "openai" in class_path:
                provider = "openai"

            metadata = metadata or {}
            tags = tags or []

            # Identify the task that triggered the model call.
            task = (
                metadata.get("langgraph_node")
                or metadata.get("task")
                or (tags[0] if tags else "unlabeled")
            )

            parent_id = (
                str(parent_run_id) if parent_run_id else None
            )

            trace_id = (
                self.run_contexts.get(parent_id, parent_id)
                if parent_id
                else str(run_id)
            )

            app_metadata = _metadata_context.get()

            compact_before, compact_after = _take_compaction()

            profile, call_site, call_chain = self._profile_call(
                messages,
                kwargs
            )

            self.active_calls[str(run_id)] = {
                "span_id": str(run_id),
                "trace_id": trace_id,
                "parent_id": parent_id,

                "timestamp": datetime.now(timezone.utc).isoformat(),

                "app": self.app,
                "env": self.env,
                "workflow": app_metadata.get("workflow"),
                "feature": app_metadata.get("feature"),
                "user_id": app_metadata.get("user_id"),
                "session_id": app_metadata.get("session_id"),

                "provider": provider,
                "model": model,
                "task": task,

                "run_id": _run_context.get(),
                "call_site": call_site,
                "call_chain": call_chain,
                "profile": profile,
                "compact_before": compact_before,
                "compact_after": compact_after,
                "tools_sent": _sent_tool_names(
                    kwargs.get("invocation_params")
                ),

                "start_time": time.time()
            }

        except Exception:
            print("TokenScope start callback error.")

    def on_llm_end(
        self,
        response,
        *,
        run_id,
        parent_run_id=None,
        **kwargs
    ):
        """
        Called when an LLM call finishes successfully.
        """

        try:
            call = self.active_calls.pop(str(run_id), None)

            if call is None:
                return

            latency_ms = round(
                (time.time() - call["start_time"]) * 1000,
                2
            )

            
            llm_output = response.llm_output or {}

            # Extract provider-specific raw usage
            raw_usage = sanitize_usage(
                call["provider"],
                llm_output.get("token_usage") or {}
            )

            # Extract LangChain usage metadata
            usage_metadata = {}

            for group in response.generations:
                for generation in group:
                    message = getattr(generation, "message", None)

                    if message and message.usage_metadata:
                        usage_metadata = message.usage_metadata
                        break
                                        
                if usage_metadata:
                    break

            usage_metadata = sanitize_usage(
                                call["provider"],
                                usage_metadata,
                                api_format="langchain"
                            )

            # Select one source; never combine token counts
            if raw_usage:
                selected_usage = raw_usage
                usage_source = "provider_raw"

            elif usage_metadata:
                selected_usage = usage_metadata
                usage_source = "langchain_metadata"

            else:
                selected_usage = {}
                usage_source = "unavailable"

            # Normalize selected usage using the appropriate format
            if usage_source == "langchain_metadata":
                normalized_usage = normalize(
                    call["provider"],
                    selected_usage,
                    api_format="langchain"
                )
            else:
                normalized_usage = normalize(
                    call["provider"],
                    selected_usage
                )


            span = {
                "span_id": call["span_id"],
                "trace_id": call["trace_id"],
                "parent_id": call["parent_id"],

                "compact_before": call.get("compact_before"),
                "compact_after": call.get("compact_after"),
                "tools_sent": call.get("tools_sent"),
                "tools_called": _called_tool_names(response),

                "timestamp": call["timestamp"],

                "app": call["app"],
                "env": call["env"],
                "workflow": call["workflow"],
                "feature": call["feature"],
                "user_id": call["user_id"],

                "provider": call["provider"],
                "model": call["model"],
                "task": call["task"],

                "usage": raw_usage,
                "usage_source": usage_source,
                "normalized_usage": normalized_usage,

                "latency_ms": latency_ms,
                "status": "success"
            }

            span.update(self._call_metadata(call, normalized_usage))

            self.submit_capture(span)

        except Exception:
            print("TokenScope: LLM end callback failed.")

    

    
    def on_llm_error(
        self,
        error,
        *,
        run_id,
        parent_run_id=None,
        **kwargs
    ):
        """
        Called when an LLM call fails.

        Capture recognised provider token usage when available,
        without storing prompts, headers or detailed exceptions.
        """

        try:
            call = self.active_calls.pop(str(run_id), None)

            if call is None:
                return

            latency_ms = round(
                (time.time() - call["start_time"]) * 1000,
                2
            )

            # 1. Inspect provider exception body.
            error_body = getattr(error, "body", None)

            # 2. Inspect LangChain response metadata.
            response = kwargs.get("response")
            metadata_candidates = []

            if response is not None:
                for group in getattr(response, "generations", []):
                    for generation in group:
                        message = getattr(
                            generation,
                            "message",
                            None
                        )

                        if message is not None:
                            metadata = (
                                getattr(message, "response_metadata", None)
                                or {}
                            )

                            if isinstance(metadata, dict):
                                metadata_candidates.append(metadata)

            # 3. Extract provider usage.
            selected_usage = {}

            if isinstance(error_body, dict):
                body_usage = error_body.get("usage")

                if isinstance(body_usage, dict) and body_usage:
                    selected_usage = body_usage

            # If exception body has no usage, inspect response metadata.
            if not selected_usage:
                for metadata in metadata_candidates:
                    candidates = [
                        metadata.get("token_usage"),
                        metadata.get("usage"),
                        (
                            metadata.get("body") or {}
                        ).get("usage")
                        if isinstance(metadata.get("body"), dict)
                        else None
                    ]

                    for candidate in candidates:
                        if isinstance(candidate, dict) and candidate:
                            selected_usage = candidate
                            break

                    if selected_usage:
                        break

            # 4. Sanitise usage regardless of its source.
            # Only recognised provider token fields are retained.
            selected_usage = sanitize_usage(
                call["provider"],
                selected_usage
            )

            # 5. Normalise the sanitised usage.
            if selected_usage:
                usage_source = "provider_raw"

                normalized_usage = normalize(
                    call["provider"],
                    selected_usage
                )

            else:
                usage_source = "unavailable"

                normalized_usage = normalize(
                    call["provider"],
                    {}
                )

            # 6. Build privacy-safe error span.
            span = {
                "span_id": call["span_id"],
                "trace_id": call["trace_id"],
                "parent_id": call["parent_id"],

                "timestamp": call["timestamp"],

                "app": call["app"],
                "env": call["env"],
                "workflow": call["workflow"],
                "feature": call["feature"],
                "user_id": call["user_id"],

                "provider": call["provider"],
                "model": call["model"],
                "task": call["task"],

                "usage": selected_usage,
                "usage_source": usage_source,
                "normalized_usage": normalized_usage,

                "latency_ms": latency_ms,
                "status": "error",
                "error": "LLM request failed."
            }

            span.update(self._call_metadata(call, normalized_usage))

            self.submit_capture(span)

        except Exception:
            print("TokenScope error callback failed.")




# ---------------------------------------------------------------------
# EXPLICIT HTTPX CAPTURE ADAPTER
# ---------------------------------------------------------------------

def _httpx_usage_payload(provider, response):
    """Extract recognised provider usage fields without retaining response text."""
    try:
        payload = response.json()
    except Exception:
        return {}

    if not isinstance(payload, dict):
        return {}

    if provider == "gemini":
        usage = payload.get("usageMetadata")
    elif provider == "ollama":
        usage = payload
    elif provider == "ibm":
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            results = payload.get("results")
            usage = (
                results[0]
                if isinstance(results, list) and results
                and isinstance(results[0], dict)
                else None
            )
    else:
        usage = payload.get("usage")

    return sanitize_usage(provider, usage) if isinstance(usage, dict) else {}


def configure_httpx_client(
    client, *, tracker, provider, model="unknown", app=None, env=None,
    task="unlabeled"
):
    """Attach opt-in usage-only hooks to one HTTPX Client or AsyncClient.

    No global monkey-patching is performed. Request and response bodies,
    headers and credentials are never added to the captured span. HTTPX
    response hooks are supported for successful responses and HTTP error
    responses; transport exceptions that produce no response are not
    observable through HTTPX's standard event-hook interface.
    """
    provider = str(provider or "").strip().lower()
    supported = {"openai", "groq", "anthropic", "gemini", "ibm", "ollama", "azure"}
    if provider not in supported:
        raise ValueError("Unsupported TokenScope provider")
    if tracker is None or not callable(getattr(tracker, "submit_capture", None)):
        raise TypeError("tracker must be an initialised TokenScope tracker")

    hooks = getattr(client, "event_hooks", None)
    if not isinstance(hooks, dict):
        raise TypeError("client must be an HTTPX Client or AsyncClient")
    if getattr(client, "_tokenscope_hooks_attached", False):
        return client

    hooks.setdefault("request", [])
    hooks.setdefault("response", [])
    is_async = any("asyncclient" in cls.__name__.lower() for cls in type(client).__mro__)

    def request_start(request):
        if os.getenv("TOKENSCOPE_DISABLED", "").strip() == "1":
            return
        metadata = _metadata_context.get()
        request.extensions["tokenscope.capture"] = {
            "span_id": str(uuid.uuid4()),
            "trace_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "start_time": time.time(),
            "workflow": metadata.get("workflow"),
            "feature": metadata.get("feature"),
            "user_id": metadata.get("user_id"),
            "session_id": metadata.get("session_id"),
            "run_id": _run_context.get(),
        }

    def response_finish(response):
        state = response.request.extensions.pop("tokenscope.capture", None)
        if not state:
            return
        try:
            usage = _httpx_usage_payload(provider, response)
            normalized = normalize(provider, usage) if usage else normalize(provider, {})
            span = {
                "span_id": state["span_id"],
                "trace_id": state["trace_id"],
                "parent_id": None,
                "timestamp": state["timestamp"],
                "app": app if app is not None else getattr(tracker, "app", None),
                "env": env if env is not None else getattr(tracker, "env", None),
                "workflow": state["workflow"],
                "feature": state["feature"],
                "user_id": state["user_id"],
                "session_id": state["session_id"],
                "run_id": state["run_id"],
                "provider": provider,
                "model": model,
                "task": task,
                "usage": usage,
                "usage_source": "provider_raw" if usage else "unavailable",
                "normalized_usage": normalized,
                "latency_ms": round((time.time() - state["start_time"]) * 1000, 2),
                "status": "success" if response.is_success else "error",
            }
            if not response.is_success:
                span["error"] = "LLM request failed."
            tracker.submit_capture(span)
        except Exception:
            # Observability must never change application request behaviour.
            print("TokenScope: HTTPX capture failed.")

    if is_async:
        async def request_hook(request):
            request_start(request)

        async def response_hook(response):
            await response.aread()
            response_finish(response)
    else:
        def request_hook(request):
            request_start(request)

        def response_hook(response):
            response.read()
            response_finish(response)

    hooks["request"].append(request_hook)
    hooks["response"].append(response_hook)
    try:
        setattr(client, "_tokenscope_hooks_attached", True)
    except Exception:
        pass
    return client


_tracker_instance = None


# ---------------------------------------------------------------------
# EXPLANATION INPUT PREPARATION — BATCH 6.1
# ---------------------------------------------------------------------

_EXPLANATION_COMPONENTS = {
    "system",
    "tools",
    "history",
    "retrieved",
    "user",
}

# Only numeric evidence fields are passed to the explainer.
# Free-text fields, IDs and fingerprints are deliberately excluded.
_EXPLANATION_NUMERIC_EVIDENCE = {
    "span_count",
    "total_calls",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "application_total_tokens",
    "task_share_pct",
    "input_share_pct",
    "output_share_pct",
    "input_output_ratio",
    "output_input_ratio",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cache_read_ratio_pct",
    "failed_calls",
    "failed_tokens",
    "failed_calls_with_known_usage",
    "failed_calls_with_partial_or_missing_usage",
    "failed_call_retries",
    "total_retries_all_calls",
    "failure_rate_pct",
    "spike_multiplier",
    "threshold_tokens",
    "deviation_pct",
    "similar_call_count",
    "population_count",
    "similarity_pct",
    "median_input_tokens",
    "observed_min_input_tokens",
    "observed_max_input_tokens",
    "candidate_min_input_tokens",
    "component_tokens_est",
    "component_share_pct",
    "total_component_tokens_est",
    "profiled_calls",
    "component_share_threshold_pct",
    "min_component_tokens",
    "repeated_call_count",
    "repeated_estimated_tokens_after_first",
}


def prepare_explanation_input(finding):
    """
    Build a privacy-safe, bounded input for an on-demand explanation.

    Only recognised finding metadata and numeric evidence are retained.
    Raw prompt content, arbitrary strings, span IDs and fingerprints
    are never forwarded.

    This function does not call an LLM.
    """

    if not isinstance(finding, dict):
        raise TypeError("finding must be a dictionary")

    required = {
        "finding_type",
        "classification",
        "priority",
        "measured_evidence",
        "impact_tokens",
        "potential_savings",
    }

    missing = required - set(finding)

    if missing:
        raise ValueError(
            "finding is missing required fields: "
            + ", ".join(sorted(missing))
        )

    finding_type = finding["finding_type"]
    classification = finding["classification"]
    priority = finding["priority"]
    evidence = finding["measured_evidence"]
    impact_tokens = finding["impact_tokens"]
    savings = finding["potential_savings"]

    if not isinstance(finding_type, str) or not finding_type:
        raise ValueError("finding_type must be a non-empty string")

    if classification not in ("measured_pattern", "inferred"):
        raise ValueError("Unsupported finding classification")

    if priority not in ("high", "medium", "low"):
        raise ValueError("Unsupported finding priority")

    if not isinstance(evidence, dict):
        raise TypeError("measured_evidence must be a dictionary")

    if (
        isinstance(impact_tokens, bool)
        or not isinstance(impact_tokens, int)
        or impact_tokens < 0
    ):
        raise ValueError("impact_tokens must be a non-negative integer")

    if not isinstance(savings, dict):
        raise TypeError("potential_savings must be a dictionary")

    savings_status = savings.get("status")

    if savings_status not in (
        "not_estimated",
        "estimated",
        "measured",
    ):
        raise ValueError("Unsupported potential_savings status")

    safe_evidence = {}

    for key, value in evidence.items():
        if key == "component":
            if value in _EXPLANATION_COMPONENTS:
                safe_evidence[key] = value
            continue

        if key not in _EXPLANATION_NUMERIC_EVIDENCE:
            continue

        if value is None:
            safe_evidence[key] = None
        elif (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            if isinstance(value, float):
                import math

                if not math.isfinite(value):
                    continue

            safe_evidence[key] = value
        elif isinstance(value, bool):
            safe_evidence[key] = value

    return {
        "schema_version": "1.0",
        "finding_type": finding_type,
        "classification": classification,
        "priority": priority,
        "impact_tokens": impact_tokens,
        "potential_savings_status": savings_status,
        "measured_evidence": safe_evidence,
        "privacy": {
            "raw_prompt_content_included": False,
            "free_text_metadata_included": False,
            "span_ids_included": False,
            "fingerprints_included": False,
        },
    }


# ---------------------------------------------------------------------
# ON-DEMAND LLM EXPLAINER — BATCH 6.2
# ---------------------------------------------------------------------

def explain_finding(model, finding):
    """
    Explain one TokenScope optimisation finding using an application-
    supplied LangChain chat model.

    This function makes an LLM request only when explicitly called.
    It sends only the privacy-safe payload prepared by
    prepare_explanation_input().

    Returns a validated explanation dictionary.
    """

    if model is None or not callable(getattr(model, "invoke", None)):
        raise TypeError(
            "model must be a LangChain-compatible chat model "
            "with an invoke() method"
        )

    safe_input = prepare_explanation_input(finding)

    system_prompt = """
You are TokenScope's LLM optimisation explainer.

Explain the supplied optimisation finding to a software developer.

Rules:
1. Use only the supplied finding and numeric evidence.
2. Do not invent measurements, savings, causes or application details.
3. Clearly distinguish measured evidence from possible explanations.
4. Treat possible causes as hypotheses, not confirmed facts.
5. Never claim that impact_tokens represents achievable token savings.
6. If potential savings status is not_estimated, explicitly say that
   savings have not been established.
7. Recommend practical changes relevant to the finding.
8. Mention meaningful trade-offs or risks.
9. Do not ask for or assume access to raw prompts or private data.
10. Return only a valid JSON object with these exact fields:

{
  "summary": "Short explanation of the finding",
  "evidence_interpretation": "What the supplied evidence demonstrates",
  "possible_causes": [
    "Possible cause, clearly presented as a hypothesis"
  ],
  "recommendations": [
    "Practical recommendation"
  ],
  "tradeoffs": [
    "Relevant trade-off or risk"
  ],
  "caveats": [
    "Limitations and uncertainties"
  ]
}

All fields are required. Use arrays of strings for the list fields.
Do not include Markdown fences or text outside the JSON object.
"""

    user_prompt = (
        "Explain this TokenScope finding using the supplied evidence:\n\n"
        + json.dumps(safe_input, ensure_ascii=False, sort_keys=True)
    )

    # Keep explainer calls separate from application analytics.
    # The existing TokenScope callback captures this metadata.
    with run(
        workflow="tokenscope",
        feature="tokenscope_explainer",
    ):
        response = model.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ],
            config={
                "tags": ["tokenscope_explainer"],
                "metadata": {
                    "task": "tokenscope_explainer",
                    "feature": "tokenscope_explainer",
                },
            },
        )

    content = getattr(response, "content", None)

    if isinstance(content, str):
        response_text = content.strip()
    elif isinstance(content, list):
        response_text, _ = _content_to_text(content)
        response_text = response_text.strip()
    else:
        raise ValueError("Explainer returned an unsupported response format")

    if not response_text:
        raise ValueError("Explainer returned an empty response")

    try:
        explanation = json.loads(response_text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "Explainer did not return valid JSON"
        ) from exc

    required_fields = {
        "summary",
        "evidence_interpretation",
        "possible_causes",
        "recommendations",
        "tradeoffs",
        "caveats",
    }

    if not isinstance(explanation, dict):
        raise ValueError("Explainer response must be a JSON object")

    if set(explanation) != required_fields:
        raise ValueError("Explainer response has an invalid field structure")

    for field in ("summary", "evidence_interpretation"):
        value = explanation[field]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Explainer response field '{field}' must be non-empty text"
            )

    for field in ("possible_causes", "recommendations", "tradeoffs", "caveats"):
        value = explanation[field]

        if (
            not isinstance(value, list)
            or not all(isinstance(item, str) and item.strip() for item in value)
        ):
            raise ValueError(
                f"Explainer response field '{field}' must be a list of strings"
            )

    return {
        "status": "success",
        "finding_type": safe_input["finding_type"],
        "classification": safe_input["classification"],
        "explanation": explanation,
        "privacy": safe_input["privacy"],
    }



def init(
    sink=None,
    queue_size=1000,
    batch_size=100,
    flush_interval=2,
    spool=None,
    app=None,
    env=None
):
    global _tracker_instance

    if os.getenv("TOKENSCOPE_DISABLED", "").strip() == "1":
        _tracker_instance = None
        _tracker_context.set(None)
        print("TokenScope: tracking disabled.")
        return None

    span_queue = SpanQueue(maxsize=queue_size)

    if sink is None:
        sink = LocalSink()

    sender = BackgroundSender(
        span_queue=span_queue,
        sink=sink,
        batch_size=batch_size,
        flush_interval=flush_interval,
        spool=spool
    )

    _tracker_instance = TokenTracker(
        sender=sender,
        app=app,
        env=env
    )

    _tracker_context.set(_tracker_instance)

    return _tracker_instance