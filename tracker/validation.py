from datetime import datetime, timezone
from tracker.db import Span
import json
import math
import re


# --- Input-composition ("sections") limits -------------------------------
# Sections carry counts and keyed fingerprints only. Anything else is
# rejected so prompt text can never be stored through this field.

SECTION_BASES = ("raw_estimate", "scaled_to_input_total")
SECTION_COMPONENTS = ("system", "tools", "history", "retrieved", "user")
SECTION_ITEM_KEYS = {
    "kind", "component", "chars", "est_tokens", "fingerprint", "non_text_blocks",
    "save_chars"
}
SECTION_KEYS = {"basis", "truncated", "items", "components"}
MAX_SECTION_ITEMS = 30
MAX_SECTIONS_JSON_BYTES = 8192
MAX_COUNT = 9223372036854775807
_FINGERPRINT_PATTERN = re.compile(r"^[0-9a-f]{16,64}$")


def _is_count(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= MAX_COUNT
    )


def validate_sections(sections):
    """Validate the optional input-composition object. Returns errors."""

    if sections is None:
        return []

    if not isinstance(sections, dict):
        return ["sections must be an object"]

    errors = []

    unknown = set(sections) - SECTION_KEYS
    if unknown:
        errors.append(
            "sections contains unsupported keys: "
            + ", ".join(sorted(str(key) for key in unknown))
        )
        return errors

    if sections.get("basis") not in SECTION_BASES:
        errors.append("sections.basis is not supported")

    if not isinstance(sections.get("truncated", False), bool):
        errors.append("sections.truncated must be a boolean")

    components = sections.get("components")

    if not isinstance(components, dict):
        errors.append("sections.components must be an object")
    else:
        for name, value in components.items():
            if name not in SECTION_COMPONENTS:
                errors.append(f"sections.components.{name} is not supported")
            elif not _is_count(value):
                errors.append(
                    f"sections.components.{name} must be a non-negative integer"
                )

    items = sections.get("items")

    if not isinstance(items, list):
        errors.append("sections.items must be a list")
        return errors

    if len(items) > MAX_SECTION_ITEMS:
        errors.append(
            f"sections.items cannot contain more than {MAX_SECTION_ITEMS} items"
        )
        return errors

    for index, item in enumerate(items):

        if not isinstance(item, dict):
            errors.append(f"sections.items[{index}] must be an object")
            continue

        extra = set(item) - SECTION_ITEM_KEYS
        if extra:
            errors.append(
                f"sections.items[{index}] contains unsupported keys: "
                + ", ".join(sorted(str(key) for key in extra))
            )
            continue

        kind = item.get("kind")
        if not isinstance(kind, str) or not kind or len(kind) > 30:
            errors.append(f"sections.items[{index}].kind is invalid")

        if item.get("component") not in SECTION_COMPONENTS:
            errors.append(f"sections.items[{index}].component is invalid")

        for field in ("chars", "est_tokens"):
            if not _is_count(item.get(field)):
                errors.append(
                    f"sections.items[{index}].{field} must be a "
                    "non-negative integer"
                )

        if "non_text_blocks" in item and not _is_count(item["non_text_blocks"]):
            errors.append(
                f"sections.items[{index}].non_text_blocks must be a "
                "non-negative integer"
            )

        if "save_chars" in item and not _is_count(item["save_chars"]):
            errors.append(
                f"sections.items[{index}].save_chars must be a "
                "non-negative integer"
            )

        fingerprint = item.get("fingerprint")
        if fingerprint is not None and not (
            isinstance(fingerprint, str)
            and _FINGERPRINT_PATTERN.match(fingerprint)
        ):
            errors.append(
                f"sections.items[{index}].fingerprint must be a hex digest"
            )

    if not errors:
        try:
            size = len(json.dumps(sections).encode("utf-8"))
        except (TypeError, ValueError):
            size = MAX_SECTIONS_JSON_BYTES + 1

        if size > MAX_SECTIONS_JSON_BYTES:
            errors.append(
                f"sections cannot exceed {MAX_SECTIONS_JSON_BYTES} bytes"
            )

    return errors


def validate_span(span):

    errors = []

    # 1. Check payload type
    if not isinstance(span, dict):
        return ["Span must be a JSON object"]

    # 2. Required string fields
    required_fields = [
        "span_id",
        "timestamp",
        "provider",
        "model",
        "status",
    ]

    for field in required_fields:
        value = span.get(field)

        if not isinstance(value, str) or not value.strip():
            errors.append(f"{field} is required")

    # Stop further checks if essential fields are missing.
    if errors:
        return errors

    # 3. Validate string lengths against database schema
    string_limits = {
        "span_id": 100,
        "timestamp": 64,
        "provider": 50,
        "model": 150,
        "status": 30,
        "trace_id": 100,
        "parent_id": 100,
        "app": 100,
        "env": 50,
        "workflow": 100,
        "task": 100,
        "feature": 100,
        "user_id": 100,
        "session_id": 100,
        "run_id": 100,
        "call_site": 255,
        "call_chain": 512,
        "endpoint": 255,
        "api_type": 50,
    }

    for field, maximum in string_limits.items():
        value = span.get(field)

        if isinstance(value, str) and len(value) > maximum:
            errors.append(
                f"{field} cannot exceed {maximum} characters"
            )

    # 4. Validate timestamp
    try:
        timestamp = datetime.fromisoformat(
            span["timestamp"].replace("Z", "+00:00")
        )

        if timestamp.tzinfo is None:
            errors.append("timestamp must include a timezone")

    except (ValueError, TypeError):
        errors.append(
            "timestamp must be a valid ISO 8601 timestamp"
        )

    # 5. Validate status
    if span["status"] not in ("success", "error"):
        errors.append("status must be success or error")

    # 6. Validate optional string fields
    optional_string_fields = [
        "trace_id",
        "parent_id",
        "app",
        "env",
        "workflow",
        "feature",
        "user_id",
        "task",
        "session_id",
        "run_id",
        "call_site",
        "call_chain",
        "endpoint",
        "api_type",
    ]

    for field in optional_string_fields:
        value = span.get(field)

        if value is not None and not isinstance(value, str):
            errors.append(f"{field} must be a string")

    # 7. Validate successful span usage
    if span["status"] == "success":

        usage = span.get("normalized_usage")

        if not isinstance(usage, dict):
            errors.append("normalized_usage must be an object")

        else:
            token_fields = [
                "input_total",
                "cache_read",
                "cache_write",
                "output",
                "reasoning",
                "tool_use_input",
            ]

            for field in token_fields:
                value = usage.get(field)

                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                    or value > 9223372036854775807
                ):
                    errors.append(
                        f"normalized_usage.{field} must be a "
                        "non-negative integer within the supported range"
                    )

    # 8. Validate latency
    latency = span.get("latency_ms")

    if latency is not None:
        try:
            valid_latency = (
                not isinstance(latency, bool)
                and isinstance(latency, (int, float))
                and math.isfinite(latency)
                and latency >= 0
            )
        except (OverflowError, TypeError):
            valid_latency = False

        if not valid_latency:
            errors.append(
                "latency_ms must be a finite non-negative number"
            )

    # 9. Validate optional input composition
    errors.extend(validate_sections(span.get("sections")))

    for field in ("compact_before", "compact_after"):
        if span.get(field) is not None and not _is_count(span[field]):
            errors.append(f"{field} must be a non-negative integer")

    for field in ("tools_sent", "tools_called"):
        names = span.get(field)
        if names is None:
            continue
        if not (isinstance(names, list) and len(names) <= 128 and all(
            isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9_.:\-]{1,128}", n)
            for n in names
        )):
            errors.append(f"{field} must be a list of tool names")

    return errors


def span_to_model(data):
    usage = data.get("normalized_usage") or {}

    sections = data.get("sections")
    components = (
        sections.get("components") if isinstance(sections, dict) else None
    ) or {}

    return Span(
        compact_before=data.get("compact_before"),
        compact_after=data.get("compact_after"),
        tools_sent=data.get("tools_sent"),
        tools_called=data.get("tools_called"),
        span_id=data["span_id"],
        trace_id=data.get("trace_id"),
        parent_id=data.get("parent_id"),

        ts=datetime.fromisoformat(
            data["timestamp"].replace("Z", "+00:00")
        ).astimezone(timezone.utc),

        app=data.get("app"),
        env=data.get("env"),
        workflow=data.get("workflow"),
        task=data.get("task"),
        feature=data.get("feature"),
        user_id=data.get("user_id"),
        session_id=data.get("session_id"),

        provider=data["provider"],
        model=data["model"],

        usage_source=data.get("usage_source"),

        input_total=usage.get("input_total", 0),
        cache_read=usage.get("cache_read", 0),
        cache_write=usage.get("cache_write", 0),
        output=usage.get("output", 0),
        reasoning=usage.get("reasoning", 0),

        tool_use_input=usage.get("tool_use_input", 0),

        latency_ms=data.get("latency_ms"),
        status=data["status"],

        usage_complete=usage.get("usage_complete"),
        missing_fields=usage.get("missing_fields"),

        raw_usage=data.get("usage"),

        run_id=data.get("run_id"),
        call_site=data.get("call_site"),
        call_chain=data.get("call_chain"),

        sections=sections,
        components_basis=(
            sections.get("basis") if isinstance(sections, dict) else None
        ),
        system_tokens_est=components.get("system"),
        tools_tokens_est=components.get("tools"),
        history_tokens_est=components.get("history"),
        retrieved_tokens_est=components.get("retrieved"),
        user_tokens_est=components.get("user"),
    )