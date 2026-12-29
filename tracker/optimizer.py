"""
Per-task token report: what each task uses, what to change, and how many
tokens each change would remove. Works from the first recorded call.

Each saving has a basis, so a guess is never shown as a measurement:
  measured   provider token counts of calls that need not have happened
  estimated  size of removable text found in the recorded input
  assumed    a what-if; the assumed reduction is stated in "assumption"
Savings overlap, so they are never added together.
"""

from collections import defaultdict

from sqlalchemy import and_, or_, select

from .analytics import STATUS_ERROR
from .db import Span, engine
from .recommendations import _signature, _tool_names, _valid_items

LOW_CONFIDENCE_CALLS = 5
MIN_SAVING = 20  # tokens over all recorded calls; below this is noise

# component: (share of input that triggers it, assumed cut, change, how)
COMPONENT_RULES = {
    "history": (0.30, 0.5, "Shorten conversation history",
                "Keep the last 4-6 turns verbatim and replace older turns "
                "with a short summary."),
    "retrieved": (0.30, 0.4, "Retrieve less context",
                  "Lower top-k (for example 8 to 4), rerank, and drop chunks "
                  "below a relevance score."),
    "system": (0.30, 0.3, "Tighten the system prompt",
               "State each rule once, cut role-play filler and politeness, "
               "keep only the examples that change the output, and move "
               "rarely needed rules into the calls that need them."),
}


def _sum(rows, column):
    return sum(r[column] or 0 for r in rows)


def _text_waste(rows):
    """Estimated tokens in whitespace, JSON indentation and repeated lines."""
    waste = defaultdict(float)
    for row in rows:
        sections = row["sections"] if isinstance(row["sections"], dict) else {}
        for item in sections.get("items") or []:
            chars, save = item.get("chars") or 0, item.get("save_chars") or 0
            if chars and save:
                waste[item["component"]] += item["est_tokens"] * min(save, chars) / chars
    return waste


def _duplicate_blocks(rows):
    extra = 0
    for row in rows:
        seen = set()
        for component, key, tokens in _valid_items(row["sections"]):
            if (component, key) in seen:
                extra += tokens
            seen.add((component, key))
    return extra


def _merge_savings(all_rows):
    """
    Calls of one run resend shared context. For each later call, count what
    an earlier call of the same run already sent. Returns per task:
    [tokens, later calls, other task names, used a fallback].
    """
    runs = defaultdict(list)
    for row in all_rows:
        run = row["run_id"] or row["trace_id"]
        if run and row["status"] != STATUS_ERROR:
            runs[(row["app"], run)].append(row)

    found = defaultdict(lambda: [0, 0, set(), False])
    for calls in runs.values():
        seen, earlier = set(), []
        for row in calls:  # already in time order
            items = list(_valid_items(row["sections"]))
            if earlier:
                if items:
                    shared = sum(t for c, k, t in items if (c, k) in seen)
                else:  # no fingerprints: assume the system prompt is resent
                    shared = min(row["system_tokens_est"] or 0,
                                 earlier[-1]["system_tokens_est"] or 0)
                if shared:
                    entry = found[(row["workflow"], row["env"], row["task"],
                                   row["provider"], row["model"])]
                    entry[0] += shared
                    entry[1] += 1
                    entry[2].update(r["task"] or "(unnamed)" for r in earlier)
                    entry[3] = entry[3] or not items
            seen.update((c, k) for c, k, _ in items)
            earlier.append(row)
    return found


def _suggest(rows, merge):
    ok = [r for r in rows if r["status"] != STATUS_ERROR and r["usage_complete"]]
    if not ok:
        return []
    total = _sum(ok, "input_total") + _sum(ok, "output")
    found = []

    def add(kind, change, how, tokens, basis, assumption=None):
        tokens = min(int(tokens), total)
        if tokens >= MIN_SAVING:
            found.append({
                "type": kind, "change": change, "how": how,
                "tokens_saved": tokens,
                "tokens_saved_per_call": round(tokens / len(ok)),
                "task_reduction_pct": round(100 * tokens / total, 1),
                "basis": basis, "assumption": assumption,
            })

    repeats, groups = [], defaultdict(list)
    for row in ok:
        signature = _signature(row)
        if signature:
            groups[signature].append(row)
    for group in groups.values():
        repeats += group[1:]
    add("cache_repeats", "Reuse answers for identical requests",
        f"{len(repeats)} call(s) sent the same input again. Cache the response "
        "by input (tokenscope_guard.Guard does this for questions).",
        _sum(repeats, "input_total") + _sum(repeats, "output"), "measured")

    add("duplicate_blocks", "Send each block once",
        "The same message or chunk appears more than once inside a request. "
        "De-duplicate before building the prompt.",
        _duplicate_blocks(ok), "estimated")

    for component, tokens in _text_waste(ok).items():
        add(f"clean_{component}", f"Strip waste from {component} text",
            "Remove extra spaces and blank lines, send JSON without "
            "indentation (tokenscope.compact()), and drop repeated lines "
            "after checking they are not deliberate.", tokens, "estimated")

    sent, called = set(), set()
    for row in ok:
        sent.update(_tool_names(row["tools_sent"]) or [])
        called.update(_tool_names(row["tools_called"]) or [])
    unused = sent - called
    if unused:
        add("unused_tools", "Stop sending unused tools",
            "Never called here: " + ", ".join(sorted(unused)) +
            ". Bind only the tools this task needs.",
            _sum(ok, "tools_tokens_est") * len(unused) / len(sent), "assumed",
            "All tool definitions are about the same size.")

    estimated_input = sum(_sum(ok, f"{c}_tokens_est") for c in
                          ("system", "tools", "history", "retrieved", "user"))
    for component, (share, cut, change, how) in COMPONENT_RULES.items():
        tokens = _sum(ok, f"{component}_tokens_est")
        if tokens > share * estimated_input and tokens / len(ok) >= 200:
            add(f"reduce_{component}", change,
                f"{component.title()} is {100 * tokens / estimated_input:.0f}% "
                f"of input. {how}", tokens * cut, "assumed",
                f"The {component} text shrinks by {cut:.0%}.")

    output, reasoning = _sum(ok, "output"), _sum(ok, "reasoning")
    if reasoning > 0.3 * output:
        add("reduce_reasoning", "Lower reasoning effort",
            f"Reasoning is {100 * reasoning / output:.0f}% of output. Set a "
            "lower reasoning effort for this task.",
            reasoning * 0.5, "assumed", "Reasoning tokens halve.")
    elif output / len(ok) >= 300:
        add("reduce_output", "Cap the answer length",
            "Ask for a fixed format and a word limit, and set max_tokens.",
            (output - reasoning) * 0.3, "assumed", "Answers get 30% shorter.")

    if merge:
        tokens, later, others, fallback = merge
        add("merge_calls", "Make fewer LLM calls",
            f"{later} call(s) followed {', '.join(sorted(others))} in the same "
            "run and resent shared context. Where the earlier step does not "
            "need its own call, ask for both results in one structured "
            "response.", tokens, "assumed" if fallback else "estimated",
            "The calls can be merged; check the logic between them.")

    failed = [r for r in rows if r["status"] == STATUS_ERROR and r["usage_complete"]]
    add("failures", "Fix failing calls",
        f"{len(failed)} failed call(s) still used tokens. Fix the error and "
        "cap retries.",
        _sum(failed, "input_total") + _sum(failed, "output"), "measured")

    if not found:
        # No rule fired: still point at the biggest part, and say it is weak.
        parts = {c: _sum(ok, f"{c}_tokens_est") for c in
                 ("system", "tools", "history", "retrieved", "user")}
        largest = max(parts, key=parts.get)
        name, tokens = f"{largest} text", parts[largest]
        if not tokens:  # no input breakdown (for example the HTTPX adapter)
            name, tokens = "input", _sum(ok, "input_total")
        add("review_largest", f"Review the {name}",
            "It is the largest part of this task's input. Remove what the "
            "answer does not depend on, then compare the answers.",
            tokens * 0.2, "assumed",
            f"A fifth of the {name} can go. Nothing shows that it can.")

    found.sort(key=lambda s: s["tokens_saved"], reverse=True)
    return found


def _execution_identity(row):
    """Return a stable grouping key for one application execution."""
    if row["run_id"]:
        return "run", str(row["run_id"])
    if row["trace_id"]:
        return "trace", str(row["trace_id"])
    return "span", str(row["span_id"])


def _iso_timestamp(value):
    return value.isoformat() if hasattr(value, "isoformat") else value


def _build_execution_report(rows):
    """Group LLM spans into executions, then list each execution's tasks."""
    executions = {}

    for row in rows:
        kind, reference = _execution_identity(row)
        key = (row["app"], kind, reference)
        execution = executions.get(key)
        if execution is None:
            execution = {
                "execution_id": reference,
                "key": f"{kind}:{reference}",
                "grouped_by": kind,
                "run_id": row["run_id"],
                "trace_id": row["trace_id"],
                "workflow": row["workflow"] or "(unnamed workflow)",
                "environment": row["env"] or "(unspecified)",
                "started_at": _iso_timestamp(row["ts"]),
                "last_seen_at": _iso_timestamp(row["ts"]),
                "calls": 0,
                "measured_calls": 0,
                "incomplete_usage_calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "avg_latency_ms": None,
                "models": set(),
                "providers": set(),
                "_latencies": [],
                "_tasks": {},
            }
            executions[key] = execution

        execution["calls"] += 1
        execution["started_at"] = min(
            filter(None, (execution["started_at"], _iso_timestamp(row["ts"])))
        )
        execution["last_seen_at"] = max(
            filter(None, (execution["last_seen_at"], _iso_timestamp(row["ts"])))
        )
        execution["models"].add(row["model"] or "(unknown model)")
        execution["providers"].add(row["provider"] or "(unknown provider)")

        failed = row["status"] == STATUS_ERROR
        execution["failed_calls"] += int(failed)
        execution["successful_calls"] += int(not failed)
        if row["usage_complete"]:
            input_tokens = row["input_total"] or 0
            output_tokens = row["output"] or 0
            execution["measured_calls"] += 1
            execution["input_tokens"] += input_tokens
            execution["output_tokens"] += output_tokens
            execution["total_tokens"] += input_tokens + output_tokens
        else:
            execution["incomplete_usage_calls"] += 1

        if row["latency_ms"] is not None:
            execution["_latencies"].append(float(row["latency_ms"]))

        task_name = row["task"] or "(unnamed task)"
        task_key = (task_name, row["provider"], row["model"])
        task = execution["_tasks"].get(task_key)
        if task is None:
            task = {
                "task": task_name,
                "provider": row["provider"] or "(unknown provider)",
                "model": row["model"] or "(unknown model)",
                "calls": 0,
                "measured_calls": 0,
                "failed_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }
            execution["_tasks"][task_key] = task
        task["calls"] += 1
        task["failed_calls"] += int(failed)
        if row["usage_complete"]:
            task["measured_calls"] += 1
            task["input_tokens"] += row["input_total"] or 0
            task["output_tokens"] += row["output"] or 0
            task["total_tokens"] += (row["input_total"] or 0) + (row["output"] or 0)

    result = []
    for execution in executions.values():
        latencies = execution.pop("_latencies")
        execution["avg_latency_ms"] = (
            round(sum(latencies) / len(latencies), 2) if latencies else None
        )
        execution["models"] = sorted(execution["models"])
        execution["providers"] = sorted(execution["providers"])
        execution["tasks"] = sorted(
            execution.pop("_tasks").values(),
            key=lambda item: item["total_tokens"], reverse=True,
        )
        result.append(execution)

    result.sort(key=lambda item: item["started_at"] or "", reverse=True)
    return result


def execution_filter(key):
    """SQL condition for one execution key: run:ID, trace:ID or span:ID."""
    kind, separator, reference = key.partition(":")
    no_run = or_(Span.run_id.is_(None), Span.run_id == "")
    if separator and reference:
        if kind == "run":
            return Span.run_id == reference
        if kind == "trace":
            return and_(no_run, Span.trace_id == reference)
        if kind == "span":
            return and_(no_run, or_(Span.trace_id.is_(None), Span.trace_id == ""),
                        Span.span_id == reference)
    raise ValueError("execution must look like run:ID, trace:ID or span:ID")


def _utc_iso(value):
    """Spans are stored in UTC; say so, or browsers read them as local time."""
    if value and value[-6] not in "+-" and not value.endswith("Z"):
        return value + "+00:00"
    return value


def list_executions(filters=None, db_engine=engine):
    """Application executions, newest first (by start time)."""
    executions = get_task_report(filters, db_engine)["executions"]
    for execution in executions:
        for field in ("started_at", "last_seen_at"):
            execution[field] = _utc_iso(execution[field])
    return executions


def list_calls(filters, db_engine=engine):
    """Individual application LLM calls. No prompt or response text."""
    columns = ("span_id", "ts", "task", "workflow", "provider", "model",
               "status", "usage_complete", "input_total", "output", "reasoning",
               "cache_read", "cache_write", "latency_ms")
    query = select(*(getattr(Span, c) for c in columns)).where(
        or_(Span.feature.is_(None), Span.feature != "tokenscope_explainer"),
        *filters,
    ).order_by(Span.ts, Span.id)
    with db_engine.connect() as connection:
        rows = connection.execute(query).mappings().all()
    return [{**row, "ts": _utc_iso(_iso_timestamp(row["ts"]))} for row in rows]


def get_task_report(filters=None, db_engine=engine):
    columns = (
        "app", "env", "task", "model", "provider", "workflow", "call_site",
        "call_chain", "user_id", "session_id", "run_id", "trace_id", "span_id",
        "ts", "latency_ms", "status", "usage_complete", "input_total", "output",
        "reasoning", "sections", "components_basis", "tools_sent", "tools_called",
        "system_tokens_est", "tools_tokens_est", "history_tokens_est",
        "retrieved_tokens_est", "user_tokens_est",
    )
    query = select(*(getattr(Span, c) for c in columns)).where(
        or_(Span.feature.is_(None), Span.feature != "tokenscope_explainer")
    ).order_by(Span.ts, Span.id)
    if filters:
        query = query.where(and_(*filters))
    with db_engine.connect() as connection:
        rows = connection.execute(query).mappings().all()

    groups = defaultdict(list)
    for row in rows:
        key = (
            row["workflow"], row["env"], row["task"],
            row["provider"], row["model"],
        )
        groups[key].append(row)

    merges = _merge_savings(rows)
    tasks, app_total, measured_calls = [], 0, 0
    for (workflow, env, task_name, provider, model), calls in groups.items():
        measured = [r for r in calls if r["usage_complete"]]
        inputs, outputs = _sum(measured, "input_total"), _sum(measured, "output")
        app_total += inputs + outputs
        measured_calls += len(measured)
        merge_key = (workflow, env, task_name, provider, model)
        suggestions = _suggest(calls, merges.pop(merge_key, None))
        execution_ids = {
            _execution_identity(row) for row in calls
        }
        latencies = [float(r["latency_ms"]) for r in calls if r["latency_ms"] is not None]
        tasks.append({
            "task": task_name or "(unnamed task)",
            "workflow": workflow or "(unnamed workflow)",
            "environment": env or "(unspecified)",
            "provider": provider or "(unknown provider)",
            "model": model or "(unknown model)",
            "calls": len(calls),
            "measured_calls": len(measured),
            "failed_calls": sum(r["status"] == STATUS_ERROR for r in calls),
            "execution_count": len(execution_ids),
            "input_tokens": inputs,
            "output_tokens": outputs,
            "total_tokens": inputs + outputs,
            "tokens_per_call": round((inputs + outputs) / len(measured)) if measured else None,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "components_est": {
                c: _sum(measured, f"{c}_tokens_est")
                for c in ("system", "tools", "history", "retrieved", "user")
            },
            "low_confidence": len(measured) < LOW_CONFIDENCE_CALLS,
            "fingerprinted": any(True for r in calls for _ in _valid_items(r["sections"])),
            "identified": all(r["user_id"] and r["session_id"] for r in calls),
            "suggestions": suggestions,
        })

    for task in tasks:
        task["share_pct"] = round(100 * task["total_tokens"] / app_total, 1) if app_total else 0.0
    tasks.sort(key=lambda item: item["total_tokens"], reverse=True)

    executions = _build_execution_report(rows)
    return {
        "total_tokens": app_total,
        "total_calls": len(rows),
        "measured_calls": measured_calls,
        "executions": executions,
        "tasks": tasks,
        "note": "Calls are grouped by workflow and task. Executions are grouped by run_id; trace_id is used when run_id is unavailable. Token totals include only complete measured usage.",
    }