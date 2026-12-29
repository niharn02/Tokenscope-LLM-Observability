"""
Token-reduction recommendations, based on evidence in each task's own calls:
gaps between calls, repeated inputs, failed calls and unused tools.

A task that is large on every call shows no gap and is not flagged. Figures
are not additive, and prompt caching is a cost tip, not a token saving.
"""

import re
from collections import defaultdict
from datetime import timezone

from sqlalchemy import and_, or_, select

from .analytics import STATUS_ERROR, _eligible_condition, _is_named
from .db import Span, engine

MIN_CALLS = 3
MIN_TOOL_CALLS = 10


# Settings. None of them depends on how large a task is.
MIN_BASELINE_CALLS = 20  # fewer calls cannot show what is normal
MIN_GAP_SHARE = 0.20     # the excess must be 20% of what the task used
MIN_APP_SHARE = 0.01     # and at least 1% of the application's tokens

ACTIONS = {
    "history": "Compare long calls with lean ones: trim or summarise old turns.",
    "retrieved": "Compare large retrievals with lean ones: lower top-k or rerank.",
    "tools": "Check why some calls carry far more tool text than others.",
    "system": "Check why the system prompt grows on some calls.",
    "output": "Check why some answers are much longer; ask for a fixed format.",
    "reasoning": "Check why some calls reason far more; test a lower effort.",
}


# P25 (nearest rank): sort the n values and take number ceil(n / 4),
# counting from 1. No interpolation, so it is always a value that occurred.
# Statuses, per detector and per group:
#   opportunity_found     evidence that passes the impact threshold
#   no_opportunity_found  enough data, and nothing qualifying
#   not_enough_data       the detector could not judge
MIN_UNCACHED_SHARE = 0.50   # for the prompt-caching tip
MAX_MIX_SHIFT = 0.30        # before/after workload warning
MAX_INCOMPLETE_SHARE = 0.05  # for before/after comparisons


def _gap(values):
    """Tokens above the group's own 25th percentile."""
    total = sum(values)
    if len(values) < MIN_BASELINE_CALLS or not total:
        return 0, 0
    baseline = sorted(values)[(len(values) - 1) // 4]
    excess = sum(max(0, v - baseline) for v in values)
    return (excess, baseline) if excess >= MIN_GAP_SHARE * total else (0, baseline)


# Calls are only ever compared with calls that agree on all of these.
GROUP = ("app", "env", "workflow", "task", "model", "provider",
         "call_site", "call_chain")


def _rec(kind, action, evidence, tokens, measure, check):
    """measure: "measured_usage", "estimated" or "not_estimated"."""
    return {
        "type": kind, "action": action, "evidence": evidence,
        "tokens_involved": None if tokens is None else int(tokens),
        "figure": "qualitative" if tokens is None else "potential_excess",
        "potential_savings": "not_validated",
        "measure": measure, "check_before_applying": check,
    }


_COMPONENTS = ("system", "tools", "history", "retrieved", "user")
_FINGERPRINT = re.compile(r"[0-9a-f]{16,64}")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_.:\-]{1,128}")


def _items(sections):
    items = sections.get("items") if isinstance(sections, dict) else None
    return items if isinstance(items, list) else []


def _identity(item):
    """(component, fingerprint) of a well-formed entry, else None."""
    if not isinstance(item, dict):
        return None
    component, key = item.get("component"), item.get("fingerprint")
    if (component in _COMPONENTS and isinstance(key, str)
            and _FINGERPRINT.fullmatch(key)):
        return component, key
    return None


def _tool_names(value):
    """The list if every entry is a valid tool name, else None."""
    if isinstance(value, list) and all(
            isinstance(n, str) and _TOOL_NAME.fullmatch(n) for n in value):
        return value
    return None


def _signature(row):
    """Same user, session, model and ordered text, or None if unknown."""
    if row["components_basis"] != "scaled_to_input_total":
        return None
    # Unknown user, session or call site: we cannot say the context matches.
    if not (row["user_id"] and row["session_id"] and row["call_site"]):
        return None
    parts = [_identity(item) for item in _items(row["sections"])]
    if None in parts:  # one bad entry: the input cannot be identified
        return None
    if not parts:
        return None
    return tuple(row[c] for c in GROUP + ("user_id", "session_id")) + (tuple(parts),)


def _valid_items(sections):
    """Well-formed (component, fingerprint, tokens) entries only."""
    for item in _items(sections):
        identity, tokens = _identity(item), None
        if identity:
            tokens = item.get("est_tokens")
        if identity and type(tokens) is int and tokens >= 0:
            yield (*identity, tokens)


def _history_growth(rows):
    """Extra history resent as it grows across the calls of one run."""
    runs = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r["ts"], r["id"])):
        run = row["run_id"] or row["trace_id"]
        run = run and (*(row[c] for c in GROUP), row["user_id"],
                       row["session_id"], run)
        if run and row["components_basis"] == "scaled_to_input_total":
            if row["history_tokens_est"] is not None:
                runs[run].append(row["history_tokens_est"])
    usable = [h for h in runs.values() if len(h) >= 3]
    total = sum(sum(h) for h in usable)
    excess, growing = 0, 0
    for h in usable:
        if h[-1] > h[0] and all(b >= a for a, b in zip(h, h[1:])):
            growing += 1
            excess += sum(v - h[0] for v in h)
    if not total or excess < MIN_GAP_SHARE * total:
        excess = 0
    return excess, growing, len(usable)


def _check_group(rows):
    """Returns (findings, {check name: had enough data to judge})."""
    out, enough = [], {}
    ok = [r for r in rows
          if r["status"] != STATUS_ERROR and r["usage_complete"]]
    profiled = [r for r in ok if r["components_basis"] == "scaled_to_input_total"]

    for name in ACTIONS:
        counted = name in ("output", "reasoning")
        group = ok if counted else profiled
        column = name if counted else f"{name}_tokens_est"
        values = [r[column] for r in group if r[column] is not None]
        enough[f"reduce_{name}"] = len(values) >= MIN_BASELINE_CALLS
        excess, baseline = _gap(values)
        if excess:
            out.append(_rec(
                f"reduce_{name}", ACTIONS[name],
                f"Over {len(values)} comparable calls, {excess:,} {name} tokens "
                f"were above the lean level of {baseline:,} per call.",
                excess, "measured_usage" if counted else "estimated",
                "Longer calls may be justified. Compare answer quality."))

    excess, growing, usable = _history_growth(ok)
    enough["history_growth"] = usable > 0
    if excess:
        out.append(_rec(
            "history_growth", "Trim or summarise history inside a run.",
            f"History grew in {growing} of {usable} run(s), adding up to "
            f"{excess:,} resent tokens.", excess, "estimated",
            "Older turns may still be needed."))

    extra, has_prints = 0, False
    for row in ok:
        seen = set()
        for component, key, tokens in _valid_items(row["sections"]):
            has_prints = True
            if (component, key) in seen:
                extra += tokens
            seen.add((component, key))
    enough["duplicate_text"] = has_prints
    if extra:
        out.append(_rec(
            "duplicate_text", "Send each repeated block only once.",
            f"About {extra:,} tokens were extra copies within a request.",
            extra, "estimated", "Some repetition may be deliberate."))

    groups = defaultdict(list)
    for row in ok:
        signature = _signature(row)
        if signature:
            groups[signature].append(row)
    enough["repeated_calls"] = sum(map(len, groups.values())) >= 2
    repeats = [r for g in groups.values() for r in g[1:]]
    if repeats:
        out.append(_rec(
            "repeated_calls",
            "Check whether the earlier response could be reused.",
            f"{len(repeats)} call(s) repeated the text of an earlier call in "
            "the same context.",
            sum(r["input_total"] + r["output"] for r in repeats),
            "measured_usage",
            "Confirm settings match and the answer cannot have changed."))

    failed = [r for r in rows if r["status"] == STATUS_ERROR]
    usable = [r for r in failed
              if r["usage_complete"] and r["input_total"] + r["output"] > 0]
    # Failures without usable counts cannot be judged, or given a figure.
    enough["failures"] = bool(usable) or (bool(ok) and not failed)
    tokens = sum(r["input_total"] + r["output"] for r in usable)
    if tokens:
        out.append(_rec(
            "failures", "Fix the errors and cap retries.",
            f"{len(usable)} failed call(s) recorded {tokens:,} tokens.",
            tokens, "measured_usage", "Some retries may still be needed."))

    offered = defaultdict(list)  # tool name -> calls that offered it
    for r in ok:
        sent = _tool_names(r["tools_sent"])
        called = _tool_names(r["tools_called"])
        if sent is not None and called is not None:
            for name in set(sent):
                offered[name].append(r)
    judged = {n: calls for n, calls in offered.items()
              if len(calls) >= MIN_TOOL_CALLS}
    unused = sorted(n for n, calls in judged.items()
                    if not any(n in r["tools_called"] for r in calls))
    # "Nothing unused" can only be said once every offered tool has a sample.
    enough["unused_tools"] = bool(unused) or (
        bool(judged) and len(judged) == len(offered))
    if unused:
        out.append(_rec(
            "unused_tools", "Consider not sending: " + ", ".join(unused),
            "; ".join(f"{n}: offered in {len(judged[n])} calls, never called"
                      for n in unused) + ".",
            None, "not_estimated", "A tool may be needed only in rare cases."))

    return out, enough


def _cost_tips(task, rows):
    """Advice that lowers price or delay trade-offs, not token counts."""
    ok = [r for r in rows if r["status"] != STATUS_ERROR]
    if len(ok) < MIN_CALLS:
        return []
    tips = []

    prefixes = defaultdict(list)  # repeated block -> calls containing it
    for row in ok:
        for block in {(comp, k) for comp, k, _ in _valid_items(row["sections"])
                      if comp in ("system", "tools")}:
            prefixes[block].append(row["cache_read"] or 0)
    uncached = [
        (sum(not read for read in reads), len(reads))
        for reads in prefixes.values() if len(reads) >= MIN_CALLS
    ]
    uncached = [(n, total) for n, total in uncached
                if n / total >= MIN_UNCACHED_SHARE]
    if uncached:
        n, total = max(uncached)
        tips.append({
            "task": task, "type": "prompt_caching",
            "tip": f"{n} of {total} calls with the same system or tool text "
                   "recorded no cache reads. Check your provider's "
                   "prompt-caching rules.",
        })

    if (sum(r["output"] for r in ok) <= 100 * len(ok)
            and not any(r["reasoning"] for r in ok)):
        tips.append({
            "task": task, "type": "smaller_model",
            "tip": "Answers are short. Test a smaller model and compare quality.",
        })

    return tips


def compression_savings(filters=None, db_engine=engine):
    """Estimated size of data passed to compact(), before and after."""
    query = select(Span.compact_before, Span.compact_after).where(
        Span.compact_before > 0)
    if filters:
        query = query.where(and_(*filters))
    with db_engine.connect() as connection:
        rows = connection.execute(query).all()
    before = sum(r[0] for r in rows)
    after = sum(r[1] or 0 for r in rows)
    return {"calls": len(rows), "before": before, "after": after,
            "saved": before - after}


def _utc(value):
    """Naive times are taken to be UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


CONTEXT = ("app", "env", "workflow", "model", "provider",
           "call_site", "call_chain")


def _mix_warnings(before, after):
    """Signs that the traffic changed, apart from any code change."""
    if not before or not after:
        return []
    if any(not r["user_id"] or not r["session_id"] for r in before + after):
        return ["User or session is missing on some calls, so the workload "
                "mix cannot be checked."]

    def user_shares(rows):
        counts = defaultdict(int)
        for r in rows:
            counts[r["user_id"]] += 1
        return {user: n / len(rows) for user, n in counts.items()}

    def depth(rows):  # session IDs are new over time, so compare their length
        return len(rows) / len({(r["user_id"], r["session_id"]) for r in rows})

    old, new = user_shares(before), user_shares(after)
    warnings = []
    if sum(abs(old.get(u, 0) - new.get(u, 0))
           for u in old.keys() | new.keys()) / 2 > MAX_MIX_SHIFT:
        warnings.append("The mix of users changed substantially.")
    if abs(depth(after) - depth(before)) / depth(before) > MAX_MIX_SHIFT:
        warnings.append("Calls per session changed substantially.")
    return warnings


def compare_change(task, changed_at, filters=None, db_engine=engine):
    """Tokens and errors before and after, only where the sides are alike."""
    changed_at = _utc(changed_at)
    query = select(
        Span.app, Span.env, Span.workflow, Span.provider, Span.call_site,
        Span.call_chain, Span.model, Span.ts, Span.status,
        Span.usage_complete, Span.input_total, Span.output,
        Span.user_id, Span.session_id,
    ).where(Span.task == task)
    if filters:
        query = query.where(and_(*filters))
    groups = defaultdict(lambda: {"before": [], "after": []})
    with db_engine.connect() as connection:
        for row in connection.execute(query).mappings():
            side = "after" if _utc(row["ts"]) >= changed_at else "before"
            groups[tuple(row[n] for n in CONTEXT)][side].append(row)

    def summary(rows):
        ok = [r for r in rows if r["status"] != STATUS_ERROR]
        measured = [r for r in ok if r["usage_complete"]]
        return {
            "calls": len(rows),
            "successful_calls": len(ok),
            "measured_calls": len(measured),
            "tokens_per_call": round(sum(
                r["input_total"] + r["output"] for r in measured
            ) / len(measured)) if measured else None,
            "error_pct": round(
                100 * (len(rows) - len(ok)) / len(rows), 1) if rows else None,
        }

    results = []
    for key, sides in groups.items():
        before, after = summary(sides["before"]), summary(sides["after"])
        status, reasons = "compared", []
        if min(before["measured_calls"], after["measured_calls"]) < MIN_BASELINE_CALLS:
            status = "not_enough_data"
            reasons.append(f"Each side needs {MIN_BASELINE_CALLS} measured calls.")
        elif any(x["successful_calls"] - x["measured_calls"]
                 > MAX_INCOMPLETE_SHARE * x["successful_calls"]
                 for x in (before, after)):
            status = "not_comparable"
            reasons.append("Too many calls have incomplete token usage.")
        old, new = before["tokens_per_call"], after["tokens_per_call"]
        results.append({
            **dict(zip(CONTEXT, key)), "before": before, "after": after,
            "status": status, "reasons": reasons,
            "warnings": _mix_warnings(sides["before"], sides["after"]),
            "change_pct": round(100 * (new - old) / old, 1)
            if status == "compared" and old else None,
        })
    return {"task": task, "results": results,
            "note": "Observed change, not proof of cause. Answer quality has "
                    "not been measured."}


def get_recommendations(filters=None, db_engine=engine, limit=10):
    columns = GROUP + (
        "id", "ts", "status", "usage_complete", "sections",
        "components_basis", "input_total", "output", "reasoning",
        "system_tokens_est", "tools_tokens_est", "history_tokens_est",
        "retrieved_tokens_est", "cache_read", "tools_sent", "tools_called",
        "run_id", "trace_id", "session_id", "user_id",
    )
    query = select(*(getattr(Span, c) for c in columns)).where(
        or_(_eligible_condition(), Span.status == STATUS_ERROR)
    ).order_by(Span.ts, Span.id)
    if filters:
        query = query.where(and_(*filters))

    groups = defaultdict(list)
    app_tokens = defaultdict(int)  # denominator: all of one app's tokens
    unnamed = 0
    with db_engine.connect() as connection:
        for row in connection.execute(query).mappings():
            if row["usage_complete"]:
                app_tokens[row["app"]] += row["input_total"] + row["output"]
            if _is_named(row["task"]):
                groups[tuple(row[c] for c in GROUP)].append(row)
            else:
                unnamed += 1

    found, status, tips, below = [], [], [], 0
    for key, rows in groups.items():
        context = dict(zip(GROUP, key))
        findings, enough = _check_group(rows)
        checks = {n: "no_opportunity_found" if ok else "not_enough_data"
                  for n, ok in enough.items()}
        explanations = {}
        total = app_tokens[context["app"]]
        for rec in findings:
            name = rec["type"]
            tokens = rec["tokens_involved"]
            share = None
            if tokens is not None:
                share = 100 * tokens / total if total else 0.0
            if share is not None and share < 100 * MIN_APP_SHARE:
                below += 1
                checks[name] = "no_opportunity_found"
                explanations[name] = (
                    f"{rec['tokens_involved']:,} tokens found, below the "
                    "application impact threshold.")
                continue
            checks[name] = "opportunity_found"
            found.append({**context, **rec,
                          "application_share_pct":
                              None if share is None else round(share, 2)})
        status.append({**context, "calls": len(rows), "checks": checks,
                       "explanations": explanations})
        tips += _cost_tips(context["task"], rows)

    found.sort(key=lambda r: r["application_share_pct"] or 0, reverse=True)

    return {
        "recommendations": found[:limit],
        "task_status": status,
        "below_threshold_count": below,
        "cost_tips": tips,
        "compression": compression_savings(filters, db_engine),
        "unnamed_calls_skipped": unnamed,
        "batch_tip": "If a task can wait, consider your provider's batch API.",
        "note": "Figures are potential excess, not validated savings. They "
                "overlap, so do not add them. Use the compare endpoint to "
                "measure a change.",
    }
