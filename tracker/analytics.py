"""
tracker/analytics.py

Read-only analytics and optimization engine for TokenScope.

Layers
------
1. Filtering and data quality   build_filters, classify_span, get_data_quality_summary
2. Analytics (Step 11)          get_analytics_summary, get_breakdown, token shares, latency
3. Optimization (Step 12)       seven detectors returning one consistent finding structure
4. Runner                       run_optimization_analysis

This module never inserts, updates or deletes rows, and it never handles HTTP.

Rules that apply everywhere
---------------------------
* Token totals use ELIGIBLE spans only (successful, complete usage).
* Call counts, failures and retries use ALL spans.
* Total tokens = input + output. Cache and reasoning stay separate metrics.
* Findings keep measured evidence apart from inferred recommendations.
"""

import inspect
import re
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo
from math import ceil
from statistics import median

from sqlalchemy import and_, case, func, or_, select

from tracker.db import engine, Span


# Status values stored in spans.status. Change here if your data differs.
STATUS_SUCCESS = "success"
STATUS_ERROR = "error"


# =========================================================
# 1. FILTERING AND DATA QUALITY
# =========================================================

def _resolve_timezone(tz):
    """None means UTC. Otherwise tz is an IANA name such as "Asia/Kolkata"."""

    if tz is None:
        return timezone.utc

    try:
        return ZoneInfo(tz)
    except Exception as exc:  # unknown name, or tzdata missing (Windows)
        raise ValueError(
            f"Unknown timezone: {tz}. Use an IANA name such as 'Asia/Kolkata'. "
            "On Windows, run: pip install tzdata"
        ) from exc


def _parse_time_boundary(value, is_end=False, tz=None):
    """
    Convert a date, datetime or ISO string into a UTC datetime.

    Date-only values are calendar days in `tz` (default UTC):
      start: 2026-12-01 -> 00:00 of that day in tz
      end:   2026-12-15 -> 00:00 of the NEXT day in tz (exclusive)

    Datetime values are exact boundaries and carry their own timezone, so
    `tz` does not apply to them. Naive datetimes are rejected.
    """

    if value is None:
        return None

    is_date_only = False

    if isinstance(value, datetime):  # must be checked before date
        dt = value

    elif isinstance(value, date):
        dt = datetime.combine(value, time.min)
        is_date_only = True

    elif isinstance(value, str):
        value = value.strip()

        if not value:
            raise ValueError("Time boundary cannot be empty")

        try:
            if len(value) == 10:
                dt = datetime.combine(date.fromisoformat(value), time.min)
                is_date_only = True
            else:
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid time boundary: {value}") from exc

    else:
        raise TypeError("Time boundary must be a date, datetime or ISO string")

    if is_date_only:
        day = dt.date()
        if is_end:
            day += timedelta(days=1)  # calendar arithmetic, safe across DST
        dt = datetime.combine(day, time.min, tzinfo=_resolve_timezone(tz))
        dt = dt.astimezone(timezone.utc)
    else:
        if dt.tzinfo is None:
            raise ValueError("Datetime boundaries must include a timezone")
        dt = dt.astimezone(timezone.utc)

    return dt


def _database_datetime(value, dialect):
    """SQLite stores naive UTC datetimes; PostgreSQL gets aware UTC values."""

    if dialect == "sqlite":
        return value.replace(tzinfo=None)

    return value


def build_filters(
    app=None,
    env=None,
    workflow=None,
    model=None,
    start_time=None,
    end_time=None,
    db_engine=engine,
    tz=None,
):
    """
    Build reusable SQLAlchemy filter conditions.

    None means "no restriction". Time interval is [start_time, end_time).
    A date-only end date includes that whole day.

    db_engine is used to pick the correct datetime format for the dialect,
    so it must be the same engine you pass to the analytics functions.

    tz sets the timezone for date-only boundaries (default UTC). Spans are
    stored in UTC, so with tz="Asia/Kolkata", end_time="2026-12-15" means
    up to 2026-12-15 24:00 IST, not UTC.
    """

    conditions = []

    if app is not None:
        conditions.append(Span.app == app)
    if env is not None:
        conditions.append(Span.env == env)
    if workflow is not None:
        conditions.append(Span.workflow == workflow)
    if model is not None:
        conditions.append(Span.model == model)

    start = _parse_time_boundary(start_time, tz=tz)
    end = _parse_time_boundary(end_time, is_end=True, tz=tz)

    if start is not None and end is not None and start >= end:
        raise ValueError("start_time must be earlier than end_time")

    dialect = db_engine.dialect.name

    if start is not None:
        conditions.append(Span.ts >= _database_datetime(start, dialect))
    if end is not None:
        conditions.append(Span.ts < _database_datetime(end, dialect))

    return conditions


def classify_span(span):
    """
    Classify a span into exactly one category.

    Precedence: error > other_status > unavailable > incomplete
                > unknown > eligible

    "eligible" requires status == success AND complete usage.
    Any other status (pending, cancelled, missing...) is "other_status".
    """

    if span.status == STATUS_ERROR:
        return "error"
    if span.status != STATUS_SUCCESS:  # includes None
        return "other_status"
    if span.usage_source == "unavailable":
        return "unavailable"
    if span.usage_complete is False:
        return "incomplete"
    if span.usage_complete is None:
        return "unknown"
    return "eligible"


def _classification_expression():
    """SQL equivalent of classify_span(), with the same precedence."""

    return case(
        (Span.status == STATUS_ERROR, "error"),
        (or_(Span.status.is_(None), Span.status != STATUS_SUCCESS), "other_status"),
        (Span.usage_source == "unavailable", "unavailable"),
        (Span.usage_complete.is_(False), "incomplete"),
        (Span.usage_complete.is_(None), "unknown"),
        else_="eligible",
    )


def _eligible_condition():
    """SQL condition for spans whose tokens may be summed."""

    return _classification_expression() == "eligible"


_QUALITY_CATEGORIES = (
    "eligible", "error", "other_status", "unavailable", "incomplete", "unknown"
)


def get_data_quality_summary(filters=None, db_engine=engine):
    """
    Count spans per data-quality category. Categories are mutually
    exclusive, and the counts must add up to total_spans.
    unnamed_task_spans is a separate observation, not a category.
    """

    classification = _classification_expression()

    query = select(
        func.count(Span.span_id).label("total_spans"),
        *[_sum_if(classification == name).label(name) for name in _QUALITY_CATEGORIES],
        _sum_if(_unnamed_task_condition()).label("unnamed_task_spans"),
    )

    if filters:
        query = query.where(and_(*filters))

    with db_engine.connect() as connection:
        row = connection.execute(query).mappings().one()

    total = int(row["total_spans"] or 0)
    result = {"total_spans": total}

    for name in _QUALITY_CATEGORIES:
        result[name] = int(row[name] or 0)

    classified = sum(result[name] for name in _QUALITY_CATEGORIES)

    if classified != total:
        raise RuntimeError(
            "Data-quality classification reconciliation failed: "
            f"total={total}, classified={classified}"
        )

    # Observation only (overlaps the categories above). Unnamed spans stay in
    # application totals but are excluded from task-specific detectors.
    result["unnamed_task_spans"] = int(row["unnamed_task_spans"] or 0)

    result["usage_coverage_pct"] = (
        round(result["eligible"] / total * 100, 2) if total else 0.0
    )

    return result


# =========================================================
# SHARED HELPERS
# =========================================================

def _safe_int(value):
    return int(value or 0)


def _sum_if(condition, value=1):
    """SQL: SUM(CASE WHEN condition THEN value ELSE 0 END)."""

    return func.sum(case((condition, value), else_=0))


def _check_number(name, value, minimum=None, maximum=None,
                  exclusive_min=False, integer=False):
    """Validate a configuration value. Booleans are rejected."""

    expected = int if integer else (int, float)

    if isinstance(value, bool) or not isinstance(value, expected):
        raise ValueError(f"{name} must be {'an integer' if integer else 'a number'}")

    if minimum is not None:
        too_small = value <= minimum if exclusive_min else value < minimum
        if too_small:
            op = ">" if exclusive_min else ">="
            raise ValueError(f"{name} must be {op} {minimum}")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")


def _check_limit(limit):
    if limit is not None:
        _check_number("limit", limit, minimum=1, integer=True)


# The SDK stores this placeholder when a call has no task name.
_UNNAMED_VALUES = ("", "unlabeled")


def _is_named(name):
    return bool(name) and str(name).strip().lower() not in _UNNAMED_VALUES


def _named_task_condition():
    """SQL: the span has a non-blank task name."""

    return and_(
        Span.task.is_not(None),
        func.lower(func.trim(Span.task)).not_in(_UNNAMED_VALUES),
    )


def _unnamed_task_condition():
    return or_(
        Span.task.is_(None),
        func.lower(func.trim(Span.task)).in_(_UNNAMED_VALUES),
    )


def _calculate_p95(values):
    """Nearest-rank P95. Returns None for an empty list."""

    if not values:
        return None

    values = sorted(float(v) for v in values)
    rank = max(1, ceil(0.95 * len(values)))
    return round(values[rank - 1], 2)


def _pct(part, whole):
    return round(part / whole * 100, 2) if whole else 0.0


def _no_estimate(reason):
    return {"status": "not_estimated", "reason": reason}


def _make_finding(finding_type, priority, title, description,
                  inferred_recommendation, measured_evidence,
                  impact_tokens, potential_savings,
                  classification="measured_pattern"):
    """
    One structure for every detector.

    classification          "measured_pattern": the pattern itself (counts,
                            shares, ratios, threshold crossed) is measured
                            "inferred": the finding itself rests on a proxy
                            (used by repetitive_calls)
    measured_evidence       facts read from the database
    inferred_recommendation suggestion to investigate (never a proven fault)
    impact_tokens           measured token volume involved, used for ranking
                            only; it is NOT an estimate of savings
    potential_savings       "not_estimated" unless evidence shows the tokens
                            are avoidable
    """

    return {
        "finding_type": finding_type,
        "classification": classification,
        "priority": priority,
        "title": title,
        "description": description,
        "inferred_recommendation": inferred_recommendation,
        "measured_evidence": measured_evidence,
        "impact_tokens": int(impact_tokens or 0),
        "potential_savings": potential_savings,
    }


def _sort_and_limit(findings, key, limit):
    findings.sort(key=key, reverse=True)
    return findings[:limit] if limit is not None else findings


# =========================================================
# 2. ANALYTICS (STEP 11)
# =========================================================

ALLOWED_BREAKDOWN_FIELDS = {
    "app": Span.app,
    "env": Span.env,
    "provider": Span.provider,
    "model": Span.model,
    "workflow": Span.workflow,
    "task": Span.task,
    "feature": Span.feature,
}

_METRIC_NAMES = (
    "total_calls", "successful_calls", "failed_calls", "eligible_calls",
    "estimated_calls", "total_retries",
    "input_tokens", "output_tokens", "cache_read_tokens",
    "cache_write_tokens", "reasoning_tokens",
    "tool_use_input_tokens", "tool_use_input_known_calls",
)


def _usage_columns():
    """Aggregate columns shared by the summary and every breakdown."""

    eligible = _eligible_condition()
    tool_known = and_(eligible, Span.tool_use_input.is_not(None))

    return [
        func.count(Span.span_id).label("total_calls"),
        _sum_if(Span.status == STATUS_SUCCESS).label("successful_calls"),
        _sum_if(Span.status == STATUS_ERROR).label("failed_calls"),
        _sum_if(eligible).label("eligible_calls"),
        _sum_if(Span.estimated.is_(True)).label("estimated_calls"),
        func.sum(func.coalesce(Span.retry_count, 0)).label("total_retries"),
        _sum_if(eligible, Span.input_total).label("input_tokens"),
        _sum_if(eligible, Span.output).label("output_tokens"),
        _sum_if(eligible, Span.cache_read).label("cache_read_tokens"),
        _sum_if(eligible, Span.cache_write).label("cache_write_tokens"),
        _sum_if(eligible, Span.reasoning).label("reasoning_tokens"),
        _sum_if(tool_known, Span.tool_use_input).label("tool_use_input_tokens"),
        _sum_if(tool_known).label("tool_use_input_known_calls"),
    ]


def _metrics_from_row(row):
    return {name: _safe_int(row[name]) for name in _METRIC_NAMES}


def _derived_metrics(m):
    """Ratios computed from integer metrics. total_tokens = input + output."""

    total_tokens = m["input_tokens"] + m["output_tokens"]

    return {
        "total_tokens": total_tokens,
        "input_output_tokens": total_tokens,
        "tokens_per_call": (
            round(total_tokens / m["eligible_calls"], 2)
            if m["eligible_calls"] else None
        ),
        "cache_read_ratio_pct": _pct(m["cache_read_tokens"], m["input_tokens"]),
        "usage_coverage_pct": _pct(m["eligible_calls"], m["total_calls"]),
        "success_rate_pct": _pct(m["successful_calls"], m["total_calls"]),
        "failure_rate_pct": _pct(m["failed_calls"], m["total_calls"]),
        "retry_intensity": (
            round(m["total_retries"] / m["total_calls"], 2)
            if m["total_calls"] else 0.0
        ),
        "input_output_ratio": (
            round(m["input_tokens"] / m["output_tokens"], 2)
            if m["output_tokens"] else None
        ),
    }


def _total_eligible_tokens(filters=None, db_engine=engine):
    """Application-wide eligible input + output tokens (lightweight query)."""

    eligible = _eligible_condition()
    query = select(
        _sum_if(eligible, Span.input_total).label("input_tokens"),
        _sum_if(eligible, Span.output).label("output_tokens"),
    )

    if filters:
        query = query.where(and_(*filters))

    with db_engine.connect() as connection:
        row = connection.execute(query).mappings().one()

    return _safe_int(row["input_tokens"]) + _safe_int(row["output_tokens"])



def _get_latency_metrics(connection, filters=None):
    """
    Calculate latency metrics in the database.

    Latency includes every span with a recorded latency,
    including failed calls.

    P95 uses the existing nearest-rank definition.
    """

    # 1. Calculate count and average in SQL.
    aggregate_query = select(
        func.count(Span.latency_ms).label("latency_count"),
        func.avg(Span.latency_ms).label("avg_latency_ms")
    ).where(
        Span.latency_ms.is_not(None)
    )

    if filters:
        aggregate_query = aggregate_query.where(and_(*filters))

    aggregate = connection.execute(
        aggregate_query
    ).mappings().one()

    latency_count = int(aggregate["latency_count"] or 0)

    if latency_count == 0:
        return {
            "latency_count": 0,
            "avg_latency_ms": None,
            "p95_latency_ms": None
        }

    # 2. Calculate the nearest-rank P95 position.
    p95_rank = max(1, ceil(0.95 * latency_count))

    # 3. Retrieve only the P95 value from the database.
    p95_query = (
        select(Span.latency_ms)
        .where(Span.latency_ms.is_not(None))
        .order_by(Span.latency_ms.asc())
        .offset(p95_rank - 1)
        .limit(1)
    )

    if filters:
        p95_query = p95_query.where(and_(*filters))

    p95_value = connection.execute(
        p95_query
    ).scalar_one()

    return {
        "latency_count": latency_count,
        "avg_latency_ms": round(
            float(aggregate["avg_latency_ms"]), 2
        ),
        "p95_latency_ms": round(float(p95_value), 2)
    }



def get_latency_metrics(filters=None, db_engine=engine):
    """Public latency analytics (average and P95)."""

    with db_engine.connect() as connection:
        return _get_latency_metrics(connection, filters)


def get_analytics_summary(filters=None, db_engine=engine):
    """
    Overall summary. Call, failure and retry metrics use all spans.
    Token metrics use eligible spans only. Latency uses every span
    with a recorded latency.
    """

    query = select(*_usage_columns())

    if filters:
        query = query.where(and_(*filters))

    with db_engine.connect() as connection:
        row = connection.execute(query).mappings().one()
        latency = _get_latency_metrics(connection, filters)

    metrics = _metrics_from_row(row)

    return {**metrics, **_derived_metrics(metrics), **latency}


def get_usage_separation(filters=None, db_engine=engine):
    """
    Separate application usage from TokenScope's internal explainer usage.

    Null and empty feature values remain part of application usage.
    All metrics use the same rules as get_analytics_summary().
    """

    internal_feature = "tokenscope_explainer"

    base_filters = list(filters or [])

    internal_filters = base_filters + [
        Span.feature == internal_feature
    ]

    application_filters = base_filters + [
        or_(
            Span.feature.is_(None),
            Span.feature != internal_feature
        )
    ]

    application_usage = get_analytics_summary(
        filters=application_filters,
        db_engine=db_engine
    )

    tokenscope_internal_usage = get_analytics_summary(
        filters=internal_filters,
        db_engine=db_engine
    )

    combined_usage = get_analytics_summary(
        filters=base_filters,
        db_engine=db_engine
    )

    return {
        "application_usage": application_usage,
        "tokenscope_internal_usage": tokenscope_internal_usage,
        "combined_usage": combined_usage,
    }


def get_breakdown(dimension, filters=None, db_engine=engine,
                  limit=None, extra_dimensions=()):
    """
    Grouped analytics for an approved dimension.

    extra_dimensions adds more grouping columns, for example
    get_breakdown("model", extra_dimensions=("provider",)).

    Token totals use eligible spans only.
    """

    allowed = ", ".join(sorted(ALLOWED_BREAKDOWN_FIELDS))

    if dimension not in ALLOWED_BREAKDOWN_FIELDS:
        raise ValueError(
            f"Unsupported breakdown dimension: {dimension}. Allowed: {allowed}"
        )

    for extra in extra_dimensions:
        if extra not in ALLOWED_BREAKDOWN_FIELDS:
            raise ValueError(
                f"Unsupported breakdown dimension: {extra}. Allowed: {allowed}"
            )

    _check_limit(limit)

    names = [dimension] + [d for d in extra_dimensions if d != dimension]
    group_columns = [ALLOWED_BREAKDOWN_FIELDS[n] for n in names]

    query = select(
        *[ALLOWED_BREAKDOWN_FIELDS[n].label(n) for n in names],
        *_usage_columns(),
        func.avg(Span.latency_ms).label("avg_latency_ms"),
    )

    if filters:
        query = query.where(and_(*filters))

    query = query.group_by(*group_columns).order_by(
        func.count(Span.span_id).desc(), *group_columns
    )

    if limit is not None:
        query = query.limit(limit)

    with db_engine.connect() as connection:
        rows = connection.execute(query).mappings().all()

    results = []

    for row in rows:
        metrics = _metrics_from_row(row)
        avg_latency = row["avg_latency_ms"]

        results.append({
            **{n: row[n] for n in names},
            **metrics,
            **_derived_metrics(metrics),
            "avg_latency_ms": (
                round(float(avg_latency), 2) if avg_latency is not None else None
            ),
        })

    return results


def _token_share(dimension, share_key, filters, db_engine, limit):
    """Breakdown plus each group's share of total eligible tokens."""

    rows = get_breakdown(dimension, filters, db_engine, limit)
    total = _total_eligible_tokens(filters, db_engine)

    return [
        {
            **row,
            share_key: _pct(row["total_tokens"], total),
            "application_total_tokens": total,
        }
        for row in rows
    ]


def get_task_token_share(filters=None, db_engine=engine, limit=None):
    """Task usage with each task's share of total eligible tokens."""

    return _token_share("task", "task_share_pct", filters, db_engine, limit)


def get_workflow_token_share(filters=None, db_engine=engine, limit=None):
    """Workflow usage with each workflow's share of total eligible tokens."""

    return _token_share("workflow", "workflow_share_pct", filters, db_engine, limit)


# =========================================================
# 3. OPTIMIZATION (STEP 12)
# =========================================================

def detect_high_consumption_tasks(
    filters=None,
    db_engine=engine,
    share_threshold_pct=30.0,
    min_total_tokens=0,
    min_calls=1,
    min_tasks=2,
    limit=None,
):
    """
    Tasks that account for a large share of eligible tokens.

    Skipped when fewer than min_tasks tasks exist, because a one-task
    application would always show 100%.
    """

    _check_number("share_threshold_pct", share_threshold_pct,
                  minimum=0, maximum=100, exclusive_min=True)
    _check_number("min_total_tokens", min_total_tokens, minimum=0, integer=True)
    _check_number("min_calls", min_calls, minimum=1, integer=True)
    _check_number("min_tasks", min_tasks, minimum=1, integer=True)
    _check_limit(limit)

    task_data = [
        t for t in get_task_token_share(filters, db_engine)
        if _is_named(t["task"])
    ]

    if len(task_data) < min_tasks:
        return []

    findings = []

    for task in task_data:
        share = task["task_share_pct"]

        if (share < share_threshold_pct
                or task["total_tokens"] < min_total_tokens
                or task["eligible_calls"] < min_calls):
            continue

        name = task["task"]

        findings.append(_make_finding(
            "high_consumption_task",
            "high" if share >= 50 else "medium",
            f"High token consumption in task: {name}",
            f"This task accounts for {share}% of the application's "
            "eligible token consumption.",
            "Prioritize this task for review. Inspect its prompts, retrieved "
            "context, repeated calls and workflow logic.",
            {
                "task": task["task"],
                "span_count": task["eligible_calls"],
                "total_calls": task["total_calls"],
                "input_tokens": task["input_tokens"],
                "output_tokens": task["output_tokens"],
                "total_tokens": task["total_tokens"],
                "application_total_tokens": task["application_total_tokens"],
                "task_share_pct": share,
            },
            task["total_tokens"],
            _no_estimate("A high share shows where tokens go, not how many are avoidable."),
        ))

    return _sort_and_limit(
        findings, lambda f: f["measured_evidence"]["task_share_pct"], limit
    )




def detect_unusual_token_spikes(
    filters=None,
    db_engine=engine,
    spike_multiplier=3.0,
    min_tokens=1000,
    min_task_calls=3,
    limit=None,
):
    """Eligible calls far above their own task's median token usage."""

    _check_number("spike_multiplier", spike_multiplier, minimum=1, exclusive_min=True)
    _check_number("min_tokens", min_tokens, minimum=0, integer=True)
    _check_number("min_task_calls", min_task_calls, minimum=2, integer=True)
    _check_limit(limit)

    query = select(
        Span.span_id, Span.task, Span.input_total, Span.output
    ).where(
        _eligible_condition(),
        _named_task_condition(),
    )

    if filters:
        query = query.where(and_(*filters))

    task_calls = {}

    with db_engine.connect() as connection:
        rows = connection.execute(query).mappings()

        for row in rows:
            name = row["task"]

            if not _is_named(name):
                continue

            input_tokens = _safe_int(row["input_total"])
            output_tokens = _safe_int(row["output"])

            task_calls.setdefault(name, []).append({
                "span_id": row["span_id"],
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            })

    findings = []

    for name, calls in task_calls.items():
        if len(calls) < min_task_calls:
            continue

        task_median = median(c["total_tokens"] for c in calls)
        threshold = task_median * spike_multiplier

        for call in calls:
            tokens = call["total_tokens"]

            if tokens < min_tokens or tokens <= threshold:
                continue

            excess = max(0, tokens - task_median)

            findings.append(_make_finding(
                "unusual_token_spike",
                "high" if tokens >= task_median * 5 else "medium",
                f"Unusual token spike in task: {name}",
                f"This call used {tokens} tokens, against a task median "
                f"of {round(task_median, 2)} tokens.",
                "Inspect the prompt, retrieved context, conversation history "
                "and model output to find what increased token use.",
                {
                    "task": name,
                    "span_id": call["span_id"],
                    "span_count": len(calls),
                    "input_tokens": call["input_tokens"],
                    "output_tokens": call["output_tokens"],
                    "total_tokens": tokens,
                    "task_median_tokens": round(task_median, 2),
                    "spike_multiplier": spike_multiplier,
                    "threshold_tokens": round(threshold, 2),
                    "deviation_pct": (
                        round((tokens - task_median) / task_median * 100, 2)
                        if task_median > 0 else None
                    ),
                },
                excess,
                _no_estimate(
                    "Tokens above the median are not necessarily avoidable."
                ),
            ))

    return _sort_and_limit(findings, lambda f: f["impact_tokens"], limit)



def detect_input_heavy_tasks(
    filters=None,
    db_engine=engine,
    input_share_threshold_pct=80.0,
    min_input_tokens=1000,
    min_calls=3,
    limit=None,
):
    """Tasks where input is a very large share of input + output tokens."""

    _check_number("input_share_threshold_pct", input_share_threshold_pct,
                  minimum=0, maximum=100, exclusive_min=True)
    _check_number("min_input_tokens", min_input_tokens, minimum=0, integer=True)
    _check_number("min_calls", min_calls, minimum=1, integer=True)
    _check_limit(limit)

    findings = []

    for task in get_breakdown("task", filters, db_engine):
        if not _is_named(task["task"]):
            continue

        input_tokens = task["input_tokens"]
        total_tokens = task["total_tokens"]

        if (input_tokens < min_input_tokens
                or task["eligible_calls"] < min_calls
                or total_tokens == 0):
            continue

        share = _pct(input_tokens, total_tokens)

        if share < input_share_threshold_pct:
            continue

        name = task["task"]

        findings.append(_make_finding(
            "input_heavy_task",
            "high" if share >= 90 else "medium",
            f"Input-heavy token usage in task: {name}",
            f"Input tokens are {share}% of this task's eligible token usage.",
            "Review system prompts, conversation history and retrieved "
            "context. Remove redundant instructions or unnecessary context.",
            {
                "task": task["task"],
                "span_count": task["eligible_calls"],
                "total_calls": task["total_calls"],
                "input_tokens": input_tokens,
                "output_tokens": task["output_tokens"],
                "cache_read_tokens": task["cache_read_tokens"],
                "total_tokens": total_tokens,
                "input_share_pct": share,
                "input_output_ratio": task["input_output_ratio"],
                "threshold_pct": input_share_threshold_pct,
            },
            input_tokens,
            _no_estimate("Input size alone does not show how much is unnecessary."),
        ))

    return _sort_and_limit(
        findings, lambda f: f["measured_evidence"]["input_share_pct"], limit
    )


def detect_output_heavy_tasks(
    filters=None,
    db_engine=engine,
    output_share_threshold_pct=80.0,
    min_output_tokens=1000,
    min_calls=3,
    limit=None,
):
    """
    Tasks where output is a very large share of input + output tokens.
    Reasoning tokens are reported in the evidence but kept separate.
    """

    _check_number("output_share_threshold_pct", output_share_threshold_pct,
                  minimum=0, maximum=100, exclusive_min=True)
    _check_number("min_output_tokens", min_output_tokens, minimum=0, integer=True)
    _check_number("min_calls", min_calls, minimum=1, integer=True)
    _check_limit(limit)

    findings = []

    for task in get_breakdown("task", filters, db_engine):
        if not _is_named(task["task"]):
            continue

        output_tokens = task["output_tokens"]
        total_tokens = task["total_tokens"]

        if (output_tokens < min_output_tokens
                or task["eligible_calls"] < min_calls
                or total_tokens == 0):
            continue

        share = _pct(output_tokens, total_tokens)

        if share < output_share_threshold_pct:
            continue

        name = task["task"]

        findings.append(_make_finding(
            "output_heavy_task",
            "high" if share >= 90 else "medium",
            f"Output-heavy token usage in task: {name}",
            f"Output tokens are {share}% of this task's eligible token usage.",
            "Review response length, output limits and repeated content. "
            "Consider concise formats and generation constraints. Review "
            "reasoning-token use separately where available.",
            {
                "task": task["task"],
                "span_count": task["eligible_calls"],
                "total_calls": task["total_calls"],
                "input_tokens": task["input_tokens"],
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "output_share_pct": share,
                "output_input_ratio": (
                    round(output_tokens / task["input_tokens"], 2)
                    if task["input_tokens"] else None
                ),
                "reasoning_tokens": task["reasoning_tokens"],
                "threshold_pct": output_share_threshold_pct,
            },
            output_tokens,
            _no_estimate("Output length alone does not show how much is avoidable."),
        ))

    return _sort_and_limit(
        findings, lambda f: f["measured_evidence"]["output_share_pct"], limit
    )


def detect_low_cache_utilization(
    filters=None,
    db_engine=engine,
    cache_read_threshold_pct=10.0,
    min_input_tokens=10000,
    min_calls=3,
    limit=None,
):
    """
    Provider/model pairs with a low cache-read share of input tokens.

    When no cache reads or writes were recorded at all, the provider may
    not support or report caching, so the finding is ranked low.
    """

    _check_number("cache_read_threshold_pct", cache_read_threshold_pct,
                  minimum=0, maximum=100)
    _check_number("min_input_tokens", min_input_tokens, minimum=0, integer=True)
    _check_number("min_calls", min_calls, minimum=1, integer=True)
    _check_limit(limit)

    findings = []

    rows = get_breakdown("model", filters, db_engine, extra_dimensions=("provider",))

    for row in rows:
        input_tokens = row["input_tokens"]

        if input_tokens < min_input_tokens or row["eligible_calls"] < min_calls:
            continue

        ratio = _pct(row["cache_read_tokens"], input_tokens)

        if ratio >= cache_read_threshold_pct:
            continue

        no_activity = (
            row["cache_read_tokens"] == 0 and row["cache_write_tokens"] == 0
        )

        if no_activity:
            priority = "low"
            note = (" No cache reads or writes were recorded, so this "
                    "provider or model may not report prompt caching.")
        else:
            priority = "high" if ratio < 5 else "medium"
            note = ""

        findings.append(_make_finding(
            "low_cache_utilization",
            priority,
            f"Low prompt-cache utilization: {row['model']}",
            f"Only {ratio}% of input tokens were recorded as cache reads "
            f"for this model.{note}",
            "Check whether the provider and model support prompt caching. "
            "Review repeated prompt prefixes and prompt structure, keeping "
            "dynamic content after stable sections where the provider's "
            "caching rules allow it.",
            {
                "model": row["model"],
                "provider": row["provider"],
                "span_count": row["eligible_calls"],
                "total_calls": row["total_calls"],
                "input_tokens": input_tokens,
                "cache_read_tokens": row["cache_read_tokens"],
                "cache_write_tokens": row["cache_write_tokens"],
                "cache_read_ratio_pct": ratio,
                "no_cache_activity_recorded": no_activity,
                "threshold_pct": cache_read_threshold_pct,
            },
            input_tokens,
            _no_estimate("Cacheable share of the prompts is not measurable from totals."),
        ))

    return _sort_and_limit(
        findings, lambda f: -f["measured_evidence"]["cache_read_ratio_pct"], limit
    )


def detect_failure_waste(
    filters=None,
    db_engine=engine,
    min_failed_calls=2,
    min_failed_tokens=1000,
    min_failure_rate_pct=20.0,
    min_retries=3,
    retry_scope="failed",
    limit=None,
):
    """
    Named tasks with repeated failures or retries.

    A task is flagged when any one of these holds:
      * failed_call_tokens: enough failed calls AND enough tokens on them
      * failure_rate: enough failed calls AND a high failure rate (failed
        calls often report no tokens, so tokens alone would hide them)
      * retries: retries reach min_retries

    retry_scope decides which retries count toward the retries trigger:
      "failed"  retry_count on failed calls only (default)
      "all"     retry_count on every call, including successful ones
    Use "all" only if retry_count means retries that preceded the result.
    Both totals are always reported in the evidence.

    Tokens on failed calls are measured volume, not proven waste, so no
    savings are estimated.
    """

    _check_number("min_failed_calls", min_failed_calls, minimum=1, integer=True)
    _check_number("min_failed_tokens", min_failed_tokens, minimum=0, integer=True)
    _check_number("min_failure_rate_pct", min_failure_rate_pct,
                  minimum=0, maximum=100)
    _check_number("min_retries", min_retries, minimum=1, integer=True)
    _check_limit(limit)

    if retry_scope not in ("failed", "all"):
        raise ValueError('retry_scope must be "failed" or "all"')

    failed = Span.status == STATUS_ERROR
    retries_col = func.coalesce(Span.retry_count, 0)

    query = select(
        Span.task.label("task"),
        func.count(Span.span_id).label("total_calls"),
        _sum_if(failed).label("failed_calls"),
        _sum_if(
            failed,
            func.coalesce(Span.input_total, 0) + func.coalesce(Span.output, 0),
        ).label("failed_tokens"),
        _sum_if(failed, retries_col).label("failed_call_retries"),
        func.sum(retries_col).label("total_retries_all_calls"),
        _sum_if(
            and_(failed, Span.input_total.is_not(None), Span.output.is_not(None))
        ).label("failed_calls_with_known_usage"),
    ).where(_named_task_condition())

    if filters:
        query = query.where(and_(*filters))

    query = query.group_by(Span.task)

    with db_engine.connect() as connection:
        rows = connection.execute(query).mappings().all()

    findings = []

    for row in rows:
        total_calls = _safe_int(row["total_calls"])
        failed_calls = _safe_int(row["failed_calls"])
        failed_tokens = _safe_int(row["failed_tokens"])
        failed_retries = _safe_int(row["failed_call_retries"])
        all_retries = _safe_int(row["total_retries_all_calls"])
        known_usage = _safe_int(row["failed_calls_with_known_usage"])
        rate = _pct(failed_calls, total_calls)

        scoped_retries = failed_retries if retry_scope == "failed" else all_retries

        triggers = []

        if failed_calls >= min_failed_calls and failed_tokens >= min_failed_tokens:
            triggers.append("failed_call_tokens")
        if failed_calls >= min_failed_calls and rate >= min_failure_rate_pct:
            triggers.append("failure_rate")
        if scoped_retries >= min_retries:
            triggers.append("retries")

        if not triggers:
            continue

        escalated = (
            (min_failed_tokens > 0 and failed_tokens >= min_failed_tokens * 2)
            or scoped_retries >= min_retries * 2
            or rate >= 50
        )

        findings.append(_make_finding(
            "failure_waste",
            "high" if escalated else "medium",
            f"Failure-related token use: {row['task']}",
            f"{failed_calls} of {total_calls} calls failed ({rate}%), with "
            f"{failed_tokens} tokens recorded on failed calls "
            f"({known_usage} of {failed_calls} failed calls reported usage). "
            f"Retries: {failed_retries} on failed calls, {all_retries} "
            "across all calls.",
            "Investigate the underlying errors, retry behaviour and provider "
            "responses. Review retry limits and use controlled backoff for "
            "transient failures.",
            {
                "task": row["task"],
                "total_calls": total_calls,
                "failed_calls": failed_calls,
                "failed_tokens": failed_tokens,
                "failed_calls_with_known_usage": known_usage,
                "failed_calls_with_partial_or_missing_usage": failed_calls - known_usage,
                "failed_tokens_complete": known_usage == failed_calls,
                "failed_call_retries": failed_retries,
                "total_retries_all_calls": all_retries,
                "retry_scope": retry_scope,
                "failure_rate_pct": rate,
                "triggers": triggers,
            },
            failed_tokens,
            _no_estimate(
                "Tokens on failed calls may have been unavoidable; "
                "avoidable waste is not measurable from this data."
            ),
        ))

    return _sort_and_limit(
        findings,
        lambda f: (
            f["measured_evidence"]["failed_tokens"],
            f["measured_evidence"]["failed_call_retries"],
        ),
        limit,
    )



def detect_repetitive_calls(
    filters=None,
    db_engine=engine,
    min_similar_calls=5,
    similarity_tolerance_pct=5.0,
    min_input_tokens=100,
    limit=None,
):
    """
    Named tasks with many calls whose input-token counts are close to the
    task median. This is a weak signal: similar sizes do not prove
    identical requests.

    The median uses EVERY eligible call with known input usage, so small
    calls are not dropped from the baseline. min_input_tokens only limits
    which calls count as candidates.
    """

    _check_number("min_similar_calls", min_similar_calls, minimum=2, integer=True)
    _check_number(
        "similarity_tolerance_pct",
        similarity_tolerance_pct,
        minimum=0,
        maximum=100,
    )
    _check_number("min_input_tokens", min_input_tokens, minimum=0, integer=True)
    _check_limit(limit)

    query = select(
        Span.span_id, Span.task, Span.input_total
    ).where(
        _eligible_condition(),
        _named_task_condition(),
        Span.input_total.is_not(None),
    )

    if filters:
        query = query.where(and_(*filters))

    task_calls = {}

    with db_engine.connect() as connection:
        rows = connection.execute(query).mappings()

        for row in rows:
            name = row["task"]

            if not _is_named(name):
                continue

            task_calls.setdefault(name, []).append({
                "span_id": row["span_id"],
                "input_tokens": _safe_int(row["input_total"]),
            })

    findings = []

    for name, calls in task_calls.items():
        population = len(calls)

        if population < min_similar_calls:
            continue

        values = [c["input_tokens"] for c in calls]
        median_input = median(values)

        if median_input <= 0:
            continue

        lower = median_input * (1 - similarity_tolerance_pct / 100)
        upper = median_input * (1 + similarity_tolerance_pct / 100)

        similar = [
            c for c in calls
            if lower <= c["input_tokens"] <= upper
            and c["input_tokens"] >= min_input_tokens
        ]

        if len(similar) < min_similar_calls:
            continue

        similarity_pct = _pct(len(similar), population)

        findings.append(_make_finding(
            "repetitive_calls",
            "medium",
            f"Repeated similar calls in task: {name}",
            f"{len(similar)} of {population} calls ({similarity_pct}%) have "
            "input-token counts close to the task median.",
            "Review whether these calls repeat the same or similar work. If "
            "so, consider caching results, deduplicating requests or "
            "batching operations.",
            {
                "task": name,
                "span_count": population,
                "population_count": population,
                "similar_call_count": len(similar),
                "similarity_pct": similarity_pct,
                "median_input_tokens": median_input,
                "observed_min_input_tokens": min(values),
                "observed_max_input_tokens": max(values),
                "candidate_min_input_tokens": min_input_tokens,
                "similarity_tolerance_pct": similarity_tolerance_pct,
                "similar_call_span_ids": [c["span_id"] for c in similar[:20]],
            },
            sum(c["input_tokens"] for c in similar),
            _no_estimate(
                "Similar token counts do not prove the requests are identical."
            ),
            classification="inferred",
        ))

    return _sort_and_limit(
        findings,
        lambda f: (
            f["measured_evidence"]["similar_call_count"],
            f["measured_evidence"]["similarity_pct"],
        ),
        limit,
    )



# =========================================================
# 4. UNIFIED RUNNER
# =========================================================

_DETECTORS = {
    "high_consumption_task": detect_high_consumption_tasks,
    "unusual_token_spike": detect_unusual_token_spikes,
    "input_heavy_task": detect_input_heavy_tasks,
    "output_heavy_task": detect_output_heavy_tasks,
    "low_cache_utilization": detect_low_cache_utilization,
    "failure_waste": detect_failure_waste,
    "repetitive_calls": detect_repetitive_calls,
}

_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def run_optimization_analysis(
    filters=None,
    db_engine=engine,
    detector_config=None,
    limit_per_detector=None,
):
    """
    Run all Optimization v1 detectors and return one report.

    detector_config maps a detector name to keyword overrides, e.g.
        {"input_heavy_task": {"input_share_threshold_pct": 70}}

    Findings are ordered by priority, then by impact_tokens.
    """

    if detector_config is None:
        detector_config = {}

    if not isinstance(detector_config, dict):
        raise TypeError("detector_config must be a dictionary")

    unknown = set(detector_config) - set(_DETECTORS)

    if unknown:
        raise ValueError(
            f"Unknown detector(s) in detector_config: {', '.join(sorted(unknown))}. "
            f"Valid names: {', '.join(_DETECTORS)}"
        )

    _check_limit(limit_per_detector)

    # Validate every option before running anything. filters and db_engine
    # are shared and cannot be overridden per detector.
    for name, config in detector_config.items():
        if not isinstance(config, dict):
            raise TypeError(f"Configuration for {name} must be a dictionary")

        allowed = set(inspect.signature(_DETECTORS[name]).parameters) - {
            "filters", "db_engine"
        }
        invalid = set(config) - allowed

        if invalid:
            raise ValueError(
                f"Invalid option(s) for {name}: {', '.join(sorted(invalid))}. "
                f"Allowed: {', '.join(sorted(allowed))}"
            )

    findings = []

    for name, detector in _DETECTORS.items():
        config = detector_config.get(name, {})

        arguments = {"filters": filters, "db_engine": db_engine, **config}

        if limit_per_detector is not None:
            arguments["limit"] = limit_per_detector

        findings.extend(
            _validate_optimization_finding(item)
            for item in detector(**arguments)
        )

    findings.sort(
        key=lambda f: (_PRIORITY_ORDER.get(f["priority"], 3), -f["impact_tokens"])
    )

    return {
        "analysis_type": "optimization_v1",
        "total_findings": len(findings),
        "findings_by_type": {
            name: sum(1 for f in findings if f["finding_type"] == name)
            for name in _DETECTORS
        },
        "findings_by_priority": {
            p: sum(1 for f in findings if f["priority"] == p)
            for p in ("high", "medium", "low")
        },
        "findings": findings,
    }


# =========================================================
# 5. OPTIMIZATION ADVICE (facts + techniques)
# =========================================================

# Label for calls that carry no task name (grouped into one entry).
UNNAMED_TASK_LABEL = "(unnamed tasks)"

# Providers whose APIs offer prompt caching. Edit as providers change.
CACHING_PROVIDERS = {"openai", "azure", "anthropic", "gemini"}

TECHNIQUES = {
    "trim_input": {
        "title": "Reduce input size",
        "how": "Shorten the system prompt, remove redundant instructions and "
               "extra examples, retrieve less context, and truncate or "
               "summarize conversation history.",
        "tradeoff": "Too little context can lower answer quality. Compare "
                    "outputs before and after.",
    },
    "concise_output": {
        "title": "Reduce output length",
        "how": "Ask for concise answers, set max_tokens, and use structured "
               "output so the model returns only the fields you need.",
        "tradeoff": "A tight limit can cut answers short. Set it above your "
                    "longest legitimate response.",
    },
    "lower_reasoning": {
        "title": "Lower reasoning effort",
        "how": "Use a lower reasoning effort or budget for simple steps, or "
               "a non-reasoning model for them.",
        "tradeoff": "Harder tasks may get less accurate answers.",
    },
    "prompt_caching": {
        "title": "Enable prompt caching",
        "how": "Put static content (system prompt, tool definitions, fixed "
               "documents) first and variable content last, and follow the "
               "provider's caching rules.",
        "tradeoff": "Only helps when the same prefix repeats across calls, "
                    "and some providers require a minimum prompt size.",
    },
    "fix_failures": {
        "title": "Fix failing calls and limit retries",
        "how": "Find the cause of the errors, cap retries, and use backoff "
               "for transient failures so failed calls stop consuming tokens.",
        "tradeoff": "Fewer retries means some transient errors are not "
                    "recovered automatically.",
    },
    "reuse_results": {
        "title": "Cache or batch repeated work",
        "how": "If a task sends the same or similar requests more than once, "
               "cache the result, remove duplicate calls, or batch requests "
               "that are not time-sensitive.",
        "tradeoff": "Cached answers can go stale. Batching adds latency.",
    },
}


_COMPONENT_COLUMNS = {
    "system": Span.system_tokens_est,
    "tools": Span.tools_tokens_est,
    "history": Span.history_tokens_est,
    "retrieved": Span.retrieved_tokens_est,
    "user": Span.user_tokens_est,
}

COMPONENT_TIPS = {
    "system": "Shorten the system prompt: remove duplicated or rarely used "
              "instructions and extra examples, and keep it stable so it "
              "can be cached.",
    "tools": "Send only the tools each step needs (prune unused tools or "
             "load them on demand), shorten tool descriptions and schemas, "
             "and trim large tool outputs before they go back to the model.",
    "history": "Truncate or summarize older turns, drop tool results the "
               "model no longer needs, and keep only recent messages.",
    "retrieved": "Retrieve fewer or smaller chunks (lower top-k, rerank, "
                 "shorter chunks) and drop passages the answer does not use.",
    "user": "Trim the current request: remove boilerplate and send only the "
            "fields the task needs.",
}


def _component_summary(row):
    tokens = {name: _safe_int(row[name]) for name in _COMPONENT_COLUMNS}
    total = sum(tokens.values())

    focus = sorted(
        (
            {
                "component": name,
                "tokens": value,
                "share_pct": _pct(value, total),
                "how": COMPONENT_TIPS[name],
            }
            for name, value in tokens.items()
            if value > 0
        ),
        key=lambda item: item["tokens"],
        reverse=True,
    )

    return {
        "basis": "scaled_to_input_total",
        "spans_with_breakdown": _safe_int(row["spans"]),
        "tokens": tokens,
        "focus": focus,
    }


def _component_totals(filters=None, db_engine=engine):
    """
    Estimated input components per task.

    Only spans whose estimates were reconciled with the provider's measured
    input are used (basis scaled_to_input_total). These are estimates, they
    describe the composition of the measured input, and they are never
    added to token totals. Unnamed calls are grouped under
    UNNAMED_TASK_LABEL.
    """

    base = [
        _eligible_condition(),
        Span.components_basis == "scaled_to_input_total",
    ]

    columns = [func.count(Span.span_id).label("spans")] + [
        func.sum(column).label(name)
        for name, column in _COMPONENT_COLUMNS.items()
    ]

    named = select(Span.task.label("task"), *columns).where(
        *base, _named_task_condition()
    ).group_by(Span.task)

    unnamed = select(*columns).where(*base, _unnamed_task_condition())

    if filters:
        named = named.where(and_(*filters))
        unnamed = unnamed.where(and_(*filters))

    with db_engine.connect() as connection:
        named_rows = connection.execute(named).mappings().all()
        unnamed_row = connection.execute(unnamed).mappings().one()

    result = {row["task"]: _component_summary(row) for row in named_rows}

    if _safe_int(unnamed_row["spans"]) > 0:
        result[UNNAMED_TASK_LABEL] = _component_summary(unnamed_row)

    return result


def detect_component_heavy_input(
    filters=None,
    db_engine=engine,
    component_share_threshold_pct=50.0,
    min_component_tokens=1000,
    min_profiled_calls=3,
    component=None,
    limit=None,
):
    """
    Find tasks whose estimated input composition is concentrated in one
    component (system, tools, history, retrieved, or user).

    Only profiles reconciled to provider-reported input usage are included.
    Component counts are estimates, not additional measured tokens. A large
    component is a review signal, not proof that its content is unnecessary.
    """

    _check_number(
        "component_share_threshold_pct", component_share_threshold_pct,
        minimum=0, maximum=100, exclusive_min=True,
    )
    _check_number("min_component_tokens", min_component_tokens, minimum=0, integer=True)
    _check_number("min_profiled_calls", min_profiled_calls, minimum=1, integer=True)
    _check_limit(limit)

    if component is not None and component not in _COMPONENT_COLUMNS:
        raise ValueError(
            "component must be one of: " + ", ".join(_COMPONENT_COLUMNS)
        )

    findings = []

    for task, summary in _component_totals(filters, db_engine).items():
        profiled_calls = summary["spans_with_breakdown"]
        if profiled_calls < min_profiled_calls:
            continue

        component_tokens = summary["tokens"]
        total_component_tokens = sum(component_tokens.values())
        if total_component_tokens <= 0:
            continue

        candidates = (component,) if component else tuple(_COMPONENT_COLUMNS)
        for name in candidates:
            tokens = component_tokens[name]
            share = _pct(tokens, total_component_tokens)
            if tokens < min_component_tokens or share < component_share_threshold_pct:
                continue

            findings.append(_make_finding(
                "component_heavy_input",
                "high" if share >= 75 else "medium",
                f"Large {name} component in task: {task}",
                f"The {name} component represents {share}% of the estimated "
                f"input composition across {profiled_calls} profiled calls.",
                COMPONENT_TIPS[name],
                {
                    "task": task,
                    "component": name,
                    "component_tokens_est": tokens,
                    "component_share_pct": share,
                    "total_component_tokens_est": total_component_tokens,
                    "profiled_calls": profiled_calls,
                    "component_share_threshold_pct": component_share_threshold_pct,
                    "min_component_tokens": min_component_tokens,
                    "basis": summary["basis"],
                },
                tokens,
                _no_estimate(
                    "A large estimated component is not proof that its content "
                    "can be removed or reduced safely."
                ),
                classification="inferred",
            ))

    return _sort_and_limit(
        findings,
        lambda finding: (
            finding["measured_evidence"]["component_share_pct"],
            finding["impact_tokens"],
        ),
        limit,
    )


# Register after component helpers are defined; the unified runner reads this
# shared registry at call time.
_DETECTORS["component_heavy_input"] = detect_component_heavy_input



def detect_repeated_sections(
    filters=None,
    db_engine=engine,
    min_repeated_calls=2,
    min_repeated_tokens=100,
    component=None,
    limit=None,
):
    """
    Detect exact section repeats across eligible calls using existing HMAC
    fingerprints. A fingerprint is compared only within the same task and
    component. Raw prompt text is never read or returned.

    Repeated token volume is an estimate from section profiles, not measured
    savings. The first occurrence is excluded from the repeated-volume sum.
    """
    _check_number("min_repeated_calls", min_repeated_calls, minimum=2, integer=True)
    _check_number("min_repeated_tokens", min_repeated_tokens, minimum=0, integer=True)
    _check_limit(limit)

    allowed_components = ("system", "tools", "history", "retrieved", "user")
    if component is not None and component not in allowed_components:
        raise ValueError(
            "component must be one of: " + ", ".join(allowed_components)
        )

    query = select(
        Span.span_id, Span.task, Span.sections
    ).where(
        _eligible_condition(),
        _named_task_condition(),
        Span.sections.is_not(None),
    )
    if filters:
        query = query.where(and_(*filters))

    # Keyed by task, component and digest. Only valid HMAC-like hex digests
    # are considered; malformed or missing profile items are ignored.
    groups = {}
    with db_engine.connect() as connection:
        rows = connection.execute(query).mappings().all()
        for row in rows:
            sections = row["sections"]
            if not isinstance(sections, dict):
                continue
            items = sections.get("items")
            if not isinstance(items, list):
                continue

            seen_in_call = set()
            for item in items:
                if not isinstance(item, dict):
                    continue
                name = item.get("component")
                digest = item.get("fingerprint")
                if name not in allowed_components or (component and name != component):
                    continue
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{16,64}", digest):
                    continue

                key = (row["task"], name, digest)
                if key in seen_in_call:
                    continue
                seen_in_call.add(key)

                token_estimate = item.get("est_tokens", 0)
                if isinstance(token_estimate, bool) or not isinstance(token_estimate, int):
                    token_estimate = 0
                token_estimate = max(0, token_estimate)

                group = groups.setdefault(key, {"spans": [], "tokens": []})
                group["spans"].append(row["span_id"])
                group["tokens"].append(token_estimate)

    findings = []
    for (task, name, _digest), group in groups.items():
        # A fingerprint can occur at most once per span in the population.
        span_count = len(group["spans"])
        if span_count < min_repeated_calls:
            continue

        repeated_tokens = sum(group["tokens"][1:])
        if repeated_tokens < min_repeated_tokens:
            continue

        findings.append(_make_finding(
            "repeated_section",
            "medium" if span_count < 5 else "high",
            f"Repeated {name} section in task: {task}",
            f"The same {name} section fingerprint appeared in {span_count} "
            "eligible calls for this task.",
            "Review whether this stable section can use provider prompt "
            "caching, be moved to a reusable prefix, or be reduced safely.",
            {
                "task": task,
                "component": name,
                "repeated_call_count": span_count,
                "repeated_estimated_tokens_after_first": repeated_tokens,
                "span_ids": group["spans"][:20],
                "fingerprint_match": "exact_hmac_match",
                "comparison_scope": "same_task_and_component",
            },
            repeated_tokens,
            _no_estimate(
                "Repeated content may be required and provider caching behaviour "
                "varies; repeated estimated tokens are not proven savings."
            ),
            classification="inferred",
        ))

    return _sort_and_limit(
        findings,
        lambda finding: (
            finding["measured_evidence"]["repeated_call_count"],
            finding["impact_tokens"],
        ),
        limit,
    )


_DETECTORS["repeated_section"] = detect_repeated_sections


def _validate_optimization_finding(finding):
    """Guard the unified report against malformed detector output."""
    required = {
        "finding_type", "classification", "priority", "title", "description",
        "inferred_recommendation", "measured_evidence", "impact_tokens",
        "potential_savings",
    }
    if not isinstance(finding, dict) or not required.issubset(finding):
        raise ValueError("Optimization detector returned an invalid finding")

    if finding["classification"] not in ("measured_pattern", "inferred"):
        raise ValueError("Optimization finding has an unsupported classification")
    if finding["priority"] not in ("high", "medium", "low"):
        raise ValueError("Optimization finding has an unsupported priority")
    if not isinstance(finding["measured_evidence"], dict):
        raise ValueError("Optimization finding evidence must be an object")
    if (
        isinstance(finding["impact_tokens"], bool)
        or not isinstance(finding["impact_tokens"], int)
        or finding["impact_tokens"] < 0
    ):
        raise ValueError("Optimization finding impact_tokens must be non-negative")
    savings = finding["potential_savings"]
    if not isinstance(savings, dict) or savings.get("status") not in (
        "not_estimated", "estimated", "measured"
    ):
        raise ValueError("Optimization finding potential_savings is invalid")
    return finding



def _advice(technique_id, because):
    """One advice entry. `because` states the measured fact that matched."""

    technique = TECHNIQUES[technique_id]

    return {
        "technique": technique_id,
        "title": technique["title"],
        "because": because,
        "how": technique["how"],
        "tradeoff": technique["tradeoff"],
    }


def get_optimization_advice(filters=None, db_engine=engine, limit=None):
    """
    Facts per task plus the techniques whose conditions are true for it.

    There are no thresholds and no "too high" judgments. Tasks are ordered
    by eligible token volume. Input and output advice is offered whenever
    that side used tokens, the larger side first, so a task can be
    optimised even when its input is a minority of its tokens. Each advice
    entry states the measured fact behind it. No savings are estimated.

    Calls with no task name are grouped into one "(unnamed tasks)" entry so
    that all token use receives advice; naming tasks makes the advice
    task-specific.
    """

    _check_limit(limit)

    summary = get_analytics_summary(filters, db_engine)
    quality = get_data_quality_summary(filters, db_engine)
    total_tokens = summary["total_tokens"]

    tasks = [
        t for t in get_breakdown("task", filters, db_engine)
        if _is_named(t["task"])
    ]

    # Calls without a task name still consume tokens, so they get an entry too.
    unnamed_filters = list(filters or []) + [_unnamed_task_condition()]
    unnamed = get_analytics_summary(unnamed_filters, db_engine)

    if unnamed["total_calls"] > 0:
        tasks.append({"task": UNNAMED_TASK_LABEL, **unnamed})

    tasks.sort(key=lambda t: t["total_tokens"], reverse=True)

    # Providers that offer caching but recorded no cache reads, per task.
    uncached = {}

    for row in get_breakdown("task", filters, db_engine,
                             extra_dimensions=("provider",)):
        if (_is_named(row["task"])
                and row["provider"] in CACHING_PROVIDERS
                and row["eligible_calls"] > 0
                and row["cache_read_tokens"] == 0):
            uncached.setdefault(row["task"], set()).add(row["provider"])

    if unnamed["total_calls"] > 0:
        for row in get_breakdown("provider", unnamed_filters, db_engine):
            if (row["provider"] in CACHING_PROVIDERS
                    and row["eligible_calls"] > 0
                    and row["cache_read_tokens"] == 0):
                uncached.setdefault(UNNAMED_TASK_LABEL, set()).add(row["provider"])

    components = _component_totals(filters, db_engine)

    results = []

    for t in tasks:
        inp, out = t["input_tokens"], t["output_tokens"]
        breakdown = components.get(t["task"])
        advice = []

        # Input and output advice are always offered when that side has
        # tokens. There is no cutoff; the larger side is listed first.
        io_total = inp + out
        calls = t["eligible_calls"]
        calls_text = f"{calls} call" + ("" if calls == 1 else "s")
        io_advice = []

        if inp > 0:
            trim = _advice(
                "trim_input",
                f"Average input is {inp / calls:,.0f} tokens per call "
                f"(over {calls_text}); input is {_pct(inp, io_total)}% of "
                f"this task's tokens ({inp:,} of {io_total:,}).")

            if breakdown and breakdown["focus"]:
                top = breakdown["focus"][0]
                trim["because"] += (
                    f" Estimated largest part of the input: "
                    f"{top['component']} ({top['share_pct']}%), based on "
                    f"{breakdown['spans_with_breakdown']} call(s) with a "
                    "breakdown."
                )
                trim["focus"] = breakdown["focus"]

            io_advice.append((inp, trim))

        if out > 0:
            io_advice.append((out, _advice(
                "concise_output",
                f"Average output is {out / calls:,.0f} tokens per call "
                f"(over {calls_text}); output is {_pct(out, io_total)}% of "
                f"this task's tokens ({out:,} of {io_total:,}).")))

        io_advice.sort(key=lambda pair: pair[0], reverse=True)
        advice.extend(item for _, item in io_advice)

        if t["reasoning_tokens"] > 0:
            advice.append(_advice(
                "lower_reasoning",
                f"{t['reasoning_tokens']:,} reasoning tokens were recorded."))

        if t["task"] in uncached:
            names = ", ".join(sorted(uncached[t["task"]]))
            advice.append(_advice(
                "prompt_caching",
                f"{names} offers prompt caching, and no cache reads were "
                "recorded for this task."))

        if t["failed_calls"] > 0 or t["total_retries"] > 0:
            advice.append(_advice(
                "fix_failures",
                f"{t['failed_calls']} of {t['total_calls']} calls failed, "
                f"and {t['total_retries']} retries were recorded."))

        if t["eligible_calls"] >= 2:
            advice.append(_advice(
                "reuse_results",
                f"The task made {t['eligible_calls']} measured calls."))

        entry = {
            "task": t["task"],
            "facts": {
                "total_calls": t["total_calls"],
                "eligible_calls": t["eligible_calls"],
                "input_tokens": inp,
                "output_tokens": out,
                "total_tokens": t["total_tokens"],
                "input_share_of_task_pct": _pct(inp, inp + out),
                "output_share_of_task_pct": _pct(out, inp + out),
                "avg_input_tokens_per_call": (
                    round(inp / t["eligible_calls"], 2)
                    if t["eligible_calls"] else None
                ),
                "avg_output_tokens_per_call": (
                    round(out / t["eligible_calls"], 2)
                    if t["eligible_calls"] else None
                ),
                "input_to_output_ratio": round(inp / out, 2) if out else None,
                "input_components": breakdown,
                "share_of_total_pct": _pct(t["total_tokens"], total_tokens),
                "cache_read_tokens": t["cache_read_tokens"],
                "cache_write_tokens": t["cache_write_tokens"],
                "reasoning_tokens": t["reasoning_tokens"],
                "failed_calls": t["failed_calls"],
                "total_retries": t["total_retries"],
            },
            "advice": advice,
        }

        if t["task"] == UNNAMED_TASK_LABEL:
            entry["note"] = (
                "These calls have no task name, so they are grouped together. "
                "Naming tasks gives separate, task-specific advice."
            )

        results.append(entry)

    unnamed_tokens = unnamed["total_tokens"] if unnamed["total_calls"] > 0 else 0

    if limit is not None:
        results = results[:limit]

    message = None

    if summary["total_calls"] == 0:
        message = ("No calls have been recorded for these filters yet. Run "
                   "the application, then request the advice again.")
    elif summary["eligible_calls"] == 0:
        message = ("Calls were recorded, but none has complete token usage "
                   "yet, so there are no token averages to advise on. See "
                   "data_quality for the reason.")

    return {
        "analysis_type": "optimization_advice",
        "message": message,
        "application_facts": {
            "total_calls": summary["total_calls"],
            "eligible_calls": summary["eligible_calls"],
            "input_tokens": summary["input_tokens"],
            "output_tokens": summary["output_tokens"],
            "total_tokens": total_tokens,
            "cache_read_tokens": summary["cache_read_tokens"],
            "reasoning_tokens": summary["reasoning_tokens"],
            "failed_calls": summary["failed_calls"],
            "tokens_in_unnamed_tasks": unnamed_tokens,
            "usage_coverage_pct": quality["usage_coverage_pct"],
        },
        "data_quality": quality,
        "tasks": results,
    }
