"""
Validation experiments: which executions are baseline or candidate, and whether
their telemetry is complete enough to compare. No savings are calculated here.

An execution is a run_id from tokenscope.run(). Its expected call count is
declared when it is associated, and checked against what actually arrived.
"""
import re
import uuid
from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request
from sqlalchemy import or_, select, update

from . import auth
from .db import RejectedSpan, SessionLocal, Span, Validation

bp = Blueprint("validations", __name__, url_prefix="/v1/validations")
ARMS = ("baseline", "candidate")
ID = re.compile(r"[A-Za-z0-9_.:\-]{1,100}")
MAX_EXECUTIONS = 200


class Invalid(ValueError):
    pass


def _id(value, name):
    if not (isinstance(value, str) and ID.fullmatch(value)):
        raise Invalid(f"{name} must be 1-100 letters, digits, _ . : or -")
    return value


def _count(value, name):
    """A positive whole number, or None when unknown."""
    if value is None or (type(value) is int and 0 < value <= 10_000):
        return value
    raise Invalid(f"{name} must be a whole number from 1 to 10000")


def _rows(session, app, run_ids):
    """Application spans only: TokenScope's own calls are never included."""
    return session.execute(select(Span).where(
        Span.app == app, Span.run_id.in_(run_ids),
        or_(Span.feature.is_(None), Span.feature != "tokenscope_explainer"),
    )).scalars().all()


def manifest(session, record):
    """One entry per associated execution: expected against recorded."""
    run_ids = [e["run_id"] for e in record.executions]
    spans, rejected = {}, {}
    for span in _rows(session, record.app_name, run_ids):
        spans.setdefault(span.run_id, []).append(span)
    stored = {s.span_id for group in spans.values() for s in group}
    for row in session.execute(select(RejectedSpan).where(
            RejectedSpan.app == record.app_name)).scalars():
        payload = row.payload or {}
        # Retries repeat rejections; a span accepted later is not missing.
        if payload.get("run_id") in run_ids and payload.get("span_id") not in stored:
            rejected.setdefault(payload["run_id"], set()).add(payload.get("span_id"))

    entries = []
    for execution in record.executions:
        group = spans.get(execution["run_id"], [])
        expected, recorded = execution["expected_calls"], len(group)
        entry = {
            **execution,
            "recorded_calls": recorded,
            "missing_calls": None if expected is None else max(0, expected - recorded),
            "failed_calls": sum(s.status == "error" for s in group),
            "incomplete_usage_calls": sum(s.usage_complete is not True for s in group),
            "estimated_calls": sum(bool(s.estimated) for s in group),
            "rejected_calls": len(rejected.get(execution["run_id"], ())),
        }
        reasons = []
        if not recorded:
            reasons.append("no telemetry received")
        if expected is None:
            reasons.append("expected call count unknown")
        elif recorded != expected:
            reasons.append(f"expected {expected} calls, recorded {recorded}")
        for field in ("failed_calls", "incomplete_usage_calls",
                      "estimated_calls", "rejected_calls"):
            if entry[field]:
                reasons.append(f"{entry[field]} {field.replace('_', ' ')}")
        entry.update(complete=not reasons, reasons=reasons)
        entries.append((entry, group))
    return entries


def _metrics(items):
    """Measured totals for one arm. Only call when every execution is complete."""
    spans = [s for _, group in items for s in group]
    latencies = [s.latency_ms for s in spans]
    by_case = {}
    for entry, group in items:
        by_case.setdefault(entry["test_case_id"], []).append(
            sum(s.input_total + s.output for s in group))
    return {
        "basis": "measured",
        "executions": len(items),
        "calls": len(spans),
        **{f: sum(getattr(s, f) or 0 for s in spans)
           for f in ("input_total", "output", "reasoning", "cache_read")},
        "total_tokens": sum(s.input_total + s.output for s in spans),
        "avg_latency_ms": None if None in latencies
        else round(sum(latencies) / len(latencies), 2),
        "tokens_per_execution": {
            case: round(sum(t) / len(t), 2) for case, t in by_case.items()},
    }


def assess(session, record):
    entries = manifest(session, record)
    cases = [c["id"] for c in record.config["test_cases"]]
    reasons, warnings, metrics = [], [], {}
    for case in cases:
        for arm in ARMS:
            if not any(e["test_case_id"] == case and e["arm"] == arm
                       for e, _ in entries):
                reasons.append(f"test case {case} has no {arm} execution")
    reasons += [f"{e['arm']} {e['run_id']}: {'; '.join(e['reasons'])}"
                for e, _ in entries if not e["complete"]]
    for arm in ARMS:
        items = [(e, g) for e, g in entries if e["arm"] == arm]
        ok = items and all(e["complete"] for e, _ in items)
        metrics[arm] = _metrics(items) if ok else None
    for case in cases:
        seen = {arm: {(s.task, s.model) for e, g in entries
                      if e["arm"] == arm and e["test_case_id"] == case for s in g}
                for arm in ARMS}
        if all(seen.values()) and seen["baseline"] != seen["candidate"]:
            warnings.append(f"test case {case}: tasks or models differ between arms")
    return {
        "ready": not reasons, "reasons": reasons, "warnings": warnings,
        "metrics": metrics, "manifest": [e for e, _ in entries],
    }


def _view(record):
    return {
        "validation_id": record.id, "application": record.app_name,
        "name": record.name, "recommendation_id": record.recommendation_id,
        "status": record.status, "created_at": record.created_at.isoformat(),
        "evaluation_config": record.config, "executions": record.executions,
        "baseline_metrics": (record.result or {}).get("metrics", {}).get("baseline"),
        "candidate_metrics": (record.result or {}).get("metrics", {}).get("candidate"),
        "summary": record.result,
    }


def _handle(validation_id, action):
    """Authenticate, load only this application's record, and reply."""
    header = request.headers.get("Authorization", "")
    app = auth.verify_api_key(header[7:].strip()) if header.startswith("Bearer ") else None
    if app is None:
        return jsonify(status="error", message="Invalid or revoked API key"), 401
    sessions = current_app.config.get("VALIDATION_SESSIONS", SessionLocal)
    try:
        with sessions() as session:
            record = None
            if validation_id:
                record = session.get(Validation, validation_id)
                if record is None or record.app_name != app:
                    return jsonify(status="error", message="Validation not found"), 404
            body = None
            if request.method == "POST":
                body = request.get_json(silent=True)
                if not isinstance(body, dict):
                    raise Invalid("Send a JSON object")
            data, code = action(session, app, record, body)
            return jsonify(status="success", data=data), code
    except Invalid as error:
        return jsonify(status="error", message=str(error)), 400


def _create(session, app, _, body):
    name = body.get("name")
    cases = body.get("test_cases")
    if not (isinstance(name, str) and 0 < len(name.strip()) <= 100):
        raise Invalid("name must be 1-100 characters")
    if not (isinstance(cases, list) and 0 < len(cases) <= 100
            and all(isinstance(c, dict) for c in cases)):
        raise Invalid("test_cases must be a list of 1-100 objects")
    cases = [{"id": _id(c.get("id"), "test case id"),
              "expected_calls": _count(c.get("expected_calls"), "expected_calls")}
             for c in cases]
    if len({c["id"] for c in cases}) != len(cases):
        raise Invalid("test case ids must be unique")
    recommendation = body.get("recommendation_id")
    if recommendation is not None:
        _id(recommendation, "recommendation_id")
    record = Validation(
        id=str(uuid.uuid4()), app_name=app, name=name.strip(),
        recommendation_id=recommendation, status="draft",
        created_at=datetime.now(timezone.utc), config={"test_cases": cases},
        executions=[], version=0)
    session.add(record)
    session.commit()
    return _view(record), 201


def _save(session, record, **values):
    """Refuse to overwrite a change made by another request."""
    done = session.execute(update(Validation).where(
        Validation.id == record.id, Validation.version == record.version,
    ).values(version=record.version + 1, **values))
    session.commit()
    session.refresh(record)
    return done.rowcount == 1


def _associate(session, app, record, body):
    arm = body.get("arm")
    if arm not in ARMS:
        raise Invalid("arm must be baseline or candidate")
    cases = {c["id"]: c for c in record.config["test_cases"]}
    case = _id(body.get("test_case_id"), "test_case_id")
    if case not in cases:
        raise Invalid("unknown test_case_id")
    run_id = _id(body.get("run_id"), "run_id")
    if any(e["run_id"] == run_id for e in record.executions):
        raise Invalid("run_id is already in this validation")
    if len(record.executions) >= MAX_EXECUTIONS:
        raise Invalid("too many executions")
    expected = _count(body.get("expected_calls"), "expected_calls")
    entry = {"arm": arm, "test_case_id": case, "run_id": run_id,
             "expected_calls": expected or cases[case]["expected_calls"]}
    # A new execution makes any earlier evaluation out of date.
    if not _save(session, record, executions=record.executions + [entry],
                 status="collecting", result=None):
        return {"message": "Changed by another request, try again"}, 409
    return _view(record), 201


def _evaluate(session, app, record, body):
    result = assess(session, record)
    result["evaluated_at"] = datetime.now(timezone.utc).isoformat()
    result["conclusion"] = "not_analysed"
    if not _save(session, record, result=result,
                 status="ready" if result["ready"] else "incomplete"):
        return {"message": "Changed by another request, try again"}, 409
    return _view(record), 200


@bp.post("")
def create():
    return _handle(None, _create)


@bp.get("/<validation_id>")
def details(validation_id):
    return _handle(validation_id, lambda s, a, r, b: (_view(r), 200))


@bp.post("/<validation_id>/executions")
def associate(validation_id):
    return _handle(validation_id, _associate)


@bp.get("/<validation_id>/manifest")
def manifests(validation_id):
    return _handle(validation_id, lambda s, a, r, b: (
        {"executions": assess(s, r)["manifest"]}, 200))


@bp.get("/<validation_id>/readiness")
def readiness(validation_id):
    def action(s, a, r, b):
        result = assess(s, r)
        return {k: result[k] for k in ("ready", "reasons", "warnings")}, 200
    return _handle(validation_id, action)


@bp.post("/<validation_id>/evaluate")
def evaluate(validation_id):
    return _handle(validation_id, _evaluate)
