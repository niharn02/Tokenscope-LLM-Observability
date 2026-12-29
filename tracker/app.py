from datetime import datetime, timezone
from flask import Flask, request, jsonify, render_template
from sqlalchemy import or_, text
from sqlalchemy.exc import IntegrityError
from tracker.experiments import bp as validations_blueprint
from tracker.optimizer import execution_filter, get_task_report, list_calls, list_executions
from tracker.db import GuardStat
from tracker.db import engine, SessionLocal, Span, RejectedSpan
from tracker.validation import validate_span, span_to_model
from tracker.auth import verify_api_key

from tracker.recommendations import compare_change, get_recommendations

from tracker.analytics import (
    build_filters,
    get_analytics_summary,
    get_breakdown,
    get_data_quality_summary,
    get_optimization_advice,
    get_usage_separation,
    run_optimization_analysis,
)


def create_app():

    app = Flask(__name__)

    app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB

    @app.route("/health", methods=["GET"])
    def health_check():

        return jsonify({
            "status": "healthy",
            "service": "TokenScope Tracker API",
            "message": "Tracker is running successfully"
        }), 200

    @app.errorhandler(413)
    def request_too_large(error):
        return jsonify({
            "status": "error",
            "message": "Request body exceeds the 1 MB limit"
        }), 413

    return app


app = create_app()
app.register_blueprint(validations_blueprint)


# --------------------------------------------------
# ANALYTICS AUTHENTICATION AND FILTERS
# --------------------------------------------------

def authenticate_analytics_request():
    """
    Authenticate an analytics request and return its application name.
    """

    auth_header = request.headers.get("Authorization", "")

    if not auth_header.startswith("Bearer "):
        return None

    api_key = auth_header.split(" ", 1)[1].strip()

    return verify_api_key(api_key)


def get_analytics_filters(app_name):
    """
    Build analytics filters while enforcing application-level access.

    The application name always comes from the authenticated API key.
    """

    filters = build_filters(
        app=app_name,
        env=request.args.get("env"),
        workflow=request.args.get("workflow"),
        model=request.args.get("model"),
        start_time=request.args.get("start_time"),
        end_time=request.args.get("end_time"),
        tz=request.args.get("tz")
    )

    # One place, so every analytics endpoint honours the same selection.
    execution = request.args.get("execution")
    if execution is not None:
        filters.append(execution_filter(execution))

    return filters


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health/db", methods=["GET"])
def database_health_check():

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return jsonify({
            "status": "healthy",
            "database": "connected"
        }), 200

    except Exception:
        app.logger.exception("Database health check failed")

        return jsonify({
            "status": "unhealthy",
            "database": "disconnected"
        }), 503


# --------------------------------------------------
# SPAN INGESTION
# --------------------------------------------------


@app.route("/v1/ingest", methods=["POST"])
def ingest_spans():

    # 1. Authenticate the SDK client
    auth_header = request.headers.get("Authorization", "")

    if not auth_header.startswith("Bearer "):
        return jsonify({
            "status": "error",
            "message": "Missing or invalid Authorization header"
        }), 401

    api_key = auth_header.split(" ", 1)[1].strip()
    app_name = verify_api_key(api_key)

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    # 2. Receive the batch
    batch = request.get_json(silent=True)

    if not isinstance(batch, list):
        return jsonify({
            "status": "error",
            "message": "Request body must be a JSON array"
        }), 400

    if not batch:
        return jsonify({
            "status": "error",
            "message": "Batch cannot be empty"
        }), 400

    # 3. Enforce batch size limit
    if len(batch) > 500:
        return jsonify({
            "status": "error",
            "message": "Batch cannot contain more than 500 spans"
        }), 400

    # 4. Validate incoming spans
    valid_spans = []
    errors = []

    for index, span in enumerate(batch):
        validation_errors = validate_span(span)

        if validation_errors:
            errors.append({
                "index": index,
                "errors": validation_errors
            })
        else:
            valid_spans.append(span)

    # 5. Insert valid spans and store rejected spans
    inserted_count = 0
    duplicate_count = 0

    # A concurrent request can commit the same span between the duplicate
    # check (5.2) and the insert (5.3). The database then rejects the insert
    # with a unique-constraint error. Re-checking sees the committed span and
    # counts it as a duplicate, so the request still succeeds.
    max_attempts = 3

    for attempt in range(max_attempts):

        inserted_count = 0
        duplicate_count = 0

        with SessionLocal() as session:
            try:
                # 5.1 Remove duplicate IDs within the incoming batch.
                seen_span_ids = set()
                unique_spans = []

                for span_data in valid_spans:
                    span_id = span_data["span_id"]

                    if span_id in seen_span_ids:
                        duplicate_count += 1
                        continue

                    seen_span_ids.add(span_id)

                    # Always use authenticated application identity.
                    span_data = span_data.copy()
                    span_data["app"] = app_name

                    unique_spans.append(span_data)

                # 5.2 Fetch existing span IDs in batches.
                existing_span_ids = set()

                span_ids = [
                    span_data["span_id"]
                    for span_data in unique_spans
                ]

                for start in range(0, len(span_ids), 500):
                    id_chunk = span_ids[start:start + 500]

                    existing_rows = (
                        session.query(Span.span_id)
                        .filter(
                            Span.app == app_name,
                            Span.span_id.in_(id_chunk)
                        )
                        .all()
                    )

                    existing_span_ids.update(
                        row[0] for row in existing_rows
                    )

                # 5.3 Insert only new spans.
                for span_data in unique_spans:
                    if span_data["span_id"] in existing_span_ids:
                        duplicate_count += 1
                        continue

                    db_span = span_to_model(span_data)
                    session.add(db_span)
                    inserted_count += 1

                # 5.4 Store only minimal rejection information.
                for item in errors:
                    rejected_span = batch[item["index"]]

                    rejected_record = RejectedSpan(
                        app=app_name,
                        reason="; ".join(item["errors"]),
                        payload={
                            "span_id": rejected_span.get("span_id")
                        }
                    )

                    # Lets a validation see which run lost a call.
                    run_id = rejected_span.get("run_id")
                    if isinstance(run_id, str) and run_id:
                        rejected_record.payload["run_id"] = run_id[:100]

                    session.add(rejected_record)

                # 5.5 Commit database changes.
                session.commit()


                break

            except IntegrityError:
                session.rollback()

                if attempt < max_attempts - 1:
                    continue

                app.logger.exception(
                    "Failed to process incoming spans"
                )

                return jsonify({
                    "status": "error",
                    "message": "Database insertion failed"
                }), 500

            except Exception:
                session.rollback()

                app.logger.exception(
                    "Failed to process incoming spans"
                )

                return jsonify({
                    "status": "error",
                    "message": "Database insertion failed"
                }), 500

    # 6. Return ingestion summary
    return jsonify({
        "status": "success",
        "received": len(batch),
        "inserted": inserted_count,
        "duplicates": duplicate_count,
        "rejected": len(errors),
        "errors": errors
    }), 200



# --------------------------------------------------
# ANALYTICS 1: OVERALL SUMMARY
# --------------------------------------------------

@app.route("/v1/analytics/summary", methods=["GET"])
def analytics_summary():

    # 1. Authenticate the request
    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    try:
        # 2. Build application-scoped filters
        filters = get_analytics_filters(app_name)

        # 3. Retrieve analytics
        summary = get_analytics_summary(filters=filters)

        # 4. Return the result
        return jsonify({
            "status": "success",
            "app": app_name,
            "data": summary
        }), 200

    except (ValueError, TypeError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Analytics summary request failed"
        )

        return jsonify({
            "status": "error",
            "message": "Unable to retrieve analytics summary"
        }), 500


# --------------------------------------------------
# ANALYTICS 2: DIMENSIONAL BREAKDOWN
# --------------------------------------------------

@app.route("/v1/analytics/breakdown", methods=["GET"])
def analytics_breakdown():

    # 1. Authenticate the request
    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    try:
        # 2. Read the requested dimension
        dimension = request.args.get("dimension", "model")

        # 3. Read optional result limit
        limit_value = request.args.get("limit")
        limit = int(limit_value) if limit_value is not None else None

        # 4. Build application-scoped filters
        filters = get_analytics_filters(app_name)

        # 5. Retrieve grouped analytics
        results = get_breakdown(
            dimension=dimension,
            filters=filters,
            limit=limit
        )

        # 6. Return the result
        return jsonify({
            "status": "success",
            "app": app_name,
            "dimension": dimension,
            "data": results
        }), 200

    except (ValueError, TypeError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Analytics breakdown request failed"
        )

        return jsonify({
            "status": "error",
            "message": "Unable to retrieve analytics breakdown"
        }), 500


# --------------------------------------------------
# ANALYTICS: APPLICATION VS INTERNAL USAGE
# --------------------------------------------------

@app.route("/v1/analytics/usage-separation", methods=["GET"])
def analytics_usage_separation():

    # 1. Authenticate the request
    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    try:
        # 2. Build application-scoped filters
        filters = get_analytics_filters(app_name)

        # 3. Separate application and TokenScope internal usage
        results = get_usage_separation(filters=filters)

        # 4. Return the result
        return jsonify({
            "status": "success",
            "app": app_name,
            "data": results
        }), 200

    except (ValueError, TypeError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Usage separation request failed"
        )

        return jsonify({
            "status": "error",
            "message": "Unable to retrieve usage separation"
        }), 500


# --------------------------------------------------
# ANALYTICS 3: DATA QUALITY
# --------------------------------------------------

@app.route("/v1/analytics/data-quality", methods=["GET"])
def analytics_data_quality():

    # 1. Authenticate the request
    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    try:
        # 2. Build application-scoped filters
        filters = get_analytics_filters(app_name)

        # 3. Retrieve data-quality information
        quality_summary = get_data_quality_summary(
            filters=filters
        )

        # 4. Return the result
        return jsonify({
            "status": "success",
            "app": app_name,
            "data": quality_summary
        }), 200

    except (ValueError, TypeError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Analytics data-quality request failed"
        )

        return jsonify({
            "status": "error",
            "message": "Unable to retrieve data-quality information"
        }), 500


# --------------------------------------------------
# ANALYTICS 4: OPTIMIZATION ADVICE
# --------------------------------------------------

@app.route("/v1/analytics/advice", methods=["GET"])
def analytics_advice():

    # 1. Authenticate the request
    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    try:
        # 2. Build application-scoped filters
        filters = get_analytics_filters(app_name)

        # 3. Optional limit on the number of tasks returned
        limit = request.args.get("limit")

        if limit is not None:
            try:
                limit = int(limit)
            except ValueError:
                raise ValueError("limit must be an integer")

        # 4. Facts and matching techniques for this application
        advice = get_optimization_advice(
            filters=filters,
            limit=limit
        )

        # 5. Return the result
        return jsonify({
            "status": "success",
            "app": app_name,
            "data": advice
        }), 200

    except (ValueError, TypeError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Analytics advice request failed"
        )

        return jsonify({
            "status": "error",
            "message": "Unable to retrieve optimization advice"
        }), 500


@app.route("/v1/analytics/recommendations", methods=["GET"])
def analytics_recommendations():

    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    try:
        data = get_recommendations(
            filters=get_analytics_filters(app_name)
        )
        return jsonify({"status": "success", "app": app_name, "data": data}), 200

    except (ValueError, TypeError) as error:
        return jsonify({"status": "error", "message": str(error)}), 400

    except Exception:
        app.logger.exception("Recommendations request failed")
        return jsonify({
            "status": "error",
            "message": "Unable to retrieve recommendations"
        }), 500

@app.route("/v1/analytics/tasks", methods=["GET"])
def analytics_tasks():
    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    try:
        data = get_task_report(
            filters=get_analytics_filters(app_name)
        )

        return jsonify({
            "status": "success",
            "app": app_name,
            "data": data
        }), 200

    except (ValueError, TypeError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        app.logger.exception("Task report request failed")

        return jsonify({
            "status": "error",
            "message": "Unable to retrieve the task report"
        }), 500
    
@app.route("/v1/analytics/compare", methods=["GET"])
def analytics_compare():

    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    task = request.args.get("task")

    try:
        changed_at = datetime.fromisoformat(
            request.args.get("changed_at", "").replace("Z", "+00:00"))
    except ValueError:
        changed_at = None

    if not task or changed_at is None or changed_at.tzinfo is None:
        return jsonify({
            "status": "error",
            "message": "Give task, and changed_at as ISO time with timezone"
        }), 400

    data = compare_change(
        task, changed_at.astimezone(timezone.utc),
        filters=get_analytics_filters(app_name))

    return jsonify({"status": "success", "app": app_name, "data": data}), 200


def _execution_snapshot(filters):
    """Everything shown for one execution, computed from the same filters."""
    application = filters + [or_(
        Span.feature.is_(None), Span.feature != "tokenscope_explainer"
    )]
    return {
        "usage": get_usage_separation(filters=filters)["application_usage"],
        "tasks": get_task_report(filters=filters)["tasks"],
        "findings": run_optimization_analysis(
            filters=application, limit_per_detector=5),
        "recommendations": get_recommendations(filters=application),
    }


@app.route("/v1/analytics/executions", methods=["GET"])
def analytics_executions():
    app_name = authenticate_analytics_request()
    if app_name is None:
        return jsonify({"status": "error", "message": "Invalid or revoked API key"}), 401
    try:
        filters = get_analytics_filters(app_name)
        executions = list_executions(filters=filters)
        data = {
            "executions": executions,
            "latest": executions[0]["key"] if executions else None,
        }
        if request.args.get("execution") is not None:
            data["calls"] = list_calls(filters)
        return jsonify({"status": "success", "app": app_name, "data": data}), 200
    except (ValueError, TypeError) as error:
        return jsonify({"status": "error", "message": str(error)}), 400
    except Exception:
        app.logger.exception("Execution list request failed")
        return jsonify({"status": "error", "message": "Unable to list executions"}), 500


@app.route("/v1/analytics/executions/compare", methods=["GET"])
def analytics_compare_executions():
    app_name = authenticate_analytics_request()
    if app_name is None:
        return jsonify({"status": "error", "message": "Invalid or revoked API key"}), 401
    keys = [request.args.get("first"), request.args.get("second")]
    if not all(keys) or keys[0] == keys[1]:
        return jsonify({"status": "error", "message": "Choose two different executions"}), 400
    try:
        base = build_filters(app=app_name)
        sides = []
        for key in keys:
            filters = base + [execution_filter(key)]
            found = list_executions(filters=filters)
            if not found:
                return jsonify({"status": "error", "message": "Execution not found"}), 404
            sides.append((found[0], filters))
        sides.sort(key=lambda side: side[0]["started_at"] or "")
        baseline, newer = (
            {**info, **_execution_snapshot(filters)} for info, filters in sides
        )

        warnings = [
            "A difference between two executions is not proof of an "
            "optimisation saving: inputs may differ and quality is not measured."
        ]
        for label, field in (("workflow", "workflow"), ("models", "models"),
                             ("number of calls", "calls")):
            if baseline[field] != newer[field]:
                warnings.append(f"The {label} differ between the executions.")
        if baseline["incomplete_usage_calls"] or newer["incomplete_usage_calls"]:
            warnings.append("Some calls have incomplete usage, so totals are partial.")

        return jsonify({"status": "success", "app": app_name, "data": {
            "baseline": baseline, "newer": newer, "warnings": warnings,
        }}), 200
    except (ValueError, TypeError) as error:
        return jsonify({"status": "error", "message": str(error)}), 400
    except Exception:
        app.logger.exception("Execution comparison failed")
        return jsonify({"status": "error", "message": "Unable to compare executions"}), 500


@app.route("/v1/guard/stats", methods=["GET", "POST"])
def guard_stats():

    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    routes = ("greeting", "cache", "out_of_domain", "llm")

    with SessionLocal() as session:
        if request.method == "POST":
            body = request.get_json(silent=True)
            if not isinstance(body, dict) or not all(
                name in routes and type(n) is int and 0 <= n <= 1_000_000
                for name, n in body.items()
            ):
                return jsonify({"status": "error", "message": "Invalid counts"}), 400
            for name, n in body.items():
                row = session.get(GuardStat, (app_name, name))
                if row is None:
                    session.add(GuardStat(app_name=app_name, route=name, count=n))
                else:
                    row.count = GuardStat.count + n
            session.commit()

        data = {name: 0 for name in routes}
        for name in routes:
            row = session.get(GuardStat, (app_name, name))
            if row is not None:
                data[name] = row.count

    return jsonify({"status": "success", "app": app_name, "data": data}), 200


# --------------------------------------------------
# ANALYTICS 5: OPTIMIZATION FINDINGS
# --------------------------------------------------

@app.route("/v1/analytics/findings", methods=["GET"])
def analytics_findings():

    # 1. Authenticate the request
    app_name = authenticate_analytics_request()

    if app_name is None:
        return jsonify({
            "status": "error",
            "message": "Invalid or revoked API key"
        }), 401

    try:
        # 2. Build application-scoped filters
        filters = get_analytics_filters(app_name)

        # Exclude TokenScope's own explainer activity from
        # application optimisation findings.
        filters.append(
            or_(
                Span.feature.is_(None),
                Span.feature != "tokenscope_explainer"
            )
        )

        # 3. Optional limit for each detector
        limit_value = request.args.get("limit_per_detector")

        limit = None

        if limit_value is not None:
            try:
                limit = int(limit_value)
            except ValueError:
                raise ValueError(
                    "limit_per_detector must be an integer"
                )

        # 4. Run the registered optimisation detectors
        report = run_optimization_analysis(
            filters=filters,
            limit_per_detector=limit
        )

        # 5. Return structured findings
        return jsonify({
            "status": "success",
            "app": app_name,
            "data": report
        }), 200

    except (ValueError, TypeError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Optimization findings request failed"
        )

        return jsonify({
            "status": "error",
            "message": "Unable to retrieve optimization findings"
        }), 500



@app.route("/dashboard", methods=["GET"])
def dashboard():
    return render_template("dashboard.html")


# --------------------------------------------------
# DATABASE INFORMATION
# --------------------------------------------------

print("TokenScope Tracker Database:")
print(engine.url.render_as_string(hide_password=True))

if engine.url.get_backend_name() == "sqlite":
    import os

    print(
        "Database file:",
        os.path.abspath(engine.url.database)
    )


# --------------------------------------------------
# RUN SERVER
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=8000,
        debug=True
    )