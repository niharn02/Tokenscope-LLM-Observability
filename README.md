# TokenScope

**LLM token observability and optimisation insights for Python applications.**

TokenScope is a Python SDK with a self-hosted Flask tracker and dashboard. It captures LLM usage metadata, groups calls by application workflow and execution, normalises provider usage, and turns measured telemetry into analytics, optimisation findings and recommendations.

It is designed to be added to an existing application without changing how that application builds prompts or invokes models. TokenScope observes supported calls and sends privacy-conscious metadata to a tracker that you control.

> **Repository name suggestion:** `tokenscope-llm-observability`  
> **Package name:** `tokenscope-sdk`

---

## What TokenScope does

### 1. Captures LLM usage

The SDK integrates with LangChain callbacks and can also instrument explicitly configured HTTPX clients.

For each supported LLM call, TokenScope can record metadata such as:

- Application and environment.
- Provider and model.
- Workflow, task and feature.
- User, session and execution identifiers when supplied.
- Input, output, reasoning and cache token counts when reported by the provider.
- Latency and call status.
- Usage completeness and missing usage fields.
- Retry and call-site metadata where available.
- Input composition counts and keyed fingerprints.

TokenScope does not automatically change prompts, model settings, application code or provider requests.

### 2. Normalises provider usage

Provider-specific usage formats are converted into a consistent structure:

| Normalised field | Meaning |
|---|---|
| `input_total` | Provider-reported input tokens |
| `output` | Provider-reported output tokens |
| `reasoning` | Reasoning tokens when reported |
| `cache_read` | Cached input tokens when reported |
| `cache_write` | Cache-creation/write tokens when reported |
| `tool_use_input` | Tool-use input tokens when reported |
| `usage_complete` | Whether required usage fields were present |
| `missing_fields` | Usage fields that were unavailable |

Provider mappings are implemented for OpenAI, Groq, Anthropic, Gemini, IBM, Ollama and Azure usage formats. LangChain's standardised usage metadata is also supported.

Provider-specific metrics are only available when the provider reports them. Missing values are not proof of zero usage.

### 3. Groups calls into executions

Use `tokenscope.run()` to group LLM calls belonging to one application execution. `tokenscope.context()` can attach workflow, feature, user and session metadata.

This makes it possible to inspect:

- Individual LLM calls.
- Task-level token consumption.
- Workflow-level usage.
- Application-level totals.
- Separate application executions.
- Historical execution comparisons.

### 4. Delivers spans reliably

The SDK includes:

- A bounded `SpanQueue`.
- Background batched delivery.
- Retry handling with exponential backoff.
- Disk-backed spool and replay after delivery failures.
- Shutdown flushing.
- A fail-open approach so telemetry errors do not intentionally interrupt the host application.
- `TOKENSCOPE_DISABLED=1` as a tracking kill switch.

The SDK supports an HTTP tracker sink and a local JSON Lines sink.

### 5. Profiles input composition

For supported LangChain chat inputs, TokenScope can estimate how input is distributed across:

- System instructions.
- Tool definitions.
- Conversation history.
- Retrieved context.
- User input.

These are estimates based on input content length. When complete provider input usage is available and the input contains no non-text blocks, estimates can be scaled to the measured input total. They remain composition estimates and are not added to measured token usage.

Retrieved context can be tagged explicitly with `tokenscope.section()`.

Optional HMAC fingerprints allow repeated sections to be compared without storing the section text. Configure a stable secret using `TOKENSCOPE_FINGERPRINT_KEY` if cross-call fingerprint matching is required.

### 6. Analyses usage and identifies optimisation opportunities

The tracker analytics include:

- Usage summaries and breakdowns.
- Application versus TokenScope internal usage separation.
- Task and workflow token attribution.
- Latency metrics.
- Data-quality summaries.
- High-consumption task detection.
- Unusual token-spike detection.
- Input-heavy and output-heavy task detection.
- Low cache-utilisation analysis.
- Failure-waste analysis.
- Repetitive-call detection.
- Component-heavy input findings.
- Repeated-section findings.

The recommendation layer consolidates evidence into potential optimisation opportunities and provides historical before/after comparisons.

**Important:** A recommendation is an opportunity to investigate, not proof of savings. Estimated token opportunities are not measured savings. The observational comparison endpoint does not evaluate answer quality.

### 7. Provides a dashboard

The self-hosted dashboard provides:

- Application usage metrics.
- Execution selection.
- Task and model breakdowns.
- Individual LLM call details.
- Optimisation opportunities and findings.
- Detailed detector diagnostics.
- Historical execution comparison.
- TokenScope internal usage, separately from application usage.
- Guard activity statistics where the optional Guard is used.

### 8. Includes validation infrastructure

The current validation infrastructure provides a foundation for associating baseline and candidate executions with a validation record.

It supports:

- Validation record creation.
- Baseline and candidate execution association.
- Test-case identifiers.
- Expected versus recorded call manifests.
- Detection of missing, failed, rejected and incomplete telemetry.
- Identification of estimated usage.
- Validation readiness checks.

**Current scope:** This infrastructure checks execution association and telemetry readiness. It does not yet perform a complete automated optimisation experiment, calculate a validated before/after outcome, or evaluate answer quality. Do not interpret a readiness result as proof that an optimisation is successful.

### 9. Optional Guard utility

`tokenscope_guard.py` provides an optional application-controlled layer for greeting responses, in-memory answer caching and optional semantic/out-of-domain checks. It is not automatically inserted into model calls. Your application explicitly calls `Guard.ask()`.

The Guard can publish numeric route counters to the tracker. Semantic behaviour requires an embedding function; `ollama_embed()` is provided for a local Ollama embedding endpoint.

### 10. Code-aware review helper

`tokenscope_review.py` is a local, pattern-based source review helper. It uses telemetry and source patterns to suggest areas for inspection. Its results are hints, not a full static analysis or proof that a code change is required.

---

## Architecture and data flow

```mermaid
flowchart TD
    A["Your Python application"] --> B["TokenScope SDK"]
    B --> C["LangChain / LangGraph callback"]
    B --> D["Explicit HTTPX client hooks"]
    C --> E["Capture and provider normalisation"]
    D --> E
    E --> F["Input composition profile"]
    F --> G["SpanQueue"]
    G --> H["Background sender"]
    H --> I{"Delivery"}
    I -->|"HTTP"| J["TokenScope Tracker API"]
    I -->|"Local"| K["Local JSONL sink"]
    H -. "Retry / spool / replay" .-> L["DiskSpool"]
    L -. "Retry delivery" .-> H
    J --> M["SQLite database"]
    M --> N["Analytics and data-quality checks"]
    N --> O["Optimisation detectors"]
    O --> P["Recommendations"]
    M --> Q["Execution and validation manifests"]
    N --> R["Dashboard and execution comparisons"]
    P --> R
    Q --> R
```

### Main repository structure

```text
TokenScope/
├── tokenscope.py                 # SDK, callbacks, normalisation and delivery
├── tokenscope_guard.py           # Optional Guard utility
├── tokenscope_review.py          # Local code-aware review helper
├── generate_api_key.py           # Application API-key generator
├── example_graph.py              # LangGraph + Groq integration example
├── pyproject.toml                 # Package metadata and optional dependencies
├── README.md
├── .gitignore
├── .env.example
├── tokenscope.empty.db            # Empty SQLite schema template; no application data
└── tracker/
    ├── __init__.py
    ├── app.py                     # Flask API and dashboard routes
    ├── auth.py                    # API-key verification
    ├── db.py                      # SQLAlchemy models and database setup
    ├── analytics.py               # Usage analytics and optimisation detectors
    ├── optimizer.py               # Execution grouping and task reports
    ├── recommendations.py         # Recommendation and comparison logic
    ├── experiments.py             # Validation experiment APIs and manifests
    ├── validation.py              # Span and input-profile validation
    └── templates/
        └── dashboard.html
```

---

## Quick start: run the TokenScope tracker

The tracker is self-hosted. It receives telemetry from your application and serves the dashboard.

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/tokenscope-llm-observability.git
cd tokenscope-llm-observability
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install tracker dependencies

```bash
python -m pip install --upgrade pip
pip install -e ".[tracker]"
```

### 4. Initialise a fresh database

```bash
python -m tracker.db
```

By default, TokenScope creates `tokenscope.db` in the current working directory. The database schema is created from the SQLAlchemy models. No sample spans, application records or API keys are inserted.

You can use a different database URL by setting `TOKENSCOPE_DATABASE_URL` before starting the tracker. For example:

**Windows PowerShell**

```powershell
$env:TOKENSCOPE_DATABASE_URL = "sqlite:///my_tokenscope.db"
```

**macOS / Linux**

```bash
export TOKENSCOPE_DATABASE_URL="sqlite:///my_tokenscope.db"
```

### 5. Generate an API key for your application

```bash
python generate_api_key.py "my-application"
```

The key is displayed once. Copy it into a secure environment variable or secret manager. TokenScope stores only its SHA-256 hash in the database.

Generate a separate key for each application you want to isolate.

### 6. Start the tracker

```bash
python -m tracker.app
```

The default local addresses are:

- Dashboard: `http://127.0.0.1:8000/dashboard`
- Health check: `http://127.0.0.1:8000/health`
- Database health: `http://127.0.0.1:8000/health/db`

The dashboard is served by the tracker. Use your application API key in the dashboard's connection form to load its telemetry.

For production deployments, place the tracker behind an appropriate HTTPS reverse proxy and apply your own network access, secret management, backup and operational controls. The development server is not a production WSGI server.

---

## Add TokenScope to an existing Python application

There are two parts:

1. Install and initialise the SDK in the application that makes LLM calls.
2. Point the SDK at your TokenScope tracker using an application-specific API key.

### Install from a GitHub repository

After pushing this repository, install it directly from GitHub:

```bash
pip install "git+https://github.com/<your-username>/tokenscope-llm-observability.git"
```

The base SDK dependencies include `requests` and `langchain-core`.

If you are developing from a local clone:

```bash
pip install -e .
```

### Minimal LangChain integration

Add the following near your application's LLM setup:

```python
import tokenscope
from tokenscope import HttpSink, DiskSpool

tracker = tokenscope.init(
    sink=HttpSink(
        server_url="http://127.0.0.1:8000",
        api_key="YOUR_TOKENSCOPE_API_KEY",
    ),
    app="my-application",
    env="development",
    batch_size=20,
    flush_interval=2,
    spool=DiskSpool(directory="tokenscope_spool"),
)
```

`tokenscope.init()` registers the tracker as an inheritable LangChain callback. Calls made through supported LangChain integrations are captured automatically.

Add execution and task metadata around your existing application logic:

```python
import tokenscope

with tokenscope.run(
    workflow="customer-support",
    feature="answer-question",
    user_id="user-123",
    session_id="conversation-456",
):
    response = llm.invoke(
        "Explain how API authentication works.",
        config={
            "metadata": {
                "task": "generate-answer",
            }
        },
    )
```

Use your existing `llm` instance and application logic. The example above only shows where to initialise TokenScope and how to attach execution metadata.

### Add context without creating a new execution

Use `tokenscope.context()` when you want to attach metadata to calls but do not need a new `run_id`:

```python
with tokenscope.context(
    workflow="document-processing",
    feature="summarisation",
    user_id="user-123",
    session_id="session-456",
):
    result = llm.invoke(
        "Summarise this document.",
        config={"metadata": {"task": "summarise"}},
    )
```

### Use a local JSONL sink

For local development without a running tracker server:

```python
import tokenscope

tracker = tokenscope.init(
    app="my-application",
    env="development",
)
```

When no sink is supplied, TokenScope uses `LocalSink` and appends captured spans to `tokenscope_spans.jsonl`.

### Explicit HTTPX instrumentation

TokenScope also supports usage-only instrumentation for an explicitly configured HTTPX `Client` or `AsyncClient`. Install the optional dependency:

```bash
pip install "tokenscope-sdk[httpx]"
```

Example:

```python
import httpx
import tokenscope
from tokenscope import HttpSink

tracker = tokenscope.init(
    sink=HttpSink(
        server_url="http://127.0.0.1:8000",
        api_key="YOUR_TOKENSCOPE_API_KEY",
    ),
    app="my-application",
    env="development",
)

client = httpx.Client()

tokenscope.configure_httpx_client(
    client,
    tracker=tracker,
    provider="openai",
    model="gpt-4o-mini",
)
```

Configure each HTTPX client explicitly. TokenScope does not globally patch HTTPX. The adapter captures recognised usage fields and request metadata; it does not add request or response bodies, headers or credentials to captured spans.

### Tag retrieved context for input profiling

```python
with tokenscope.section("retrieved_context") as retrieved:
    context_message = retrieved.message(joined_documents)

messages = [
    system_message,
    context_message,
    user_message,
]

response = llm.invoke(messages)
```

The profiler records composition counts and optional keyed fingerprints, not the text of the messages.

### Disable tracking

Set the kill switch to disable capture:

**Windows PowerShell**

```powershell
$env:TOKENSCOPE_DISABLED = "1"
```

**macOS / Linux**

```bash
export TOKENSCOPE_DISABLED=1
```

Remove the variable or set it to `0` to enable tracking again.

### Flush on application shutdown

The background sender registers shutdown flushing. If your application manages lifecycle explicitly, you can stop the sender:

```python
if tracker is not None:
    tracker.sender.stop()
```

Keep the tracker instance alive for the lifetime of the application.

---

## API overview

Analytics endpoints require an application API key:

```http
Authorization: Bearer YOUR_TOKENSCOPE_API_KEY
```

The application associated with the API key is used to scope analytics access.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Tracker health |
| `GET /health/db` | Database connectivity |
| `POST /v1/ingest` | Receive SDK spans |
| `GET /v1/analytics/summary` | Usage summary |
| `GET /v1/analytics/breakdown` | Breakdown by a supported dimension |
| `GET /v1/analytics/usage-separation` | Application versus internal usage |
| `GET /v1/analytics/data-quality` | Telemetry quality summary |
| `GET /v1/analytics/advice` | Optimisation advice |
| `GET /v1/analytics/recommendations` | Potential optimisation recommendations |
| `GET /v1/analytics/tasks` | Task-level usage report |
| `GET /v1/analytics/findings` | Detector findings |
| `GET /v1/analytics/compare` | Time-based before/after usage comparison |
| `GET /v1/analytics/executions` | List executions or inspect one execution |
| `GET /v1/analytics/executions/compare` | Compare two executions |
| `GET /v1/guard/stats` | Guard route counters |

The analytics endpoints support an `execution` query parameter to scope results to a selected execution where implemented.

### Validation experiment endpoints

The validation API is mounted under `/v1/validations`:

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/v1/validations` | Create a validation record |
| `GET` | `/v1/validations/<validation_id>` | Retrieve validation details |
| `POST` | `/v1/validations/<validation_id>/executions` | Associate a baseline or candidate execution |
| `GET` | `/v1/validations/<validation_id>/manifest` | Retrieve execution manifests |
| `GET` | `/v1/validations/<validation_id>/readiness` | Check telemetry readiness |
| `POST` | `/v1/validations/<validation_id>/evaluate` | Evaluate manifest readiness |

Validation records associate executions and assess telemetry completeness. They do not currently provide a complete quality-aware optimisation verdict.

---

## Privacy and security

TokenScope is designed to capture usage metadata rather than application content.

- Prompt and response text are not stored in telemetry spans.
- HTTPX request/response bodies, headers and credentials are not added to captured spans.
- Input profiling stores counts and optional keyed fingerprints, not raw section text.
- Fingerprinting is optional and uses a secret key.
- API keys are stored as SHA-256 hashes, not plaintext.
- Analytics are scoped to the application associated with the authenticated API key.
- TokenScope internal usage is kept separate from application usage.
- The SDK uses a fail-open approach so telemetry failures do not intentionally break the host application.

You are responsible for protecting the tracker endpoint, API keys, fingerprint secret, database and deployment environment. Use HTTPS outside local development and do not commit secrets or runtime database contents.

---

## Configuration

| Setting | Purpose | Default |
|---|---|---|
| `TOKENSCOPE_DATABASE_URL` | SQLAlchemy database URL for the tracker | `sqlite:///tokenscope.db` |
| `TOKENSCOPE_DISABLED` | Disable SDK capture when set to `1` | Disabled |
| `TOKENSCOPE_FINGERPRINT_KEY` | Secret used for stable input-section fingerprints | Not set |

The SDK's `init()` also accepts sink, queue size, batch size, flush interval, spool, application and environment configuration.

---

## Current limitations

- TokenScope depends on provider-reported usage fields. Some providers or model routes may not report every token category.
- Input composition profiling is an estimate, not a provider measurement of each individual prompt section.
- HTTPX instrumentation must be explicitly attached to the client being used.
- The recommendation engine identifies opportunities; it does not automatically rewrite application code or prompts.
- Potential token reductions must not be presented as realised savings without a controlled measurement.
- The validation infrastructure currently covers experiment records, execution association and telemetry readiness. Automated quality evaluation and a complete validation decision workflow are not included yet.
- The built-in Guard is optional and application-controlled. It is not a general-purpose replacement for an application's own policy or safety layer.

---

## Example integration

`example_graph.py` contains a LangGraph + Groq example showing SDK setup, execution metadata, Guard counters and finding explanations.

Install the optional example dependencies:

```bash
pip install -e ".[tracker,examples]"
```

Set `GROQ_API_KEY` in your environment, initialise the TokenScope tracker, generate an application API key, and run:

```bash
python example_graph.py
```

The example prompts for the TokenScope API key. Do not hardcode real API keys in source code.

---

## License

No open-source license is included yet. Choose and add a license before publishing if you want to specify how others may use, modify and distribute this project.
