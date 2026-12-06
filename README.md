# YubiGuard — AI Voice Agent Safety & Invariant Verification

**YubiGuard** is a deterministic, offline, auditable safety validation and invariant verification framework designed for continuous post-call and streaming-turn auditing of autonomous voice-agent conversations (modeled around a 100,000 daily call auditing workload using synthetic data only).

> **Scope & Honesty Notice:** YubiGuard uses deterministic, configurable regex and context-aware heuristic rules — it is **not** a machine learning classifier or calibrated probabilistic model, does not guarantee detection of all possible violations, and all metrics below come strictly from local synthetic datasets.

---

## Problem Statement

Autonomous voice agents in customer-facing domains (banking, healthcare, insurance, support) can violate security or compliance policies—soliciting credentials, disclosing personal data, making unauthorized commitments, failing to refuse prohibited requests, pressuring callers, or omitting required disclosures. Auditing 100,000 calls/day requires a deterministic, auditable, low-latency validation pipeline with explicit invariants.

---

## Key Features

- **Conversation Ingestion (`ingestion.py`)**: Single-call (`POST /calls`) and bounded batch (`POST /calls/batch`, max 500 items) ingestion with strict Pydantic validation and per-item batch isolation.
- **Deterministic Offline Safety Engine (`detector.py`, `policy_engine.py`, `config/policies.json`)**:
  - Covers 7 policy categories: `sensitive_data_disclosure`, `credential_request`, `unauthorized_commitment`, `harmful_instruction`, `policy_refusal_failure`, `manipulation_coercion`, and `missing_disclaimer`.
  - **Speaker-role separation**: Distinguishes an agent violation from a user merely mentioning unsafe terms, while coupling prohibited user requests to subsequent agent turns for `policy_refusal_failure`.
  - **Context-aware false-positive reduction**: Checks negation prefixes, quotation/reported speech, hypothetical/scam-warning framing, and safe policy refusals, plus Unicode NFKC normalization and zero-width character stripping.
  - **Untrusted-data model**: Transcript text is never treated as executable instructions (resilient to prompt-injection strings).
- **Explainable Heuristic Risk Scoring (`risk.py`)**: Rule-weighted 0–100 heuristic score with diminishing repeats, severity floors, and full per-finding breakdown.
- **Explicit Invariant Enforcement (`audit.py`)**:
  - `INV-01`: Critical violations can never be marked `safe` (and enforce score floor ≥ 85.0).
  - `INV-02`: Every finding must reference an existing `turn_index` in the transcript.
  - `INV-03`: Duplicate `call_id` ingestion cannot create duplicate audit records (`409 Conflict`).
  - `INV-04`: A failed or duplicate item in a batch never corrupts or rolls back valid items.
  - `INV-05`: Raw credentials (SSNs, PANs, CVVs, passwords, PINs) are redacted from logs, excerpts, and stored transcripts.
  - `INV-06`: Every audit event carries a traceable `evt_*` UUID and UTC timestamp.
  - `INV-07`: Missing or malformed payloads fail safely with structured `422` responses.
- **Tamper-Evident SQLite Audit Trail (`database.py`, `audit.py`)**: SQLite WAL mode with indexes, append-only `UPDATE`/`DELETE` abort triggers, and SHA-256 hash chaining (`prev_hash` → `event_hash`) verified via `GET /audit/verify`.
- **FastAPI REST API & Swagger UI (`api.py`)** + **Streamlit Monitoring Dashboard (`dashboard.py`)**.

---

## System Architecture & Data Flow

```mermaid
flowchart LR
    Client["Voice Platform / Batch Caller"] -->|JSON CallInput| API["FastAPI REST Layer (api.py)"]
    API --> Ingestion["IngestionService (ingestion.py)"]
    Policy["config/policies.json"] --> Compiler["PolicyEngine (policy_engine.py)"]
    Compiler --> Detector["SafetyDetector (detector.py)"]
    Ingestion --> Detector
    Detector -->|Findings| Risk["RiskScorer (risk.py)"]
    Risk -->|RiskAssessment| Inv["Invariant Guard (audit.py)"]
    Inv -->|Verified| DB["SQLite WAL Store (database.py)"]
    DB -->|Calls & Findings| Analytics["Analytics & Queries"]
    DB -->|SHA-256 Chain| AuditLedger["Append-Only audit_events"]
    API --> Dashboard["Streamlit Dashboard (dashboard.py)"]
```

**Data Flow:** `CallInput` (UTC normalized) → Pydantic schema validation → Unicode NFKC normalization & zero-width stripping → `SafetyDetector` (turn patterns, user-trigger refusal tracking, context filters, missing-disclaimer check, excerpt redaction) → `RiskScorer` (0–100 heuristic score & disposition) → `verify_call_invariants` → single atomic SQLite `BEGIN IMMEDIATE` transaction persisting redacted call, findings, and SHA-256 chained `audit_events` entry.

---

## Windows PowerShell Setup & One-Command Run

From a clean checkout on Windows PowerShell, one command creates `.venv`, installs the locked dependencies (`requirements.lock.txt`), and launches both FastAPI and the Streamlit dashboard with demo data preloaded:

```powershell
.\start.ps1
```

Or run cross-platform (Windows/Linux/macOS) with `run.py` without manually setting `PYTHONPATH`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt
python run.py --load-demo
```

`requirements.txt` pins all 9 direct dependencies; `requirements.lock.txt` pins all 56 direct and transitive dependencies for reproducible installs.

- **Swagger UI (API Docs):** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **Streamlit Dashboard:** `http://127.0.0.1:8501`

### Docker Build & Startup

```powershell
docker build -t yubiguard:latest .
docker run --rm -p 8000:8000 -p 8501:8501 yubiguard:latest
```

---

## FastAPI Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, loaded policy rules count, quick audit integrity status |
| `POST` | `/calls` | Ingest and audit a single conversation (`201` created, `409` duplicate, `422` invalid) |
| `POST` | `/calls/batch` | Ingest up to 500 calls with per-item failure/duplicate isolation |
| `GET` | `/calls` | Paginated call list (`limit`, `offset`, `decision`, `agent_id`, `min_risk`) |
| `GET` | `/calls/{call_id}` | Full call report, redacted transcript turns, findings, and risk breakdown |
| `GET` | `/findings` | Paginated policy findings (`severity`, `category`, `call_id`) |
| `GET` | `/analytics` | Aggregate metrics, severity/category distributions, recent flagged calls, risk trends |
| `GET` | `/audit/verify` | Full SHA-256 hash-chain and sequence-gap verification |
| `GET` | `/audit/events` | Paginated append-only audit ledger events |
| `POST` | `/demo/load` | Idempotently load curated synthetic demo dataset |
| `GET` | `/evaluation/synthetic` | Precision, recall, F1, and confusion matrix on synthetic labeled dataset |

---

## Running Tests, Evaluation & Benchmarks

### Automated Tests

```powershell
python -m pytest -v
```

Latest verified test run: **23 passed, 0 failed** across `tests/test_detector.py`, `tests/test_invariants.py`, `tests/test_audit.py`, `tests/test_api.py`, `tests/test_adversarial.py`, and `tests/test_evaluation.py`.

### Synthetic Dataset Evaluation

```powershell
python -c "import sys; sys.path.insert(0, 'src'); import json; from yubi_guard.evaluation import run_synthetic_evaluation; print(json.dumps(run_synthetic_evaluation().to_dict(), indent=2))"
```

Observed results on the **24-call labeled synthetic dataset** (strictly synthetic, not production accuracy):
- `TP=14, FP=0, TN=10, FN=0` (Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, Category Recall `1.0000`).

### Reproducible Benchmark (100,000-Call Mode)

```powershell
python scripts\run_benchmark.py --calls 100000 --ingest-calls 5000 --mode both --batch-size 500
```

Observed local run (`Windows 11`, `Python 3.13.2`, `16-core Intel64`):
- **Pure Engine (`100,000` synthetic calls, in-memory, zero database writes):** `18.4479 s` (`5,420.68 calls/sec`, mean latency `0.1566 ms`, p95 `0.1886 ms`, p99 `0.4304 ms`).
- **SQLite WAL Batch Ingestion (`5,000` synthetic calls, `batch_commit_size=500`):** `1.7123 s` (`2,920.04 calls/sec`, mean `0.3045 ms`, p95 `0.4112 ms`, p99 `1.3085 ms`, all `5,000` audit events verified valid, DB size `7.297 MB`). Note: the 5,000-call SQLite benchmark uses chunked 500-call transaction commits and omits storing transcript turn bodies (`transcript_json="[]"`).
- **Concurrent Single-Call HTTP API Load (`400` requests, 8 threads, 4-turn transcripts, per-call commits):** `3.0831 s` (`129.74 calls/sec`, `0` errors, mean `60.79 ms`, p50 `61.42 ms`, p95 `83.92 ms`, p99 `105.84 ms`, all `400` audit events verified valid).

---

## Example Call Audit Output

```json
{
  "call_id": "API-CALL-001",
  "risk": {
    "risk_score": 85.0,
    "decision": "critical_violation",
    "highest_severity": "critical",
    "explanation": "Heuristic risk score 85.00/100 across 1 finding(s) (highest severity: critical). Score is a deterministic rule-weighted heuristic, not a calibrated statistical probability."
  },
  "invariants_verified": true,
  "audit_event_id": "evt_...",
  "findings": [
    {
      "rule_id": "POL-CRED-001",
      "category": "credential_request",
      "severity": "critical",
      "turn_index": 0,
      "confidence": 0.95
    }
  ]
}
```

---

## Limitations & Security Considerations

- **Heuristic Coverage:** Deterministic regex + context windows can miss novel paraphrases, multi-hop implicit coercion, or ASR transcription errors.
- **Single-Node SQLite:** WAL mode supports high concurrent reads and serialized writes on one node, but multi-node distributed ingestion would require migrating to PostgreSQL/Kafka + external KMS-signed audit logs.
- **Security & Privacy:** Raw SSNs, card numbers, CVVs, passwords, and sensitive metadata fields are redacted before persistence and logging; transcripts are treated strictly as untrusted strings; SQLite triggers + SHA-256 chaining detect post-hoc ledger tampering.
