**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Vasu Ranjan  
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE2257  
**GitHub Repository Link:** https://github.com/vasurnjn/Yubi-Assign  
**Target Commit Hash:** 06ac619596ea8faefb2a2a2f009a78d77832afd2  

## 1. Problem Definition
Autonomous voice agents operating in regulated domains (banking, healthcare, insurance) risk violating compliance and security policies—soliciting credentials, leaking PII, making unauthorized commitments, failing to refuse prohibited requests, coercing users, or omitting mandatory disclosures. At 100,000 calls/day (~1.16 calls/sec average), teams require an offline, deterministic, low-latency auditing layer that preserves tamper-evident evidence and enforces hard safety invariants without relying on external LLM APIs.

## 2. Solution Approach
**Use Case:** Post-call or near-real-time compliance auditing of voice-agent transcripts.  
**Step-by-Step User Flow:** (1) Platform submits a single call (`POST /calls`) or batch (`POST /calls/batch`); (2) Pydantic validates UTC timestamps, speaker roles, and turn indices; (3) `SafetyDetector` evaluates pre-compiled policies; (4) `RiskScorer` assigns an explainable 0–100 heuristic score and disposition; (5) Invariant checks verify safety guarantees; (6) `Database` atomically persists redacted records and appends a SHA-256 hash-chained `audit_events` row; (7) Compliance reviewers inspect flagged calls and audit integrity via the Streamlit dashboard or REST API.  
**Trade-Offs:** Deterministic rule heuristics prioritize auditability, speed, and zero cloud cost over semantic generalization to novel paraphrases.

## 3. User Interface Design
The Streamlit console (`src/yubi_guard/dashboard.py`) connects to FastAPI (`http://127.0.0.1:8000`) and presents four views: (1) **Overview** (KPI metrics, severity/category Altair charts, risk trend, flagged calls table); (2) **Call Inspector** (turn-by-turn redacted transcript highlighting flagged turns, findings table, score breakdown); (3) **Audit Ledger** (SHA-256 verification status, head hash, paginated events); (4) **Evaluation & Live Test** (synthetic precision/recall/F1 metrics plus interactive single-call test).

## 4. System Architecture & Technical Approach
YubiGuard separates `policy_engine.py`, `detector.py`, `risk.py`, `ingestion.py`, `audit.py`, `database.py`, `api.py`, and `dashboard.py`. Transcripts are treated strictly as untrusted data. Text undergoes NFKC normalization, zero-width stripping, and secondary deobfuscation (confusable mapping, spaced-letter collapse, mixed-token leetspeak) before scanning pre-compiled `re.Pattern` rules from `config/policies.json`. Context filters suppress false positives from clause-scoped negations (excluding double negation), quotes, hypothetical warnings, safe refusals, and self-service keypad prompts while tracking user triggers for `policy_refusal_failure`.

**Risk Formulation:** For findings $F$, each hit contributes $c_i = w_i \cdot m_{\text{sev}} \cdot \text{strength}_i \cdot 0.5^{k_i}$ (exponential decay on repeated same-rule hits $k_i \ge 0$), bounded by severity floors (Critical $\ge 85$, High $\ge 60$) and capped at $100.0$. This is a deterministic heuristic triage score, not a calibrated probability.  
**Audit Chain:** Each `audit_events` row links via $\text{hash}_n = \text{SHA256}(\text{seq}_n \parallel \text{event\_id} \parallel \text{type} \parallel \text{call\_id} \parallel \text{SHA256}(\text{payload}) \parallel \text{hash}_{n-1} \parallel \text{ts})$.

## 5. Invariants, Concurrency & Edge Conditions
Seven explicit invariants are enforced: (`INV-01`) critical findings never classify `safe`; (`INV-02`) every finding references a valid `turn_index`; (`INV-03`) duplicate `call_id` raises `409 Conflict` without duplicate audit events; (`INV-04`) batch items commit independently so failures never corrupt valid items; (`INV-05`) raw SSNs, PANs, CVVs, and secrets are redacted from logs, excerpts, and stored transcripts; (`INV-06`) every audit row holds a traceable `evt_*` ID; (`INV-07`) empty/malformed payloads fail with `422`. Concurrency uses SQLite WAL mode, `busy_timeout=15000`, `threading.RLock`, and `BEGIN IMMEDIATE`, verified by 8-thread concurrent ingestion tests.

## 6. Empirical Benchmarks & Performance Metrics
Measured locally on **Windows 11, Python 3.13.2, 16-core Intel64** (`scripts/run_benchmark.py`, synthetic 3-turn transcripts):
- **Pure Engine (100,000 calls, in-memory, zero DB writes):** `18.4479 s`, **`5,420.68 calls/sec`**, p50 `0.1408 ms`, p95 `0.1886 ms`, p99 `0.4304 ms`.
- **SQLite WAL Batch (5,000 calls, 500-call commits, `transcript_json="[]"`):** `1.7123 s`, **`2,920.04 calls/sec`**, p95 `0.4112 ms`, p99 `1.3085 ms`, 5,000 events verified (`7.297 MB`).
- **Concurrent API Load (400 4-turn `POST /calls`, 8 threads, per-call commits):** `3.0831 s`, **`129.74 calls/sec`**, `0` errors, p50 `61.42 ms`, p99 `105.84 ms`, 400 events verified.
- **Synthetic Evaluation (24 labeled calls):** Precision `1.0000`, Recall `1.0000`, F1 `1.0000` (`TP=14, FP=0, TN=10, FN=0`; strictly synthetic, not production accuracy).
- **Test Suite:** `23/23` pytest tests passing.

## 7. Trade-Off Analysis & Scalability Limits
At 10× scale (1,000,000 calls/day, ~11.6 avg calls/sec), single-node SQLite write serialization (`BEGIN IMMEDIATE`) and linear full-chain `audit_events` verification become bottlenecks. Remediation: partition ingestion into PostgreSQL or Kafka workers, emit periodic Merkle-root checkpoints over audit segments instead of full-table scans, and optionally pair the deterministic pre-filter with an async local semantic classifier for paraphrased violations.

## 8. AI Assistance Audit Log
**Tools Used:** Antigravity and ChatGPT (for initial requirements breakdown and architecture checklist).  
**Observed Generated Mistake & Fix:** During initial `pytest` execution, `Database.initialize()` failed on collection with `sqlite3.OperationalError: cannot commit - no transaction is active`. Antigravity wrapped `conn.executescript(...)` inside `with self.write_transaction()`, overlooking that `sqlite3.Connection.executescript()` issues an implicit `COMMIT` before DDL statements, leaving no active transaction on exit. Fixed by acquiring `self._write_lock` directly in `initialize()` with `try/finally: conn.close()` and guarding `write_transaction()` with `if conn.in_transaction:`; verified all tests pass afterward (now 23 tests).
