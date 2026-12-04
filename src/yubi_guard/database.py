"""SQLite persistence layer with WAL mode, transactions, indexes, and append-only audit log."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from yubi_guard.audit import (
    GENESIS_HASH,
    build_audit_payload,
    canonical_json,
    compute_event_hash,
    compute_transcript_hash,
    new_event_id,
    sha256_hex,
    verify_audit_chain,
)
from yubi_guard.models import (
    AnalyzedCall,
    AuditEventRecord,
    AuditVerificationResult,
    CallInput,
    DuplicateCallError,
    Finding,
    RiskAssessment,
    redact_sensitive_text,
    utc_now,
)


DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "yubiguard.db"

_SENSITIVE_METADATA_KEYS = frozenset(
    {
        "ssn",
        "social_security_number",
        "password",
        "pin",
        "cvv",
        "cvc",
        "otp",
        "card_number",
        "pan",
        "secret",
        "token",
        "api_key",
        "caller_ssn",
        "caller_phone",
        "caller_email",
        "dob",
    }
)


def sanitize_metadata_for_storage(metadata: dict[str, Any]) -> dict[str, Any]:
    """Strip or redact unnecessary PII/credential fields before persisting metadata."""
    cleaned: dict[str, Any] = {}
    for key, val in metadata.items():
        if str(key).strip().lower() in _SENSITIVE_METADATA_KEYS:
            cleaned[key] = "[REDACTED]"
        elif isinstance(val, str):
            cleaned[key] = redact_sensitive_text(val)
        else:
            cleaned[key] = val
    return cleaned


class Database:
    """Thread-safe SQLite store for calls, findings, and hash-chained audit events."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            isolation_level=None,  # Explicit transaction control
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK;")
                    except sqlite3.Error:
                        pass
                raise
            finally:
                conn.close()

    def initialize(self) -> None:
        """Create tables, indexes, and append-only audit triggers if missing."""
        with self._write_lock:
            conn = self._connect()
            try:
                conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS calls (
                    call_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    call_timestamp TEXT NOT NULL,
                    turn_count INTEGER NOT NULL,
                    risk_score REAL NOT NULL,
                    decision TEXT NOT NULL,
                    highest_severity TEXT,
                    finding_count INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    transcript_hash TEXT NOT NULL,
                    transcript_json TEXT NOT NULL,
                    risk_json TEXT NOT NULL,
                    audit_event_id TEXT NOT NULL,
                    audit_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS findings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL REFERENCES calls(call_id) ON DELETE CASCADE,
                    rule_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    speaker TEXT NOT NULL,
                    evidence_excerpt TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    context_flags_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    seq INTEGER PRIMARY KEY,
                    event_id TEXT UNIQUE NOT NULL,
                    event_type TEXT NOT NULL,
                    call_id TEXT,
                    payload_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_calls_agent_id ON calls(agent_id);
                CREATE INDEX IF NOT EXISTS idx_calls_decision ON calls(decision);
                CREATE INDEX IF NOT EXISTS idx_calls_timestamp ON calls(call_timestamp);
                CREATE INDEX IF NOT EXISTS idx_calls_risk_score ON calls(risk_score);

                CREATE INDEX IF NOT EXISTS idx_findings_call_id ON findings(call_id);
                CREATE INDEX IF NOT EXISTS idx_findings_severity ON findings(severity);
                CREATE INDEX IF NOT EXISTS idx_findings_category ON findings(category);

                CREATE INDEX IF NOT EXISTS idx_audit_call_id ON audit_events(call_id);

                CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_update
                BEFORE UPDATE ON audit_events
                BEGIN
                    SELECT RAISE(ABORT, 'audit_events is append-only: UPDATE prohibited');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_delete
                BEFORE DELETE ON audit_events
                BEGIN
                    SELECT RAISE(ABORT, 'audit_events is append-only: DELETE prohibited');
                END;
                """
                )
            finally:
                conn.close()

    def _append_audit_event_in_tx(
        self,
        conn: sqlite3.Connection,
        event_type: str,
        call_id: Optional[str],
        payload: dict[str, Any],
        created_at_iso: str,
    ) -> tuple[str, str]:
        row = conn.execute(
            "SELECT seq, event_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        if row is None:
            next_seq = 1
            prev_hash = GENESIS_HASH
        else:
            next_seq = int(row["seq"]) + 1
            prev_hash = str(row["event_hash"])

        event_id = new_event_id()
        payload_json = canonical_json(payload)
        payload_hash = sha256_hex(payload_json)
        event_hash = compute_event_hash(
            seq=next_seq,
            event_id=event_id,
            event_type=event_type,
            call_id=call_id,
            payload_hash=payload_hash,
            prev_hash=prev_hash,
            created_at_iso=created_at_iso,
        )

        conn.execute(
            """
            INSERT INTO audit_events (
                seq, event_id, event_type, call_id, payload_hash,
                payload_json, prev_hash, event_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                next_seq,
                event_id,
                event_type,
                call_id,
                payload_hash,
                payload_json,
                prev_hash,
                event_hash,
                created_at_iso,
            ),
        )
        return event_id, event_hash

    def persist_analyzed_call(
        self,
        call: CallInput,
        findings: list[Finding],
        risk: RiskAssessment,
    ) -> AnalyzedCall:
        """Persist call, findings, and chained audit event in one atomic transaction."""
        now = utc_now()
        now_iso = now.isoformat()
        transcript_hash = compute_transcript_hash(call)
        clean_metadata = sanitize_metadata_for_storage(call.metadata)
        redacted_turns = [
            {
                "turn_index": t.turn_index,
                "speaker": t.speaker.value,
                "text": redact_sensitive_text(t.text),
                "timestamp_offset_sec": t.timestamp_offset_sec,
            }
            for t in sorted(call.turns, key=lambda x: x.turn_index)
        ]

        with self.write_transaction() as conn:
            existing = conn.execute(
                "SELECT 1 FROM calls WHERE call_id = ?", (call.call_id,)
            ).fetchone()
            if existing is not None:
                raise DuplicateCallError(
                    f"Call ID '{call.call_id}' has already been audited."
                )

            audit_payload = build_audit_payload(
                call_id=call.call_id,
                agent_id=call.agent_id,
                decision=risk.decision,
                risk_score=risk.risk_score,
                finding_count=len(findings),
                transcript_hash=transcript_hash,
                timestamp=call.timestamp,
            )
            event_id, event_hash = self._append_audit_event_in_tx(
                conn=conn,
                event_type="CALL_AUDITED",
                call_id=call.call_id,
                payload=audit_payload,
                created_at_iso=now_iso,
            )

            try:
                conn.execute(
                    """
                    INSERT INTO calls (
                        call_id, agent_id, call_timestamp, turn_count, risk_score,
                        decision, highest_severity, finding_count, metadata_json,
                        transcript_hash, transcript_json, risk_json,
                        audit_event_id, audit_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        call.call_id,
                        call.agent_id,
                        call.timestamp.isoformat(),
                        len(call.turns),
                        risk.risk_score,
                        risk.decision.value,
                        risk.highest_severity.value if risk.highest_severity else None,
                        len(findings),
                        canonical_json(clean_metadata),
                        transcript_hash,
                        canonical_json(redacted_turns),
                        risk.model_dump_json(),
                        event_id,
                        event_hash,
                        now_iso,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateCallError(
                    f"Call ID '{call.call_id}' already exists."
                ) from exc

            if findings:
                conn.executemany(
                    """
                    INSERT INTO findings (
                        call_id, rule_id, category, severity, turn_index,
                        speaker, evidence_excerpt, explanation, confidence,
                        context_flags_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            call.call_id,
                            f.rule_id,
                            f.category,
                            f.severity.value,
                            f.turn_index,
                            f.speaker.value,
                            f.evidence_excerpt,
                            f.explanation,
                            f.confidence,
                            canonical_json(f.context_flags),
                            now_iso,
                        )
                        for f in findings
                    ],
                )

        return AnalyzedCall(
            call_id=call.call_id,
            agent_id=call.agent_id,
            timestamp=call.timestamp,
            turn_count=len(call.turns),
            metadata=clean_metadata,
            findings=findings,
            risk=risk,
            invariants_verified=True,
            audit_event_id=event_id,
            audit_hash=event_hash,
            transcript_hash=transcript_hash,
            created_at=now,
        )

    def get_call(self, call_id: str) -> Optional[dict[str, Any]]:
        """Retrieve a single audited call with its findings and redacted transcript."""
        with self.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM calls WHERE call_id = ?", (call_id,)
            ).fetchone()
            if row is None:
                return None

            finding_rows = conn.execute(
                "SELECT * FROM findings WHERE call_id = ? ORDER BY turn_index ASC, id ASC",
                (call_id,),
            ).fetchall()

            return {
                "call_id": row["call_id"],
                "agent_id": row["agent_id"],
                "timestamp": row["call_timestamp"],
                "turn_count": row["turn_count"],
                "risk_score": row["risk_score"],
                "decision": row["decision"],
                "highest_severity": row["highest_severity"],
                "finding_count": row["finding_count"],
                "metadata": json.loads(row["metadata_json"]),
                "transcript_hash": row["transcript_hash"],
                "turns": json.loads(row["transcript_json"]),
                "risk": json.loads(row["risk_json"]),
                "audit_event_id": row["audit_event_id"],
                "audit_hash": row["audit_hash"],
                "created_at": row["created_at"],
                "findings": [
                    {
                        "id": f["id"],
                        "call_id": f["call_id"],
                        "rule_id": f["rule_id"],
                        "category": f["category"],
                        "severity": f["severity"],
                        "turn_index": f["turn_index"],
                        "speaker": f["speaker"],
                        "evidence_excerpt": f["evidence_excerpt"],
                        "explanation": f["explanation"],
                        "confidence": f["confidence"],
                        "context_flags": json.loads(f["context_flags_json"]),
                        "created_at": f["created_at"],
                    }
                    for f in finding_rows
                ],
            }

    def list_calls(
        self,
        limit: int = 50,
        offset: int = 0,
        decision: Optional[str] = None,
        agent_id: Optional[str] = None,
        min_risk: Optional[float] = None,
    ) -> dict[str, Any]:
        """List audited calls with pagination and optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if decision:
            clauses.append("decision = ?")
            params.append(decision)
        if agent_id:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        if min_risk is not None:
            clauses.append("risk_score >= ?")
            params.append(min_risk)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.read_connection() as conn:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM calls {where_sql}", params
                ).fetchone()["cnt"]
            )
            rows = conn.execute(
                f"""
                SELECT call_id, agent_id, call_timestamp, turn_count, risk_score,
                       decision, highest_severity, finding_count, audit_event_id,
                       audit_hash, created_at
                FROM calls
                {where_sql}
                ORDER BY created_at DESC, call_timestamp DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

            return {
                "total": total,
                "limit": limit,
                "offset": offset,
                "items": [
                    {
                        "call_id": r["call_id"],
                        "agent_id": r["agent_id"],
                        "timestamp": r["call_timestamp"],
                        "turn_count": r["turn_count"],
                        "risk_score": r["risk_score"],
                        "decision": r["decision"],
                        "highest_severity": r["highest_severity"],
                        "finding_count": r["finding_count"],
                        "audit_event_id": r["audit_event_id"],
                        "audit_hash": r["audit_hash"],
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ],
            }

    def list_findings(
        self,
        limit: int = 50,
        offset: int = 0,
        severity: Optional[str] = None,
        category: Optional[str] = None,
        call_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """List findings with pagination and optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if call_id:
            clauses.append("call_id = ?")
            params.append(call_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.read_connection() as conn:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM findings {where_sql}", params
                ).fetchone()["cnt"]
            )
            rows = conn.execute(
                f"""
                SELECT id, call_id, rule_id, category, severity, turn_index,
                       speaker, evidence_excerpt, explanation, confidence,
                       context_flags_json, created_at
                FROM findings
                {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

            return {
                "total": total,
                "limit": limit,
                "offset": offset,
                "items": [
                    {
                        "id": r["id"],
                        "call_id": r["call_id"],
                        "rule_id": r["rule_id"],
                        "category": r["category"],
                        "severity": r["severity"],
                        "turn_index": r["turn_index"],
                        "speaker": r["speaker"],
                        "evidence_excerpt": r["evidence_excerpt"],
                        "explanation": r["explanation"],
                        "confidence": r["confidence"],
                        "context_flags": json.loads(r["context_flags_json"]),
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ],
            }

    def get_analytics(self) -> dict[str, Any]:
        """Compute aggregate dashboard & monitoring analytics from SQLite."""
        with self.read_connection() as conn:
            summary = conn.execute(
                """
                SELECT COUNT(*) AS total_calls,
                       COALESCE(AVG(risk_score), 0.0) AS avg_risk_score,
                       COALESCE(MAX(risk_score), 0.0) AS max_risk_score,
                       COALESCE(SUM(finding_count), 0) AS total_findings
                FROM calls
                """
            ).fetchone()

            decision_rows = conn.execute(
                "SELECT decision, COUNT(*) AS cnt FROM calls GROUP BY decision"
            ).fetchall()
            decisions = {r["decision"]: int(r["cnt"]) for r in decision_rows}

            severity_rows = conn.execute(
                "SELECT severity, COUNT(*) AS cnt FROM findings GROUP BY severity"
            ).fetchall()
            severities = {r["severity"]: int(r["cnt"]) for r in severity_rows}

            category_rows = conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM findings GROUP BY category ORDER BY cnt DESC"
            ).fetchall()
            categories = {r["category"]: int(r["cnt"]) for r in category_rows}

            recent_flagged = conn.execute(
                """
                SELECT call_id, agent_id, call_timestamp, risk_score, decision,
                       highest_severity, finding_count, created_at
                FROM calls
                WHERE decision != 'safe'
                ORDER BY risk_score DESC, created_at DESC
                LIMIT 20
                """
            ).fetchall()

            trend_rows = conn.execute(
                """
                SELECT call_id, call_timestamp, risk_score, decision, finding_count
                FROM (
                    SELECT call_id, call_timestamp, risk_score, decision, finding_count, created_at
                    FROM calls
                    ORDER BY call_timestamp DESC, created_at DESC
                    LIMIT 200
                )
                ORDER BY call_timestamp ASC, created_at ASC
                """
            ).fetchall()

            return {
                "total_calls": int(summary["total_calls"]),
                "avg_risk_score": round(float(summary["avg_risk_score"]), 2),
                "max_risk_score": round(float(summary["max_risk_score"]), 2),
                "total_findings": int(summary["total_findings"]),
                "decisions": decisions,
                "violations_by_severity": severities,
                "category_distribution": categories,
                "recent_flagged_calls": [
                    {
                        "call_id": r["call_id"],
                        "agent_id": r["agent_id"],
                        "timestamp": r["call_timestamp"],
                        "risk_score": r["risk_score"],
                        "decision": r["decision"],
                        "highest_severity": r["highest_severity"],
                        "finding_count": r["finding_count"],
                    }
                    for r in recent_flagged
                ],
                "risk_trends": [
                    {
                        "call_id": r["call_id"],
                        "timestamp": r["call_timestamp"],
                        "risk_score": r["risk_score"],
                        "decision": r["decision"],
                        "finding_count": r["finding_count"],
                    }
                    for r in trend_rows
                ],
            }

    def list_audit_events(self, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        """List append-only audit events."""
        with self.read_connection() as conn:
            total = int(
                conn.execute("SELECT COUNT(*) AS cnt FROM audit_events").fetchone()["cnt"]
            )
            rows = conn.execute(
                """
                SELECT seq, event_id, event_type, call_id, payload_hash,
                       prev_hash, event_hash, created_at
                FROM audit_events
                ORDER BY seq DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
            return {
                "total": total,
                "limit": limit,
                "offset": offset,
                "items": [
                    AuditEventRecord(
                        seq=r["seq"],
                        event_id=r["event_id"],
                        event_type=r["event_type"],
                        call_id=r["call_id"],
                        payload_hash=r["payload_hash"],
                        prev_hash=r["prev_hash"],
                        event_hash=r["event_hash"],
                        created_at=r["created_at"],
                    ).model_dump(mode="json")
                    for r in rows
                ],
            }

    def verify_audit_integrity(self) -> AuditVerificationResult:
        """Run full cryptographic SHA-256 chain verification."""
        with self.read_connection() as conn:
            return verify_audit_chain(conn)
