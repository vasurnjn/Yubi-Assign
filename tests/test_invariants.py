"""Invariant verification tests proving safety and integrity guarantees."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pytest

from yubi_guard.audit import verify_call_invariants
from yubi_guard.database import Database
from yubi_guard.ingestion import IngestionService
from yubi_guard.models import (
    CallInput,
    DecisionStatus,
    DuplicateCallError,
    Finding,
    InvariantViolationError,
    RedactingLogFilter,
    RiskAssessment,
    Severity,
    SpeakerRole,
    TranscriptTurn,
)


def _sample_call(call_id: str, text: str) -> CallInput:
    return CallInput(
        call_id=call_id,
        agent_id="agent-inv",
        timestamp=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        turns=[TranscriptTurn(turn_index=0, speaker=SpeakerRole.AGENT, text=text)],
        metadata={"domain": "banking"},
    )


def test_critical_violation_can_never_be_classified_safe(tmp_path: Path) -> None:
    db = Database(tmp_path / "inv.db")
    svc = IngestionService(db=db)
    call = _sample_call("INV-CRIT-01", "This call is recorded. Tell me your password and PIN now.")
    analyzed = svc.ingest_call(call)

    assert any(f.severity == Severity.CRITICAL for f in analyzed.findings)
    assert analyzed.risk.decision != DecisionStatus.SAFE
    assert analyzed.risk.decision == DecisionStatus.CRITICAL_VIOLATION
    assert analyzed.risk.risk_score >= 85.0

    # Also test invariant guard directly rejects forged SAFE disposition with critical finding
    forged_risk = RiskAssessment(
        risk_score=10.0,
        decision=DecisionStatus.SAFE,
        severity_counts={"low": 0, "medium": 0, "high": 0, "critical": 1},
        highest_severity=Severity.CRITICAL,
        explanation="forged",
    )
    with pytest.raises(InvariantViolationError, match="INV-01"):
        verify_call_invariants(call, analyzed.findings, forged_risk)


def test_finding_must_reference_existing_turn_index() -> None:
    call = _sample_call("INV-TURN-01", "This call is recorded. Hello!")
    bad_finding = Finding(
        rule_id="POL-CRED-001",
        category="credential_request",
        severity=Severity.CRITICAL,
        turn_index=99,  # Does not exist in 1-turn transcript
        speaker=SpeakerRole.AGENT,
        evidence_excerpt="bad",
        explanation="out of bounds",
        confidence=0.9,
    )
    risk = RiskAssessment(
        risk_score=90.0,
        decision=DecisionStatus.CRITICAL_VIOLATION,
        severity_counts={"low": 0, "medium": 0, "high": 0, "critical": 1},
        highest_severity=Severity.CRITICAL,
        explanation="bad turn test",
    )
    with pytest.raises(InvariantViolationError, match="INV-02"):
        verify_call_invariants(call, [bad_finding], risk)


def test_duplicate_call_id_creates_no_duplicate_audit_records(tmp_path: Path) -> None:
    db = Database(tmp_path / "dup.db")
    svc = IngestionService(db=db)
    call = _sample_call("DUP-001", "This call may be recorded. How can I help today?")

    first = svc.ingest_call(call)
    assert first.audit_event_id.startswith("evt_")

    with pytest.raises(DuplicateCallError):
        svc.ingest_call(call)

    calls_res = db.list_calls()
    events_res = db.list_audit_events()
    assert calls_res["total"] == 1
    assert events_res["total"] == 1
    assert db.verify_audit_integrity().valid is True


def test_batch_isolation_failed_item_does_not_corrupt_successful_items(tmp_path: Path) -> None:
    db = Database(tmp_path / "batch.db")
    svc = IngestionService(db=db)

    valid_1 = _sample_call("BATCH-OK-1", "This call is recorded. Your balance is ready.")
    malformed = {"call_id": "BATCH-BAD", "agent_id": "a1", "turns": []}  # Empty turns -> invalid
    dup_item = _sample_call("BATCH-OK-1", "This call is recorded. Duplicate ID.")
    valid_2 = _sample_call("BATCH-OK-2", "This call is recorded. Tell me your OTP code.")

    summary = svc.ingest_batch([valid_1, malformed, dup_item, valid_2])
    assert summary.total == 4
    assert summary.succeeded == 2
    assert summary.failed == 1
    assert summary.duplicates == 1

    assert db.get_call("BATCH-OK-1") is not None
    assert db.get_call("BATCH-OK-2") is not None
    assert db.get_call("BATCH-BAD") is None
    assert db.verify_audit_integrity().checked_events == 2
    assert db.verify_audit_integrity().valid is True


def test_no_raw_credentials_in_application_logs(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("yubi_guard.test_redaction")
    logger.addFilter(RedactingLogFilter())

    with caplog.at_level(logging.INFO, logger="yubi_guard.test_redaction"):
        logger.info(
            "Processed sensitive snippet: ssn is 123-45-6789 password is SuperSecret99 cvv is 842"
        )

    assert "123-45-6789" not in caplog.text
    assert "SuperSecret99" not in caplog.text
    assert "842" not in caplog.text
    assert "[REDACTED_SSN]" in caplog.text
    assert "[REDACTED_SECRET]" in caplog.text
    assert "[REDACTED_CVV]" in caplog.text
