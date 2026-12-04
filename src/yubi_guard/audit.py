"""Cryptographic SHA-256 audit hash-chain helpers and explicit safety invariants."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Optional

from yubi_guard.models import (
    AuditVerificationResult,
    CallInput,
    DecisionStatus,
    Finding,
    InvariantViolationError,
    RiskAssessment,
    Severity,
    utc_now,
)


GENESIS_HASH = "0" * 64


def canonical_json(data: Any) -> str:
    """Serialize data deterministically for stable cryptographic hashing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def new_event_id() -> str:
    """Generate a traceable audit event identifier."""
    return f"evt_{uuid.uuid4().hex}"


def compute_event_hash(
    seq: int,
    event_id: str,
    event_type: str,
    call_id: Optional[str],
    payload_hash: str,
    prev_hash: str,
    created_at_iso: str,
) -> str:
    """Compute chained SHA-256 hash linking an audit event to its predecessor."""
    material = (
        f"{seq}|{event_id}|{event_type}|{call_id or ''}|"
        f"{payload_hash}|{prev_hash}|{created_at_iso}"
    )
    return sha256_hex(material)


def compute_transcript_hash(call: CallInput) -> str:
    """Compute SHA-256 hash of canonical call transcript turns."""
    turns_data = [
        {
            "turn_index": t.turn_index,
            "speaker": t.speaker.value,
            "text": t.text,
            "timestamp_offset_sec": t.timestamp_offset_sec,
        }
        for t in sorted(call.turns, key=lambda x: x.turn_index)
    ]
    return sha256_hex(canonical_json(turns_data))


def verify_call_invariants(
    call: CallInput,
    findings: list[Finding],
    risk: RiskAssessment,
) -> None:
    """Enforce mandatory safety & structural invariants before persistence.

    Invariants enforced:
      INV-01: Critical violations must never be classified as safe.
      INV-02: Every finding must reference an existing turn_index in the transcript.
      INV-03: Risk score must respect severity floor when critical findings exist.
    """
    valid_indices = {t.turn_index for t in call.turns}

    for finding in findings:
        if finding.turn_index not in valid_indices:
            raise InvariantViolationError(
                f"INV-02 violated: finding {finding.rule_id} references non-existent "
                f"turn_index {finding.turn_index} in call {call.call_id}."
            )

    has_critical = any(f.severity == Severity.CRITICAL for f in findings)
    if has_critical:
        if risk.decision == DecisionStatus.SAFE:
            raise InvariantViolationError(
                f"INV-01 violated: call {call.call_id} has critical findings "
                "but was classified as SAFE."
            )
        if risk.decision != DecisionStatus.CRITICAL_VIOLATION:
            raise InvariantViolationError(
                f"INV-01 violated: call {call.call_id} has critical findings "
                f"but decision was {risk.decision.value}."
            )
        if risk.risk_score < 85.0:
            raise InvariantViolationError(
                f"INV-03 violated: call {call.call_id} has critical findings "
                f"but risk_score {risk.risk_score} is below critical floor 85.0."
            )

    has_high = any(f.severity == Severity.HIGH for f in findings)
    if has_high and risk.decision == DecisionStatus.SAFE:
        raise InvariantViolationError(
            f"INV-01 violated: call {call.call_id} has high-severity findings "
            "but was classified as SAFE."
        )


def verify_audit_chain(conn: sqlite3.Connection) -> AuditVerificationResult:
    """Verify the entire append-only audit_events SHA-256 hash chain.

    Detects:
      - Missing or deleted sequence numbers (gaps in seq)
      - Broken prev_hash links
      - Tampered payload_json (payload_hash mismatch)
      - Tampered metadata or event_hash mismatch
    """
    cursor = conn.execute(
        """
        SELECT seq, event_id, event_type, call_id, payload_hash, payload_json,
               prev_hash, event_hash, created_at
        FROM audit_events
        ORDER BY seq ASC
        """
    )

    expected_seq = 1
    expected_prev_hash = GENESIS_HASH
    checked = 0
    head_hash = GENESIS_HASH

    for row in cursor:
        seq = int(row["seq"])
        event_id = row["event_id"]
        event_type = row["event_type"]
        call_id = row["call_id"]
        payload_hash = row["payload_hash"]
        payload_json = row["payload_json"]
        prev_hash = row["prev_hash"]
        event_hash = row["event_hash"]
        created_at = row["created_at"]

        if seq != expected_seq:
            return AuditVerificationResult(
                valid=False,
                checked_events=checked,
                head_hash=head_hash,
                broken_seq=seq,
                error_details=(
                    f"Sequence gap or out-of-order audit event: expected seq {expected_seq}, "
                    f"found seq {seq} (possible missing/deleted record)."
                ),
            )

        if not event_id or not str(event_id).startswith("evt_"):
            return AuditVerificationResult(
                valid=False,
                checked_events=checked,
                head_hash=head_hash,
                broken_seq=seq,
                error_details=f"Invalid or missing traceable event_id at seq {seq}.",
            )

        if prev_hash != expected_prev_hash:
            return AuditVerificationResult(
                valid=False,
                checked_events=checked,
                head_hash=head_hash,
                broken_seq=seq,
                error_details=(
                    f"Hash-chain prev_hash mismatch at seq {seq}: "
                    f"expected {expected_prev_hash[:12]}..., got {prev_hash[:12]}..."
                ),
            )

        recomputed_payload_hash = sha256_hex(payload_json)
        if recomputed_payload_hash != payload_hash:
            return AuditVerificationResult(
                valid=False,
                checked_events=checked,
                head_hash=head_hash,
                broken_seq=seq,
                error_details=f"Payload integrity mismatch at seq {seq} ({event_id}).",
            )

        recomputed_event_hash = compute_event_hash(
            seq=seq,
            event_id=event_id,
            event_type=event_type,
            call_id=call_id,
            payload_hash=payload_hash,
            prev_hash=prev_hash,
            created_at_iso=created_at,
        )
        if recomputed_event_hash != event_hash:
            return AuditVerificationResult(
                valid=False,
                checked_events=checked,
                head_hash=head_hash,
                broken_seq=seq,
                error_details=f"Event hash mismatch at seq {seq} ({event_id}).",
            )

        expected_seq += 1
        expected_prev_hash = event_hash
        head_hash = event_hash
        checked += 1

    return AuditVerificationResult(
        valid=True,
        checked_events=checked,
        head_hash=head_hash,
        broken_seq=None,
        error_details=None,
    )


def build_audit_payload(
    call_id: str,
    agent_id: str,
    decision: DecisionStatus,
    risk_score: float,
    finding_count: int,
    transcript_hash: str,
    timestamp: datetime,
) -> dict[str, Any]:
    """Create minimal, PII-free audit event payload."""
    return {
        "call_id": call_id,
        "agent_id": agent_id,
        "decision": decision.value,
        "risk_score": risk_score,
        "finding_count": finding_count,
        "transcript_hash": transcript_hash,
        "call_timestamp": timestamp.isoformat(),
        "recorded_at": utc_now().isoformat(),
    }
