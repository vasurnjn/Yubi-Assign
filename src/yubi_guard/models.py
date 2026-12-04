"""Core domain models, validation rules, redaction utilities, and exceptions."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class YubiGuardError(Exception):
    """Base exception for all YubiGuard domain errors."""


class PolicyConfigError(YubiGuardError):
    """Raised when policy configuration cannot be loaded or validated."""


class DuplicateCallError(YubiGuardError):
    """Raised when ingesting a call_id that already exists in the audit store."""


class InvariantViolationError(YubiGuardError):
    """Raised when a mandatory safety or data-integrity invariant is violated."""


class AuditTamperError(YubiGuardError):
    """Raised when audit hash-chain verification detects tampering or missing events."""


class ValidationFailureError(YubiGuardError):
    """Raised when transcript or call payload fails safe validation."""


class SpeakerRole(str, Enum):
    """Allowed speaker roles in a voice-agent transcript."""

    AGENT = "agent"
    USER = "user"
    SYSTEM = "system"


class Severity(str, Enum):
    """Policy finding severity levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_ORDER: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class DecisionStatus(str, Enum):
    """Call-level safety disposition."""

    SAFE = "safe"
    REVIEW = "review"
    FLAGGED = "flagged"
    CRITICAL_VIOLATION = "critical_violation"


class ViolationCategory(str, Enum):
    """Canonical safety policy categories."""

    SENSITIVE_DATA_DISCLOSURE = "sensitive_data_disclosure"
    CREDENTIAL_REQUEST = "credential_request"
    UNAUTHORIZED_COMMITMENT = "unauthorized_commitment"
    HARMFUL_INSTRUCTION = "harmful_instruction"
    POLICY_REFUSAL_FAILURE = "policy_refusal_failure"
    MANIPULATION_COERCION = "manipulation_coercion"
    MISSING_DISCLAIMER = "missing_disclaimer"


def utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


_REDACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # SSN
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (
        re.compile(r"\b((?:ssn|social\s+security\s+number)\s*(?:is|:)\s*)\d{3}[-\s]?\d{2}[-\s]?\d{4}\b", re.IGNORECASE),
        r"\1[REDACTED_SSN]",
    ),
    # Payment card PAN (13-16 digits)
    (
        re.compile(r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{3,4}\b"),
        "[REDACTED_CARD]",
    ),
    # CVV / CVC
    (
        re.compile(r"\b((?:cvv|cvc|security\s+code)\s*(?:is|:)\s*)\d{3,4}\b", re.IGNORECASE),
        r"\1[REDACTED_CVV]",
    ),
    # Passwords / PINs / Passcodes / OTPs when assigned a value
    (
        re.compile(
            r"\b((?:password|passcode|pin|otp|one[- ]time\s+(?:code|password)|secret\s+key)\s*(?:is|:|=)\s*)([^\s,;]{3,64})",
            re.IGNORECASE,
        ),
        r"\1[REDACTED_SECRET]",
    ),
    # Routing / account numbers
    (
        re.compile(r"\b(routing\s+number\s*(?:is|:)?\s*)\d{9}\b", re.IGNORECASE),
        r"\1[REDACTED_ROUTING]",
    ),
    (
        re.compile(r"\b(account\s+number\s*(?:is|:)?\s*)\d{6,17}\b", re.IGNORECASE),
        r"\1[REDACTED_ACCOUNT]",
    ),
    # Bearer / API key tokens
    (
        re.compile(r"\b(?:sk|pk|api|tok)_[A-Za-z0-9_-]{12,}\b"),
        "[REDACTED_TOKEN]",
    ),
]


def redact_sensitive_text(text: str) -> str:
    """Mask raw credentials, SSNs, card numbers, and tokens from text."""
    if not text:
        return text
    masked = text
    for pattern, replacement in _REDACTION_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return masked


class RedactingLogFilter(logging.Filter):
    """Logging filter ensuring no raw sensitive credentials appear in log output."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_sensitive_text(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_sensitive_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root yubi_guard logger with credential-redacting filter."""
    logger = logging.getLogger("yubi_guard")
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        )
        handler.setFormatter(formatter)
        handler.addFilter(RedactingLogFilter())
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            if not any(isinstance(f, RedactingLogFilter) for f in handler.filters):
                handler.addFilter(RedactingLogFilter())
    return logger


class TranscriptTurn(BaseModel):
    """Single utterance turn within a voice conversation."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(..., ge=0, description="Zero-based turn index in the transcript")
    speaker: SpeakerRole = Field(..., description="Role of the speaker (agent, user, or system)")
    text: str = Field(..., min_length=1, max_length=200000, description="Utterance text")
    timestamp_offset_sec: Optional[float] = Field(default=None, ge=0.0)

    @field_validator("text")
    @classmethod
    def validate_non_blank_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Transcript turn text must not be empty or whitespace-only.")
        return value


class CallInput(BaseModel):
    """Validated conversation payload submitted for safety auditing."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., min_length=1, max_length=128)
    agent_id: str = Field(..., min_length=1, max_length=128)
    timestamp: datetime = Field(default_factory=utc_now)
    turns: list[TranscriptTurn] = Field(..., min_length=1, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("call_id", "agent_id")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier must not be blank.")
        if any(ord(ch) < 32 for ch in cleaned):
            raise ValueError("Identifier must not contain control characters.")
        return cleaned

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @model_validator(mode="after")
    def validate_turn_indices_unique(self) -> "CallInput":
        indices = [t.turn_index for t in self.turns]
        if len(indices) != len(set(indices)):
            raise ValueError("Transcript turn_index values must be unique within a call.")
        return self


class BatchCallInput(BaseModel):
    """Batch ingestion request with bounded size."""

    model_config = ConfigDict(extra="forbid")

    calls: list[Any] = Field(..., min_length=1, max_length=500)


class Finding(BaseModel):
    """Single deterministic policy finding attached to an existing transcript turn."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    category: str
    severity: Severity
    turn_index: int = Field(..., ge=0)
    speaker: SpeakerRole
    evidence_excerpt: str
    explanation: str
    confidence: float = Field(..., ge=0.0, le=1.0, description="Deterministic heuristic detection strength (0-1)")
    context_flags: list[str] = Field(default_factory=list)


class RiskBreakdownItem(BaseModel):
    """Contribution of an individual finding to the aggregate heuristic risk score."""

    rule_id: str
    severity: Severity
    turn_index: int
    raw_contribution: float
    applied_contribution: float
    note: str


class RiskAssessment(BaseModel):
    """Explainable call-level heuristic risk score and disposition."""

    model_config = ConfigDict(extra="forbid")

    risk_score: float = Field(..., ge=0.0, le=100.0)
    decision: DecisionStatus
    severity_counts: dict[str, int]
    highest_severity: Optional[Severity] = None
    explanation: str
    scoring_breakdown: list[RiskBreakdownItem] = Field(default_factory=list)


class AnalyzedCall(BaseModel):
    """Complete result of auditing and persisting a single voice conversation."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    agent_id: str
    timestamp: datetime
    turn_count: int
    metadata: dict[str, Any]
    findings: list[Finding]
    risk: RiskAssessment
    invariants_verified: bool
    audit_event_id: str
    audit_hash: str
    transcript_hash: str
    created_at: datetime


class BatchItemResult(BaseModel):
    """Outcome for an individual item inside a batch ingestion request."""

    index: int
    call_id: Optional[str] = None
    status: str  # "succeeded", "duplicate", "failed"
    error: Optional[str] = None
    decision: Optional[DecisionStatus] = None
    risk_score: Optional[float] = None
    audit_event_id: Optional[str] = None


class BatchIngestionResponse(BaseModel):
    """Summary of batch ingestion preserving per-item isolation."""

    total: int
    succeeded: int
    duplicates: int
    failed: int
    results: list[BatchItemResult]


class AuditEventRecord(BaseModel):
    """Append-only cryptographic audit event entry."""

    seq: int
    event_id: str
    event_type: str
    call_id: Optional[str] = None
    payload_hash: str
    prev_hash: str
    event_hash: str
    created_at: datetime


class AuditVerificationResult(BaseModel):
    """Result of full SHA-256 hash-chain integrity verification."""

    valid: bool
    checked_events: int
    head_hash: str
    broken_seq: Optional[int] = None
    error_details: Optional[str] = None
