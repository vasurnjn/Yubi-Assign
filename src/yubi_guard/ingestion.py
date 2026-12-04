"""Conversation ingestion coordinator enforcing validation, invariants, and batch isolation."""

from __future__ import annotations

import logging
from typing import Any, Optional

from pydantic import ValidationError

from yubi_guard.audit import verify_call_invariants
from yubi_guard.database import Database
from yubi_guard.detector import SafetyDetector
from yubi_guard.models import (
    AnalyzedCall,
    BatchIngestionResponse,
    BatchItemResult,
    CallInput,
    DuplicateCallError,
    InvariantViolationError,
    RiskAssessment,
    ValidationFailureError,
    configure_logging,
)
from yubi_guard.policy_engine import PolicyConfig, load_policy_config
from yubi_guard.risk import RiskScorer


logger = configure_logging()


class IngestionService:
    """Orchestrates validation -> detection -> scoring -> invariant verification -> persistence."""

    def __init__(
        self,
        db: Optional[Database] = None,
        policy_config: Optional[PolicyConfig] = None,
    ) -> None:
        self.policy_config = policy_config or load_policy_config()
        self.detector = SafetyDetector(self.policy_config)
        self.scorer = RiskScorer(self.policy_config)
        self.db = db or Database()

    def evaluate_only(self, call: CallInput) -> tuple[list[Any], RiskAssessment]:
        """Run pure offline detection, scoring, and invariant checks without DB I/O."""
        findings = self.detector.detect(call)
        risk = self.scorer.score(findings)
        verify_call_invariants(call, findings, risk)
        return findings, risk

    def ingest_call(self, payload: CallInput | dict[str, Any]) -> AnalyzedCall:
        """Validate, audit, verify invariants, and persist a single conversation."""
        try:
            call = (
                payload
                if isinstance(payload, CallInput)
                else CallInput.model_validate(payload)
            )
        except ValidationError as exc:
            logger.warning("Call validation failed: %s", str(exc))
            raise ValidationFailureError(f"Invalid call payload: {exc}") from exc

        findings, risk = self.evaluate_only(call)
        analyzed = self.db.persist_analyzed_call(call, findings, risk)
        logger.info(
            "Audited call_id=%s agent_id=%s decision=%s risk=%.2f findings=%d event_id=%s",
            analyzed.call_id,
            analyzed.agent_id,
            analyzed.risk.decision.value,
            analyzed.risk.risk_score,
            len(analyzed.findings),
            analyzed.audit_event_id,
        )
        return analyzed

    def ingest_batch(self, raw_calls: list[Any]) -> BatchIngestionResponse:
        """Ingest a batch of calls with strict per-item isolation.

        Invariant INV-04: A failed or duplicate item never rolls back or corrupts
        successful items in the same batch.
        """
        results: list[BatchItemResult] = []
        succeeded = 0
        duplicates = 0
        failed = 0

        for idx, raw_item in enumerate(raw_calls):
            raw_call_id: Optional[str] = None
            if isinstance(raw_item, CallInput):
                raw_call_id = raw_item.call_id
            elif isinstance(raw_item, dict) and isinstance(raw_item.get("call_id"), str):
                raw_call_id = raw_item.get("call_id")

            try:
                analyzed = self.ingest_call(raw_item)
                succeeded += 1
                results.append(
                    BatchItemResult(
                        index=idx,
                        call_id=analyzed.call_id,
                        status="succeeded",
                        decision=analyzed.risk.decision,
                        risk_score=analyzed.risk.risk_score,
                        audit_event_id=analyzed.audit_event_id,
                    )
                )
            except DuplicateCallError as exc:
                duplicates += 1
                results.append(
                    BatchItemResult(
                        index=idx,
                        call_id=raw_call_id,
                        status="duplicate",
                        error=str(exc),
                    )
                )
            except (ValidationFailureError, InvariantViolationError, Exception) as exc:
                failed += 1
                logger.warning(
                    "Batch item index=%d call_id=%s failed safely: %s",
                    idx,
                    raw_call_id or "unknown",
                    str(exc),
                )
                results.append(
                    BatchItemResult(
                        index=idx,
                        call_id=raw_call_id,
                        status="failed",
                        error=str(exc),
                    )
                )

        return BatchIngestionResponse(
            total=len(raw_calls),
            succeeded=succeeded,
            duplicates=duplicates,
            failed=failed,
            results=results,
        )
