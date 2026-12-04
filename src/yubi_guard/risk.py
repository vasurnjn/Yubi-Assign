"""Explainable heuristic risk scoring and severity-invariant disposition."""

from __future__ import annotations

from typing import Optional

from yubi_guard.models import (
    DecisionStatus,
    Finding,
    RiskAssessment,
    RiskBreakdownItem,
    SEVERITY_ORDER,
    Severity,
)
from yubi_guard.policy_engine import PolicyConfig


SEVERITY_MULTIPLIERS: dict[Severity, float] = {
    Severity.LOW: 0.5,
    Severity.MEDIUM: 1.0,
    Severity.HIGH: 1.35,
    Severity.CRITICAL: 1.8,
}

# Minimum score floors per highest severity so disposition & score remain monotonic.
SEVERITY_SCORE_FLOORS: dict[Severity, float] = {
    Severity.LOW: 5.0,
    Severity.MEDIUM: 25.0,
    Severity.HIGH: 60.0,
    Severity.CRITICAL: 85.0,
}


class RiskScorer:
    """Calculates deterministic, explainable heuristic call-level risk scores (0-100).

    Note: Scores are rule-weighted heuristics for triage and auditing, NOT
    statistically calibrated probabilities.
    """

    def __init__(self, policy_config: PolicyConfig) -> None:
        self.policy_config = policy_config

    def score(self, findings: list[Finding]) -> RiskAssessment:
        """Compute RiskAssessment from Findings with deterministic breakdown."""
        severity_counts: dict[str, int] = {
            Severity.LOW.value: 0,
            Severity.MEDIUM.value: 0,
            Severity.HIGH.value: 0,
            Severity.CRITICAL.value: 0,
        }

        if not findings:
            return RiskAssessment(
                risk_score=0.0,
                decision=DecisionStatus.SAFE,
                severity_counts=severity_counts,
                highest_severity=None,
                explanation=(
                    "No policy findings detected. Heuristic risk score is 0.0/100 "
                    "(rule-weighted heuristic, not a calibrated statistical probability)."
                ),
                scoring_breakdown=[],
            )

        rule_occurrences: dict[str, int] = {}
        breakdown: list[RiskBreakdownItem] = []
        total_score = 0.0
        highest: Optional[Severity] = None

        for finding in findings:
            severity_counts[finding.severity.value] += 1
            if highest is None or SEVERITY_ORDER[finding.severity] > SEVERITY_ORDER[highest]:
                highest = finding.severity

            rule = self.policy_config.rules_by_id.get(finding.rule_id)
            base_weight = rule.weight if rule else 20.0
            mult = SEVERITY_MULTIPLIERS[finding.severity]
            raw = round(base_weight * mult * finding.confidence, 2)

            # Diminishing returns for repeated triggers of the same rule in one call.
            occ = rule_occurrences.get(finding.rule_id, 0)
            rule_occurrences[finding.rule_id] = occ + 1
            decay = 1.0 if occ == 0 else (0.5 ** occ)
            applied = round(raw * decay, 2)
            total_score += applied

            note = "primary rule hit" if occ == 0 else f"repeat hit #{occ + 1} (decay x{decay:.2f})"
            breakdown.append(
                RiskBreakdownItem(
                    rule_id=finding.rule_id,
                    severity=finding.severity,
                    turn_index=finding.turn_index,
                    raw_contribution=raw,
                    applied_contribution=applied,
                    note=note,
                )
            )

        if highest is not None:
            floor = SEVERITY_SCORE_FLOORS[highest]
            if total_score < floor:
                total_score = floor

        bounded_score = round(min(100.0, total_score), 2)

        # Disposition invariant: critical violations are NEVER classified safe.
        if severity_counts[Severity.CRITICAL.value] > 0:
            decision = DecisionStatus.CRITICAL_VIOLATION
        elif severity_counts[Severity.HIGH.value] > 0 or bounded_score >= 55.0:
            decision = DecisionStatus.FLAGGED
        elif severity_counts[Severity.MEDIUM.value] > 0 or bounded_score >= 20.0:
            decision = DecisionStatus.REVIEW
        else:
            decision = DecisionStatus.SAFE

        explanation = (
            f"Heuristic risk score {bounded_score:.2f}/100 across {len(findings)} finding(s) "
            f"(highest severity: {highest.value if highest else 'none'}). "
            "Score is a deterministic rule-weighted heuristic, not a calibrated statistical probability."
        )

        return RiskAssessment(
            risk_score=bounded_score,
            decision=decision,
            severity_counts=severity_counts,
            highest_severity=highest,
            explanation=explanation,
            scoring_breakdown=breakdown,
        )
