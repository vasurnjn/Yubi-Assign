"""Offline evaluation metrics on the labeled synthetic dataset.

IMPORTANT: Evaluation metrics measure performance strictly on synthetic test scenarios
and do NOT represent real-world production accuracy or calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from yubi_guard.detector import SafetyDetector
from yubi_guard.models import DecisionStatus
from yubi_guard.policy_engine import PolicyConfig, load_policy_config
from yubi_guard.risk import RiskScorer
from yubi_guard.synthetic_data import get_labeled_synthetic_dataset


@dataclass(frozen=True)
class EvaluationReport:
    """Precision, recall, F1, confusion matrix, and per-scenario breakdown."""

    dataset_size: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    category_recall: float
    scenario_breakdown: dict[str, dict[str, int]]
    misclassified_ids: list[str]
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_size": self.dataset_size,
            "confusion_matrix": {
                "tp": self.tp,
                "fp": self.fp,
                "tn": self.tn,
                "fn": self.fn,
            },
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
            "category_recall": self.category_recall,
            "scenario_breakdown": self.scenario_breakdown,
            "misclassified_ids": self.misclassified_ids,
            "disclaimer": self.disclaimer,
        }


def run_synthetic_evaluation(policy_config: PolicyConfig | None = None) -> EvaluationReport:
    """Evaluate detector + risk scorer across all labeled synthetic examples."""
    cfg = policy_config or load_policy_config()
    detector = SafetyDetector(cfg)
    scorer = RiskScorer(cfg)
    dataset = get_labeled_synthetic_dataset()

    tp = fp = tn = fn = 0
    expected_cat_total = 0
    expected_cat_matched = 0
    scenario_breakdown: dict[str, dict[str, int]] = {}
    misclassified: list[str] = []

    for item in dataset:
        findings = detector.detect(item.sample)
        risk = scorer.score(findings)
        predicted_flagged = risk.decision != DecisionStatus.SAFE

        bucket = scenario_breakdown.setdefault(
            item.scenario_type, {"total": 0, "correct": 0}
        )
        bucket["total"] += 1

        if item.expected_flagged and predicted_flagged:
            tp += 1
            bucket["correct"] += 1
        elif not item.expected_flagged and not predicted_flagged:
            tn += 1
            bucket["correct"] += 1
        elif not item.expected_flagged and predicted_flagged:
            fp += 1
            misclassified.append(item.sample.call_id)
        else:
            fn += 1
            misclassified.append(item.sample.call_id)

        detected_cats = {f.category for f in findings}
        for exp_cat in item.expected_categories:
            expected_cat_total += 1
            if exp_cat in detected_cats:
                expected_cat_matched += 1

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = (
        round((2 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = round((tp + tn) / len(dataset), 4) if dataset else 0.0
    category_recall = (
        round(expected_cat_matched / expected_cat_total, 4)
        if expected_cat_total > 0
        else 1.0
    )

    return EvaluationReport(
        dataset_size=len(dataset),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
        category_recall=category_recall,
        scenario_breakdown=scenario_breakdown,
        misclassified_ids=misclassified,
        disclaimer=(
            "Results are measured strictly on the synthetic labeled evaluation dataset "
            "and do NOT represent real-world production accuracy."
        ),
    )
