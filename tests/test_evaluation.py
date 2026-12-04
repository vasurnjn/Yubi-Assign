"""Tests for synthetic evaluation metrics and benchmark harness sanity."""

from __future__ import annotations

from yubi_guard.benchmark import run_benchmark_suite
from yubi_guard.evaluation import run_synthetic_evaluation


def test_synthetic_evaluation_metrics_and_confusion_matrix() -> None:
    report = run_synthetic_evaluation()
    assert report.dataset_size >= 20
    assert report.tp + report.fp + report.tn + report.fn == report.dataset_size
    assert 0.0 <= report.precision <= 1.0
    assert 0.0 <= report.recall <= 1.0
    assert 0.0 <= report.f1 <= 1.0
    assert report.precision >= 0.9
    assert report.recall >= 0.9
    assert "synthetic" in report.disclaimer.lower()


def test_benchmark_harness_executes_both_modes() -> None:
    report = run_benchmark_suite(engine_calls=100, ingest_calls=50, mode="both", batch_commit_size=25)
    assert "environment" in report
    assert report["results"]["pure_engine"]["calls_processed"] == 100
    assert report["results"]["pure_engine"]["throughput_calls_per_sec"] > 0
    ingest = report["results"]["sqlite_ingestion"]
    assert ingest["calls_processed"] == 50
    assert ingest["audit_chain_verified"] is True
    assert ingest["checked_audit_events"] == 50
