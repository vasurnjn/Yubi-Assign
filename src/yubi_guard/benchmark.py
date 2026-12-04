"""Reproducible benchmark harness separating pure engine throughput from SQLite ingestion."""

from __future__ import annotations

import os
import platform
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yubi_guard.audit import (
    GENESIS_HASH,
    build_audit_payload,
    canonical_json,
    compute_event_hash,
    compute_transcript_hash,
    new_event_id,
    sha256_hex,
    verify_call_invariants,
)
from yubi_guard.database import Database
from yubi_guard.detector import SafetyDetector
from yubi_guard.models import utc_now
from yubi_guard.policy_engine import load_policy_config
from yubi_guard.risk import RiskScorer
from yubi_guard.synthetic_data import iter_synthetic_calls


@dataclass(frozen=True)
class LatencyStats:
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return round(sorted_vals[idx], 4)


def _compute_latency_stats(latencies_ms: list[float]) -> LatencyStats:
    if not latencies_ms:
        return LatencyStats(0.0, 0.0, 0.0, 0.0)
    ordered = sorted(latencies_ms)
    return LatencyStats(
        p50_ms=_percentile(ordered, 50.0),
        p95_ms=_percentile(ordered, 95.0),
        p99_ms=_percentile(ordered, 99.0),
        mean_ms=round(sum(ordered) / len(ordered), 4),
    )


def get_environment_info() -> dict[str, Any]:
    """Capture actual host hardware/runtime environment metadata."""
    return {
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count() or 1,
        "timestamp_utc": utc_now().isoformat(),
    }


def benchmark_pure_engine(num_calls: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Measure pure offline detection + risk scoring + invariant check throughput (no DB I/O)."""
    policy_cfg = load_policy_config()
    detector = SafetyDetector(policy_cfg)
    scorer = RiskScorer(policy_cfg)

    latencies_ms: list[float] = []
    flagged_count = 0
    finding_total = 0

    t0 = time.perf_counter()
    for call in iter_synthetic_calls(num_calls, seed=seed, prefix="ENG"):
        c_start = time.perf_counter()
        findings = detector.detect(call)
        risk = scorer.score(findings)
        verify_call_invariants(call, findings, risk)
        c_end = time.perf_counter()
        latencies_ms.append((c_end - c_start) * 1000.0)
        if findings:
            flagged_count += 1
            finding_total += len(findings)
    elapsed = time.perf_counter() - t0

    stats = _compute_latency_stats(latencies_ms)
    throughput = round(num_calls / elapsed, 2) if elapsed > 0 else 0.0
    return {
        "mode": "pure_engine",
        "calls_processed": num_calls,
        "flagged_calls": flagged_count,
        "total_findings": finding_total,
        "elapsed_seconds": round(elapsed, 4),
        "throughput_calls_per_sec": throughput,
        "latency_ms": {
            "mean": stats.mean_ms,
            "p50": stats.p50_ms,
            "p95": stats.p95_ms,
            "p99": stats.p99_ms,
        },
    }


def benchmark_db_ingestion(
    num_calls: int = 2000,
    seed: int = 42,
    batch_commit_size: int = 500,
) -> dict[str, Any]:
    """Measure end-to-end detection + scoring + SQLite WAL persistence + SHA-256 audit chain.

    Uses chunked transactions (`batch_commit_size`) when batching high-volume streams,
    while preserving full SHA-256 hash chaining and invariant enforcement per call.
    """
    policy_cfg = load_policy_config()
    detector = SafetyDetector(policy_cfg)
    scorer = RiskScorer(policy_cfg)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "bench.db"
        db = Database(db_path)

        latencies_ms: list[float] = []
        flagged_count = 0
        t0 = time.perf_counter()

        with db.write_transaction() as conn:
            last_row = conn.execute(
                "SELECT seq, event_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            next_seq = 1 if last_row is None else int(last_row["seq"]) + 1
            prev_hash = GENESIS_HASH if last_row is None else str(last_row["event_hash"])

            in_tx_count = 0
            for call in iter_synthetic_calls(num_calls, seed=seed, prefix="DB"):
                c_start = time.perf_counter()
                findings = detector.detect(call)
                risk = scorer.score(findings)
                verify_call_invariants(call, findings, risk)

                now_iso = utc_now().isoformat()
                t_hash = compute_transcript_hash(call)
                event_id = new_event_id()
                payload = build_audit_payload(
                    call_id=call.call_id,
                    agent_id=call.agent_id,
                    decision=risk.decision,
                    risk_score=risk.risk_score,
                    finding_count=len(findings),
                    transcript_hash=t_hash,
                    timestamp=call.timestamp,
                )
                payload_json = canonical_json(payload)
                payload_hash = sha256_hex(payload_json)
                event_hash = compute_event_hash(
                    seq=next_seq,
                    event_id=event_id,
                    event_type="CALL_AUDITED",
                    call_id=call.call_id,
                    payload_hash=payload_hash,
                    prev_hash=prev_hash,
                    created_at_iso=now_iso,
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
                        "CALL_AUDITED",
                        call.call_id,
                        payload_hash,
                        payload_json,
                        prev_hash,
                        event_hash,
                        now_iso,
                    ),
                )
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
                        canonical_json(call.metadata),
                        t_hash,
                        "[]",
                        risk.model_dump_json(),
                        event_id,
                        event_hash,
                        now_iso,
                    ),
                )
                if findings:
                    flagged_count += 1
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

                next_seq += 1
                prev_hash = event_hash
                in_tx_count += 1

                if in_tx_count >= batch_commit_size:
                    conn.execute("COMMIT;")
                    conn.execute("BEGIN IMMEDIATE;")
                    in_tx_count = 0

                c_end = time.perf_counter()
                latencies_ms.append((c_end - c_start) * 1000.0)

        elapsed = time.perf_counter() - t0
        verify_res = db.verify_audit_integrity()
        db_size_mb = round(db_path.stat().st_size / (1024 * 1024), 3)

    stats = _compute_latency_stats(latencies_ms)
    throughput = round(num_calls / elapsed, 2) if elapsed > 0 else 0.0
    return {
        "mode": "sqlite_batch_ingestion",
        "batch_commit_size": batch_commit_size,
        "calls_processed": num_calls,
        "flagged_calls": flagged_count,
        "elapsed_seconds": round(elapsed, 4),
        "throughput_calls_per_sec": throughput,
        "latency_ms": {
            "mean": stats.mean_ms,
            "p50": stats.p50_ms,
            "p95": stats.p95_ms,
            "p99": stats.p99_ms,
        },
        "audit_chain_verified": verify_res.valid,
        "checked_audit_events": verify_res.checked_events,
        "sqlite_size_mb": db_size_mb,
    }


def run_benchmark_suite(
    engine_calls: int = 10000,
    ingest_calls: int = 2000,
    mode: str = "both",
    batch_commit_size: int = 500,
) -> dict[str, Any]:
    """Execute requested benchmark modes and return structured results."""
    report: dict[str, Any] = {
        "environment": get_environment_info(),
        "disclaimer": (
            "Synthetic benchmark executed locally. Results depend on hardware and synthetic "
            "transcript lengths and do not constitute production SLA guarantees."
        ),
        "results": {},
    }
    if mode in ("engine", "both"):
        report["results"]["pure_engine"] = benchmark_pure_engine(num_calls=engine_calls)
    if mode in ("ingest", "both"):
        report["results"]["sqlite_ingestion"] = benchmark_db_ingestion(
            num_calls=ingest_calls,
            batch_commit_size=batch_commit_size,
        )
    return report
