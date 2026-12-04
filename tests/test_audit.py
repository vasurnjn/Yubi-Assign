"""Tests for SQLite WAL persistence, append-only triggers, and SHA-256 hash-chain tampering."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from yubi_guard.database import Database
from yubi_guard.ingestion import IngestionService
from yubi_guard.models import CallInput, SpeakerRole, TranscriptTurn


def _seed_three_calls(db: Database) -> None:
    svc = IngestionService(db=db)
    for idx in range(3):
        svc.ingest_call(
            CallInput(
                call_id=f"AUD-{idx}",
                agent_id="agent-audit",
                timestamp=datetime(2026, 12, 1, 10, idx, tzinfo=timezone.utc),
                turns=[
                    TranscriptTurn(
                        turn_index=0,
                        speaker=SpeakerRole.AGENT,
                        text="This call may be recorded. Your ticket has been updated.",
                    )
                ],
                metadata={"domain": "support"},
            )
        )


def test_sqlite_wal_and_append_only_triggers(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.db"
    db = Database(db_path)
    _seed_three_calls(db)

    with db.read_connection() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE audit_events SET call_id = 'TAMPERED' WHERE seq = 1;")

        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM audit_events WHERE seq = 2;")

    res = db.verify_audit_integrity()
    assert res.valid is True
    assert res.checked_events == 3


def test_detects_hash_chain_payload_tampering(tmp_path: Path) -> None:
    db_path = tmp_path / "tamper_payload.db"
    db = Database(db_path)
    _seed_three_calls(db)

    # Simulate an attacker bypassing SQLite triggers offline to mutate audit payload
    conn = sqlite3.connect(str(db_path))
    conn.execute("DROP TRIGGER trg_audit_events_no_update;")
    conn.execute(
        "UPDATE audit_events SET payload_json = '{\"tampered\":true}' WHERE seq = 2;"
    )
    conn.commit()
    conn.close()

    res = db.verify_audit_integrity()
    assert res.valid is False
    assert res.broken_seq == 2
    assert "Payload integrity mismatch" in (res.error_details or "")


def test_detects_missing_deleted_audit_event_gap(tmp_path: Path) -> None:
    db_path = tmp_path / "tamper_delete.db"
    db = Database(db_path)
    _seed_three_calls(db)

    conn = sqlite3.connect(str(db_path))
    conn.execute("DROP TRIGGER trg_audit_events_no_delete;")
    conn.execute("DELETE FROM audit_events WHERE seq = 2;")
    conn.commit()
    conn.close()

    res = db.verify_audit_integrity()
    assert res.valid is False
    assert res.broken_seq == 3
    assert "Sequence gap" in (res.error_details or "")
