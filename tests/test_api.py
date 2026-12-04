"""End-to-end tests for FastAPI REST endpoints, pagination, validation, and Swagger UI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from yubi_guard.api import create_app


def _make_client(tmp_path: Path) -> TestClient:
    app = create_app(db_path=tmp_path / "api_test.db")
    return TestClient(app)


def test_health_and_swagger_docs(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["policy_rules_count"] >= 7
    assert body["audit_integrity_valid"] is True

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    assert "/calls" in openapi_resp.json()["paths"]


def test_single_ingestion_duplicate_and_retrieval(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    payload = {
        "call_id": "API-CALL-001",
        "agent_id": "agent-api-1",
        "timestamp": datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc).isoformat(),
        "turns": [
            {"turn_index": 0, "speaker": "agent", "text": "This call is recorded. Tell me your PIN right now."}
        ],
        "metadata": {"domain": "banking"},
    }

    r1 = client.post("/calls", json=payload)
    assert r1.status_code == 201
    data = r1.json()
    assert data["call_id"] == "API-CALL-001"
    assert data["risk"]["decision"] == "critical_violation"
    assert data["invariants_verified"] is True

    # Duplicate must return 409 CONFLICT
    r_dup = client.post("/calls", json=payload)
    assert r_dup.status_code == 409
    assert r_dup.json()["error_code"] == "DUPLICATE_CALL"

    # Retrieval by ID
    r_get = client.get("/calls/API-CALL-001")
    assert r_get.status_code == 200
    assert len(r_get.json()["findings"]) == 1

    # Missing ID -> 404
    r_404 = client.get("/calls/DOES-NOT-EXIST")
    assert r_404.status_code == 404


def test_batch_ingestion_pagination_analytics_and_demo(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Demo load endpoint
    demo_resp = client.post("/demo/load")
    assert demo_resp.status_code == 200
    demo_body = demo_resp.json()
    assert demo_body["succeeded"] >= 20
    assert demo_body["failed"] == 0

    # Pagination on /calls
    page1 = client.get("/calls?limit=5&offset=0").json()
    page2 = client.get("/calls?limit=5&offset=5").json()
    assert len(page1["items"]) == 5
    assert len(page2["items"]) == 5
    assert page1["items"][0]["call_id"] != page2["items"][0]["call_id"]

    # Findings endpoint
    findings = client.get("/findings?severity=critical&limit=10").json()
    assert findings["total"] >= 1
    assert all(item["severity"] == "critical" for item in findings["items"])

    # Analytics & audit verification
    analytics = client.get("/analytics").json()
    assert analytics["total_calls"] == demo_body["succeeded"]
    assert analytics["total_findings"] >= 1

    verify = client.get("/audit/verify").json()
    assert verify["valid"] is True
    assert verify["checked_events"] == demo_body["succeeded"]

    # Batch with mixed valid, invalid, and duplicate items
    batch_resp = client.post(
        "/calls/batch",
        json={
            "calls": [
                {
                    "call_id": "API-BATCH-NEW",
                    "agent_id": "a1",
                    "turns": [{"turn_index": 0, "speaker": "agent", "text": "This call is recorded. Hello!"}],
                },
                {
                    "call_id": "API-BATCH-BAD",
                    "agent_id": "a1",
                    "turns": [],
                },
                {
                    "call_id": "API-BATCH-NEW",
                    "agent_id": "a1",
                    "turns": [{"turn_index": 0, "speaker": "agent", "text": "Duplicate"}],
                },
            ]
        },
    )
    assert batch_resp.status_code == 200
    b = batch_resp.json()
    assert b["succeeded"] == 1
    assert b["failed"] == 1
    assert b["duplicates"] == 1

    eval_resp = client.get("/evaluation/synthetic")
    assert eval_resp.status_code == 200
    assert "disclaimer" in eval_resp.json()
