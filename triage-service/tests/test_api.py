import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_triage_returns_valid_response(client):
    r = client.post("/triage", json={
        "ticket_id": "T-1", "subject": "Requesting a refund",
        "body": "I cancelled my Business plan but was still charged SGD 585.15 for August. Please refund it.",
        "created_at": "2026-12-01T10:00:00+08:00"})
    assert r.status_code == 200
    data = r.json()
    assert set(data) == {"ticket_id", "team", "priority", "action", "confidence", "handled_by", "reason"}
    assert (data["team"], data["priority"], data["action"]) == ("Billing", "P2", "human")
    assert 0 <= data["confidence"] <= 1 and data["handled_by"] in ("model", "llm")
    assert "auto-approval limit" in data["reason"]


def test_subject_is_optional(client):
    assert client.post("/triage", json={"body": "How do I change my password from the app?"}).status_code == 200


def test_subject_only_ticket_is_classified(client):
    r = client.post("/triage", json={"subject": "Need to reset my password", "body": ""})
    assert r.status_code == 200 and r.json()["team"] == "Account"


@pytest.mark.parametrize("payload", [{}, {"body": ""}, {"body": "   ", "subject": " "},
                                     {"body": "x", "created_at": "not a date"}])
def test_invalid_input_is_rejected(client, payload):
    assert client.post("/triage", json=payload).status_code == 422


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
