"""
Integration tests for FastAPI REST endpoints using TestClient.
"""

import pytest
from starlette.testclient import TestClient
from adapt_runtime.server.app import create_app


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


def test_chat_completions_endpoint(client):
    payload = {
        "model": "adapt-agent-v1",
        "messages": [
            {"role": "system", "content": "You are a test assistant."},
            {"role": "user", "content": "Hello world."}
        ],
        "max_tokens": 50,
    }
    response = client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "choices" in data
    assert "usage" in data
    assert "session_id" in data


def test_native_agent_endpoints(client):
    exec_payload = {
        "system_prompt": "System test",
        "prompt": "Run tool search.",
        "priority_class": "HIGH"
    }
    resp1 = client.post("/v1/agent/execute", json=exec_payload)
    assert resp1.status_code == 200
    res1_data = resp1.json()
    sess_id = res1_data["session_id"]

    # Test status endpoint
    resp_status = client.get("/v1/cluster/status")
    assert resp_status.status_code == 200

    # Test metrics endpoint
    resp_metrics = client.get("/v1/telemetry/metrics")
    assert resp_metrics.status_code == 200

    # Test healthz endpoint
    resp_health = client.get("/healthz")
    assert resp_health.status_code == 200
    assert resp_health.json()["status"] == "healthy"

