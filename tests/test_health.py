from fastapi.testclient import TestClient

from app.core.settings import settings
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_too_many_requests_can_be_read_by_a_browser_and_health_checks_still_answer(monkeypatch):
    monkeypatch.setattr(settings, "ENV", "dev")  # the limiter sleeps in "test"
    visitor = {"X-Forwarded-For": "203.0.113.7", "Origin": "https://example.com"}  # not counted for the other tests
    for _ in range(settings.RATE_LIMIT_PER_MINUTE):
        assert client.get("/nothing", headers=visitor).status_code == 404
    refused = client.get("/nothing", headers=visitor)
    assert refused.status_code == 429
    assert "access-control-allow-origin" in refused.headers
    assert client.get("/health/ready", headers=visitor).status_code != 429
