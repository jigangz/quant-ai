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
    for _ in range(settings.RATE_LIMIT_PER_MINUTE):
        assert client.get("/nothing").status_code == 404
    refused = client.get("/nothing", headers={"Origin": "https://example.com"})
    assert refused.status_code == 429
    assert "access-control-allow-origin" in refused.headers
    assert client.get("/health/ready").status_code != 429
