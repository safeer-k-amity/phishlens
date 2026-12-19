import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import app as webapp  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    webapp.app.config["DB_PATH"] = tmp_path / "test.db"
    webapp.app.config["TESTING"] = True
    with webapp.app.test_client() as c:
        yield c


def test_health(client):
    assert client.get("/api/health").get_json() == {"status": "ok"}


def test_check_returns_score_and_reasons(client):
    r = client.post("/api/check", json={"url": "https://paypal-account-verify-login.web.app/x"})
    body = r.get_json()
    assert r.status_code == 200
    assert 0 <= body["risk"] <= 100
    assert body["verdict"] in {"dangerous", "suspicious", "uncertain", "likely_safe"}
    assert body["host"] == "paypal-account-verify-login.web.app"
    assert isinstance(body["reasons_risky"], list)


def test_obvious_phishing_scores_higher_than_known_site(client):
    bad = client.post("/api/check", json={"url": "paypal-account-verify-login.web.app"}).get_json()
    good = client.post("/api/check", json={"url": "wikipedia.org"}).get_json()
    assert bad["risk"] > good["risk"]


def test_empty_and_invalid_input(client):
    assert client.post("/api/check", json={"url": ""}).status_code == 400
    assert client.post("/api/check", json={"url": "notalink"}).status_code == 400
    assert client.post("/api/check", json={"url": "a" * 3000 + ".com"}).status_code == 400


def test_batch_limit_and_mixed_input(client):
    r = client.post("/api/batch", json={"urls": ["example.com", "bad"]}).get_json()
    assert len(r["results"]) == 2 and "error" in r["results"][1]
    assert client.post("/api/batch", json={"urls": ["a.com"] * 101}).status_code == 400


def test_history_saved_and_cleared(client):
    client.post("/api/check", json={"url": "example.com"})
    assert len(client.get("/api/history").get_json()["history"]) == 1
    client.delete("/api/history")
    assert client.get("/api/history").get_json()["history"] == []
