from fastapi.testclient import TestClient
from backend.app import app


def test_model_status():
    client = TestClient(app)
    resp = client.get("/model/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "active_model" in data
    assert "tfidf_available" in data


def test_select_model_invalid():
    client = TestClient(app)
    resp = client.post("/model/select", json={"model": "unknown"})
    assert resp.status_code == 400
