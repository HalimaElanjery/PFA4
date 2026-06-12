"""API endpoint tests."""

import os


def test_root(api_client):
    response = api_client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["db_connected"] is True


def test_predict_positive(api_client):
    response = api_client.post("/predict", json={"text": "I love this amazing product!"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["sentiment"] == "Positive"
    assert payload["sentiment_value"] == 1
    assert payload["db_saved"] is True
    assert payload["db_connected"] is True


def test_predict_negative(api_client):
    response = api_client.post("/predict", json={"text": "This is terrible and awful"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["sentiment"] == "Negative"
    assert payload["sentiment_value"] == -1


def test_predict_empty_text(api_client):
    response = api_client.post("/predict", json={"text": "   "})
    assert response.status_code == 400


def test_predictions_list(api_client):
    api_client.post("/predict", json={"text": "Great service"})
    response = api_client.get("/predictions?limit=5")
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) >= 1
    assert "sentiment" in predictions[0]


def test_stats(api_client):
    api_client.post("/predict", json={"text": "Bad experience"})
    response = api_client.get("/stats")
    assert response.status_code == 200
    stats = response.json()
    assert "total" in stats
    assert stats["total"] >= 1


def test_stats_trend(api_client):
    api_client.post("/predict", json={"text": "Neutral comment here"})
    response = api_client.get("/stats/trend?days=7")
    assert response.status_code == 200
    assert "trend" in response.json()


def test_invalid_limit(api_client):
    response = api_client.get("/predictions?limit=0")
    assert response.status_code == 400


def test_websocket(api_client):
    with api_client.websocket_connect("/ws") as websocket:
        websocket.send_text("ping")


def test_dataset_exists():
    dataset_path = os.path.join("data", "processed", "clean_dataset.csv")
    assert os.path.exists(dataset_path)


def test_model_files_exist():
    model_path = os.path.join("model", "saved_model", "sentiment_model.pkl")
    vectorizer_path = os.path.join("model", "saved_model", "vectorizer.pkl")
    assert os.path.exists(model_path)
    assert os.path.exists(vectorizer_path)
