from datetime import datetime, timedelta, timezone

import mongomock
import pytest

from backend.app import detect_language, translate_to_english
from backend.analytics.analytics import get_word_frequencies
from backend.evaluation.eval import get_comparison_metrics
from backend.insights.engine import generate_insights
from backend.models.model_manager import ModelManager
from backend.models.xlmr_model import XLMRModel
from backend.mongodb import MongoDBClient
from backend.topic_modeling.topic import extract_topics
import backend.bulk_analysis.bulk as bulk_mod


class FakeTFIDF:
    def is_loaded(self):
        return True

    def predict(self, text):
        return 1, 0.9


class FakeXLMR:
    def __init__(self):
        self.loaded = True

    def is_loaded(self):
        return self.loaded

    def predict(self, text):
        return 1, 0.8


class FakeManager:
    def __init__(self):
        self.active = "tfidf"
        self.xlmr_loading = False
        self.xlmr_loaded = False
        self.xlmr_error = None
        self.tfidf = FakeTFIDF()
        self.xlmr = FakeXLMR()

    def get_active(self):
        return self.active

    def set_active(self, mode: str):
        if mode not in ("tfidf", "xlmr"):
            raise ValueError("mode must be 'tfidf' or 'xlmr'")
        self.active = mode

    def get_model_status(self):
        return {
            "active_model": self.active,
            "tfidf_available": True,
            "xlmr_available": self.xlmr.is_loaded(),
            "xlmr_status": "loaded" if self.xlmr.is_loaded() else "not_started",
            "xlmr_loading": self.xlmr_loading,
            "xlmr_load_start": None,
            "xlmr_load_end": None,
            "xlmr_load_time_seconds": None,
            "xlmr_error": self.xlmr_error,
        }

    def predict(self, text: str, language=None):
        if self.active == "xlmr" and self.xlmr.is_loaded():
            return {"sentiment_value": 1, "confidence": 0.8, "model_used": "xlmr"}
        return {"sentiment_value": 1, "confidence": 0.9, "model_used": "tfidf"}

    def load_xlmr_background(self, model_name=None):
        self.xlmr_loading = True
        return True

    def init_xlmr(self, model_name=None):
        self.xlmr_loaded = True
        return True


class FakeWSManager:
    def __init__(self):
        self.messages = []

    async def broadcast(self, message):
        self.messages.append(message)


@pytest.fixture
def fake_mongo_client():
    client = mongomock.MongoClient()
    db = client["sentiment_analysis"]
    collection = db["predictions"]
    return client, db, collection


def test_detect_language_various_inputs():
    assert detect_language("This is a test") == "en"
    assert detect_language("Bonjour, je suis content") == "fr"
    assert detect_language("سلام عليكم") == "ar"


def test_translate_to_english_for_french():
    source = "le produit est excellent"
    translated = translate_to_english(source)
    assert "product" in translated
    assert "excellent" in translated


def test_get_word_frequencies_filters_stopwords():
    texts = ["amazing product", "really bad experience", "excellent service", "terrible quality"]
    sentiments = ["Positive", "Negative", "Positive", "Negative"]
    pos_cloud, neg_cloud = get_word_frequencies(texts, sentiments)
    assert any(item["text"] == "amazing" for item in pos_cloud)
    assert any(item["text"] == "terrible" for item in neg_cloud)


def test_extract_topics_fallback_for_small_batch():
    topics, assignments = extract_topics(["text1", "text2"], ["Positive", "Negative"])
    assert len(topics) == 1
    assert assignments == [0, 0]
    assert topics[0]["dominant_sentiment"] in {"Positive", "Negative"}


def test_extract_topics_normal_batch():
    texts = ["excellent product", "bad service", "good support"]
    sentiments = ["Positive", "Negative", "Positive"]
    topics, assignments = extract_topics(texts, sentiments, n_topics=2)
    assert len(assignments) == 3
    assert isinstance(topics, list)
    assert all("topic_id" in topic for topic in topics)


def test_generate_insights_for_positive_and_negative():
    insights = generate_insights(
        total_comments=4,
        sentiment_stats={"Positive": 2, "Neutral": 0, "Negative": 2},
        topics_data=[
            {"topic_id": 0, "label": "Sujet 1: service", "percentage": 50.0, "dominant_sentiment": "Negative"}
        ],
        top_positive_words=["service", "good"],
        top_negative_words=["bad", "slow"],
    )
    assert any("insatisfaction" in insight or "frustration" in insight for insight in insights)
    assert any("mots-clés" in insight or "caractérisés" in insight for insight in insights)


def test_model_manager_activation_and_prediction(monkeypatch):
    monkeypatch.setattr("backend.models.model_manager.ModelManager._init_tfidf", lambda self: None)
    manager = ModelManager()
    manager.tfidf = FakeTFIDF()
    manager.xlmr = FakeXLMR()
    manager.xlmr_loaded = False
    manager.xlmr_loading = False

    assert manager.get_active() == "tfidf"
    manager.set_active("xlmr")
    assert manager.active == "xlmr"
    manager.set_active("tfidf")
    assert manager.predict("test")["model_used"] == "tfidf"

    manager.active = "xlmr"
    manager.xlmr.loaded = False
    assert manager.predict("test")["model_used"] == "tfidf"

    manager.tfidf = None
    manager.xlmr.loaded = False
    with pytest.raises(RuntimeError):
        manager.predict("test")

    with pytest.raises(ValueError):
        manager.set_active("unknown")


def test_xlmr_model_pipeline_label_mapping(monkeypatch):
    monkeypatch.setattr(XLMRModel, "_load", lambda self: None)
    model = XLMRModel()
    model.pipeline = lambda txt: [{"label": "POSITIVE", "score": 0.8}]
    assert model.predict("x") == (1, 0.8)
    model.pipeline = lambda txt: [{"label": "NEGATIVE", "score": 0.4}]
    assert model.predict("x") == (-1, 0.4)
    model.pipeline = lambda txt: [[{"label": "neutral", "score": 0.5}]]
    assert model.predict("x") == (0, 0.5)


def test_get_comparison_metrics_defaults_when_data_missing(monkeypatch):
    monkeypatch.setattr("os.path.exists", lambda path: False)
    metrics = get_comparison_metrics()
    assert "tfidf_model" in metrics
    assert "bert_model" in metrics
    assert metrics["classes"] == ["Negative", "Neutral", "Positive"]


def test_mongodb_prediction_counts_and_distribution():
    client = mongomock.MongoClient()
    db_client = MongoDBClient()
    db_client.client = client
    db_client.db = client["sentiment_analysis"]
    db_client.collection = db_client.db["predictions"]

    db_client.collection.insert_many([
        {
            "text": "love",
            "sentiment": "Positive",
            "sentiment_value": 1,
            "model_used": "tfidf",
            "language": "en",
            "timestamp": datetime.now().isoformat(),
            "created_at": datetime.now(timezone.utc),
        },
        {
            "text": "bad",
            "sentiment": "Negative",
            "sentiment_value": -1,
            "model_used": "tfidf",
            "language": "en",
            "timestamp": datetime.now().isoformat(),
            "created_at": datetime.now(timezone.utc),
        },
    ])

    counts = db_client.get_prediction_counts_by_model()
    assert counts["tfidf"] == 2

    by_lang = db_client.get_sentiment_stats_by_language()
    assert by_lang["en"]["Positive"] == 1

    trend = db_client.get_sentiment_trend(days=7)
    assert isinstance(trend["trend"], list)

    assert db_client.clear_collection() is True
    assert db_client.collection.count_documents({}) == 0

    # Test delete old predictions
    old_doc = {
        "text": "old",
        "sentiment": "Neutral",
        "sentiment_value": 0,
        "timestamp": datetime.now().isoformat(),
        "created_at": datetime.now(timezone.utc) - timedelta(days=60),
    }
    db_client.collection.insert_one(old_doc)
    deleted = db_client.delete_old_predictions(days=30)
    assert deleted == 1


def test_process_bulk_analysis_with_mocked_dependencies(monkeypatch):
    fake_db = mongomock.MongoClient()
    db_obj = type("DB", (), {})()
    db_obj.db = fake_db["sentiment_analysis"]
    db_obj.collection = db_obj.db["predictions"]
    db_obj.get_sentiment_stats = lambda: {"Positive": 2, "Neutral": 0, "Negative": 0, "total": 2}

    fake_manager = FakeManager()

    monkeypatch.setattr(bulk_mod, "get_db_client", lambda: db_obj)
    monkeypatch.setattr("backend.models.model_manager.get_manager", lambda: fake_manager)
    monkeypatch.setattr(bulk_mod, "extract_topics", lambda texts, sentiments: ([{"topic_id": 0, "label": "Test", "keywords": ["test"], "count": 2, "percentage": 100.0, "dominant_sentiment": "Positive"}], [0, 0]))
    monkeypatch.setattr(bulk_mod, "get_word_frequencies", lambda texts, sentiments: ([{"text": "good", "value": 2}], []))
    monkeypatch.setattr(bulk_mod, "generate_insights", lambda *args, **kwargs: ["Insight"])
    monkeypatch.setattr(bulk_mod, "explain_prediction", lambda *args, **kwargs: [])

    class DummyWS:
        def __init__(self):
            self.sent = []

        async def broadcast(self, message):
            self.sent.append(message)

    ws = DummyWS()
    result = __import__("asyncio").run(bulk_mod.process_bulk_analysis(["I love it 😍", "Bad service 😡"], ws_manager=ws))

    assert result["total_comments"] == 2
    assert result["sentiment_stats"]["Positive"] == 2
    assert result["topics"][0]["topic_id"] == 0
    assert len(ws.sent) >= 1


def test_app_model_selection_and_status_endpoints(monkeypatch, api_client):
    fake_manager = FakeManager()
    monkeypatch.setattr("backend.app.get_manager", lambda: fake_manager)

    response = api_client.post("/model/select", json={"model": "tfidf"})
    assert response.status_code == 200
    assert response.json()["model"] == "tfidf"

    response = api_client.get("/model/status")
    assert response.status_code == 200
    status = response.json()
    assert status["active_model"] == "tfidf"

    response = api_client.post("/model/select", json={"model": "xlmr"})
    assert response.status_code == 200
    assert response.json()["model"] == "xlmr"

    response = api_client.post("/model/select", json={"model": "invalid"})
    assert response.status_code == 400


def test_dashboard_endpoints_with_bulk_data(api_client, monkeypatch):
    class StubDB:
        def __init__(self):
            now = datetime.now(timezone.utc)
            self._bulk = [{
                "bulk_id": "id123",
                "created_at": now,
                "timestamp": now.isoformat(),
                "total_comments": 1,
                "sentiment_stats": {"Positive": 1, "Neutral": 0, "Negative": 0, "total": 1},
                "topics": [],
                "word_cloud": {"positive": [], "negative": []},
                "insights": [],
            }]

        def __getitem__(self, item):
            return self

        def find_one(self, sort=None):
            return self._bulk[0]

        def find(self):
            class Cursor:
                def __init__(self, items):
                    self._items = items
                def sort(self, *args, **kwargs):
                    return self
                def limit(self, n):
                    return self
                def __iter__(self):
                    return iter(self._items)
            return Cursor(self._bulk)

    class StubClient:
        def __init__(self):
            self.db = StubDB()

    monkeypatch.setattr("backend.app.get_db_client", lambda: StubClient())

    response = api_client.get("/analytics/latest-bulk")
    assert response.status_code == 200
    assert response.json()["bulk_id"] == "id123"

    response = api_client.get("/analytics/all-bulks?limit=1")
    assert response.status_code == 200
    assert len(response.json()["bulks"]) == 1

    # Stats models endpoint
    class StubDBModels:
        def get_prediction_counts_by_model(self):
            return {"tfidf": 1}

    monkeypatch.setattr("backend.app.get_db_client", lambda: StubDBModels())
    response = api_client.get("/stats/models")
    assert response.status_code == 200
    assert response.json()["models"]["tfidf"] == 1


def test_bulk_predict_endpoint(monkeypatch, api_client):
    async def fake_bulk_process(texts, ws_manager=None):
        return {"success": True, "count": len(texts)}

    monkeypatch.setattr("backend.app.process_bulk_analysis", fake_bulk_process)
    response = api_client.post("/bulk-predict", json={"texts": ["a", "b"]})
    assert response.status_code == 200
    assert response.json()["count"] == 2


def test_evaluation_compare_endpoint(monkeypatch, api_client):
    monkeypatch.setattr(
        "backend.app.get_comparison_metrics",
        lambda: {"tfidf_model": {"accuracy": 0.99}, "bert_model": {"accuracy": 0.95}, "classes": []},
    )
    response = api_client.get("/evaluation/compare")
    assert response.status_code == 200
    assert response.json()["tfidf_model"]["accuracy"] == 0.99
