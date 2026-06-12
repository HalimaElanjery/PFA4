"""MongoDB integration tests using mongomock."""

from datetime import datetime, timezone

from backend.mongodb import MongoDBClient


def test_save_and_fetch_prediction():
    import mongomock

    client = mongomock.MongoClient()
    db_client = MongoDBClient()
    db_client.client = client
    db_client.db = client["sentiment_analysis"]
    db_client.collection = db_client.db["predictions"]

    doc_id = db_client.save_prediction("hello world", "Positive", 1)
    assert doc_id is not None

    predictions = db_client.get_predictions(limit=1)
    assert len(predictions) == 1
    assert predictions[0]["text"] == "hello world"
    assert predictions[0]["sentiment"] == "Positive"


def test_sentiment_stats():
    import mongomock

    client = mongomock.MongoClient()
    db_client = MongoDBClient()
    db_client.client = client
    db_client.db = client["sentiment_analysis"]
    db_client.collection = db_client.db["predictions"]

    db_client.save_prediction("positive text", "Positive", 1)
    db_client.save_prediction("negative text", "Negative", -1)
    db_client.save_prediction("neutral text", "Neutral", 0)

    stats = db_client.get_sentiment_stats()
    assert stats["total"] == 3
    assert stats["Positive"] == 1
    assert stats["Negative"] == 1
    assert stats["Neutral"] == 1


def test_sentiment_trend():
    import mongomock

    client = mongomock.MongoClient()
    db_client = MongoDBClient()
    db_client.client = client
    db_client.db = client["sentiment_analysis"]
    db_client.collection = db_client.db["predictions"]

    db_client.collection.insert_one(
        {
            "text": "trend sample",
            "sentiment": "Positive",
            "sentiment_value": 1,
            "timestamp": datetime.now().isoformat(),
            "created_at": datetime.now(timezone.utc),
        }
    )

    trend = db_client.get_sentiment_trend(days=7)
    assert len(trend["trend"]) >= 1
