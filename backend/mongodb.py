"""
MongoDB integration for storing predictions.
"""

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
import logging
import os

from pymongo import MongoClient

try:
    from .config import COLLECTION_NAME, DATABASE_NAME, MONGODB_URL
except ImportError:
    from config import COLLECTION_NAME, DATABASE_NAME, MONGODB_URL

logger = logging.getLogger("sentiment_api.mongodb")


class MongoDBClient:
    """MongoDB client for storing and retrieving predictions."""

    def __init__(self, connection_string: str = MONGODB_URL):
        self.connection_string = connection_string
        self.client = None
        self.db = None
        self.collection = None

    def connect(self) -> bool:
        """Connect to MongoDB."""
        try:
            self.client = MongoClient(self.connection_string, serverSelectionTimeoutMS=5000)
            self.client.admin.command("ping")
            self.db = self.client[DATABASE_NAME]
            if COLLECTION_NAME not in self.db.list_collection_names():
                self.db.create_collection(COLLECTION_NAME)
            self.collection = self.db[COLLECTION_NAME]
            logger.info("MongoDB connected: %s.%s", DATABASE_NAME, COLLECTION_NAME)
            return True
        except Exception as exc:
            logger.warning("MongoDB connection failed (%s): %s", self.connection_string, exc)
            self.collection = None
            return False

    def disconnect(self):
        """Close MongoDB connection."""
        if self.client:
            self.client.close()
            logger.info("MongoDB disconnected")

    def save_prediction(self, text: str, sentiment: str, sentiment_value: int) -> Optional[str]:
        """Save a prediction to MongoDB."""
        if self.collection is None:
            return None

        try:
            document = {
                "text": text,
                "sentiment": sentiment,
                "sentiment_value": sentiment_value,
                "timestamp": datetime.now().isoformat(),
                "created_at": datetime.now(timezone.utc),
            }
            result = self.collection.insert_one(document)
            return str(result.inserted_id)
        except Exception as exc:
            logger.error("Error saving prediction: %s", exc)
            return None

    def get_predictions(self, limit: int = 10, offset: int = 0) -> List[Dict]:
        """Get recent predictions."""
        if self.collection is None:
            return []

        try:
            predictions = (
                self.collection.find()
                .sort("created_at", -1)
                .skip(offset)
                .limit(limit)
            )

            return [
                {
                    "id": str(prediction["_id"]),
                    "text": prediction["text"],
                    "sentiment": prediction["sentiment"],
                    "sentiment_value": prediction["sentiment_value"],
                    "timestamp": prediction["timestamp"],
                }
                for prediction in predictions
            ]
        except Exception as exc:
            logger.error("Error retrieving predictions: %s", exc)
            return []

    def get_sentiment_stats(self) -> Dict:
        """Get sentiment distribution statistics."""
        if self.collection is None:
            return {"Positive": 0, "Neutral": 0, "Negative": 0, "total": 0}

        try:
            stats = self.collection.aggregate(
                [{"$group": {"_id": "$sentiment", "count": {"$sum": 1}}}]
            )

            result = {"Positive": 0, "Neutral": 0, "Negative": 0}
            total = 0
            for stat in stats:
                label = stat["_id"]
                count = stat["count"]
                if label in result:
                    result[label] = count
                    total += count

            result["total"] = total
            return result
        except Exception as exc:
            logger.error("Error getting stats: %s", exc)
            return {"Positive": 0, "Neutral": 0, "Negative": 0, "total": 0}

    def get_sentiment_stats_by_language(self) -> Dict:
        """Get sentiment distribution counts grouped by detected language."""
        if self.collection is None:
            return {}

        try:
            pipeline = [
                {
                    "$group": {
                        "_id": {"language": {"$ifNull": ["$language", "und"]}, "sentiment": "$sentiment"},
                        "count": {"$sum": 1},
                    }
                }
            ]

            rows = list(self.collection.aggregate(pipeline))
            lang_map = {}
            for row in rows:
                lang = row["_id"]["language"]
                sentiment = row["_id"]["sentiment"]
                count = row["count"]
                if lang not in lang_map:
                    lang_map[lang] = {"Positive": 0, "Neutral": 0, "Negative": 0, "total": 0}
                if sentiment in lang_map[lang]:
                    lang_map[lang][sentiment] = count
                    lang_map[lang]["total"] += count

            return lang_map
        except Exception as exc:
            logger.error("Error getting stats by language: %s", exc)
            return {}

    def get_prediction_counts_by_model(self) -> Dict:
        """Return counts of predictions grouped by model_used."""
        if self.collection is None:
            return {}

        try:
            pipeline = [
                {"$group": {"_id": {"model": {"$ifNull": ["$model_used", "unknown"]}}, "count": {"$sum": 1}}}
            ]
            rows = list(self.collection.aggregate(pipeline))
            out = {}
            for row in rows:
                model = row["_id"]["model"]
                out[model] = row["count"]
            return out
        except Exception as exc:
            logger.error("Error getting counts by model: %s", exc)
            return {}

    def delete_old_predictions(self, days: int = 30) -> int:
        """Delete predictions older than specified days."""
        if self.collection is None:
            return 0

        try:
            cutoff_date = datetime.now(timezone.utc) - timedelta(days=days)
            result = self.collection.delete_many({"created_at": {"$lt": cutoff_date}})
            return result.deleted_count
        except Exception as exc:
            logger.error("Error deleting predictions: %s", exc)
            return 0

    def clear_collection(self) -> bool:
        """Clear all predictions from collection."""
        if self.collection is None:
            return False

        try:
            self.collection.delete_many({})
            logger.info("Collection cleared")
            return True
        except Exception as exc:
            logger.error("Error clearing collection: %s", exc)
            return False

    def get_sentiment_trend(self, days: int = 7) -> Dict:
        """Get daily sentiment trend for the dashboard."""
        if self.collection is None:
            return {"trend": []}

        try:
            cutoff_date = datetime.now(timezone.utc) - timedelta(days=days)

            pipeline = [
                {"$match": {"created_at": {"$gte": cutoff_date}}},
                {
                    "$project": {
                        "date": {
                            "$dateToString": {
                                "format": "%Y-%m-%d",
                                "date": "$created_at",
                            }
                        },
                        "sentiment": 1,
                    }
                },
                {
                    "$group": {
                        "_id": {"date": "$date", "sentiment": "$sentiment"},
                        "count": {"$sum": 1},
                    }
                },
                {"$sort": {"_id.date": 1}},
            ]

            rows = list(self.collection.aggregate(pipeline))
            trend_map = {}
            for row in rows:
                date = row["_id"]["date"]
                sentiment = row["_id"]["sentiment"]
                count = row["count"]
                if date not in trend_map:
                    trend_map[date] = {
                        "date": date,
                        "Positive": 0,
                        "Neutral": 0,
                        "Negative": 0,
                    }
                if sentiment in trend_map[date]:
                    trend_map[date][sentiment] = count

            return {"trend": list(trend_map.values())}
        except Exception as exc:
            logger.error("Error getting sentiment trend: %s", exc)
            return {"trend": []}


_db_client: Optional[MongoDBClient] = None


def get_db_client() -> MongoDBClient:
    """Get or create MongoDB client."""
    global _db_client

    if _db_client is None:
        _db_client = MongoDBClient()
        _db_client.connect()
    elif _db_client.collection is None or _db_client.db is None:
        # Retry connection if previous attempt failed
        _db_client.connect()

    return _db_client


def close_db_client():
    """Close MongoDB client."""
    global _db_client

    if _db_client:
        _db_client.disconnect()
        _db_client = None


def reset_db_client():
    """Reset global client (used in tests)."""
    close_db_client()
