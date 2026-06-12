"""
Application configuration loaded from environment variables.
"""
import os

MONGODB_URL = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
DATABASE_NAME = os.getenv("MONGODB_DATABASE", "sentiment_analysis")
COLLECTION_NAME = os.getenv("MONGODB_COLLECTION", "predictions")

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if origin.strip()
]

MODEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "model", "saved_model")
)
MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")

LABEL_MAP = {-1: "Negative", 0: "Neutral", 1: "Positive"}
