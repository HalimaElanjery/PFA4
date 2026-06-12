"""Shared pytest fixtures."""

import os
import pickle
import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


@pytest.fixture
def model_artifacts():
    model_path = os.path.join(PROJECT_ROOT, "model", "saved_model", "sentiment_model.pkl")
    vectorizer_path = os.path.join(PROJECT_ROOT, "model", "saved_model", "vectorizer.pkl")

    with open(model_path, "rb") as model_file:
        model = pickle.load(model_file)
    with open(vectorizer_path, "rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)

    return model, vectorizer


@pytest.fixture
def mock_mongodb():
    import mongomock

    client = mongomock.MongoClient()
    db = client["sentiment_analysis"]
    collection = db["predictions"]

    with patch("backend.mongodb.MongoClient", return_value=client):
        from backend import app as app_module
        from backend import mongodb as mongodb_module

        mongodb_module.reset_db_client()
        db_client = mongodb_module.get_db_client()
        db_client.client = client
        db_client.db = db
        db_client.collection = collection

        yield collection

        mongodb_module.reset_db_client()
        app_module._model = None
        app_module._vectorizer = None


@pytest.fixture
def api_client(mock_mongodb):
    from backend.app import app

    with TestClient(app) as client:
        yield client
