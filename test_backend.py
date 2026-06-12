#!/usr/bin/env python3
"""
Test script for sentiment analysis backend components.
"""

import os
import sys
import pickle


def test_model_loading():
    """Test if model and vectorizer can be loaded."""
    try:
        model_path = os.path.join("model", "saved_model", "sentiment_model.pkl")
        vectorizer_path = os.path.join("model", "saved_model", "vectorizer.pkl")

        print("Testing model loading...")
        print(f"Model path: {model_path}")
        print(f"Vectorizer path: {vectorizer_path}")

        if not os.path.exists(model_path):
            print("[FAIL] Model file not found")
            return False

        if not os.path.exists(vectorizer_path):
            print("[FAIL] Vectorizer file not found")
            return False

        with open(model_path, "rb") as f:
            model = pickle.load(f)

        with open(vectorizer_path, "rb") as f:
            vectorizer = pickle.load(f)

        print("[OK] Model loaded successfully")
        print(f"Model type: {type(model)}")
        print(f"Vectorizer type: {type(vectorizer)}")

        test_texts = [
            "I love this product!",
            "This is terrible",
            "It's okay",
        ]

        label_map = {-1: "Negative", 0: "Neutral", 1: "Positive"}
        for text in test_texts:
            text_vector = vectorizer.transform([text])
            prediction = model.predict(text_vector)[0]
            sentiment = label_map.get(prediction, "Unknown")
            print(f"Text: '{text}' -> {sentiment} ({prediction})")

        return True

    except Exception as e:
        print(f"[FAIL] Error loading model: {e}")
        return False


def test_mongodb_connection():
    """Test MongoDB connection."""
    try:
        from backend.mongodb import MongoDBClient

        print("Testing MongoDB connection...")
        client = MongoDBClient()
        connected = client.connect()

        if connected:
            print("[OK] MongoDB connected successfully")
            stats = client.get_sentiment_stats()
            print(f"Stats: {stats}")
            client.disconnect()
            return True

        print("[WARN] MongoDB connection failed (service may be stopped)")
        return False

    except Exception as e:
        print(f"[FAIL] Error testing MongoDB: {e}")
        return False


if __name__ == "__main__":
    print("=== Sentiment Analysis Backend Test ===\n")
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    model_ok = test_model_loading()
    print()
    mongodb_ok = test_mongodb_connection()
    print()

    print("=== Test Results ===")
    print(f"Model loading: {'PASS' if model_ok else 'FAIL'}")
    print(f"MongoDB connection: {'PASS' if mongodb_ok else 'WARN/FAIL'}")

    if model_ok:
        print("Backend ML components are working.")
    else:
        print("Some components need fixing.")
        sys.exit(1)
