"""
Prediction module for the TF-IDF sentiment model.
"""

import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from preprocessing.clean_text import clean_text

MODEL_DIR = os.path.join(".", "saved_model")
LABEL_MAP = {
    -1: "Negative",
     0: "Neutral",
     1: "Positive",
}


def load_model(model_path=None, vectorizer_path=None):
    model_path = model_path or os.path.join(MODEL_DIR, "sentiment_model.pkl")
    vectorizer_path = vectorizer_path or os.path.join(MODEL_DIR, "vectorizer.pkl")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


def predict_text(text, model, vectorizer):
    processed = clean_text(text)
    text_vector = vectorizer.transform([processed])
    prediction = model.predict(text_vector)[0]
    return prediction, LABEL_MAP.get(prediction, "Inconnu")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Predict sentiment for a text.")
    parser.add_argument("text", help="Text to predict")
    args = parser.parse_args()

    model, vectorizer = load_model()
    label_value, label_name = predict_text(args.text, model, vectorizer)

    print(f"Text: {args.text}")
    print(f"Label: {label_value} ({label_name})")


if __name__ == "__main__":
    main()
