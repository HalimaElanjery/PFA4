"""
Shared text preprocessing for inference (must match training pipeline).
"""

from preprocessing.clean_text import clean_text

LABEL_TO_NAME = {-1: "Negative", 0: "Neutral", 1: "Positive"}
NAME_TO_LABEL = {"Negative": -1, "Neutral": 0, "Positive": 1}


def preprocess_for_inference(text: str) -> str:
    """Apply the same cleaning used during dataset preparation."""
    return clean_text(text)
