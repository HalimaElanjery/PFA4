import logging
import os
import pickle
from typing import Optional, Tuple

logger = logging.getLogger("sentiment_api.tfidf")

class TFIDFModel:
    def __init__(self, model_path: str, vectorizer_path: str):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.model = None
        self.vectorizer = None
        self._load()

    def _load(self):
        try:
            with open(self.model_path, "rb") as f:
                self.model = pickle.load(f)
            with open(self.vectorizer_path, "rb") as f:
                self.vectorizer = pickle.load(f)
            logger.info("TF-IDF model and vectorizer loaded from disk")
        except Exception as exc:
            logger.exception("Error loading TF-IDF artifacts: %s", exc)

    def is_loaded(self) -> bool:
        return self.model is not None and self.vectorizer is not None

    def predict(self, text: str) -> Tuple[int, float]:
        """Return (sentiment_value, confidence).
        sentiment_value should match LABEL_MAP keys (e.g., -1, 0, 1)
        """
        if not self.is_loaded():
            raise RuntimeError("TF-IDF model not loaded")

        X = self.vectorizer.transform([text])
        pred = int(self.model.predict(X)[0])
        conf = 0.0
        try:
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(X)[0]
                # Get probability for predicted class
                conf = float(max(probs))
        except Exception:
            conf = 0.0
        return pred, conf
