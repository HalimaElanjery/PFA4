import logging
from typing import Tuple

logger = logging.getLogger("sentiment_api.xlmr")

class XLMRModel:
    def __init__(self, model_name: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment"):
        self.model_name = model_name
        self.pipeline = None
        self._load()

    def _load(self):
        try:
            from transformers import pipeline as hf_pipeline
            # use return_all_scores=False to get a single label + score
            self.pipeline = hf_pipeline("sentiment-analysis", model=self.model_name, top_k=1)
            logger.info("Loaded XLM-RoBERTa pipeline: %s", self.model_name)
        except Exception as exc:
            logger.warning("Failed to load XLM-R pipeline: %s", exc)
            self.pipeline = None

    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def predict(self, text: str) -> Tuple[int, float]:
        """Return (sentiment_value, confidence) where sentiment_value is -1/0/1."""
        if not self.is_loaded():
            raise RuntimeError("XLM-R pipeline not loaded")

        try:
            out = self.pipeline(text[:512])
            if not out:
                raise RuntimeError("Empty pipeline output")

            item = out[0]
            if isinstance(item, list) and item:
                item = item[0]

            if not isinstance(item, dict):
                raise RuntimeError(f"Unexpected XLM-R output format: {type(item)}")

            label = str(item.get("label", "")).lower()
            score = float(item.get("score", 0.0))

            if "pos" in label or "positive" in label:
                return 1, score
            if "neg" in label or "negative" in label:
                return -1, score
            if "neu" in label or "neutral" in label:
                return 0, score

            # Fallback: if label numeric mapping
            if label.isdigit():
                idx = int(label)
                if idx == 0:
                    return -1, score
                if idx == 1:
                    return 0, score
                if idx == 2:
                    return 1, score

            return 0, score
        except Exception as exc:
            logger.exception("XLM-R prediction failed: %s", exc)
            raise
