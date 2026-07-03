import logging
from typing import Optional, Tuple
try:
    from ..config import MODEL_PATH, VECTORIZER_PATH
except Exception:
    from config import MODEL_PATH, VECTORIZER_PATH
import time
import threading

logger = logging.getLogger("sentiment_api.model_manager")

_manager = None

class ModelManager:
    def __init__(self):
        self.tfidf = None
        self.xlmr = None
        self.active = "tfidf"
        # XLM-R loading status
        self.xlmr_loading = False
        self.xlmr_loaded = False
        self.xlmr_load_start = None
        self.xlmr_load_end = None
        self.xlmr_error = None
        self.xlmr_model_name = None
        self._init_tfidf()

    def _init_tfidf(self):
        try:
            from .tfidf_model import TFIDFModel
            self.tfidf = TFIDFModel(MODEL_PATH, VECTORIZER_PATH)
        except Exception as exc:
            logger.warning("Failed to init TF-IDF model: %s", exc)
            self.tfidf = None

    def init_xlmr(self, model_name: str = None):
        """Synchronous load of XLM-R. Sets status flags."""
        if self.xlmr_loaded:
            return True
        try:
            self.xlmr_loading = True
            self.xlmr_load_start = time.time()
            self.xlmr_error = None
            if model_name:
                self.xlmr_model_name = model_name
            from .xlmr_model import XLMRModel
            self.xlmr = XLMRModel(model_name=self.xlmr_model_name) if self.xlmr_model_name else XLMRModel()
            self.xlmr_loaded = bool(self.xlmr and self.xlmr.is_loaded())
            return self.xlmr_loaded
        except Exception as exc:
            logger.exception("Failed to init XLM-R model: %s", exc)
            self.xlmr = None
            self.xlmr_error = str(exc)
            self.xlmr_loaded = False
            return False
        finally:
            self.xlmr_load_end = time.time()
            self.xlmr_loading = False

    def load_xlmr_background(self, model_name: str = None) -> bool:
        """Start loading XLM-R in a background thread. Returns True if started."""
        if self.xlmr_loaded or self.xlmr_loading:
            return False
        if model_name:
            self.xlmr_model_name = model_name

        def _loader():
            try:
                self.init_xlmr()
            except Exception:
                # init_xlmr handles errors
                pass

        t = threading.Thread(target=_loader, daemon=True)
        t.start()
        return True

    def get_model_status(self) -> dict:
        xlmr_available = bool(self.xlmr and self.xlmr.is_loaded())
        if self.xlmr_loading:
            xlmr_status = "loading"
        elif xlmr_available:
            xlmr_status = "loaded"
        elif self.xlmr_error:
            xlmr_status = "failed"
        else:
            xlmr_status = "not_started"

        load_time = None
        if self.xlmr_load_start and self.xlmr_load_end:
            load_time = float(self.xlmr_load_end - self.xlmr_load_start)

        return {
            "active_model": self.active,
            "tfidf_available": bool(self.tfidf and self.tfidf.is_loaded()),
            "xlmr_available": xlmr_available,
            "xlmr_status": xlmr_status,
            "xlmr_loading": self.xlmr_loading,
            "xlmr_load_start": self.xlmr_load_start,
            "xlmr_load_end": self.xlmr_load_end,
            "xlmr_load_time_seconds": load_time,
            "xlmr_error": self.xlmr_error,
        }

    def set_active(self, mode: str):
        if mode not in ("tfidf", "xlmr"):
            raise ValueError("mode must be 'tfidf' or 'xlmr'")
        self.active = mode

    def get_active(self) -> str:
        return self.active

    def predict(self, text: str, language: Optional[str] = None) -> dict:
        """Predict using the active model. Returns dict with keys:
        sentiment_value, sentiment_label, confidence, model_used, explanations(optional)
        """
        # Prefer the chosen model; fallback to tfidf
        if self.active == "xlmr":
            if self.xlmr and self.xlmr.is_loaded():
                try:
                    val, conf = self.xlmr.predict(text)
                    return {"sentiment_value": val, "confidence": conf, "model_used": "xlmr"}
                except Exception:
                    logger.warning("XLM-R failed; falling back to TF-IDF")

        # Default TF-IDF
        if self.tfidf and self.tfidf.is_loaded():
            val, conf = self.tfidf.predict(text)
            return {"sentiment_value": val, "confidence": conf, "model_used": "tfidf"}

        raise RuntimeError("No model available for prediction")


def get_manager() -> ModelManager:
    global _manager
    if _manager is None:
        _manager = ModelManager()
    return _manager
