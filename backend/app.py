"""
FastAPI backend for sentiment analysis with MongoDB integration and advanced analytics.
"""

from contextlib import asynccontextmanager
from datetime import datetime
import io
import logging
import os
import re
import sys
import csv
from typing import List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd

try:
    from .config import CORS_ORIGINS, LABEL_MAP, MODEL_PATH, VECTORIZER_PATH
    from .mongodb import close_db_client, get_db_client
    from preprocessing.clean_text import clean_text
    from .explainability.explain import explain_prediction
    from .bulk_analysis.bulk import process_bulk_analysis
    from .evaluation.eval import get_comparison_metrics
except ImportError:
    ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if ROOT_DIR not in sys.path:
        sys.path.insert(0, ROOT_DIR)
    from config import CORS_ORIGINS, LABEL_MAP, MODEL_PATH, VECTORIZER_PATH
    from mongodb import close_db_client, get_db_client
    from preprocessing.clean_text import clean_text
    from explainability.explain import explain_prediction
    from bulk_analysis.bulk import process_bulk_analysis
    from evaluation.eval import get_comparison_metrics

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("sentiment_api")

try:
    from .models.model_manager import get_manager
except Exception:
    from models.model_manager import get_manager


# Backwards-compatible globals (delegated to ModelManager)
_multilingual_pipeline = None


FRENCH_TO_EN_MAPPING = {
    "le produit est": "the product is",
    "produit est": "product is",
    "le produit": "the product",
    "produit": "product",
    "est": "is",
    "très mauvaise qualité": "very poor quality",
    "mauvaise qualité": "poor quality",
    "mauvais": "bad",
    "mauvaise": "bad",
    "s'est cassé": "broke",
    "s est casse": "broke",
    "cassé": "broken",
    "casser": "break",
    "dès le premier jour": "from the first day",
    "premier jour": "first day",
    "jour d'utilisation": "day of use",
    "jour d utilisation": "day of use",
    "ne fonctionne pas": "does not work",
    "fonctionne pas": "does not work",
    "fonctionne": "works",
    "livraison": "delivery",
    "très": "very",
    "horrible": "horrible",
    "terrible": "terrible",
    "inacceptable": "unacceptable",
    "décevant": "disappointing",
    "cher": "expensive",
    "lent": "slow",
    "problème": "problem",
    "probleme": "problem",
    "pas": "not",
    "excellent": "excellent",
    "bon": "good",
    "bonne": "good",
    "super": "great",
    "utilisation": "use",
    "service": "service",
}

FRENCH_NEGATIVE_WORDS = {
    "mauvaise", "mauvais", "horrible", "terrible", "cassé", "casse", "inacceptable",
    "décevant", "lent", "problème", "probleme", "médiocre", "nul",
    "faible", "pauvre", "pourri", "abîmé", "cassée"
}
FRENCH_POSITIVE_WORDS = {
    "bon", "bonne", "excellent", "parfait", "super", "incroyable", "formidable",
    "fantastique", "magnifique", "rapide", "propre", "fiable", "parfait"
}


def is_likely_french(text: str) -> bool:
    if not text:
        return False

    if any(ch in text for ch in "éèêëàâäôöùûüçœæ"):
        return True

    words = re.findall(r"[\w'-]+", text.lower())
    french_keywords = {
        "le", "la", "les", "et", "dans", "pour", "sur", "c'est", "ce", "que",
        "pas", "mais", "très", "qualité", "mauvaise", "produit", "jour", "utilisation",
        "s'est", "cette", "bonne", "mauvais", "fonctionne", "livraison", "cher", "service"
    }
    matches = sum(1 for word in words if word in french_keywords)
    return matches >= 2


def detect_language(text: str) -> str:
    """Detect the language of `text`. Returns ISO language codes or 'darija' for Moroccan Arabic dialect."""
    if not text or not text.strip():
        return "und"

    # Arabic script -> likely Arabic (could be dialect)
    if re.search(r"[\u0600-\u06FF]", text):
        # crude darija detection via common romanized darija words
        lower = text.lower()
        darija_indicators = ["mzyan", "bzaf", "3ndi", "wakha", "salam", "lah" , "hachouma"]
        if any(tok in lower for tok in darija_indicators):
            return "darija"
        return "ar"

    # Try langdetect if available
    try:
        from langdetect import detect

        lang = detect(text)
        # If langdetect returns English but the text looks French, prefer French.
        if lang.startswith("en") and is_likely_french(text):
            return "fr"
        # Map two-letter codes to our supported set
        if lang.startswith("en"):
            return "en"
        if lang.startswith("fr"):
            return "fr"
        if lang.startswith("es"):
            return "es"
        if lang.startswith("de"):
            return "de"
        if lang.startswith("it"):
            return "it"
        if lang.startswith("pt"):
            return "pt"
        if lang.startswith("tr"):
            return "tr"
        if lang.startswith("ar"):
            return "ar"
        return lang
    except Exception:
        # Fallback heuristics based on keywords
        lower = text.lower()
        if any(w in lower for w in [" le ", " la ", " et ", " pas ", " très ", "bonjour", "bonsoir", "au revoir"]):
            return "fr"
        if any(w in lower for w in [" el ", " la ", " que ", " muy ", " excelente "]):
            return "es"
        if any(ch.isalpha() for ch in text):
            return "en"
        return "und"


def fallback_translate(text: str) -> str:
    translated = text.lower()
    for fr, en in sorted(FRENCH_TO_EN_MAPPING.items(), key=lambda item: len(item[0]), reverse=True):
        translated = re.sub(rf"\b{re.escape(fr)}\b", en, translated)
    return translated


def translate_to_english(text: str) -> str:
    if not is_likely_french(text):
        return text

    translated = fallback_translate(text)
    logger.info("Using fallback French-to-English translation: %s -> %s", text, translated)
    return translated


def load_multilingual_pipeline():
    """Attempt to load a multilingual sentiment pipeline from Hugging Face."""
    manager = get_manager()
    if manager.xlmr_loaded and manager.xlmr and manager.xlmr.is_loaded():
        return manager.xlmr.pipeline
    # If loading in progress, return None (not yet available)
    if manager.xlmr_loading:
        logger.info("XLM-R pipeline is loading in background")
        return None
    # No pipeline available
    logger.info("XLM-R pipeline not available")
    return None


def french_sentiment_override(text: str) -> Optional[int]:
    if not is_likely_french(text):
        return None

    words = re.findall(r"[\w'-]+", text.lower())
    neg_count = sum(1 for word in words if word in FRENCH_NEGATIVE_WORDS)
    pos_count = sum(1 for word in words if word in FRENCH_POSITIVE_WORDS)

    if neg_count >= 2 and neg_count > pos_count:
        return -1
    if pos_count >= 2 and pos_count > neg_count:
        return 1
    return None


class ConnectionManager:
    """Manage active WebSocket connections."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)

        for connection in disconnected:
            self.disconnect(connection)


manager = ConnectionManager()


def load_model():
    """Load model and vectorizer from disk."""
    # Backwards-compatible API: return (model, vectorizer) from TF-IDF wrapper
    try:
        manager = get_manager()
        if manager.tfidf and manager.tfidf.is_loaded():
            return manager.tfidf.model, manager.tfidf.vectorizer
        return None, None
    except Exception as exc:
        logger.exception("Error accessing TF-IDF model from manager: %s", exc)
        return None, None


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class ExplanationItem(BaseModel):
    word: str
    influence: float


class PredictionResponse(BaseModel):
    text: str
    sentiment: str
    sentiment_value: int
    language: Optional[str] = None
    confidence: Optional[float] = None
    model_used: Optional[str] = None
    timestamp: str
    db_saved: bool
    db_connected: bool
    id: Optional[str] = None
    explanations: Optional[List[ExplanationItem]] = None


class BulkRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1)


class ModelSelectRequest(BaseModel):
    model: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup application resources."""
    logger.info("Starting Sentiment Analysis API with Advanced Analytics")
    # Ensure TF-IDF is loaded via manager and start XLM-R loading in background
    manager = get_manager()
    # TF-IDF availability
    tfidf_ok = bool(manager.tfidf and manager.tfidf.is_loaded())
    logger.info("TF-IDF loaded: %s", tfidf_ok)

    # Start XLM-R background load (non-blocking)
    try:
        started = manager.load_xlmr_background()
        if started:
            logger.info("Started background loading of XLM-R model")
        else:
            logger.info("XLM-R load already in progress or loaded")
    except Exception as exc:
        logger.warning("Failed to start background XLM-R load: %s", exc)

    db = get_db_client()
    logger.info("MongoDB connected: %s", db.collection is not None)

    yield

    logger.info("Shutting down Sentiment Analysis API")
    close_db_client()


app = FastAPI(
    title="Sentiment Analysis API (PFA)",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "Social Sentiment & Analytics API (PFA)", "docs": "/docs"}


@app.get("/health")
async def health():
    model, _ = load_model()
    db = get_db_client()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "db_connected": db.collection is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Predict sentiment, compute XAI explanation, and save to database."""
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    model, vectorizer = load_model()
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Detect language and prepare text
        detected_lang = detect_language(text)
        text_to_predict = translate_to_english(text) if detected_lang in ("fr",) else text
        logger.info("/predict incoming text: %s", text)
        model_mgr = get_manager()
        preserve_unicode = model_mgr.get_active() == "xlmr" or not text_to_predict.isascii()
        processed_text = clean_text(text_to_predict, preserve_unicode=preserve_unicode)
        logger.info("/predict text_for_clean: %s", text_to_predict)
        logger.info("/predict preserve_unicode=%s", preserve_unicode)
        logger.info("/predict processed_text (len=%d): %s", len(processed_text), processed_text)
        override_prediction = None

        # Only apply French override when TF-IDF is actually the active model.
        if detected_lang == "fr" and model_mgr.get_active() == "tfidf":
            override_prediction = french_sentiment_override(text)

        if override_prediction is not None:
            prediction_value = override_prediction
            confidence = 1.0
            model_used = "tfidf"
        else:
            try:
                if model_mgr.xlmr and model_mgr.xlmr.is_loaded() and detected_lang != "en":
                    val, conf = model_mgr.xlmr.predict(processed_text)
                    pred_res = {"sentiment_value": val, "confidence": conf, "model_used": "xlmr"}
                else:
                    pred_res = model_mgr.predict(processed_text, language=detected_lang)

                prediction_value = pred_res.get("sentiment_value")
                confidence = float(pred_res.get("confidence", 0.0))
                model_used = pred_res.get("model_used")
            except Exception as exc:
                logger.warning("Multilingual prediction failed; falling back to TF-IDF if available: %s", exc)
                try:
                    pred_res = model_mgr.predict(processed_text, language=detected_lang)
                    prediction_value = pred_res.get("sentiment_value")
                    confidence = float(pred_res.get("confidence", 0.0))
                    model_used = pred_res.get("model_used")
                except Exception as exc2:
                    logger.exception("Prediction model unavailable: %s", exc2)
                    raise HTTPException(status_code=503, detail="Prediction model unavailable")


        sentiment = LABEL_MAP.get(prediction_value, "Unknown")

        # Explainable AI (Local Word Influence) - only for TF-IDF (vector-based) model
        explanations = []
        try:
            if model_used == "tfidf" and model_mgr.tfidf and model_mgr.tfidf.is_loaded():
                explanations = explain_prediction(text, processed_text, prediction_value, model_mgr.tfidf.model, model_mgr.tfidf.vectorizer)
        except Exception:
            explanations = []

        db = get_db_client()
        db_saved = False
        stats = {}

        doc_id = None
        if db.collection is not None:
            # We add explanations to the database document
            document = {
                "text": text[:500],
                "sentiment": sentiment,
                "sentiment_value": prediction_value,
                "language": detected_lang,
                "confidence": float(confidence),
                "model_used": model_used,
                "explanations": explanations,
                "source": "single",
                "timestamp": datetime.now().isoformat(),
                "created_at": datetime.utcnow(),
            }
            res = db.collection.insert_one(document)
            doc_id = str(res.inserted_id)
            db_saved = doc_id is not None
            stats = db.get_sentiment_stats()
            try:
                lang_stats = db.get_sentiment_stats_by_language()
                stats["by_language"] = lang_stats
            except Exception:
                stats["by_language"] = {}

        prediction_doc = {
            "id": doc_id,
            "text": text[:500],
            "sentiment": sentiment,
            "sentiment_value": prediction_value,
            "language": detected_lang,
            "confidence": float(confidence),
            "model_used": model_used,
            "timestamp": datetime.now().isoformat(),
            "db_saved": db_saved,
            "db_connected": db.collection is not None,
            "explanations": explanations,
        }

        logger.info(
            "Prediction: %s | saved=%s | explanations=%d",
            sentiment,
            db_saved,
            len(explanations)
        )

        await manager.broadcast({"type": "prediction", "payload": prediction_doc})

        if stats:
            await manager.broadcast({"type": "stats", "payload": stats})

        return prediction_doc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error while predicting sentiment: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed.")


@app.post("/bulk-predict")
async def bulk_predict(request: BulkRequest):
    """Analyze multiple comments, perform topic modeling, generate insights and return results."""
    if len(request.texts) == 0:
        raise HTTPException(status_code=400, detail="Text list cannot be empty")
        
    try:
        results = await process_bulk_analysis(request.texts, ws_manager=manager)
        return results
    except Exception as exc:
        logger.exception("Error in bulk analysis: %s", exc)
        raise HTTPException(status_code=500, detail=f"Bulk analysis failed: {str(exc)}")


@app.post("/bulk-predict/file")
async def bulk_predict_file(file: UploadFile = File(...)):
    """Parse comments from an uploaded CSV or TXT file and run bulk analysis."""
    contents = await file.read()
    filename = file.filename.lower()
    
    try:
        text_str = contents.decode("utf-8", errors="ignore")
        texts = []
        
        if filename.endswith(".csv"):
            df = pd.read_csv(io.StringIO(text_str))
            if df.empty:
                raise HTTPException(status_code=400, detail="CSV file is empty")
            
            # Look for a text-like column
            target_col = None
            keywords = ["text", "comment", "review", "message", "commentaire", "content", "body"]
            for col in df.columns:
                if any(kw in col.lower() for kw in keywords):
                    target_col = col
                    break
            
            if target_col is None:
                # Fallback to the first column
                target_col = df.columns[0]
                
            texts = df[target_col].dropna().astype(str).tolist()
        else:
            # Parse TXT file
            # Standard: comments separated by double newlines or single newlines
            if "\n\n" in text_str:
                texts = [t.strip() for t in text_str.split("\n\n") if t.strip()]
            else:
                texts = [t.strip() for t in text_str.split("\n") if t.strip()]
                
        # Filter empty lines
        texts = [t for t in texts if len(t.strip()) > 1]
        
        if not texts:
            raise HTTPException(status_code=400, detail="No valid comments found in file")
            
        logger.info("Parsed %d comments from file %s", len(texts), file.filename)
        results = await process_bulk_analysis(texts, ws_manager=manager)
        return results
        
    except Exception as exc:
        logger.exception("File bulk processing failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to process file: {str(exc)}")


@app.get("/evaluation/compare")
async def compare_models():
    """Retrieve metrics comparing current TF-IDF model and a multilingual BERT model."""
    metrics = get_comparison_metrics()
    return metrics


@app.post("/model/select")
async def select_model(selection: ModelSelectRequest):
    """Select active prediction model: 'tfidf' or 'xlmr'."""
    model = selection.model
    manager = get_manager()
    if model not in ("tfidf", "xlmr"):
        raise HTTPException(status_code=400, detail="model must be 'tfidf' or 'xlmr'")

    if model == "xlmr":
        if manager.xlmr_loading:
            manager.set_active(model)
            return {
                "model": manager.get_active(),
                "message": "XLM-R is still loading in the background",
            }
        if not manager.xlmr_loaded:
            ok = manager.init_xlmr()
            if not ok or not (manager.xlmr and manager.xlmr.is_loaded()):
                raise HTTPException(status_code=503, detail="Failed to load XLM-R model")

    manager.set_active(model)
    return {"model": manager.get_active()}


@app.get("/model/status")
async def model_status():
    """Return current model selection and availability."""
    manager = get_manager()
    return manager.get_model_status()


@app.get("/analytics/latest-bulk")
async def get_latest_bulk():
    """Retrieve the details of the most recent bulk analysis run."""
    db = get_db_client()
    if db.db is None:
        raise HTTPException(status_code=503, detail="Database not connected")
        
    try:
        latest = db.db["bulk_analyses"].find_one(sort=[("created_at", -1)])
        if not latest:
            return {"message": "No bulk runs available", "results": None}
            
        latest.pop("_id", None)
        return latest
    except Exception as exc:
        logger.exception("Error fetching latest bulk: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to retrieve latest analytics")


@app.get("/analytics/all-bulks")
async def get_all_bulks(limit: int = 10):
    """Retrieve previous bulk analysis runs."""
    db = get_db_client()
    if db.db is None:
        return {"bulks": []}
        
    try:
        bulks = db.db["bulk_analyses"].find().sort("created_at", -1).limit(limit)
        results = []
        for b in bulks:
            b.pop("_id", None)
            results.append(b)
        return {"bulks": results}
    except Exception as exc:
        logger.exception("Error getting all bulks: %s", exc)
        return {"bulks": []}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.get("/predictions")
async def get_predictions(limit: int = 10, offset: int = 0):
    """Get recent predictions from database."""
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 100")
    if offset < 0:
        raise HTTPException(status_code=400, detail="offset must be >= 0")

    db = get_db_client()
    predictions = db.get_predictions(limit=limit, offset=offset)
    return {"predictions": predictions}


@app.get("/stats")
async def get_stats():
    """Get sentiment statistics."""
    db = get_db_client()
    stats = db.get_sentiment_stats()
    try:
        stats_by_lang = db.get_sentiment_stats_by_language()
        stats["by_language"] = stats_by_lang
    except Exception:
        stats["by_language"] = {}
    return stats


@app.get("/stats/models")
async def get_stats_by_model():
    db = get_db_client()
    try:
        counts = db.get_prediction_counts_by_model()
        return {"models": counts}
    except Exception as exc:
        logger.exception("Error getting model stats: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to retrieve model stats")


@app.get("/stats/trend")
async def get_stats_trend(days: int = 7):
    """Get sentiment trend for the last N days."""
    if days < 1 or days > 90:
        raise HTTPException(status_code=400, detail="days must be between 1 and 90")

    db = get_db_client()
    return db.get_sentiment_trend(days=days)
