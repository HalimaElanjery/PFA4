"""
FastAPI backend for sentiment analysis with MongoDB integration.
"""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import logging
import pickle
import sys

try:
    from .config import CORS_ORIGINS, LABEL_MAP, MODEL_PATH, VECTORIZER_PATH
    from .mongodb import close_db_client, get_db_client
except ImportError:
    from config import CORS_ORIGINS, LABEL_MAP, MODEL_PATH, VECTORIZER_PATH
    from mongodb import close_db_client, get_db_client

from preprocessing.clean_text import clean_text

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("sentiment_api")

_model = None
_vectorizer = None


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
    global _model, _vectorizer

    if _model is not None and _vectorizer is not None:
        return _model, _vectorizer

    try:
        with open(MODEL_PATH, "rb") as model_file:
            _model = pickle.load(model_file)

        with open(VECTORIZER_PATH, "rb") as vectorizer_file:
            _vectorizer = pickle.load(vectorizer_file)

        logger.info("Model artifacts loaded from %s", MODEL_PATH)
        return _model, _vectorizer
    except FileNotFoundError as exc:
        logger.error("Model artifact not found: %s", exc)
        return None, None
    except Exception as exc:
        logger.exception("Error loading model: %s", exc)
        return None, None


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class PredictionResponse(BaseModel):
    text: str
    sentiment: str
    sentiment_value: int
    timestamp: str
    db_saved: bool
    db_connected: bool
    id: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup application resources."""
    logger.info("Starting Sentiment Analysis API")
    model, _ = load_model()
    logger.info("Model loaded: %s", model is not None)

    db = get_db_client()
    logger.info("MongoDB connected: %s", db.collection is not None)

    yield

    logger.info("Shutting down Sentiment Analysis API")
    close_db_client()


app = FastAPI(
    title="Sentiment Analysis API",
    version="1.0.0",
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
    return {"message": "Sentiment Analysis API", "docs": "/docs"}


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
    """Predict sentiment and save to database."""
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    model, vectorizer = load_model()
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        processed_text = clean_text(text)
        if not processed_text:
            raise HTTPException(status_code=400, detail="Text is empty after preprocessing")

        text_vector = vectorizer.transform([processed_text])
        prediction = int(model.predict(text_vector)[0])
        sentiment = LABEL_MAP.get(prediction, "Unknown")

        db = get_db_client()
        db_saved = False
        stats = {}

        doc_id = None
        if db.collection is not None:
            doc_id = db.save_prediction(text[:200], sentiment, prediction)
            db_saved = doc_id is not None
            stats = db.get_sentiment_stats()

        prediction_doc = {
            "id": doc_id,
            "text": text[:200],
            "sentiment": sentiment,
            "sentiment_value": prediction,
            "timestamp": datetime.now().isoformat(),
            "db_saved": db_saved,
            "db_connected": db.collection is not None,
        }

        logger.info(
            "Prediction: %s | saved=%s | db_connected=%s",
            sentiment,
            db_saved,
            db.collection is not None,
        )

        await manager.broadcast({"type": "prediction", "payload": prediction_doc})

        if stats:
            await manager.broadcast({"type": "stats", "payload": stats})

        return prediction_doc
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error while predicting sentiment")
        raise HTTPException(status_code=500, detail="Prediction failed. Check server logs.")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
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
    return db.get_sentiment_stats()


@app.get("/stats/trend")
async def get_stats_trend(days: int = 7):
    """Get sentiment trend for the last N days."""
    if days < 1 or days > 90:
        raise HTTPException(status_code=400, detail="days must be between 1 and 90")

    db = get_db_client()
    return db.get_sentiment_trend(days=days)
