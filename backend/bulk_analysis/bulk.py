"""
Bulk Analysis orchestrator to handle processing of multiple comments.
"""

from datetime import datetime, timezone
import logging
from typing import Dict, List
import uuid

try:
    from ..analytics.analytics import get_word_frequencies
    from ..config import LABEL_MAP
    from ..explainability.explain import explain_prediction
    from ..insights.engine import generate_insights
    from ..mongodb import get_db_client
    from preprocessing.clean_text import clean_text
    from ..topic_modeling.topic import extract_topics
except ImportError:
    from analytics.analytics import get_word_frequencies
    from config import LABEL_MAP
    from explainability.explain import explain_prediction
    from insights.engine import generate_insights
    from mongodb import get_db_client
    from preprocessing.clean_text import clean_text
    from topic_modeling.topic import extract_topics

logger = logging.getLogger("sentiment_api.bulk_analysis")


async def process_bulk_analysis(texts: List[str], ws_manager=None) -> Dict:
    """
    Process a list of texts, predicting sentiment, saving results to MongoDB,
    and compiling aggregate stats, topic modeling, word cloud, and insights.
    Sends progress reports via the websocket manager if provided.
    """
    db_client = get_db_client()

    # Use the ModelManager singleton to predict (will handle tfidf/xlmr and fallbacks)
    try:
        from ..models.model_manager import get_manager
        manager = get_manager()
    except Exception:
        from models.model_manager import get_manager
        manager = get_manager()

    bulk_id = str(uuid.uuid4())
    total_comments = len(texts)

    # Broadcast initial progress
    if ws_manager:
        await ws_manager.broadcast(
            {
                "type": "bulk_progress",
                "payload": {
                    "bulk_id": bulk_id,
                    "status": "processing",
                    "progress": 5,
                    "message": f"Initialisation de l'analyse massive ({total_comments} textes)...",
                },
            }
        )

    predictions_docs = []
    sentiments_list = []
    clean_texts = []

    # Process comments
    try:
        from ..app import detect_language
    except Exception:
        from app import detect_language

    for idx, raw_text in enumerate(texts):
        text = raw_text.strip()
        if not text:
            continue

        try:
            lang = detect_language(text)
            preserve_unicode = manager.get_active() == "xlmr" or not text.isascii()
            cleaned = clean_text(text, preserve_unicode=preserve_unicode)
            if not cleaned:
                continue

            # Predict using the best available model for non-English text
            if manager.xlmr and manager.xlmr.is_loaded() and lang != "en":
                pred_val, confidence = manager.xlmr.predict(cleaned)
                model_used = "xlmr"
            else:
                pred_res = manager.predict(cleaned, language=lang)
                pred_val = int(pred_res.get("sentiment_value"))
                confidence = float(pred_res.get("confidence", 0.0))
                model_used = pred_res.get("model_used", "tfidf")
            sentiment = LABEL_MAP.get(pred_val, "Neutral")

            # Local Explainability only for TF-IDF
            explanations = []
            try:
                if model_used == "tfidf" and manager.tfidf and manager.tfidf.is_loaded():
                    explanations = explain_prediction(text, cleaned, pred_val, manager.tfidf.model, manager.tfidf.vectorizer)
            except Exception:
                explanations = []

            sentiments_list.append(sentiment)
            clean_texts.append(cleaned)

            # Keep only the first 500 characters of the text in database to optimize memory
            pred_doc = {
                "text": text[:500],
                "sentiment": sentiment,
                "sentiment_value": pred_val,
                "language": lang,
                "confidence": confidence,
                "model_used": model_used,
                "explanations": explanations,
                "bulk_id": bulk_id,
                "source": "bulk",
                "timestamp": datetime.now().isoformat(),
                "created_at": datetime.now(timezone.utc),
            }
            predictions_docs.append(pred_doc)

            # Broadcast progress periodically
            if ws_manager and (
                (idx + 1) % max(1, total_comments // 8) == 0
                or idx == total_comments - 1
            ):
                progress_pct = int(((idx + 1) / total_comments) * 75)  # Scale to 75%
                await ws_manager.broadcast(
                    {
                        "type": "bulk_progress",
                        "payload": {
                            "bulk_id": bulk_id,
                            "status": "processing",
                            "progress": max(5, progress_pct),
                            "message": f"Classification : {idx + 1}/{total_comments} avis traités...",
                        },
                    }
                )
        except Exception as e:
            logger.error("Error analyzing bulk text index %d: %s", idx, e)

    # Insert individual predictions to MongoDB in bulk
    if predictions_docs and db_client.collection is not None:
        try:
            db_client.collection.insert_many(predictions_docs)
            logger.info("Inserted %d predictions from bulk run", len(predictions_docs))
        except Exception as exc:
            logger.error("Failed to insert bulk predictions: %s", exc)

    # Topic Modeling (75% to 90% progress)
    if ws_manager:
        await ws_manager.broadcast(
            {
                "type": "bulk_progress",
                "payload": {
                    "bulk_id": bulk_id,
                    "status": "processing",
                    "progress": 80,
                    "message": "Classification thématique en cours (LDA)...",
                },
            }
        )

    topics_data, text_topics = extract_topics(clean_texts, sentiments_list)

    # Associate topic IDs to prediction documents in MongoDB if needed
    # For performance, we have them in memory for the response payload
    for i, topic_id in enumerate(text_topics):
        if i < len(predictions_docs):
            predictions_docs[i]["topic_id"] = topic_id

    # Word Cloud extraction (90% to 95% progress)
    if ws_manager:
        await ws_manager.broadcast(
            {
                "type": "bulk_progress",
                "payload": {
                    "bulk_id": bulk_id,
                    "status": "processing",
                    "progress": 90,
                    "message": "Extraction des mots-clés et nuages de mots...",
                },
            }
        )

    pos_cloud, neg_cloud = get_word_frequencies(clean_texts, sentiments_list)

    # Calculate sentiment distribution for this bulk run
    pos_count = sentiments_list.count("Positive")
    neg_count = sentiments_list.count("Negative")
    neu_count = sentiments_list.count("Neutral")

    sentiment_stats = {
        "Positive": pos_count,
        "Neutral": neu_count,
        "Negative": neg_count,
        "total": len(sentiments_list),
    }

    # Generate Automatic Insights (95% to 98% progress)
    top_pos_words = [item["text"] for item in pos_cloud[:5]]
    top_neg_words = [item["text"] for item in neg_cloud[:5]]

    insights = generate_insights(
        len(sentiments_list),
        sentiment_stats,
        topics_data,
        top_pos_words,
        top_neg_words,
    )

    # Save summary of the bulk run in "bulk_analyses" collection
    bulk_run_doc = {
        "bulk_id": bulk_id,
        "timestamp": datetime.now().isoformat(),
        "created_at": datetime.now(timezone.utc),
        "total_comments": len(sentiments_list),
        "sentiment_stats": sentiment_stats,
        "topics": topics_data,
        "word_cloud": {"positive": pos_cloud, "negative": neg_cloud},
        "insights": insights,
    }

    if db_client.db is not None:
        try:
            db_client.db["bulk_analyses"].insert_one(bulk_run_doc)
            # Remove ObjectId before serializing/returning
            bulk_run_doc.pop("_id", None)
            logger.info("Saved bulk analysis run: %s", bulk_id)
        except Exception as exc:
            logger.error("Error saving bulk analysis run metadata: %s", exc)

    # Final completed broadcast
    if ws_manager:
        final_payload = {
            "bulk_id": bulk_id,
            "status": "completed",
            "progress": 100,
            "message": "Analyse massive terminée !",
            "results": bulk_run_doc,
        }
        await ws_manager.broadcast(
            {"type": "bulk_completed", "payload": final_payload}
        )

        # Broadcast general stats to refresh general dashboards
        stats = db_client.get_sentiment_stats()
        await ws_manager.broadcast({"type": "stats", "payload": stats})

    return bulk_run_doc
