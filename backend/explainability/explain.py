"""
Explainable AI (XAI) module using local linear models feature coefficients.
"""

import numpy as np
import logging

logger = logging.getLogger("sentiment_api.explainability")


def explain_prediction(text: str, cleaned_text: str, prediction: int, model, vectorizer) -> list:
    """
    Generate local explanation for a predicted sentiment.
    Returns a list of dictionaries with 'word' and 'influence' (percentage).
    """
    if model is None or vectorizer is None or not cleaned_text:
        return []

    try:
        # Transform the single text using the tf-idf vectorizer
        x_vec = vectorizer.transform([cleaned_text])
        x_arr = x_vec.toarray()[0]

        # Identify features present in the text (non-zero entries)
        active_indices = np.where(x_arr > 0)[0]
        if len(active_indices) == 0:
            return []

        feature_names = vectorizer.get_feature_names_out()
        classes = list(model.classes_)

        if prediction not in classes:
            return []

        class_idx = classes.index(prediction)

        # Retrieve weights/coefficients for the target class
        if hasattr(model, "coef_"):
            if model.coef_.ndim == 1:
                # Binary classification
                coefs = model.coef_ if class_idx == 1 else -model.coef_
            else:
                # Multi-class classification (shape: [n_classes, n_features])
                coefs = model.coef_[class_idx]
        elif hasattr(model, "feature_log_prob_"):
            # Naive Bayes probabilities
            coefs = model.feature_log_prob_[class_idx]
        else:
            # Fallback: uniform weights if model class cannot be inspected
            coefs = np.ones(len(feature_names))

        # Calculate word contributions (TF-IDF * coefficient)
        word_scores = []
        for idx in active_indices:
            word = feature_names[idx]
            tfidf_val = x_arr[idx]
            weight = coefs[idx]
            score = tfidf_val * weight
            word_scores.append((word, score))

        # Extract words pushing towards the predicted class
        # (Positive score means it contributed positively to this label)
        supporting_words = [ws for ws in word_scores if ws[1] > 0]
        if not supporting_words:
            # If no positive contribution, use absolute scores
            supporting_words = [(ws[0], abs(ws[1]) + 1e-5) for ws in word_scores]

        total_score = sum(score for _, score in supporting_words)

        explanations = []
        for word, score in supporting_words:
            percentage = round((score / total_score) * 100, 1) if total_score > 0 else 0.0
            explanations.append({"word": word, "influence": percentage})

        # Sort from highest influence to lowest
        explanations = sorted(explanations, key=lambda x: x["influence"], reverse=True)
        return explanations[:5]  # Top 5 most influential words
    except Exception as exc:
        logger.exception("Error explaining prediction: %s", exc)
        return []
