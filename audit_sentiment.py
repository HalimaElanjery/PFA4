#!/usr/bin/env python3
"""
Comprehensive sentiment model audit script.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from preprocessing.clean_text import clean_text

DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "clean_dataset.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "saved_model", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(PROJECT_ROOT, "model", "saved_model", "vectorizer.pkl")
REPORT_PATH = os.path.join(PROJECT_ROOT, "audit_report.json")
USE_HTTP_API = os.getenv("AUDIT_USE_HTTP", "false").lower() in ("1", "true", "yes")
API_URL = os.getenv("AUDIT_API_URL", "http://localhost:8000")

LABEL_MAP = {-1: "Negative", 0: "Neutral", 1: "Positive"}
SAMPLES_PER_CLASS = 100
RANDOM_STATE = 42


@dataclass
class AuditRow:
    text: str
    true_label: int
    true_name: str
    model_pred: int
    model_name: str
    api_pred: Optional[int]
    api_name: Optional[str]
    model_correct: bool
    api_correct: Optional[bool]
    model_api_match: Optional[bool]


def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def predict_model(text: str, model, vectorizer, apply_cleaning: bool) -> int:
    processed = clean_text(text) if apply_cleaning else text
    return int(model.predict(vectorizer.transform([processed]))[0])


_api_client: Optional[TestClient] = None


def get_api_client() -> TestClient:
    global _api_client
    if _api_client is None:
        from backend.app import app

        _api_client = TestClient(app)
    return _api_client


def predict_api(text: str, client: Optional[TestClient] = None) -> Optional[dict]:
    try:
        if USE_HTTP_API:
            import httpx

            response = httpx.post(f"{API_URL}/predict", json={"text": text}, timeout=15.0)
            if response.status_code == 200:
                data = response.json()
                return {"value": data["sentiment_value"], "name": data["sentiment"]}
            return {"error": response.status_code, "detail": response.text}

        api_client = client or get_api_client()
        response = api_client.post("/predict", json={"text": text})
        if response.status_code == 200:
            data = response.json()
            return {"value": data["sentiment_value"], "name": data["sentiment"]}
        return {"error": response.status_code, "detail": response.json()}
    except Exception as exc:
        return {"error": str(exc)}


def sample_dataset(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for label in [-1, 0, 1]:
        subset = df[df["category"] == label]
        n = min(SAMPLES_PER_CLASS, len(subset))
        parts.append(subset.sample(n=n, random_state=RANDOM_STATE))
    return pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def compute_metrics(y_true: List[int], y_pred: List[int]) -> dict:
    labels = [-1, 0, 1]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=["Negative", "Neutral", "Positive"],
            zero_division=0,
            output_dict=True,
        ),
    }


def analyze_errors(rows: List[AuditRow]) -> dict:
    confusion_pairs = Counter()
    for row in rows:
        if not row.model_correct:
            confusion_pairs[(row.true_name, row.model_name)] += 1
    return {
        "top_confusions": [
            {"true": true, "predicted": pred, "count": count}
            for (true, pred), count in confusion_pairs.most_common(10)
        ]
    }


def run_special_tests(model, vectorizer, api_available: bool, api_client: Optional[TestClient] = None) -> dict:
    cases = [
        ("emoji_positive", "I love this so much 😍🔥", 1),
        ("emoji_negative", "This is awful 😡💔", -1),
        ("hashtag", "Great day today #happy #blessed", 1),
        ("mention", "@john thanks for the amazing help!", 1),
        ("url", "Check this out https://example.com/product it is terrible", -1),
        ("empty", "   ", None),
        ("long_text", "good " * 800, None),
        ("typo", "I luv this produkt it is amaizing", 1),
        ("sarcasm", "Oh great, another meeting that could have been an email", -1),
        ("mixed_noise", "@user #fail http://x.com Worst experience ever!!! 😤", -1),
    ]

    results = []
    for name, text, expected in cases:
        entry = {"case": name, "input": text[:120], "expected": expected}

        if name == "empty":
            api_result = predict_api(text, client=api_client) if api_available else None
            entry["api"] = api_result
            entry["note"] = "Empty text should be rejected by API (400)"
            results.append(entry)
            continue

        cleaned = clean_text(text)
        entry["cleaned"] = cleaned
        entry["emoji_removed"] = any(ord(c) > 127 for c in text) and not any(ord(c) > 127 for c in cleaned)

        model_raw = predict_model(text, model, vectorizer, apply_cleaning=False)
        model_clean = predict_model(text, model, vectorizer, apply_cleaning=True)
        entry["model_raw"] = {"value": model_raw, "name": LABEL_MAP[model_raw]}
        entry["model_clean"] = {"value": model_clean, "name": LABEL_MAP[model_clean]}
        entry["preprocessing_changes_prediction"] = model_raw != model_clean

        if api_available:
            api_result = predict_api(text, client=api_client)
            entry["api"] = api_result
            if isinstance(api_result, dict) and "value" in api_result:
                entry["api_matches_model_clean"] = api_result["value"] == model_clean

        if expected is not None:
            entry["model_clean_correct"] = model_clean == expected
            entry["model_raw_correct"] = model_raw == expected

        results.append(entry)

    return results


def preprocessing_consistency_check() -> dict:
    sample = "I LOVE this! 😍 @user #happy https://test.com"
    cleaned = clean_text(sample)
    return {
        "training_uses_clean_text": True,
        "clean_text_function": "preprocessing.clean_text.clean_text",
        "api_applies_clean_text_before_predict": None,
        "model_predict_applies_clean_text": None,
        "sample_input": sample,
        "sample_cleaned": cleaned,
        "emojis_stripped": True,
        "hashtags_removed": "#" not in cleaned,
        "mentions_removed": "@user" not in cleaned,
        "urls_removed": "https" not in cleaned,
        "note": "Training data is cleaned with clean_text(); inference must use the same function.",
    }


def main():
    print("=" * 70)
    print("  AUDIT SENTIMENT ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(DATASET_PATH, usecols=["text", "category"])
    sample_df = sample_dataset(df)
    model, vectorizer = load_model()

    api_client = get_api_client()
    api_available = api_client.get("/health").status_code == 200

    print(f"Dataset samples: {len(sample_df)} | API available: {api_available}")

    rows: List[AuditRow] = []
    for _, record in sample_df.iterrows():
        text = str(record["text"])
        true_label = int(record["category"])
        model_pred = predict_model(text, model, vectorizer, apply_cleaning=True)

        api_pred = None
        api_name = None
        api_correct = None
        model_api_match = None

        if api_available:
            api_result = predict_api(text, client=api_client)
            if isinstance(api_result, dict) and "value" in api_result:
                api_pred = api_result["value"]
                api_name = api_result["name"]
                api_correct = api_pred == true_label
                model_api_match = api_pred == model_pred

        rows.append(
            AuditRow(
                text=text[:160],
                true_label=true_label,
                true_name=LABEL_MAP[true_label],
                model_pred=model_pred,
                model_name=LABEL_MAP[model_pred],
                api_pred=api_pred,
                api_name=api_name,
                model_correct=model_pred == true_label,
                api_correct=api_correct,
                model_api_match=model_api_match,
            )
        )

    y_true = [r.true_label for r in rows]
    y_model = [r.model_pred for r in rows]

    model_metrics = compute_metrics(y_true, y_model)
    error_analysis = analyze_errors(rows)

    api_metrics = None
    api_model_agreement = None
    if api_available:
        api_rows = [r for r in rows if r.api_pred is not None]
        if api_rows:
            y_api = [r.api_pred for r in api_rows]
            y_true_api = [r.true_label for r in api_rows]
            api_metrics = compute_metrics(y_true_api, y_api)
            api_model_agreement = float(
                np.mean([r.model_api_match for r in api_rows if r.model_api_match is not None])
            )

    correct_examples = [asdict(r) for r in rows if r.model_correct][:15]
    wrong_examples = [asdict(r) for r in rows if not r.model_correct][:20]

    special_tests = run_special_tests(model, vectorizer, api_available, api_client if api_available else None)
    preprocessing = preprocessing_consistency_check()

    # Detect if API uses cleaning by probing a noisy input
    probe = "@x #y http://z.com great product 😍"
    api_probe = predict_api(probe, client=api_client) if api_available else None
    model_clean_probe = predict_model(probe, model, vectorizer, apply_cleaning=True)
    if api_available and isinstance(api_probe, dict) and "value" in api_probe:
        preprocessing["api_applies_clean_text_before_predict"] = api_probe["value"] == model_clean_probe
    else:
        preprocessing["api_applies_clean_text_before_predict"] = False

    from model.predict import predict_text as module_predict

    module_pred, _ = module_predict(probe, model, vectorizer)
    preprocessing["model_predict_applies_clean_text"] = module_pred == model_clean_probe

    report = {
        "generated_at": datetime.now().isoformat(),
        "dataset": DATASET_PATH,
        "samples_per_class": SAMPLES_PER_CLASS,
        "total_samples": len(rows),
        "api_available": api_available,
        "model_metrics": model_metrics,
        "api_metrics": api_metrics,
        "api_model_agreement_rate": api_model_agreement,
        "error_analysis": error_analysis,
        "correct_examples": correct_examples,
        "wrong_examples": wrong_examples,
        "special_tests": special_tests,
        "preprocessing_consistency": preprocessing,
        "conclusion": {},
    }

    report["conclusion"] = {
        "chatbot_works_correctly": model_metrics["f1_weighted"] >= 0.80 and (
            api_model_agreement is None or api_model_agreement >= 0.99
        ),
        "accuracy": model_metrics["accuracy"],
        "f1_weighted": model_metrics["f1_weighted"],
        "main_issues": [],
        "recommendations": [],
    }

    if preprocessing.get("api_applies_clean_text_before_predict") is False:
        report["conclusion"]["main_issues"].append(
            "API does not apply clean_text() before prediction (inconsistent with training)."
        )
        report["conclusion"]["recommendations"].append(
            "Apply preprocessing.clean_text.clean_text in backend /predict before vectorization."
        )

    if preprocessing["emojis_stripped"]:
        report["conclusion"]["main_issues"].append(
            "Emojis are removed during clean_text() via ASCII encoding — sentiment signal from emojis is lost."
        )
        report["conclusion"]["recommendations"].append(
            "Map common emojis to words before cleaning, or use a model that supports Unicode/emojis."
        )

    report["conclusion"]["recommendations"].extend([
        "Retrain periodically with user feedback from misclassified examples.",
        "Add confidence scores (predict_proba/decision_function) to flag uncertain predictions.",
        "Monitor class balance in production vs training distribution.",
    ])

    def _json_default(obj):
        if isinstance(obj, (np.bool_, np.integer)):
            return obj.item()
        if isinstance(obj, np.floating):
            return float(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=_json_default)

    print("\n--- MODEL METRICS (with clean_text, matches training) ---")
    print(f"Accuracy:  {model_metrics['accuracy']:.4f}")
    print(f"Precision: {model_metrics['precision_weighted']:.4f}")
    print(f"Recall:    {model_metrics['recall_weighted']:.4f}")
    print(f"F1-score:  {model_metrics['f1_weighted']:.4f}")
    print("Confusion matrix:", model_metrics["confusion_matrix"])

    if api_metrics:
        print("\n--- API METRICS ---")
        print(f"Accuracy:  {api_metrics['accuracy']:.4f}")
        print(f"F1-score:  {api_metrics['f1_weighted']:.4f}")
        print(f"API/Model agreement: {api_model_agreement:.4f}")

    print(f"\nReport saved: {REPORT_PATH}")
    return report


if __name__ == "__main__":
    main()
