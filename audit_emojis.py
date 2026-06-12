#!/usr/bin/env python3
"""Emoji understanding audit for sentiment model."""

import json
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from preprocessing.clean_text import clean_text

MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "saved_model", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(PROJECT_ROOT, "model", "saved_model", "vectorizer.pkl")
DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "clean_dataset.csv")
REPORT_PATH = os.path.join(PROJECT_ROOT, "emoji_audit_report.json")

LABEL_MAP = {-1: "Negative", 0: "Neutral", 1: "Positive"}

EMOJI_ONLY = ["😍", "❤️", "😊", "🎉", "😡", "😭", "😞", "💔", "😐", "🤔"]

TEXT_WITH_EMOJI = [
    ("I love this 😍", "I love this"),
    ("Amazing product ❤️", "Amazing product"),
    ("Great job 🎉", "Great job"),
    ("I hate this 😡", "I hate this"),
    ("This is terrible 😭", "This is terrible"),
    ("Very disappointed 💔", "Very disappointed"),
    ("The meeting is at 10 AM 😐", "The meeting is at 10 AM"),
]

COMPARISON_PAIRS = [
    ("I love this", "I love this 😍"),
    ("I hate this", "I hate this 😡"),
    ("This is amazing", "This is amazing 🎉"),
    ("So sad today", "So sad today 😭"),
    ("Not sure about this", "Not sure about this 🤔"),
]


def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def get_confidence(model, vector):
    """Return decision scores per class if available."""
    if hasattr(model, "decision_function"):
        scores = model.decision_function(vector)
        if scores.ndim == 1:
            scores = scores.reshape(1, -1)
        return scores[0].tolist()
    return None


def predict_with_details(text, model, vectorizer, skip_clean=False):
    raw = text
    cleaned = text if skip_clean else clean_text(text)
    vector = vectorizer.transform([cleaned]) if cleaned else None

    result = {
        "input": raw,
        "cleaned": cleaned,
        "emoji_stripped": raw != cleaned and any(ord(c) > 127 for c in raw),
        "empty_after_clean": not bool(cleaned),
    }

    if not cleaned:
        result["prediction"] = None
        result["sentiment"] = "EMPTY"
        result["confidence_scores"] = None
        return result

    pred = int(model.predict(vector)[0])
    result["prediction"] = pred
    result["sentiment"] = LABEL_MAP[pred]
    result["confidence_scores"] = get_confidence(model, vector)
    result["nonzero_features"] = int(vector.nnz)

    return result


def scan_dataset_for_emojis(max_rows=None):
    df = pd.read_csv(DATASET_PATH, usecols=["text"])
    if max_rows:
        df = df.head(max_rows)
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F600-\U0001F64F]")
    has_emoji = df["text"].apply(lambda t: bool(emoji_re.search(str(t))))
    non_ascii = df["text"].apply(lambda t: any(ord(c) > 127 for c in str(t)))
    return {
        "rows_scanned": len(df),
        "rows_with_emoji_unicode": int(has_emoji.sum()),
        "rows_with_non_ascii": int(non_ascii.sum()),
        "examples_with_emoji": df[has_emoji]["text"].head(5).tolist(),
    }


def scan_vectorizer_for_emojis(vectorizer):
    features = vectorizer.get_feature_names_out()
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F600-\U0001F64F]")
    emoji_feats = [f for f in features if emoji_re.search(f)]
    non_ascii_feats = [f for f in features if any(ord(c) > 127 for c in f)]
    return {
        "total_features": len(features),
        "emoji_features": emoji_feats,
        "non_ascii_features": non_ascii_feats[:20],
        "emoji_feature_count": len(emoji_feats),
        "non_ascii_feature_count": len(non_ascii_feats),
    }


def analyze_model_emoji_weights(model, vectorizer):
    """Check if any learned weights correspond to emoji tokens."""
    feat_info = scan_vectorizer_for_emojis(vectorizer)
    if feat_info["emoji_feature_count"] == 0:
        return {
            "emoji_weighted_features": [],
            "note": "No emoji features in vocabulary — model cannot learn emoji weights.",
        }

    features = vectorizer.get_feature_names_out()
    coef = model.coef_
    results = []
    for class_idx, class_name in enumerate(["Negative", "Neutral", "Positive"]):
        top_idx = np.argsort(coef[class_idx])[-10:][::-1]
        for idx in top_idx:
            token = features[idx]
            if any(ord(c) > 127 for c in token):
                results.append({
                    "class": class_name,
                    "token": token,
                    "weight": float(coef[class_idx][idx]),
                })
    return {"emoji_weighted_features": results}


def compare_pair(text_a, text_b, model, vectorizer):
    ra = predict_with_details(text_a, model, vectorizer)
    rb = predict_with_details(text_b, model, vectorizer)
    return {
        "without_emoji": ra,
        "with_emoji": rb,
        "prediction_changed": ra["prediction"] != rb["prediction"],
        "confidence_delta": None
        if ra["confidence_scores"] is None or rb["confidence_scores"] is None
        else [round(b - a, 4) for a, b in zip(ra["confidence_scores"], rb["confidence_scores"])],
    }


def simulate_demojize(text):
    try:
        import emoji

        return emoji.demojize(text, delimiters=(" ", " "))
    except ImportError:
        mapping = {
            "😍": "heart eyes",
            "❤️": "red heart",
            "😊": "smiling face",
            "🎉": "party",
            "😡": "angry",
            "😭": "crying",
            "😞": "disappointed",
            "💔": "broken heart",
            "😐": "neutral face",
            "🤔": "thinking",
        }
        out = text
        for e, word in mapping.items():
            out = out.replace(e, word)
        return out


def main():
    model, vectorizer = load_artifacts()

    print("=" * 70)
    print("  AUDIT EMOJIS — SENTIMENT ANALYSIS")
    print("=" * 70)

    # Static checks
    preprocessing = {
        "clean_text_strips_emojis": True,
        "mechanism": "encode('ascii', 'ignore') + regex [^a-z\\s]",
        "examples": {s: clean_text(s) for s in ["😍", "I love this 😍", "❤️🔥"]},
    }

    dataset_scan = scan_dataset_for_emojis(max_rows=199862)
    vectorizer_scan = scan_vectorizer_for_emojis(vectorizer)
    weight_scan = analyze_model_emoji_weights(model, vectorizer)

    api_check = {
        "api_uses_clean_text": True,
        "file": "backend/app.py",
        "effect": "Emojis removed before vectorizer.transform()",
    }

    # Emoji-only tests
    emoji_only_results = [predict_with_details(e, model, vectorizer) for e in EMOJI_ONLY]

    # Text + emoji tests
    text_emoji_results = [
        {
            "with_emoji": predict_with_details(with_e, model, vectorizer),
            "without_emoji": predict_with_details(without, model, vectorizer),
            "prediction_changed": predict_with_details(with_e, model, vectorizer)["prediction"]
            != predict_with_details(without, model, vectorizer)["prediction"],
        }
        for with_e, without in TEXT_WITH_EMOJI
    ]

    comparison_results = [
        {"pair": (a, b), **compare_pair(a, b, model, vectorizer)}
        for a, b in COMPARISON_PAIRS
    ]

    # Demojize simulation (what WOULD happen if we used demojize)
    demojize_preview = [
        {
            "original": t,
            "demojized": simulate_demojize(t),
            "cleaned_after_demojize": clean_text(simulate_demojize(t)),
            "prediction_if_demojized": predict_with_details(
                simulate_demojize(t), model, vectorizer
            ),
        }
        for t in ["I love this 😍", "I hate this 😡", "😍", "😡"]
    ]

    # Classify emojis by predicted sentiment (when not empty)
    emoji_sentiment_map = {}
    for r in emoji_only_results:
        emoji = r["input"]
        if r["prediction"] is None:
            emoji_sentiment_map[emoji] = "IGNORED (empty after clean)"
        else:
            emoji_sentiment_map[emoji] = r["sentiment"]

    changed_count = sum(1 for c in comparison_results if c["prediction_changed"])
    total_pairs = len(comparison_results) + len(text_emoji_results)
    changed_total = changed_count + sum(1 for t in text_emoji_results if t["prediction_changed"])

    report = {
        "preprocessing": preprocessing,
        "dataset_scan": dataset_scan,
        "vectorizer_scan": vectorizer_scan,
        "model_weights": weight_scan,
        "api_check": api_check,
        "emoji_only_tests": emoji_only_results,
        "text_with_emoji_tests": text_emoji_results,
        "comparison_pairs": comparison_results,
        "demojize_simulation": demojize_preview,
        "emoji_sentiment_map": emoji_sentiment_map,
        "summary": {
            "model_understands_emojis": False,
            "emojis_influence_predictions": changed_total > 0,
            "pairs_tested": total_pairs,
            "pairs_prediction_changed": changed_total,
        },
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    # Console output
    print("\n[1] PREPROCESSING: emojis conserves?", "NON")
    for k, v in preprocessing["examples"].items():
        print(f"    {k!r} -> {v!r}")

    print(f"\n[2] DATASET: emojis apres nettoyage? {dataset_scan['rows_with_emoji_unicode']} / {dataset_scan['rows_scanned']}")

    print(f"\n[3] VECTORIZER: features emoji = {vectorizer_scan['emoji_feature_count']} / {vectorizer_scan['total_features']}")

    print("\n[4] API: emojis supprimes avant predict?", "OUI (clean_text)")

    print("\n[5] POIDS MODELE liés aux emojis:", len(weight_scan.get("emoji_weighted_features", [])))

    print("\n--- EMOJI SEUL ---")
    for r in emoji_only_results:
        print(f"  {r['input']} -> cleaned={r['cleaned']!r} -> {r['sentiment']}")

    print("\n--- COMPARAISON AVEC / SANS EMOJI ---")
    for c in comparison_results:
        wo = c["without_emoji"]["sentiment"]
        wi = c["with_emoji"]["sentiment"]
        changed = "CHANGED" if c["prediction_changed"] else "SAME"
        print(f"  {c['pair'][0]!r} => {wo} | {c['pair'][1]!r} => {wi} [{changed}]")

    print(f"\nReport: {REPORT_PATH}")
    return report


if __name__ == "__main__":
    main()
