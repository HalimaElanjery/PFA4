"""Machine learning model tests."""

import os

import pandas as pd


def test_clean_dataset_labels():
    dataset_path = os.path.join("data", "processed", "clean_dataset.csv")
    df = pd.read_csv(dataset_path, usecols=["category"])
    labels = set(df["category"].unique())
    assert labels.issubset({-1, 0, 1})


def test_tfidf_pipeline(model_artifacts):
    model, vectorizer = model_artifacts

    samples = {
        "I love this product": 1,
        "This is horrible": -1,
    }

    for text, expected in samples.items():
        vector = vectorizer.transform([text])
        prediction = int(model.predict(vector)[0])
        assert prediction == expected


def test_vectorizer_features(model_artifacts):
    _, vectorizer = model_artifacts
    matrix = vectorizer.transform(["sample text for vectorization"])
    assert matrix.shape[0] == 1
    assert matrix.shape[1] > 0
