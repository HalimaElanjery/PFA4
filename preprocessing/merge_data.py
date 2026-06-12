"""
Chargement et fusion des datasets bruts Twitter et Reddit.
"""

import os
import pandas as pd

RAW_DIR = os.path.join("..", "data", "raw")
OUTPUT_DIR = os.path.join("..", "data", "processed")


def load_raw_data():
    """Charger les fichiers bruts Twitter et Reddit."""
    twitter_path = os.path.join(RAW_DIR, "Twitter_Data.csv")
    reddit_path = os.path.join(RAW_DIR, "Reddit_Data.csv")

    twitter_df = pd.read_csv(twitter_path)
    reddit_df = pd.read_csv(reddit_path)

    return twitter_df, reddit_df


def merge_raw_data(twitter_df, reddit_df):
    """Fusionner et normaliser les datasets Twitter et Reddit."""
    if "clean_text" in twitter_df.columns:
        twitter_df = twitter_df.rename(columns={"clean_text": "text"})
    if "clean_comment" in reddit_df.columns:
        reddit_df = reddit_df.rename(columns={"clean_comment": "text"})

    twitter_df = twitter_df.copy()
    reddit_df = reddit_df.copy()

    twitter_df["source"] = "twitter"
    reddit_df["source"] = "reddit"

    combined_df = pd.concat([twitter_df, reddit_df], ignore_index=True, sort=False)

    return combined_df


def save_combined_raw(df, filename="combined_raw.csv"):
    """Sauvegarder le dataset fusionné en brut."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(output_path, index=False)
    return output_path
