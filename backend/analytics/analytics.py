"""
Analytics utilities for extracting keyword frequencies for Word Clouds and Top Keywords.
"""

from collections import Counter
import logging
import re
from typing import Dict, List, Tuple

try:
    from .stopwords import STOPWORDS
except ImportError:
    from stopwords import STOPWORDS

logger = logging.getLogger("sentiment_api.analytics")


def get_word_frequencies(
    texts: List[str], sentiments: List[str]
) -> Tuple[List[Dict], List[Dict]]:
    """
    Extract frequencies of words in positive and negative texts, excluding stopwords.
    Returns a tuple: (positive_word_cloud_data, negative_word_cloud_data)
    where each item is formatted as: {"text": word, "value": frequency}
    """
    pos_words = []
    neg_words = []

    # Match alphabetical words with length >= 3, including french accented characters
    word_pattern = re.compile(r"\b[a-zàâäéèêëîïôöùûüçœ]{3,}\b")

    for text, sentiment in zip(texts, sentiments):
        if not isinstance(text, str) or not text.strip():
            continue

        # Extract tokens
        tokens = word_pattern.findall(text.lower())
        filtered_tokens = [w for w in tokens if w not in STOPWORDS]

        if sentiment == "Positive":
            pos_words.extend(filtered_tokens)
        elif sentiment == "Negative":
            neg_words.extend(filtered_tokens)

    # Calculate frequencies
    pos_counts = Counter(pos_words).most_common(25)
    neg_counts = Counter(neg_words).most_common(25)

    positive_cloud = [{"text": word, "value": count} for word, count in pos_counts]
    negative_cloud = [{"text": word, "value": count} for word, count in neg_counts]

    return positive_cloud, negative_cloud
