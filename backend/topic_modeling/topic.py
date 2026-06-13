"""
Topic Modeling using Latent Dirichlet Allocation (LDA) from scikit-learn.
"""

from collections import Counter
import logging
from typing import Dict, List, Tuple
import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from ..analytics.stopwords import STOPWORDS
except ImportError:
    from analytics.stopwords import STOPWORDS

logger = logging.getLogger("sentiment_api.topic_modeling")


def extract_topics(
    texts: List[str], sentiments: List[str], n_topics: int = 5
) -> Tuple[List[Dict], List[int]]:
    """
    Perform LDA topic modeling on a list of texts.
    Assigns each text to a topic and compiles topic statistics.
    Returns:
        - List of topic dictionaries (metrics, dominant sentiment, keywords)
        - List of topic assignments per text
    """
    total_texts = len(texts)
    if not texts or total_texts < 3:
        # Fallback for very small batches
        dominant = Counter(sentiments).most_common(1)[0][0] if sentiments else "Neutral"
        fallback_topics = [
            {
                "topic_id": 0,
                "label": "Général",
                "keywords": ["texte", "commentaire"],
                "count": total_texts,
                "percentage": 100.0,
                "dominant_sentiment": dominant,
            }
        ]
        return fallback_topics, [0] * total_texts

    try:
        # Vectorize using TF-IDF and excluding stopwords
        vectorizer = TfidfVectorizer(
            max_features=1000, stop_words=list(STOPWORDS), ngram_range=(1, 2)
        )
        dtm = vectorizer.fit_transform(texts)

        # Check if vocabulary is empty after stopping words
        feature_names = vectorizer.get_feature_names_out()
        if len(feature_names) == 0:
            raise ValueError("Empty vocabulary after stopwords filtering")

        # Fit LDA model
        n_topics = min(n_topics, total_texts)
        lda = LatentDirichletAllocation(
            n_components=n_topics, random_state=42, max_iter=10
        )
        lda.fit(dtm)

        # Get topic distributions for each document
        topic_distributions = lda.transform(dtm)
        text_topics = np.argmax(topic_distributions, axis=1)

        # Extract top 5 keywords for each topic
        topic_keywords = {}
        for topic_idx, topic_comp in enumerate(lda.components_):
            top_features_ind = topic_comp.argsort()[:-6:-1]
            topic_keywords[topic_idx] = [feature_names[i] for i in top_features_ind]

        # Compile counts of documents assigned to each topic
        topic_counts = Counter(text_topics)

        topics_data = []
        for topic_idx in range(n_topics):
            count = topic_counts.get(topic_idx, 0)
            if count == 0:
                continue

            keywords = topic_keywords[topic_idx]
            # Formulate a descriptive label from top 3 keywords
            label = f"Sujet {topic_idx + 1}: " + ", ".join(keywords[:3])

            # Calculate dominant sentiment inside this topic
            topic_sentiments = [
                sentiments[i]
                for i in range(total_texts)
                if text_topics[i] == topic_idx
            ]
            dominant_sentiment = (
                Counter(topic_sentiments).most_common(1)[0][0]
                if topic_sentiments
                else "Neutral"
            )

            percentage = round((count / total_texts) * 100, 1)

            topics_data.append(
                {
                    "topic_id": topic_idx,
                    "label": label,
                    "keywords": keywords,
                    "count": count,
                    "percentage": percentage,
                    "dominant_sentiment": dominant_sentiment,
                }
            )

        # Sort topics descending by their comment count
        topics_data = sorted(topics_data, key=lambda x: x["count"], reverse=True)
        return topics_data, text_topics.tolist()

    except Exception as exc:
        logger.exception("Error during topic modeling: %s", exc)
        dominant = Counter(sentiments).most_common(1)[0][0] if sentiments else "Neutral"
        return [
            {
                "topic_id": 0,
                "label": "Général (LDA Fallback)",
                "keywords": ["données", "analyse"],
                "count": total_texts,
                "percentage": 100.0,
                "dominant_sentiment": dominant,
            }
        ], [0] * total_texts
