"""
Insights engine to automatically generate natural language observations from sentiment analysis.
"""

from typing import Dict, List


def generate_insights(
    total_comments: int,
    sentiment_stats: Dict[str, int],
    topics_data: List[Dict],
    top_positive_words: List[str],
    top_negative_words: List[str],
) -> List[str]:
    """
    Generate automatic natural language insights based on bulk analysis stats.
    Returns a list of French strings describing patterns and recommendations.
    """
    if total_comments == 0:
        return ["Aucune donnée à analyser."]

    insights = []

    # 1. Sentiment Ratio Analysis
    pos_count = sentiment_stats.get("Positive", 0)
    neg_count = sentiment_stats.get("Negative", 0)
    neu_count = sentiment_stats.get("Neutral", 0)

    pos_pct = round((pos_count / total_comments) * 100) if total_comments > 0 else 0
    neg_pct = round((neg_count / total_comments) * 100) if total_comments > 0 else 0

    if pos_pct >= 60:
        insights.append(
            f"Forte satisfaction globale : {pos_pct}% des commentaires analysés sont positifs."
        )
    elif neg_pct >= 40:
        insights.append(
            f"Alerte e-réputation : {neg_pct}% des messages expriment une insatisfaction (sentiment négatif)."
        )
    else:
        insights.append(
            f"Sentiment partagé : les retours positifs représentent {pos_pct}% et les négatifs {neg_pct}%."
        )

    # 2. Topic Analysis Insights
    if topics_data and len(topics_data) > 0:
        # The list is pre-sorted descending by frequency
        top_topic = topics_data[0]
        topic_label = top_topic.get("label", "Général")
        if ":" in topic_label:
            topic_label = topic_label.split(":")[1].strip()

        topic_pct = top_topic.get("percentage", 0)
        insights.append(
            f"Le sujet le plus abordé concerne '{topic_label}' ({topic_pct}% des commentaires)."
        )

        # Connect sentiment to topics
        neg_topics = [
            t for t in topics_data if t.get("dominant_sentiment") == "Negative"
        ]
        if neg_topics:
            neg_topic_label = neg_topics[0].get("label", "")
            if ":" in neg_topic_label:
                neg_topic_label = neg_topic_label.split(":")[1].strip()
            insights.append(
                f"Les points de frustration majeurs se concentrent sur le sujet : '{neg_topic_label}'."
            )
        else:
            pos_topics = [
                t for t in topics_data if t.get("dominant_sentiment") == "Positive"
            ]
            if pos_topics:
                pos_topic_label = pos_topics[0].get("label", "")
                if ":" in pos_topic_label:
                    pos_topic_label = pos_topic_label.split(":")[1].strip()
                insights.append(
                    f"La satisfaction client est principalement portée par le sujet : '{pos_topic_label}'."
                )

    # 3. Top Keywords association
    if top_negative_words and neg_count > 0:
        top_neg = ", ".join(top_negative_words[:3])
        insights.append(
            f"Les plaintes récurrentes sont fortement associées aux mots-clés : {top_neg}."
        )

    if top_positive_words and pos_count > 0:
        top_pos = ", ".join(top_positive_words[:3])
        insights.append(
            f"Les points forts plébiscités sont caractérisés par les termes : {top_pos}."
        )

    # 4. Strategic Recommendation
    if neg_pct > 30:
        insights.append(
            "Recommandation stratégique : Lancer une action corrective immédiate sur les problématiques soulevées dans les thématiques négatives."
        )
    else:
        insights.append(
            "Recommandation stratégique : Capitaliser sur les atouts identifiés pour consolider la fidélisation et optimiser la communication marketing."
        )

    return insights
