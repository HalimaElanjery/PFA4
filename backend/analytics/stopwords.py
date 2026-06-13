"""
Consolidated stopwords for French and English keyword filtering.
"""

FRENCH_STOPWORDS = {
    "le", "la", "les", "de", "du", "des", "un", "une", "et", "en", "que", "qui", "dans",
    "pour", "sur", "ce", "cet", "cette", "ces", "dans", "avec", "sans", "sous", "par",
    "mais", "ou", "donc", "or", "ni", "car", "se", "sa", "son", "ses",
    "leur", "leurs", "mon", "ma", "mes", "ton", "ta", "tes", "nos", "vos",
    "est", "es", "suis", "sommes", "etes", "sont", "ai", "as", "a", "avons", "avez", "ont",
    "y", "ne", "pas", "plus", "tout", "tous", "toute", "toutes", "fait", "faire",
    "comme", "si", "bien", "tres", "plus", "moins", "non", "oui", "aussi", "avec",
    "pour", "par", "sur", "dans", "chez", "sous", "vers", "entre", "depuis", "pendant",
    "deja", "apres", "avant", "alors", "lors", "puis", "quand", "quel", "quelle",
    "quels", "quelles", "ceux", "celles", "celui", "celle", "je", "tu", "il",
    "elle", "nous", "vous", "ils", "elles", "me", "te", "lui", "eux", "ete", "etant",
    "aussi", "autre", "autres", "meme", "memes", "dont", "chaque", "quelque", "quelques",
    "plusieurs", "ceci", "cela", "ca", "surtout", "trop", "très", "donc", "encore",
    "ici", "la", "la-bas", "alors", "peut", "peuvent", "veux", "veut", "vont", "va",
    "bon", "bien", "mauvais", "fait", "faits", "tous", "tout", "toute", "toutes"
}

ENGLISH_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers",
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now",
    "about", "also", "would", "could", "should", "get", "got", "make", "made", "go",
    "went", "take", "took", "good", "bad", "well", "like", "love", "really", "very"
}

STOPWORDS = FRENCH_STOPWORDS.union(ENGLISH_STOPWORDS)
