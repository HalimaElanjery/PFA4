"""Text cleaning functions for the sentiment pipeline.

Provides a simple, robust `clean_text` used by both single and bulk prediction
pipelines. Non-alphanumeric symbols are removed consistently for the sentiment
model and backend inference.
"""

from __future__ import annotations

import re
import unicodedata


def clean_text(text, preserve_unicode: bool = False):
    """Clean text for sentiment prediction.

    Args:
        text: Raw input text.
        preserve_unicode: If True, preserve unicode letters and digits while
            removing punctuation and symbols. If False, only ASCII letters and
            spaces are kept.

    Returns:
        Normalized, lowercased cleaned text.
    """
    text = str(text).lower()
    text = unicodedata.normalize("NFKC", text)

    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text)
    text = re.sub(r'#', ' ', text)

    if preserve_unicode:
        text = re.sub(r'[^\x00-\x7f\w\s]', ' ', text, flags=re.UNICODE)
    else:
        preserved = []
        for ch in text:
            if ch.isascii():
                if ch.isalpha() or ch.isspace():
                    preserved.append(ch)
                else:
                    preserved.append(' ')
            else:
                preserved.append(' ')
        text = ''.join(preserved)

    text = re.sub(r'\s+', ' ', text).strip()
    return text
