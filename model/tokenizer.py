"""
Load a BERT tokenizer for future use.
"""

from transformers import BertTokenizer


def load_tokenizer(model_name="bert-base-uncased"):
    return BertTokenizer.from_pretrained(model_name)
