import os
import pickle
import sys

# ensure repo root in path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.clean_text import clean_text

MODEL_DIR = os.path.abspath(os.path.join(ROOT, 'model', 'saved_model'))
MODEL_PATH = os.path.join(MODEL_DIR, 'sentiment_model.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'vectorizer.pkl')

print('Model dir:', MODEL_DIR)

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
with open(VECTORIZER_PATH, 'rb') as f:
    vectorizer = pickle.load(f)

texts = [
    'I love this product, it is amazing and works great',
    'This is terrible, I hate it',
    'It is okay, nothing special',
    'Worst experience ever, totally broken',
    'Absolutely fantastic performance and quality'
]

for t in texts:
    proc = clean_text(t)
    vec = vectorizer.transform([proc])
    pred = model.predict(vec)[0]
    print(f"Text: {t}\n Cleaned: {proc}\n Pred: {pred}\n")
