import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app
from fastapi.testclient import TestClient

client = TestClient(app)
texts = [
    '😍😍😍❤️🔥',
    '😭😭💔😢',
    '🤔😐',
    'I love this product 😍',
    'This service is terrible 😡👎',
    "J'adore ce produit ❤️🔥",
    'هاد المنتج زوين بزاف 😍',
]

for t in texts:
    resp = client.post('/predict', json={'text': t})
    print('---')
    print('INPUT:', t)
    print('STATUS:', resp.status_code)
    print(json.dumps(resp.json(), ensure_ascii=False))
