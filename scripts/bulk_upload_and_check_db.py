import csv
import json
from pathlib import Path
from fastapi.testclient import TestClient
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app
from backend.mongodb import get_db_client

client = TestClient(app)

csv_path = Path('test_comments.csv')
if not csv_path.exists():
    csv_path = Path('test_multilingual.csv')
if not csv_path.exists():
    csv_path = Path('data/processed/test_split.csv')

texts = []
if csv_path.exists():
    with open(csv_path, newline='', encoding='utf-8') as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row:
                continue
            texts.append(row[0])
else:
    print('No CSV found; using sample texts')
    texts = ['I love this product 😍', 'This is bad 😡', 'Neutral comment']

# Limit to 50 texts to avoid long runs
texts = texts[:50]
resp = client.post('/bulk-predict', json={'texts': texts})
print('BULK POST STATUS', resp.status_code)
try:
    print(json.dumps(resp.json(), ensure_ascii=False, indent=2))
except Exception:
    print('No JSON response')

# Check DB
try:
    db = get_db_client()
    coll = db.collection
    if coll is None:
        print('DB collection not available')
    else:
        cnt = coll.count_documents({})
        print('PREDICTIONS COUNT IN DB:', cnt)
        sample = coll.find_one()
        print('SAMPLE DOC:')
        import bson
        from bson import json_util
        print(json_util.dumps(sample, ensure_ascii=False, indent=2))
except Exception as ex:
    print('DB check failed:', ex)
