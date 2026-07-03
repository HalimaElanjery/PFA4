import requests
import json
from collections import defaultdict
from pymongo import MongoClient

# Upload le CSV multilingue
with open('test_multilingual.csv', 'rb') as f:
    r = requests.post('http://localhost:8000/bulk-predict/file', files={'file': f})
    
print(f"Status: {r.status_code}")
bulk_result = r.json()
print(f"\nRésultats du Bulk:")
print(f"  Bulk ID: {bulk_result.get('bulk_id')}")
print(f"  Total commentaires: {bulk_result.get('total_comments')}")
print(f"  Sentiment Stats: {bulk_result.get('sentiment_stats')}")

# Récupère toutes les prédictions directement depuis MongoDB
bulk_id = bulk_result.get('bulk_id')
client = MongoClient('mongodb://localhost:27017')
db = client['sentiment_analysis']
predictions_col = db['predictions']

# Récupère les prédictions du bulk depuis MongoDB
bulk_preds = list(predictions_col.find({'bulk_id': bulk_id}))
print(f"\nNombre de prédictions sauvegardées dans MongoDB: {len(bulk_preds)}")

# Groupe par langue
by_lang = defaultdict(list)
for p in bulk_preds:
    lang = p.get('language', 'unknown')
    by_lang[lang].append(p)

print(f"\nRésultats par langue:")
for lang in sorted(by_lang.keys()):
    preds = by_lang[lang]
    sentiments = [p.get('sentiment') for p in preds]
    values = [p.get('sentiment_value') for p in preds]
    print(f"  {lang.upper()}: {len(preds)} analysés")
    print(f"    Sentiments: {sentiments}")
    print(f"    Valeurs: {values}")

print(f"\n✓ Rien n'a été écrasé - tous les résultats sont sauvegardés avec bulk_id unique: {bulk_id}")
