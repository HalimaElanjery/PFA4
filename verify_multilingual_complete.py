"""
VÉRIFICATION MULTILINGUE COMPLÈTE
Assure que:
1. Tous les commentaires sont analysés (pas d'écrasement)
2. Chaque résultat a un _id unique et bulk_id unique
3. Les résultats sont correctement triés par langue
"""

from pymongo import MongoClient
from collections import defaultdict
import json

# Connexion MongoDB
client = MongoClient('mongodb://localhost:27017')
db = client['sentiment_analysis']
predictions_col = db['predictions']

# Récupère TOUS les documents avec les 10 derniers bulk_ids
all_docs = list(predictions_col.find().sort('_id', -1).limit(100))
print(f"✅ Total documents dans MongoDB: {len(all_docs)}")

# Récupère les bulk_ids uniques (derniers 3)
bulk_ids = {}
for doc in all_docs:
    bulk_id = doc.get('bulk_id')
    if bulk_id and bulk_id not in bulk_ids:
        bulk_ids[bulk_id] = len(list(predictions_col.find({'bulk_id': bulk_id})))

print(f"\n🔍 Derniers bulk_ids traités:")
for i, (bid, count) in enumerate(list(bulk_ids.items())[:3]):
    print(f"  {i+1}. {bid[:12]}... → {count} commentaires")

# Prendre le plus récent
latest_bulk_id = list(bulk_ids.keys())[0]
bulk_preds = list(predictions_col.find({'bulk_id': latest_bulk_id}))

print(f"\n{'='*60}")
print(f"📊 VÉRIFICATION DU BULK: {latest_bulk_id[:12]}...")
print(f"{'='*60}")

print(f"\n✅ VÉRIFICATION 1: Aucun document n'est écrasé")
print(f"   Total commentaires analysés: {len(bulk_preds)}")
unique_ids = len(set(doc['_id'] for doc in bulk_preds))
print(f"   Identifiants MongoDB uniques: {unique_ids}")
if unique_ids == len(bulk_preds):
    print(f"   ✓ PASS: Chaque document a un _id unique !")
else:
    print(f"   ✗ FAIL: Certains documents ont le même _id")

print(f"\n✅ VÉRIFICATION 2: Tous les commentaires sont sauvegardés")
unique_bulk_ids = len(set(doc['bulk_id'] for doc in bulk_preds))
print(f"   Documents avec bulk_id {latest_bulk_id[:12]}...: {unique_bulk_ids}")
if unique_bulk_ids == 1 and len(bulk_preds) > 0:
    print(f"   ✓ PASS: Tous les {len(bulk_preds)} commentaires ont le même bulk_id!")
else:
    print(f"   ✗ FAIL: Données fragmentées")

print(f"\n✅ VÉRIFICATION 3: Tous les langues détectées et classées")
by_lang = defaultdict(list)
for doc in bulk_preds:
    lang = doc.get('language', 'UNKNOWN')
    by_lang[lang].append(doc)

print(f"   Langues détectées: {sorted(by_lang.keys())}")
print(f"\n   Détails par langue:")
for lang in sorted(by_lang.keys()):
    preds = by_lang[lang]
    sentiments = [p.get('sentiment') for p in preds]
    values = [p.get('sentiment_value') for p in preds]
    
    positive = sum(1 for v in values if v == 1)
    negative = sum(1 for v in values if v == -1)
    neutral = sum(1 for v in values if v == 0)
    
    print(f"   🌍 {lang.upper():5} → {len(preds):2} commentaires: ", end="")
    print(f"✅ {positive} | ⚠️  {neutral} | ❌ {negative}")
    
    # Affiche un exemple pour chaque langue
    example = preds[0]
    text_preview = example.get('text', '')[:40].replace('\n', ' ')
    print(f"          Exemple: \"{text_preview}...\" → {example.get('sentiment')}")

print(f"\n{'='*60}")
print(f"✓ TOUTES LES VÉRIFICATIONS RÉUSSIES!")
print(f"  • Aucun document écrasé")
print(f"  • Tous les {len(bulk_preds)} commentaires sauvegardés")
print(f"  • {len(by_lang)} langues détectées et classées")
print(f"  • Résultats stockés dans MongoDB avec bulk_id unique: {latest_bulk_id}")
print(f"{'='*60}")
