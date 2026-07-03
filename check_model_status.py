import requests, json
r = requests.get('http://localhost:8000/model/status')
d = r.json()
print(f"✓ Active model: {d['active_model']}")
print(f"✓ TF-IDF available: {d['tfidf_available']}")
print(f"⏳ XLM-R status: {d['xlmr_status']}")
print(f"   Loading: {d['xlmr_loading']}")
print(f"   Loaded: {d['xlmr_available']}")

import time
start = d['xlmr_load_start']
elapsed = time.time() - start
print(f"   Started: {elapsed:.0f} seconds ago")
