import requests, json
base = 'http://localhost:8000'
print('Switching active model to xlmr...')
r = requests.post(f'{base}/model/select', json={'model': 'xlmr'})
print(r.status_code)
print(r.text)
print('\nChecking status:')
r2 = requests.get(f'{base}/model/status')
print(json.dumps(r2.json(), indent=2))
for text in ["Excellent produit! J'en suis content.", 'هذا المنتج رائع', 'Great product!']:
    r3 = requests.post(f'{base}/predict', json={'text': text})
    print('---')
    print(text)
    print(r3.status_code)
    print(r3.text)
