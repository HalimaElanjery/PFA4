from backend.models.model_manager import get_manager

mgr = get_manager()
print('Active model:', mgr.get_active())
print('Status:', mgr.get_model_status())

for text in ["Excellent produit! J'en suis content.", 'هذا المنتج رائع', 'Great product!']:
    try:
        out = mgr.predict(text)
    except Exception as e:
        out = f'ERROR: {e}'
    print('TEXT:', text)
    print('PREDICT:', out)
    print('---')
