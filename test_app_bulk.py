import sys
import os

# Add backend and root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))

from fastapi.testclient import TestClient
from backend.app import app

def test_bulk():
    client = TestClient(app)
    print("Sending request to /bulk-predict...")
    try:
        response = client.post("/bulk-predict", json={"texts": ["excellent produit", "mauvais service"]})
        print("Response status:", response.status_code)
        print("Response body:", response.text)
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_bulk()
