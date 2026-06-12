from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)

print("health", client.get("/health").json())
print("stats", client.get("/stats").json())
print("predictions", client.get("/predictions").json())
response = client.post("/predict", json={"text": "This is a great product"})
print("predict status", response.status_code, "body", response.json())
