import os
os.environ["ML_API_KEY"] = "test-key"

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
KEY = {"x-api-key": "test-key"}
BODY = {"text": "My landlord is not returning my deposit"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_prediction():
    r = client.post("/predict", json=BODY, headers=KEY)
    assert r.status_code == 200
    data = r.json()
    assert "category" in data and "confidence" in data and "context" in data


def test_wrong_key():
    r = client.post("/predict", json=BODY, headers={"x-api-key": "bad"})
    assert r.status_code == 401


def test_short_text():
    r = client.post("/predict", json={"text": "hi"}, headers=KEY)
    assert r.status_code == 422


def test_rag_query():
    r = client.post("/rag/query", json={"query": "landlord deposit"}, headers=KEY)
    assert r.status_code == 200 and "results" in r.json()
