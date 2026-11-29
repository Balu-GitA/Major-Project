# tests/test_api.py
"""API integration tests using FastAPI TestClient (Phase 2)."""

from fastapi.testclient import TestClient

from backend.database import db
from backend.main import app

# Ensure the real database is initialized before requests.
db.init_db()

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_upload_item_missing_file():
    r = client.post("/wardrobe/upload_item", data={"category": "Tops"})
    assert r.status_code in (400, 422)


def test_list_items():
    r = client.get("/wardrobe/")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_get_nonexistent_item():
    r = client.get("/wardrobe/999999")
    assert r.status_code == 404
