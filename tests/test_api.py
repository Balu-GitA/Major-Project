# tests/test_api.py
"""API integration tests using FastAPI TestClient with an isolated temp DB (Phase 2)."""

import io
import sqlite3

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import settings
from backend.database import db
from backend.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Isolated database and image storage for each test."""
    db_path = tmp_path / "test.db"

    def _conn():
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(db, "_get_connection", _conn)
    monkeypatch.setattr(settings, "wardrobe_image_dir", tmp_path / "images")
    db.init_db()
    with TestClient(app) as c:
        yield c


def _image_bytes(color=(70, 130, 180)):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_upload_and_crud(client):
    r = client.post(
        "/wardrobe/upload_item",
        files={"file": ("shirt.png", _image_bytes(), "image/png")},
        data={"category": "Tops", "formality_tag": "casual", "season_tag": "summer"},
    )
    assert r.status_code == 201, r.text
    item = r.json()
    assert item["category"] == "Tops"
    assert item["id"] > 0
    assert item["color_metadata"] is not None

    item_id = item["id"]
    assert client.get(f"/wardrobe/{item_id}").status_code == 200
    listed = client.get("/wardrobe/").json()
    assert len(listed) == 1
    assert len(client.get("/wardrobe/?category=Tops").json()) == 1
    assert len(client.get("/wardrobe/?category=Shoes").json()) == 0

    updated = client.put(f"/wardrobe/{item_id}", json={"category": "Outerwear"})
    assert updated.status_code == 200
    assert updated.json()["category"] == "Outerwear"

    assert client.delete(f"/wardrobe/{item_id}").status_code == 204
    assert client.get(f"/wardrobe/{item_id}").status_code == 404


def test_duplicate_upload_conflict(client):
    payload = {"file": ("same.png", _image_bytes(), "image/png")}
    first = client.post("/wardrobe/upload_item", files=payload, data={"category": "Tops"})
    assert first.status_code == 201
    second = client.post("/wardrobe/upload_item", files=payload, data={"category": "Tops"})
    assert second.status_code == 409
    assert "already in your wardrobe" in str(second.json()["error"])
    assert len(client.get("/wardrobe/").json()) == 1


def test_invalid_extension(client):
    r = client.post(
        "/wardrobe/upload_item",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
        data={"category": "Tops"},
    )
    assert r.status_code == 400


def test_invalid_image_content(client):
    r = client.post(
        "/wardrobe/upload_item",
        files={"file": ("fake.png", b"not really a png", "image/png")},
        data={"category": "Tops"},
    )
    assert r.status_code == 400


def test_invalid_category(client):
    r = client.post(
        "/wardrobe/upload_item",
        files={"file": ("x.png", _image_bytes(), "image/png")},
        data={"category": "Spaceship"},
    )
    assert r.status_code == 422


def test_missing_file(client):
    r = client.post("/wardrobe/upload_item", data={"category": "Tops"})
    assert r.status_code in (400, 422)


def test_feedback(client):
    r = client.post("/feedback", json={"outfit_id": 1, "rating": 5})
    assert r.status_code == 200
    assert r.json()["rating"] == 5
    bad = client.post("/feedback", json={"outfit_id": 1, "rating": 6})
    assert bad.status_code == 422
