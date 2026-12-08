# tests/test_app_quality.py
"""End-to-end application quality tests (Phase D)."""

import io
import py_compile
import sqlite3
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import settings
from backend.database import db
from backend.main import app
from backend.models.compatibility import CompatibilityModel
import backend.services.recommendation_service as rs
from backend.utils.weather import WeatherService


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_path = tmp_path / "app_quality.db"

    def _conn():
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(db, "_get_connection", _conn)
    monkeypatch.setattr(settings, "wardrobe_image_dir", tmp_path / "images")
    db.init_db()
    with TestClient(app) as c:
        yield c


def _img(color):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_wardrobe_edit_and_delete(client):
    r = client.post(
        "/wardrobe/upload_item",
        files={"file": ("shirt.png", _img((20, 40, 120)), "image/png")},
        data={"category": "Tops", "formality_tag": "casual", "season_tag": "summer"},
    )
    assert r.status_code == 201
    item_id = r.json()["id"]

    upd = client.put(
        f"/wardrobe/{item_id}",
        json={"category": "Outerwear", "formality_tag": "formal", "season_tag": "winter"},
    )
    assert upd.status_code == 200
    assert upd.json()["category"] == "Outerwear"
    assert upd.json()["formality_tag"] == "formal"
    assert upd.json()["season_tag"] == "winter"

    fetched = client.get(f"/wardrobe/{item_id}")
    assert fetched.status_code == 200
    assert fetched.json()["category"] == "Outerwear"

    deleted = client.delete(f"/wardrobe/{item_id}")
    assert deleted.status_code == 204
    assert client.get(f"/wardrobe/{item_id}").status_code == 404


def test_weather_api_failure_and_manual_fallback(monkeypatch):
    def _fail(*args, **kwargs):
        raise requests.RequestException("simulated network failure")

    monkeypatch.setattr(requests, "get", _fail)
    ws = WeatherService(api_key="dummy-key")
    ctx = ws.get_weather(city="Hyderabad")
    assert ctx.source == "unavailable"
    assert ctx.season == "all-season"

    manual = ws.get_weather(city="Hyderabad", manual_temperature=5.0, manual_condition="snow")
    assert manual.source == "manual"
    assert manual.season == "winter"
    assert "5.0C" in manual.summary


def test_recommendations_fallback_and_transformer_labels_owned_only(client, monkeypatch):
    owned_ids = set()
    for name, cat, color in [
        ("top.png", "Tops", (10, 10, 200)),
        ("bot.png", "Bottoms", (30, 30, 30)),
        ("shoe.png", "Shoes", (200, 200, 200)),
    ]:
        resp = client.post(
            "/wardrobe/upload_item",
            files={"file": (name, _img(color), "image/png")},
            data={"category": cat, "formality_tag": "casual", "season_tag": "all-season"},
        )
        assert resp.status_code == 201
        owned_ids.add(resp.json()["id"])

    # 1. Force missing checkpoint -> heuristic fallback label
    unloaded = CompatibilityModel("nonexistent_checkpoint.pt", device="cpu")
    monkeypatch.setattr(rs, "compatibility_model", unloaded)
    rec_heur = client.get(
        "/recommendations",
        params={"occasion": "Casual", "temperature": 22.0, "weather_condition": "clear"},
    )
    assert rec_heur.status_code == 200
    body_h = rec_heur.json()
    assert body_h["model_loaded"] is False
    assert len(body_h["recommendations"]) >= 1
    for rec in body_h["recommendations"]:
        assert "Scoring: heuristic" in rec["explanation"]
        assert {it["item_id"] for it in rec["items"]} <= owned_ids

    # 2. If trained checkpoint exists, verify transformer+context label
    ckpt = Path("backend/checkpoints/compatibility.pt")
    if ckpt.exists():
        loaded = CompatibilityModel(str(ckpt), device="cpu")
        loaded.load()
        monkeypatch.setattr(rs, "compatibility_model", loaded)
        rec_tf = client.get(
            "/recommendations",
            params={"occasion": "Casual", "temperature": 22.0, "weather_condition": "clear"},
        )
        assert rec_tf.status_code == 200
        body_t = rec_tf.json()
        assert body_t["model_loaded"] is True
        assert len(body_t["recommendations"]) >= 1
        for rec in body_t["recommendations"]:
            assert "Scoring: transformer+context" in rec["explanation"]
            assert {it["item_id"] for it in rec["items"]} <= owned_ids


def test_static_image_path_traversal_rejected(client):
    resp = client.get("/wardrobe-images/../../etc/passwd")
    assert resp.status_code == 404


def test_frontend_pages_exist_and_compile():
    project_root = Path(__file__).resolve().parent.parent
    files = [
        project_root / "web_app/app.py",
        project_root / "web_app/api_client.py",
        project_root / "web_app/pages/1_Upload.py",
        project_root / "web_app/pages/2_Wardrobe.py",
        project_root / "web_app/pages/3_Recommend.py",
        project_root / "web_app/pages/4_Feedback.py",
    ]
    for path in files:
        assert path.exists(), f"Missing frontend file: {path}"
        py_compile.compile(str(path), doraise=True)


def test_occasion_constraints_and_graceful_fallback():
    from backend.utils.occasion_filter import filter_by_occasion

    formal_cand = {
        "items": [
            {"id": 1, "category": "Tops", "formality_tag": "formal"},
            {"id": 2, "category": "Bottoms", "formality_tag": "formal"},
        ]
    }
    party_cand = {
        "items": [
            {"id": 3, "category": "Tops", "formality_tag": "party"},
            {"id": 4, "category": "Bottoms", "formality_tag": "casual"},
        ]
    }
    # When compliant formal candidate exists, party candidate is filtered out
    filtered = filter_by_occasion([formal_cand, party_cand], "Formal")
    assert len(filtered) == 1
    assert filtered[0]["items"][0]["id"] == 1
    assert filtered[0]["occasion_violations"] == 0

    # When NO compliant formal candidate exists, graceful fallback keeps candidate
    fallback = filter_by_occasion([party_cand], "Formal")
    assert len(fallback) == 1
    assert "fallback" in fallback[0]["occasion_reason"]


def test_user_feedback_analyzer_pipeline(tmp_path, monkeypatch):
    import json
    import sys
    import evaluation.analyze_user_feedback as auf

    csv_file = tmp_path / "feedback.csv"
    csv_file.write_text(
        "session_id,outfit_id,occasion,weather_condition,compatibility_rating,weather_rating,occasion_rating,overall_rating,would_wear,comments\n"
        "U01,1,Casual,clear,4,5,4,4,Yes,Nice\n"
        "U02,2,Formal,rain,5,4,5,5,Yes,Great\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "qualitative.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["analyze_user_feedback.py", "--csv", str(csv_file), "--db", str(tmp_path / "missing.db"), "--output", str(out_json)],
    )
    assert auf.main() == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["status"] == "PASSED"
    assert data["csv_responses"] == 2
    assert data["csv_ratings"]["overall_rating"]["mean"] == 4.5
    assert data["would_wear_rate"] == 1.0
