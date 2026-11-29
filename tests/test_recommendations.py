# tests/test_recommendations.py
"""Recommendation engine tests (Phase 7)."""

import io
import sqlite3

from PIL import Image

from backend.database import db
from backend.services.recommendation_service import RecommendationService


def _conn(path):
    c = sqlite3.connect(str(path))
    c.row_factory = sqlite3.Row
    return c


def _img_bytes(color):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def test_generate_empty_wardrobe(tmp_path, monkeypatch):
    db_path = tmp_path / "t.db"
    monkeypatch.setattr(db, "_get_connection", lambda: _conn(db_path))
    db.init_db()
    svc = RecommendationService()
    result = svc.generate("Casual", top_k=5)
    assert result["recommendations"] == []


def test_generate_with_minimal_wardrobe(tmp_path, monkeypatch):
    db_path = tmp_path / "t.db"
    monkeypatch.setattr(db, "_get_connection", lambda: _conn(db_path))
    db.init_db()
    # Add minimum items
    for cat, color in [("Tops", (200, 0, 0)), ("Bottoms", (0, 0, 200)), ("Shoes", (0, 100, 0))]:
        p = tmp_path / f"{cat}.png"
        p.write_bytes(_img_bytes(color))
        db.add_item(str(p), cat, formality_tag="casual", season_tag="all-season")
    svc = RecommendationService()
    result = svc.generate("Casual", city=None, temperature=22.0, weather_condition="clear", top_k=3)
    assert "recommendations" in result
    assert len(result["recommendations"]) >= 1
    rec = result["recommendations"][0]
    assert 0.0 <= rec["compatibility_score"] <= 1.0
    assert rec["items"]
    assert "outfit_id" in rec
