# tests/test_database.py
"""Database tests using synthetic data (Phase 2)."""

import os
import tempfile

import sqlite3

from backend.database import db


def _make_conn(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def test_add_and_get_item(monkeypatch):
    fd, path = tempfile.mkstemp(suffix=".sqlite3")
    os.close(fd)
    orig = db._get_connection
    db._get_connection = lambda: _make_conn(path)
    try:
        db.init_db()
        iid = db.add_item("img1.jpg", "Tops", confidence=0.9)
        assert isinstance(iid, int)
        item = db.get_item(iid)
        assert item is not None
        assert item["category"] == "Tops"
        assert item["confidence"] == 0.9
        items = db.get_items()
        assert len(items) == 1
        assert db.item_count() == 1
        assert db.delete_item(iid) is True
        assert db.get_item(iid) is None
    finally:
        db._get_connection = orig
        os.unlink(path)


def test_category_filter(monkeypatch):
    fd, path = tempfile.mkstemp(suffix=".sqlite3")
    os.close(fd)
    orig = db._get_connection
    db._get_connection = lambda: _make_conn(path)
    try:
        db.init_db()
        db.add_item("a.jpg", "Tops")
        db.add_item("b.jpg", "Bottoms")
        tops = db.get_items(category="Tops")
        assert len(tops) == 1
        assert tops[0]["category"] == "Tops"
    finally:
        db._get_connection = orig
        os.unlink(path)
