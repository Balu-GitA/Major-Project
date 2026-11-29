# backend/database/db.py
"""SQLite database connection, schema initialization, and CRUD helpers."""

import sqlite3
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np

from backend.config import settings


def _utc_now() -> str:
    """Timezone-aware UTC timestamp (RFC 3339)."""
    return datetime.now(timezone.utc).isoformat()


def _get_connection() -> sqlite3.Connection:
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.database_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they do not exist."""
    conn = _get_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS wardrobe_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL,
                color_metadata TEXT,
                formality_tag TEXT,
                season_tag TEXT,
                image_hash TEXT,
                embedding BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS outfits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                occasion TEXT,
                weather_context TEXT,
                compatibility_score REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS outfit_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                outfit_id INTEGER REFERENCES outfits(id),
                item_id INTEGER REFERENCES wardrobe_items(id),
                position INTEGER
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                outfit_id INTEGER REFERENCES outfits(id),
                rating INTEGER CHECK(rating BETWEEN 1 AND 5),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_wardrobe_category ON wardrobe_items(category);
            CREATE INDEX IF NOT EXISTS idx_feedback_outfit ON feedback(outfit_id);
            CREATE INDEX IF NOT EXISTS idx_outfit_items_outfit ON outfit_items(outfit_id);
            """
        )
        # Lightweight forward migration for databases created before image_hash existed.
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(wardrobe_items)")}
        if "image_hash" not in columns:
            conn.execute("ALTER TABLE wardrobe_items ADD COLUMN image_hash TEXT")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_wardrobe_hash ON wardrobe_items(image_hash)"
        )
        conn.commit()
    finally:
        conn.close()


def _embedding_to_blob(embedding: Optional[np.ndarray]) -> Optional[bytes]:
    if embedding is None:
        return None
    arr = np.asarray(embedding, dtype=np.float32)
    return arr.tobytes()


def _blob_to_embedding(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32)


# --- Wardrobe CRUD ---


def add_item(
    image_path: str,
    category: str,
    confidence: Optional[float] = None,
    color_metadata: Optional[str] = None,
    formality_tag: Optional[str] = None,
    season_tag: Optional[str] = None,
    embedding: Optional[np.ndarray] = None,
    image_hash: Optional[str] = None,
) -> int:
    conn = _get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO wardrobe_items
            (image_path, category, confidence, color_metadata, formality_tag, season_tag, image_hash, embedding, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                image_path,
                category,
                confidence,
                color_metadata,
                formality_tag,
                season_tag,
                image_hash,
                _embedding_to_blob(embedding),
                _utc_now(),
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_item_by_hash(image_hash: str) -> Optional[dict]:
    """Find an existing item by its content hash (duplicate detection)."""
    conn = _get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM wardrobe_items WHERE image_hash = ? LIMIT 1", (image_hash,)
        ).fetchone()
        return _row_to_dict(row) if row else None
    finally:
        conn.close()


def get_items(category: Optional[str] = None) -> List[dict]:
    conn = _get_connection()
    try:
        if category:
            rows = conn.execute(
                "SELECT * FROM wardrobe_items WHERE category = ? ORDER BY created_at DESC",
                (category,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM wardrobe_items ORDER BY created_at DESC"
            ).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def get_item(item_id: int) -> Optional[dict]:
    conn = _get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM wardrobe_items WHERE id = ?", (item_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None
    finally:
        conn.close()


def update_item(item_id: int, fields: dict) -> bool:
    if not fields:
        return False
    cols = ", ".join(f"{k} = ?" for k in fields)
    values = list(fields.values()) + [item_id]
    conn = _get_connection()
    try:
        cur = conn.execute(f"UPDATE wardrobe_items SET {cols} WHERE id = ?", values)
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def delete_item(item_id: int) -> bool:
    conn = _get_connection()
    try:
        cur = conn.execute("DELETE FROM wardrobe_items WHERE id = ?", (item_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def item_count() -> int:
    conn = _get_connection()
    try:
        row = conn.execute("SELECT COUNT(*) AS c FROM wardrobe_items").fetchone()
        return row["c"]
    finally:
        conn.close()


# --- Outfit / Feedback ---


def add_outfit(
    occasion: Optional[str],
    weather_context: Optional[str],
    compatibility_score: float,
    item_ids: List[int],
) -> int:
    conn = _get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO outfits (occasion, weather_context, compatibility_score, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (occasion, weather_context, compatibility_score, _utc_now()),
        )
        outfit_id = cur.lastrowid
        for pos, item_id in enumerate(item_ids):
            conn.execute(
                "INSERT INTO outfit_items (outfit_id, item_id, position) VALUES (?, ?, ?)",
                (outfit_id, item_id, pos),
            )
        conn.commit()
        return outfit_id
    finally:
        conn.close()


def add_feedback(outfit_id: int, rating: int) -> int:
    conn = _get_connection()
    try:
        cur = conn.execute(
            "INSERT INTO feedback (outfit_id, rating, created_at) VALUES (?, ?, ?)",
            (outfit_id, rating, _utc_now()),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_feedback_by_id(feedback_id: int) -> Optional[dict]:
    conn = _get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM feedback WHERE id = ?", (feedback_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None
    finally:
        conn.close()


def get_feedback_for_outfit(outfit_id: int) -> List[dict]:
    conn = _get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM feedback WHERE outfit_id = ? ORDER BY created_at DESC",
            (outfit_id,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def get_outfit_items(outfit_id: int) -> List[dict]:
    conn = _get_connection()
    try:
        rows = conn.execute(
            """
            SELECT wi.id, wi.image_path, wi.category, oi.position
            FROM outfit_items oi
            JOIN wardrobe_items wi ON wi.id = oi.item_id
            WHERE oi.outfit_id = ?
            ORDER BY oi.position
            """,
            (outfit_id,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


# --- Helpers ---


def _row_to_dict(row) -> dict:
    if row is None:
        return {}
    if hasattr(row, "keys"):
        d = {k: row[k] for k in row.keys()}
    else:
        d = {f"col{i}": v for i, v in enumerate(row)}
    if d.get("embedding") is not None:
        try:
            d["embedding"] = _blob_to_embedding(d["embedding"]).tolist()
        except Exception:
            d["embedding"] = None
    return d
