# tests/test_models.py
"""Model unit tests (stubs assert placeholder behavior until Phases 4-6)."""

from backend.models.categorizer import Categorizer
from backend.models.embedder import Embedder
from backend.models.compatibility import CompatibilityModel


def test_categorizer_placeholder():
    c = Categorizer()
    assert c.is_loaded() is False
    cat, conf = c.predict("nonexistent.jpg")
    assert cat is None and conf is None


def test_embedder_placeholder():
    e = Embedder()
    assert e.is_loaded() is False
    assert e.embed("nonexistent.jpg") is None


def test_compatibility_placeholder():
    m = CompatibilityModel()
    assert m.is_loaded() is False
    assert m.score_outfit([]) is None
