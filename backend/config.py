# backend/config.py
"""Application configuration using pydantic-settings.

Values can be overridden via environment variables or a `.env` file.
Never commit real secrets; see .env.example for placeholders.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # --- Server ---
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    frontend_port: int = 8501

    # --- Device ---
    device: str = "cpu"  # "cpu" or "cuda"

    # --- Paths ---
    base_dir: Path = Path(__file__).resolve().parent.parent
    wardrobe_image_dir: Path = Path("backend/data/wardrobe_images")
    checkpoint_dir: Path = Path("backend/checkpoints")
    database_path: Path = Path("backend/data/wardrobe.db")

    # --- External ---
    openweathermap_api_key: str = ""

    # --- Model ---
    categorizer_checkpoint: str = "backend/checkpoints/categorizer.pt"
    compatibility_checkpoint: str = "backend/checkpoints/compatibility.pt"
    clip_model_name: str = "ViT-B/32"
    model_backbone: str = "resnet18"
    occasion_rerank_weight: float = 0.35

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
