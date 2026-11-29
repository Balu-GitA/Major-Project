# backend/main.py
"""FastAPI application entry point.

Loads AI models once at startup and registers all API routes.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.database.db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_db()
    # AI models are loaded lazily/in their respective modules;
    # placeholders kept so the app boots without trained checkpoints.
    yield
    # Shutdown
    pass


app = FastAPI(
    title="Fashion Recommendation & Smart Digital Wardrobe API",
    description="Backend for own-wardrobe outfit recommendations.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Route registration (imported after app creation to avoid circular imports)
from backend.routes import wardrobe, recommendations, feedback  # noqa: E402

app.include_router(wardrobe.router, prefix="/wardrobe", tags=["wardrobe"])
app.include_router(recommendations.router, tags=["recommendations"])
app.include_router(feedback.router, tags=["feedback"])


@app.get("/health", response_model=dict)
async def health():
    return {"status": "ok", "service": "fashion-recommendation-backend"}
