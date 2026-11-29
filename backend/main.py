# backend/main.py
"""FastAPI application entry point.

The AI models are loaded lazily by their respective modules on first use
and cached, so the API boots quickly even when large checkpoints are absent.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.config import settings
from backend.database.db import init_db
from backend.models.categorizer import categorizer
from backend.models.compatibility import compatibility_model
from backend.models.embedder import embedder


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure schema exists and configure model singletons.
    init_db()
    settings.wardrobe_image_dir.mkdir(parents=True, exist_ok=True)
    categorizer.checkpoint_path = settings.base_dir / settings.categorizer_checkpoint
    categorizer.device = settings.device
    categorizer.backbone_name = settings.model_backbone
    embedder.model_name = settings.clip_model_name
    embedder.device = settings.device
    compatibility_model.checkpoint_path = settings.base_dir / settings.compatibility_checkpoint
    compatibility_model.device = settings.device
    # Models load lazily on first inference and are cached (no per-request load).
    yield
    # Shutdown: no persistent resources to close.


app = FastAPI(
    title="Fashion Recommendation & Smart Digital Wardrobe API",
    description="Backend for own-wardrobe outfit recommendations.",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Consistent JSON error responses ---
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    detail = exc.detail
    if isinstance(detail, (dict, list)):
        return JSONResponse(status_code=exc.status_code, content={"error": detail})
    return JSONResponse(status_code=exc.status_code, content={"detail": detail})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": "Validation failed", "errors": exc.errors()},
    )


# Route registration (after app creation to avoid circular imports)
from backend.routes import feedback, recommendations, wardrobe  # noqa: E402

app.include_router(wardrobe.router, prefix="/wardrobe", tags=["wardrobe"])
app.include_router(recommendations.router, tags=["recommendations"])
app.include_router(feedback.router, tags=["feedback"])

# Serve uploaded wardrobe images for the frontend
settings.wardrobe_image_dir.mkdir(parents=True, exist_ok=True)
app.mount(
    "/wardrobe-images",
    StaticFiles(directory=str(settings.wardrobe_image_dir)),
    name="wardrobe-images",
)


@app.get("/health", summary="Health check")
async def health():
    return {
        "status": "ok",
        "service": "fashion-recommendation-backend",
        "models": {
            "categorizer": categorizer.status(),
            "embedder": embedder.status(),
            "compatibility": compatibility_model.status(),
        },
    }
