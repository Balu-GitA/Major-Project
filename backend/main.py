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
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.database.db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure schema exists. Models are cached on first inference use.
    init_db()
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


@app.get("/health", summary="Health check")
async def health():
    return {"status": "ok", "service": "fashion-recommendation-backend"}
