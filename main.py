"""
═══════════════════════════════════════════════════════════════
  KrishiRakshak Backend — Plant Disease Detection API
  
  AI Pipeline: YOLOv8 → EfficientNet-B4 → Ensemble → Gemini
═══════════════════════════════════════════════════════════════

Usage:
  Development:  uvicorn main:app --reload --host 0.0.0.0 --port 8000
  Production:   gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker
  
  API Docs:     http://localhost:8000/docs
  health:       http://localhost:8000/api/v1/health
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.core.config import settings
from app.core.logging_config import setup_logging
from app.core.exceptions import register_exception_handlers
from app.api.v1.router import v1_router
from app.db.database import init_db, close_db
from app.services.pipeline import detection_pipeline


# ═══════════════════════════════════════════
#  Application Lifespan (Startup / Shutdown)
# ═══════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app startup and shutdown events."""
    # ── STARTUP ──
    setup_logging()
    logger.info("=" * 60)
    logger.info(f"  {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"  Environment: {settings.APP_ENV}")
    logger.info(f"  Demo Mode: {settings.is_demo_mode}")
    logger.info("=" * 60)

    # Initialize database tables
    await init_db()
    logger.info("Database initialized")

    # Pre-load ML models
    models_status = detection_pipeline.preload_models()
    logger.info(f"Models status: {models_status}")

    # Ensure upload directory exists
    Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

    logger.info(f"Server ready at http://{settings.HOST}:{settings.PORT}")
    logger.info(f"API Docs at http://{settings.HOST}:{settings.PORT}/docs")

    yield  # ← App is running

    # ── SHUTDOWN ──
    logger.info("Shutting down...")
    await close_db()
    logger.info("Database connections closed")
    logger.info("Goodbye! KrishiRakshak shutdown complete.")


# ═══════════════════════════════════════════
#  FastAPI Application
# ═══════════════════════════════════════════

app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "🌿 **KrishiRakshak** — AI-powered Plant Disease Detection API.\n\n"
        "Upload a plant leaf photo and get:\n"
        "- 🔍 Leaf detection (YOLOv8)\n"
        "- 🧪 Disease classification (EfficientNet-B4)\n"
        "- ✅ Ensemble validation (multi-model cross-check)\n"
        "- 💡 Treatment & prevention tips (Gemini AI)\n\n"
        "---\n"
        "Built for production with FastAPI, PyTorch, and Google Gemini."
    ),
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ═══════════════════════════════════════════
#  Middleware
# ═══════════════════════════════════════════

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════
#  Register Exception Handlers
# ═══════════════════════════════════════════

register_exception_handlers(app)


# ═══════════════════════════════════════════
#  Mount Routers
# ═══════════════════════════════════════════

app.include_router(v1_router)

# Serve uploaded images as static files
uploads_dir = Path(settings.UPLOAD_DIR)
uploads_dir.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")


# ═══════════════════════════════════════════
#  Root Endpoint
# ═══════════════════════════════════════════

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint — API welcome message."""
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/api/v1/health",
        "detect": "POST /api/v1/detect",
        "message": "KrishiRakshak API is running!",
    }


# ═══════════════════════════════════════════
#  Direct Run Support
# ═══════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )
