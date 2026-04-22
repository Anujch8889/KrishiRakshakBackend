"""
KrishiRakshak - Application Configuration
==========================================
Centralized configuration using Pydantic Settings.
All environment variables are loaded and validated here.
"""

import os
from pathlib import Path
from typing import List, Optional

from pydantic_settings import BaseSettings
from pydantic import field_validator


# ── Base directory (project root) ──
BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    Fallback defaults are provided for development.
    """

    # ── App ──
    APP_NAME: str = "KrishiRakshak"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "development"  # development | staging | production
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # ── Database ──
    DATABASE_URL: str = f"sqlite+aiosqlite:///{BASE_DIR / 'krishirakshak.db'}"

    # ── Google Gemini ──
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.0-flash"

    # ── ML Model Paths ──
    YOLO_MODEL_PATH: str = str(BASE_DIR / "models" / "yolov8_leaf_detector.pt")
    EFFICIENTNET_MODEL_PATH: str = str(BASE_DIR / "models" / "efficientnet_disease.pt")
    RESNET_MODEL_PATH: str = str(BASE_DIR / "models" / "resnet_disease.pt")

    # ── Model Thresholds ──
    YOLO_CONFIDENCE_THRESHOLD: float = 0.5
    CLASSIFICATION_CONFIDENCE_THRESHOLD: float = 0.6
    ENSEMBLE_AGREEMENT_THRESHOLD: float = 0.7

    # ── Upload ──
    MAX_UPLOAD_SIZE_MB: int = 10
    UPLOAD_DIR: str = str(BASE_DIR / "uploads")
    ALLOWED_EXTENSIONS: str = "jpg,jpeg,png,webp"

    # ── CORS ──
    CORS_ORIGINS: str = "http://localhost:3000,http://localhost:5173,http://localhost:8080"

    # ── Rate Limiting ──
    RATE_LIMIT_PER_MINUTE: int = 30

    # ── Logging ──
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = str(BASE_DIR / "logs" / "app.log")

    # ── Computed Properties ──
    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def allowed_extensions_list(self) -> List[str]:
        return [ext.strip().lower() for ext in self.ALLOWED_EXTENSIONS.split(",")]

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]

    @property
    def is_production(self) -> bool:
        return self.APP_ENV == "production"

    @property
    def is_demo_mode(self) -> bool:
        """Demo mode is active when ML model files are not present."""
        return not (
            os.path.exists(self.YOLO_MODEL_PATH)
            and os.path.exists(self.EFFICIENTNET_MODEL_PATH)
        )

    model_config = {
        "env_file": str(BASE_DIR / ".env"),
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore",
    }


# ── Singleton instance ──
settings = Settings()
