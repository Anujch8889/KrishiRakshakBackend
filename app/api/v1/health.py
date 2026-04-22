"""
KrishiRakshak - Health Check Endpoint
=======================================
Server health and model status reporting.
"""

from datetime import datetime, timezone

from fastapi import APIRouter
from loguru import logger

from app.core.config import settings
from app.schemas.common import HealthResponse
from app.services.yolo_detector import yolo_detector
from app.services.classifier import efficientnet_classifier, resnet_classifier

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check server health and ML model status",
)
async def health_check():
    """Return server health status and model availability."""
    models_status = {
        "yolo_v8": {
            "loaded": yolo_detector.is_loaded,
            "demo_mode": yolo_detector.is_demo_mode,
        },
        "efficientnet_b4": {
            "loaded": efficientnet_classifier.is_loaded,
            "demo_mode": efficientnet_classifier.is_demo_mode,
        },
        "resnet50": {
            "loaded": resnet_classifier.is_loaded,
            "demo_mode": resnet_classifier.is_demo_mode,
        },
        "gemini": {
            "configured": bool(settings.GEMINI_API_KEY),
        },
    }

    return HealthResponse(
        success=True,
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.APP_ENV,
        demo_mode=settings.is_demo_mode,
        models_status=models_status,
        timestamp=datetime.now(timezone.utc),
    )
