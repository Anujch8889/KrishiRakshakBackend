"""
KrishiRakshak - API v1 Router
================================
Aggregates all v1 endpoint routers.
"""

from fastapi import APIRouter

from app.api.v1.health import router as health_router
from app.api.v1.detection import router as detection_router

# ── Main v1 router ──
v1_router = APIRouter(prefix="/api/v1")

v1_router.include_router(health_router)
v1_router.include_router(detection_router)
