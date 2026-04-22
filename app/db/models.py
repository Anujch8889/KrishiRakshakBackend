"""
KrishiRakshak - Database Models
================================
SQLAlchemy ORM models for detection results and history.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, Float, Text, DateTime, Integer, Boolean, JSON
from sqlalchemy.orm import Mapped, mapped_column

from app.db.database import Base


def generate_uuid() -> str:
    return str(uuid.uuid4())


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DetectionResult(Base):
    """Stores each plant disease detection result."""

    __tablename__ = "detection_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    
    # ── Image Info ──
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=True)
    image_height: Mapped[int] = mapped_column(Integer, nullable=True)

    # ── Detection Results ──
    plant_name: Mapped[str] = mapped_column(String(100), nullable=True)
    disease_name: Mapped[str] = mapped_column(String(200), nullable=True)
    is_healthy: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=True)
    
    # ── YOLO Detection ──
    leaf_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    leaf_bbox: Mapped[str] = mapped_column(Text, nullable=True)  # JSON: [x1,y1,x2,y2]
    yolo_confidence: Mapped[float] = mapped_column(Float, nullable=True)

    # ── Ensemble Info ──
    ensemble_agreement: Mapped[bool] = mapped_column(Boolean, nullable=True)
    primary_model_prediction: Mapped[str] = mapped_column(String(200), nullable=True)
    secondary_model_prediction: Mapped[str] = mapped_column(String(200), nullable=True)
    primary_model_confidence: Mapped[float] = mapped_column(Float, nullable=True)
    secondary_model_confidence: Mapped[float] = mapped_column(Float, nullable=True)

    # ── Gemini Explanation ──
    disease_explanation: Mapped[str] = mapped_column(Text, nullable=True)
    treatment_steps: Mapped[str] = mapped_column(Text, nullable=True)  # JSON array
    prevention_tips: Mapped[str] = mapped_column(Text, nullable=True)  # JSON array

    # ── Metadata ──
    processing_time_ms: Mapped[float] = mapped_column(Float, nullable=True)
    is_demo_result: Mapped[bool] = mapped_column(Boolean, default=False)
    model_version: Mapped[str] = mapped_column(String(50), nullable=True, default="1.0.0")

    # ── Timestamps ──
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)

    def __repr__(self) -> str:
        return f"<DetectionResult(id={self.id}, plant={self.plant_name}, disease={self.disease_name}, confidence={self.confidence})>"
