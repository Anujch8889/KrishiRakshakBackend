"""
KrishiRakshak - Detection API Endpoints
=========================================
Main disease detection endpoints.

POST /detect        → Upload image, get full disease analysis
GET  /detect/history → Past detection results
GET  /detect/{id}   → Single detection result by ID
"""

import json
import math
from datetime import datetime, timezone

from fastapi import APIRouter, UploadFile, File, Depends, Query, HTTPException, status
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.core.config import settings
from app.core.dependencies import get_db
from app.core.exceptions import InvalidImageError
from app.schemas.detection import (
    DetectionResponse,
    DetectionHistoryItem,
    DetectionHistoryResponse,
)
from app.services.pipeline import detection_pipeline
from app.db.models import DetectionResult
from app.utils.image_utils import validate_image_file, save_upload_file, load_image_pil, get_image_dimensions

router = APIRouter(prefix="/detect", tags=["Detection"])


# ═══════════════════════════════════════════
#  POST /detect — Main Detection Endpoint
# ═══════════════════════════════════════════

@router.post(
    "",
    response_model=DetectionResponse,
    summary="Detect Plant Disease",
    description="Upload a plant leaf image to detect diseases using AI",
    status_code=status.HTTP_200_OK,
)
async def detect_disease(
    file: UploadFile = File(..., description="Plant leaf image (JPG, PNG, WebP)"),
    db: AsyncSession = Depends(get_db),
):
    """
    Full AI pipeline:
    Image → Preprocess → YOLOv8 → EfficientNet → Ensemble → Gemini → Response
    """
    logger.info(f"Detection request: filename={file.filename}, type={file.content_type}")

    # ── Read & validate file ──
    content = await file.read()

    if not content:
        raise InvalidImageError("Empty file uploaded")

    validate_image_file(file.filename or "unknown.jpg", len(content))

    # ── Save uploaded file ──
    image_path = await save_upload_file(content, file.filename or "upload.jpg")

    # ── Load as PIL Image ──
    pil_image = load_image_pil(image_path)
    width, height = pil_image.size

    # ── Run ML Pipeline ──
    result: DetectionResponse = await detection_pipeline.run(pil_image)

    # ── Save to database ──
    try:
        db_record = DetectionResult(
            id=result.detection_id,
            original_filename=file.filename or "unknown",
            stored_filename=image_path.split("/")[-1] if "/" in image_path else image_path.split("\\")[-1],
            image_path=image_path,
            image_width=width,
            image_height=height,
            plant_name=result.plant_name,
            disease_name=result.disease_name,
            is_healthy=result.is_healthy,
            confidence=result.ensemble_result.final_confidence,
            leaf_detected=result.yolo_detection.leaf_detected,
            leaf_bbox=json.dumps(
                [result.yolo_detection.bounding_boxes[0].model_dump()]
                if result.yolo_detection.bounding_boxes
                else []
            ),
            yolo_confidence=(
                result.yolo_detection.bounding_boxes[0].confidence
                if result.yolo_detection.bounding_boxes
                else None
            ),
            ensemble_agreement=result.ensemble_result.models_agree,
            primary_model_prediction=(
                result.ensemble_result.primary_prediction.disease_name
                if result.ensemble_result.primary_prediction
                else None
            ),
            secondary_model_prediction=(
                result.ensemble_result.secondary_prediction.disease_name
                if result.ensemble_result.secondary_prediction
                else None
            ),
            primary_model_confidence=(
                result.ensemble_result.primary_prediction.confidence
                if result.ensemble_result.primary_prediction
                else None
            ),
            secondary_model_confidence=(
                result.ensemble_result.secondary_prediction.confidence
                if result.ensemble_result.secondary_prediction
                else None
            ),
            disease_explanation=(
                result.explanation.disease_description if result.explanation else None
            ),
            treatment_steps=(
                json.dumps(result.explanation.treatment_steps) if result.explanation else None
            ),
            prevention_tips=(
                json.dumps(result.explanation.prevention_tips) if result.explanation else None
            ),
            processing_time_ms=result.processing_time_ms,
            is_demo_result=result.is_demo_result,
            model_version=result.model_version,
        )
        db.add(db_record)
        await db.flush()
        logger.info(f"Detection saved to DB: id={result.detection_id}")
    except Exception as e:
        logger.error(f"Failed to save detection to DB: {e}")
        # Don't fail the request if DB save fails — result is still valid

    return result


# ═══════════════════════════════════════════
#  GET /detect/history — Detection History
# ═══════════════════════════════════════════

@router.get(
    "/history",
    response_model=DetectionHistoryResponse,
    summary="Detection History",
    description="Get paginated list of past detection results",
)
async def get_detection_history(
    page: int = Query(1, ge=1, description="Page number"),
    per_page: int = Query(20, ge=1, le=100, description="Results per page"),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve past detection results with pagination."""

    # Count total
    count_query = select(func.count(DetectionResult.id))
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # Fetch page
    offset = (page - 1) * per_page
    query = (
        select(DetectionResult)
        .order_by(DetectionResult.created_at.desc())
        .offset(offset)
        .limit(per_page)
    )
    results = await db.execute(query)
    records = results.scalars().all()

    # Map to response
    items = [
        DetectionHistoryItem(
            detection_id=r.id,
            plant_name=r.plant_name or "Unknown",
            disease_name=r.disease_name or "Unknown",
            is_healthy=r.is_healthy,
            confidence_percentage=round((r.confidence or 0) * 100, 2),
            image_path=r.image_path,
            is_demo_result=r.is_demo_result,
            created_at=r.created_at,
        )
        for r in records
    ]

    return DetectionHistoryResponse(
        success=True,
        page=page,
        per_page=per_page,
        total=total,
        total_pages=max(1, math.ceil(total / per_page)),
        results=items,
    )


# ═══════════════════════════════════════════
#  GET /detect/{id} — Single Detection
# ═══════════════════════════════════════════

@router.get(
    "/{detection_id}",
    summary="Get Detection by ID",
    description="Retrieve a specific detection result",
)
async def get_detection_by_id(
    detection_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Get a single detection result by its ID."""

    query = select(DetectionResult).where(DetectionResult.id == detection_id)
    result = await db.execute(query)
    record = result.scalar_one_or_none()

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Detection result not found: {detection_id}",
        )

    return {
        "success": True,
        "detection_id": record.id,
        "plant_name": record.plant_name,
        "disease_name": record.disease_name,
        "is_healthy": record.is_healthy,
        "confidence_percentage": round((record.confidence or 0) * 100, 2),
        "yolo": {
            "leaf_detected": record.leaf_detected,
            "bbox": json.loads(record.leaf_bbox) if record.leaf_bbox else [],
            "confidence": record.yolo_confidence,
        },
        "ensemble": {
            "models_agree": record.ensemble_agreement,
            "primary_prediction": record.primary_model_prediction,
            "secondary_prediction": record.secondary_model_prediction,
            "primary_confidence": record.primary_model_confidence,
            "secondary_confidence": record.secondary_model_confidence,
        },
        "explanation": {
            "description": record.disease_explanation,
            "treatment_steps": json.loads(record.treatment_steps) if record.treatment_steps else [],
            "prevention_tips": json.loads(record.prevention_tips) if record.prevention_tips else [],
        },
        "image_path": record.image_path,
        "processing_time_ms": record.processing_time_ms,
        "is_demo_result": record.is_demo_result,
        "model_version": record.model_version,
        "created_at": record.created_at.isoformat() if record.created_at else None,
    }


# ═══════════════════════════════════════════
#  GET /detect/supported-plants
# ═══════════════════════════════════════════

@router.get(
    "/supported-plants",
    summary="List Supported Plants",
    description="Returns the list of plants and diseases that this model can identify.",
)
async def get_supported_plants():
    """Return all supported plants with their known diseases."""
    from app.utils.class_labels import SUPPORTED_PLANTS, get_diseases_for_plant, DISEASE_CLASSES

    plants_info = []
    for plant in SUPPORTED_PLANTS:
        diseases = [d for d in get_diseases_for_plant(plant) if d != "Healthy"]
        plants_info.append({
            "plant_name": plant,
            "diseases": diseases,
            "can_detect_healthy": "Healthy" in get_diseases_for_plant(plant),
            "total_conditions": len(get_diseases_for_plant(plant)),
        })

    return {
        "total_plants": len(SUPPORTED_PLANTS),
        "total_classes": len(DISEASE_CLASSES),
        "plants": plants_info,
        "note": "Upload a leaf photo of any of these plants to get disease detection results.",
    }
