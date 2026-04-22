"""
KrishiRakshak - Detection Schemas
===================================
Request/Response models for the disease detection pipeline.
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════
#  Nested Models
# ═══════════════════════════════════════════

class BoundingBox(BaseModel):
    """YOLO bounding box coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


class YOLODetection(BaseModel):
    """YOLOv8 leaf detection results."""
    leaf_detected: bool
    bounding_boxes: List[BoundingBox] = []
    num_leaves: int = 0


class ClassificationResult(BaseModel):
    """Single model classification output."""
    model_name: str
    plant_name: str
    disease_name: str
    is_healthy: bool
    confidence: float = Field(ge=0.0, le=1.0)
    class_index: int


class EnsembleResult(BaseModel):
    """Ensemble validation output."""
    final_plant_name: str
    final_disease_name: str
    final_confidence: float = Field(ge=0.0, le=1.0)
    is_healthy: bool
    models_agree: bool
    primary_prediction: ClassificationResult
    secondary_prediction: Optional[ClassificationResult] = None
    confidence_level: str = "high"  # high | medium | low


class GeminiExplanation(BaseModel):
    """Gemini-generated explanation."""
    disease_description: str
    causes: List[str] = []
    symptoms: List[str] = []
    treatment_steps: List[str] = []
    prevention_tips: List[str] = []
    recommended_products: List[str] = []
    severity: str = "moderate"  # mild | moderate | severe


# ═══════════════════════════════════════════
#  Main Detection Response
# ═══════════════════════════════════════════

class DetectionResponse(BaseModel):
    """Complete disease detection response — final output to frontend."""

    success: bool = True
    detection_id: str

    # ── Plant & Disease Info ──
    plant_name: str
    disease_name: str
    is_healthy: bool
    confidence_percentage: float = Field(ge=0.0, le=100.0, description="Confidence 0-100%")

    # ── Supported Plant Check ──
    is_supported_plant: bool = Field(
        default=True,
        description="False if the uploaded plant is likely not in the 14 supported plants"
    )
    unsupported_message: Optional[str] = Field(
        default=None,
        description="Warning message when plant may not be supported"
    )
    supported_plants: Optional[List[str]] = Field(
        default=None,
        description="List of plants this model can identify (only included when plant is unsupported)"
    )

    # ── Pipeline Details ──
    yolo_detection: YOLODetection
    ensemble_result: EnsembleResult
    explanation: Optional[GeminiExplanation] = None

    # ── Metadata ──
    processing_time_ms: float
    is_demo_result: bool = False
    model_version: str = "1.0.0"
    timestamp: datetime

    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "detection_id": "abc-123-def",
                "plant_name": "Tomato",
                "disease_name": "Early Blight",
                "is_healthy": False,
                "confidence_percentage": 93.5,
                "yolo_detection": {
                    "leaf_detected": True,
                    "bounding_boxes": [{"x1": 50, "y1": 30, "x2": 200, "y2": 180, "confidence": 0.95}],
                    "num_leaves": 1,
                },
                "ensemble_result": {
                    "final_plant_name": "Tomato",
                    "final_disease_name": "Early Blight",
                    "final_confidence": 0.935,
                    "is_healthy": False,
                    "models_agree": True,
                    "primary_prediction": {
                        "model_name": "EfficientNet-B4",
                        "plant_name": "Tomato",
                        "disease_name": "Early Blight",
                        "is_healthy": False,
                        "confidence": 0.935,
                        "class_index": 0,
                    },
                    "confidence_level": "high",
                },
                "explanation": {
                    "disease_description": "Early blight is a common fungal disease...",
                    "causes": ["Fungus Alternaria solani"],
                    "symptoms": ["Dark spots on leaves", "Yellow halos"],
                    "treatment_steps": ["Remove infected leaves", "Apply fungicide"],
                    "prevention_tips": ["Crop rotation", "Proper spacing"],
                    "recommended_products": ["Mancozeb", "Chlorothalonil"],
                    "severity": "moderate",
                },
                "processing_time_ms": 1250.5,
                "is_demo_result": False,
                "model_version": "1.0.0",
                "timestamp": "2026-02-26T12:00:00Z",
            }
        }


# ═══════════════════════════════════════════
#  History Response
# ═══════════════════════════════════════════

class DetectionHistoryItem(BaseModel):
    """Simplified detection result for history listing."""
    detection_id: str
    plant_name: str
    disease_name: str
    is_healthy: bool
    confidence_percentage: float
    image_path: str
    is_demo_result: bool
    created_at: datetime


class DetectionHistoryResponse(BaseModel):
    """Paginated history response."""
    success: bool = True
    page: int
    per_page: int
    total: int
    total_pages: int
    results: List[DetectionHistoryItem]
