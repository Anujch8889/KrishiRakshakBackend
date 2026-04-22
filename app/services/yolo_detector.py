"""
KrishiRakshak - YOLOv8 Leaf Detection Service
================================================
Detects leaf regions in uploaded images using YOLOv8.

When model file is not available, runs in DEMO MODE
returning synthetic bounding boxes for development/testing.
"""

import os
from typing import List, Optional

from PIL import Image
from loguru import logger

from app.core.config import settings
from app.core.exceptions import ModelNotLoadedError, ModelInferenceError
from app.schemas.detection import BoundingBox, YOLODetection


class YOLODetector:
    """YOLOv8-based leaf detection with lazy model loading."""

    def __init__(self):
        self._model = None
        self._is_loaded = False
        self._demo_mode = False
        logger.info("YOLODetector initialized (model will load on first use)")

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def is_demo_mode(self) -> bool:
        return self._demo_mode

    def load_model(self) -> None:
        """Load the YOLOv8 model from disk (lazy, called once)."""
        model_path = settings.YOLO_MODEL_PATH

        if not os.path.exists(model_path):
            logger.warning(f"YOLO model not found at {model_path} — running in DEMO MODE")
            self._demo_mode = True
            self._is_loaded = True
            return

        try:
            from ultralytics import YOLO
            self._model = YOLO(model_path)
            self._is_loaded = True
            self._demo_mode = False
            logger.info(f"YOLOv8 model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            logger.warning("Falling back to DEMO MODE")
            self._demo_mode = True
            self._is_loaded = True

    def detect(self, image: Image.Image) -> YOLODetection:
        """
        Detect leaves in the image.
        
        Args:
            image: PIL Image (RGB)
            
        Returns:
            YOLODetection with bounding boxes and detection metadata.
        """
        if not self._is_loaded:
            self.load_model()

        if self._demo_mode:
            return self._demo_detect(image)

        return self._real_detect(image)

    def _real_detect(self, image: Image.Image) -> YOLODetection:
        """Run actual YOLOv8 inference."""
        try:
            results = self._model(image, conf=settings.YOLO_CONFIDENCE_THRESHOLD, verbose=False)

            bounding_boxes = []
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    for box in result.boxes:
                        coords = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                        conf = float(box.conf[0])

                        bounding_boxes.append(
                            BoundingBox(
                                x1=coords[0],
                                y1=coords[1],
                                x2=coords[2],
                                y2=coords[3],
                                confidence=conf,
                            )
                        )

            # Sort by confidence (highest first)
            bounding_boxes.sort(key=lambda b: b.confidence, reverse=True)

            # If no objects detected by YOLO, use the full image as the leaf region
            # This handles the case where a generic YOLOv8 model is used
            # (trained on COCO, not specifically on leaves)
            if len(bounding_boxes) == 0:
                w, h = image.size
                logger.info("YOLO: No objects detected — using full image as leaf region")
                bounding_boxes.append(
                    BoundingBox(x1=0, y1=0, x2=float(w), y2=float(h), confidence=0.85)
                )

            detection = YOLODetection(
                leaf_detected=len(bounding_boxes) > 0,
                bounding_boxes=bounding_boxes,
                num_leaves=len(bounding_boxes),
            )

            logger.info(f"YOLO detected {detection.num_leaves} region(s)")
            return detection

        except Exception as e:
            logger.error(f"YOLO inference failed: {e}")
            raise ModelInferenceError(f"Leaf detection failed: {str(e)}")

    def _demo_detect(self, image: Image.Image) -> YOLODetection:
        """Return synthetic detection for demo mode."""
        w, h = image.size

        # Simulate detecting a leaf in the center 60% of the image
        pad_x = int(w * 0.2)
        pad_y = int(h * 0.2)

        demo_bbox = BoundingBox(
            x1=float(pad_x),
            y1=float(pad_y),
            x2=float(w - pad_x),
            y2=float(h - pad_y),
            confidence=0.92,
        )

        logger.info("YOLO DEMO: Synthetic leaf detection returned")
        return YOLODetection(
            leaf_detected=True,
            bounding_boxes=[demo_bbox],
            num_leaves=1,
        )


# ── Singleton ──
yolo_detector = YOLODetector()
