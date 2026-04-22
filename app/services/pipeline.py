"""
KrishiRakshak - Detection Pipeline Orchestrator
=================================================
Master pipeline that runs the full disease detection flow:

  Image → Preprocess → YOLOv8 Detect → Crop Leaf → 
  EfficientNet Classify → Ensemble Validate → Gemini Explain → 
  Final Response

This is the single entry point called by the API endpoint.
"""

import time
import json
import uuid
from datetime import datetime, timezone

from PIL import Image
from loguru import logger

from app.schemas.detection import (
    DetectionResponse,
    YOLODetection,
    EnsembleResult,
    GeminiExplanation,
)
from app.services.preprocessing import preprocessor
from app.services.yolo_detector import yolo_detector
from app.services.classifier import efficientnet_classifier, resnet_classifier
from app.services.ensemble import ensemble_validator
from app.services.gemini_service import gemini_service
from app.core.exceptions import LeafNotDetectedError, ImageProcessingError


class DetectionPipeline:
    """Orchestrates the complete plant disease detection pipeline."""

    def __init__(self):
        logger.info("DetectionPipeline initialized")

    async def run(self, image: Image.Image) -> DetectionResponse:
        """
        Execute the full detection pipeline on an image.
        
        Args:
            image: PIL Image (RGB) of the uploaded plant photo.
            
        Returns:
            DetectionResponse with complete analysis results.
        """
        start_time = time.time()
        detection_id = str(uuid.uuid4())

        logger.info(f"[{detection_id}] Pipeline started — image size: {image.size}")

        try:
            # ════════════════════════════════════════
            #  STEP 1: Image Preprocessing for YOLO
            # ════════════════════════════════════════
            logger.info(f"[{detection_id}] Step 1: Preprocessing for YOLO")
            yolo_image = preprocessor.preprocess_for_yolo(image)

            # ════════════════════════════════════════
            #  STEP 2: YOLOv8 Leaf Detection
            # ════════════════════════════════════════
            logger.info(f"[{detection_id}] Step 2: YOLOv8 leaf detection")
            yolo_result: YOLODetection = yolo_detector.detect(yolo_image)

            if not yolo_result.leaf_detected:
                raise LeafNotDetectedError()

            logger.info(f"[{detection_id}] Detected {yolo_result.num_leaves} leaf(es)")

            # ════════════════════════════════════════
            #  STEP 3: Crop Leaf from Best Detection
            # ════════════════════════════════════════
            best_bbox = yolo_result.bounding_boxes[0]  # Highest confidence
            bbox_list = [best_bbox.x1, best_bbox.y1, best_bbox.x2, best_bbox.y2]
            cropped_leaf = preprocessor.crop_to_bbox(image, bbox_list)

            logger.info(f"[{detection_id}] Step 3: Leaf cropped — size: {cropped_leaf.size}")

            # ════════════════════════════════════════
            #  STEP 4: EfficientNet Classification
            # ════════════════════════════════════════
            logger.info(f"[{detection_id}] Step 4: EfficientNet-B4 classification")
            primary_result = efficientnet_classifier.classify(cropped_leaf)

            # ════════════════════════════════════════
            #  STEP 5: ResNet Classification (Ensemble)
            # ════════════════════════════════════════
            logger.info(f"[{detection_id}] Step 5: ResNet50 classification (ensemble)")
            secondary_result = resnet_classifier.classify(cropped_leaf)

            # ════════════════════════════════════════
            #  STEP 6: Ensemble Validation
            # ════════════════════════════════════════
            logger.info(f"[{detection_id}] Step 6: Ensemble validation")
            ensemble_result: EnsembleResult = ensemble_validator.validate(
                primary=primary_result,
                secondary=secondary_result,
            )

            # ════════════════════════════════════════
            #  STEP 6.5: Check Confidence & Gemini Fallback
            # ════════════════════════════════════════
            from app.utils.class_labels import is_prediction_reliable, SUPPORTED_PLANTS

            plant_is_supported = is_prediction_reliable(ensemble_result.final_confidence)

            if not plant_is_supported:
                # ── Low confidence → Ask Gemini AI to analyze the image ──
                logger.warning(
                    f"[{detection_id}] Low confidence ({ensemble_result.final_confidence:.2f}) — "
                    f"sending image to Gemini AI for analysis"
                )

                # Send the cropped leaf image to Gemini 2.5 for vision analysis
                gemini_analysis = await gemini_service.analyze_unknown_plant(cropped_leaf)

                processing_time = (time.time() - start_time) * 1000

                if gemini_analysis.get("is_identifiable", False):
                    # ── Gemini identified the plant! Use Gemini's results ──
                    logger.info(
                        f"[{detection_id}] Gemini identified: "
                        f"{gemini_analysis.get('plant_name')} - {gemini_analysis.get('disease_name')}"
                    )

                    gemini_explanation = GeminiExplanation(
                        disease_description=gemini_analysis.get("disease_description", ""),
                        causes=gemini_analysis.get("causes", []),
                        symptoms=gemini_analysis.get("symptoms", []),
                        treatment_steps=gemini_analysis.get("treatment_steps", []),
                        prevention_tips=gemini_analysis.get("prevention_tips", []),
                        recommended_products=gemini_analysis.get("recommended_products", []),
                        severity=gemini_analysis.get("severity", "moderate"),
                    )

                    is_demo = yolo_detector.is_demo_mode or efficientnet_classifier.is_demo_mode

                    response = DetectionResponse(
                        success=True,
                        detection_id=detection_id,
                        plant_name=gemini_analysis.get("plant_name", "Unknown"),
                        disease_name=gemini_analysis.get("disease_name", "Unknown"),
                        is_healthy=gemini_analysis.get("is_healthy", False),
                        confidence_percentage=round(ensemble_result.final_confidence * 100, 2),
                        is_supported_plant=False,
                        unsupported_message=(
                            f"🤖 This plant is not in our trained model's database (14 plants). "
                            f"Analysis powered by Gemini AI. "
                            f"Note: {gemini_analysis.get('confidence_note', 'AI-based analysis')}"
                        ),
                        supported_plants=SUPPORTED_PLANTS,
                        yolo_detection=yolo_result,
                        ensemble_result=ensemble_result,
                        explanation=gemini_explanation,
                        processing_time_ms=round(processing_time, 2),
                        is_demo_result=is_demo,
                        model_version="1.0.0-gemini-fallback",
                        timestamp=datetime.now(timezone.utc),
                    )

                    logger.info(
                        f"[{detection_id}] Pipeline complete (Gemini fallback) — "
                        f"{response.plant_name}: {response.disease_name} "
                        f"in {processing_time:.0f}ms"
                    )

                    return response

                else:
                    # ── Even Gemini couldn't identify → Tell user "no data" ──
                    logger.warning(
                        f"[{detection_id}] Gemini also could not identify the plant: "
                        f"{gemini_analysis.get('reason', 'Unknown reason')}"
                    )

                    is_demo = yolo_detector.is_demo_mode or efficientnet_classifier.is_demo_mode

                    no_data_explanation = GeminiExplanation(
                        disease_description=(
                            gemini_analysis.get('reason', 'We could not identify any plant in this image. '
                            'Our AI was unable to determine the plant species or detect any diseases.')
                        ),
                        causes=[],
                        symptoms=[],
                        treatment_steps=[
                            "Ensure you are uploading a plant leaf",
                            "Try taking a closer photo of the leaf",
                            "Ensure good lighting and minimal background",
                            "Try with one of our supported plants for best results",
                        ],
                        prevention_tips=[],
                        recommended_products=[],
                        severity="none",
                    )

                    response = DetectionResponse(
                        success=True,
                        detection_id=detection_id,
                        plant_name="Unidentified",
                        disease_name="Could not determine",
                        is_healthy=False,
                        confidence_percentage=0.0,
                        is_supported_plant=False,
                        unsupported_message=(
                            f"❌ We could not identify this plant. "
                            f"Reason: {gemini_analysis.get('reason', 'Plant not recognized')}. "
                            f"Our model supports these {len(SUPPORTED_PLANTS)} plants: "
                            f"{', '.join(SUPPORTED_PLANTS)}."
                        ),
                        supported_plants=SUPPORTED_PLANTS,
                        yolo_detection=yolo_result,
                        ensemble_result=ensemble_result,
                        explanation=no_data_explanation,
                        processing_time_ms=round(processing_time, 2),
                        is_demo_result=is_demo,
                        model_version="1.0.0",
                        timestamp=datetime.now(timezone.utc),
                    )

                    return response

            # ════════════════════════════════════════
            #  STEP 7: Gemini Explanation (high confidence path)
            # ════════════════════════════════════════
            logger.info(f"[{detection_id}] Step 7: Gemini explanation (model confident)")
            explanation: GeminiExplanation = await gemini_service.get_explanation(
                plant_name=ensemble_result.final_plant_name,
                disease_name=ensemble_result.final_disease_name,
                is_healthy=ensemble_result.is_healthy,
                confidence=ensemble_result.final_confidence,
            )

            # ════════════════════════════════════════
            #  BUILD FINAL RESPONSE (high confidence)
            # ════════════════════════════════════════
            processing_time = (time.time() - start_time) * 1000  # ms

            is_demo = yolo_detector.is_demo_mode or efficientnet_classifier.is_demo_mode

            response = DetectionResponse(
                success=True,
                detection_id=detection_id,
                plant_name=ensemble_result.final_plant_name,
                disease_name=ensemble_result.final_disease_name,
                is_healthy=ensemble_result.is_healthy,
                confidence_percentage=round(ensemble_result.final_confidence * 100, 2),
                is_supported_plant=True,
                unsupported_message=None,
                supported_plants=None,
                yolo_detection=yolo_result,
                ensemble_result=ensemble_result,
                explanation=explanation,
                processing_time_ms=round(processing_time, 2),
                is_demo_result=is_demo,
                model_version="1.0.0",
                timestamp=datetime.now(timezone.utc),
            )

            logger.info(
                f"[{detection_id}] Pipeline complete — "
                f"{response.plant_name}: {response.disease_name} "
                f"({response.confidence_percentage}%) "
                f"in {processing_time:.0f}ms"
            )

            return response

        except LeafNotDetectedError:
            raise
        except ImageProcessingError:
            raise
        except Exception as e:
            logger.error(f"[{detection_id}] Pipeline failed: {e}", exc_info=True)
            raise ImageProcessingError(f"Detection pipeline failed: {str(e)}")

    def preload_models(self) -> dict:
        """
        Pre-load all ML models at startup for faster first inference.
        Returns status dict for health endpoint.
        """
        status = {}

        logger.info("Pre-loading ML models...")

        # YOLOv8
        try:
            yolo_detector.load_model()
            status["yolo"] = {
                "loaded": yolo_detector.is_loaded,
                "demo_mode": yolo_detector.is_demo_mode,
            }
        except Exception as e:
            status["yolo"] = {"loaded": False, "error": str(e)}

        # EfficientNet
        try:
            efficientnet_classifier.load_model()
            status["efficientnet"] = {
                "loaded": efficientnet_classifier.is_loaded,
                "demo_mode": efficientnet_classifier.is_demo_mode,
            }
        except Exception as e:
            status["efficientnet"] = {"loaded": False, "error": str(e)}

        # ResNet
        try:
            resnet_classifier.load_model()
            status["resnet"] = {
                "loaded": resnet_classifier.is_loaded,
                "demo_mode": resnet_classifier.is_demo_mode,
            }
        except Exception as e:
            status["resnet"] = {"loaded": False, "error": str(e)}

        logger.info(f"Model pre-load complete: {status}")
        return status


# ── Singleton ──
detection_pipeline = DetectionPipeline()
