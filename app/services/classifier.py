"""
KrishiRakshak - Disease Classification Service
================================================
EfficientNet-B4 and ResNet based disease classification.

Supports:
  - EfficientNet-B4 (primary classifier)
  - ResNet50 (secondary classifier for ensemble)
  - Demo mode when model files or torch are not available
"""

import os
import random
from typing import Optional

from PIL import Image
from loguru import logger

from app.core.config import settings
from app.core.exceptions import ModelNotLoadedError, ModelInferenceError
from app.schemas.detection import ClassificationResult
from app.utils.class_labels import DISEASE_CLASSES, NUM_CLASSES, get_class_info


# ── Lazy torch import ──
def _get_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


class DiseaseClassifier:
    """EfficientNet / ResNet based plant disease classifier."""

    def __init__(self, model_name: str, model_path: str):
        self.model_name = model_name
        self.model_path = model_path
        self._model = None
        self._is_loaded = False
        self._demo_mode = False
        self._device = None
        logger.info(f"{model_name} classifier initialized")

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def is_demo_mode(self) -> bool:
        return self._demo_mode

    def load_model(self) -> None:
        """Load model weights from disk."""
        torch = _get_torch()

        if torch is None:
            logger.warning(f"PyTorch not installed — {self.model_name} running in DEMO MODE")
            self._demo_mode = True
            self._is_loaded = True
            return

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not os.path.exists(self.model_path):
            logger.warning(f"{self.model_name} model not found at {self.model_path} — DEMO MODE")
            self._demo_mode = True
            self._is_loaded = True
            return

        try:
            import timm

            # Determine model architecture from name
            if "efficientnet" in self.model_name.lower():
                arch = "efficientnet_b4"
            elif "resnet" in self.model_name.lower():
                arch = "resnet50"
            else:
                arch = "efficientnet_b4"

            # Create model with correct number of output classes
            self._model = timm.create_model(
                arch,
                pretrained=False,
                num_classes=NUM_CLASSES,
            )

            # Load trained weights
            state_dict = torch.load(self.model_path, map_location=self._device, weights_only=True)

            # Handle state_dict wrapped in a key (common with some training frameworks)
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            elif "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]

            self._model.load_state_dict(state_dict, strict=False)
            self._model.to(self._device)
            self._model.eval()

            self._is_loaded = True
            self._demo_mode = False
            logger.info(f"{self.model_name} model loaded successfully on {self._device}")

        except Exception as e:
            logger.error(f"Failed to load {self.model_name}: {e}")
            logger.warning(f"{self.model_name} falling back to DEMO MODE")
            self._demo_mode = True
            self._is_loaded = True

    def classify(self, image: Image.Image) -> ClassificationResult:
        """
        Classify a leaf image for disease.
        
        Args:
            image: PIL Image of the cropped leaf (RGB).
            
        Returns:
            ClassificationResult with predicted disease and confidence.
        """
        if not self._is_loaded:
            self.load_model()

        if self._demo_mode:
            return self._demo_classify()

        return self._real_classify(image)

    def _real_classify(self, image: Image.Image) -> ClassificationResult:
        """Run actual model inference."""
        torch = _get_torch()
        if torch is None:
            return self._demo_classify()

        try:
            import torch.nn.functional as F
            from app.services.preprocessing import preprocessor

            # Preprocess image → tensor
            tensor = preprocessor.preprocess_for_classification(image)
            tensor = tensor.to(self._device)

            # Inference
            with torch.no_grad():
                outputs = self._model(tensor)
                probabilities = F.softmax(outputs, dim=1)

                confidence, predicted_idx = torch.max(probabilities, 1)
                confidence = float(confidence[0])
                predicted_idx = int(predicted_idx[0])

            # Map to class info
            class_info = get_class_info(predicted_idx)

            result = ClassificationResult(
                model_name=self.model_name,
                plant_name=class_info["plant"],
                disease_name=class_info["disease"],
                is_healthy=class_info["healthy"],
                confidence=round(confidence, 4),
                class_index=predicted_idx,
            )

            logger.info(
                f"{self.model_name}: {result.plant_name} - {result.disease_name} "
                f"({result.confidence:.2%})"
            )
            return result

        except Exception as e:
            logger.error(f"{self.model_name} inference failed: {e}")
            raise ModelInferenceError(f"Classification failed ({self.model_name}): {str(e)}")

    def _demo_classify(self) -> ClassificationResult:
        """Return a realistic demo prediction."""
        # Pick a random disease class for demo
        demo_classes = [0, 5, 8, 11, 15, 20, 21, 29, 30, 32, 35, 37]
        class_idx = random.choice(demo_classes)
        class_info = get_class_info(class_idx)

        confidence = round(random.uniform(0.82, 0.97), 4)

        result = ClassificationResult(
            model_name=f"{self.model_name} (DEMO)",
            plant_name=class_info["plant"],
            disease_name=class_info["disease"],
            is_healthy=class_info["healthy"],
            confidence=confidence,
            class_index=class_idx,
        )

        logger.info(f"{self.model_name} DEMO: {result.plant_name} - {result.disease_name}")
        return result


# ═══════════════════════════════════════════
#  Singleton Classifiers
# ═══════════════════════════════════════════

efficientnet_classifier = DiseaseClassifier(
    model_name="EfficientNet-B4",
    model_path=settings.EFFICIENTNET_MODEL_PATH,
)

resnet_classifier = DiseaseClassifier(
    model_name="ResNet50",
    model_path=settings.RESNET_MODEL_PATH,
)
