"""
KrishiRakshak - Ensemble Validation Service
=============================================
Cross-checks predictions from multiple models to reduce false detections.

Logic:
  - If both models agree on the disease → HIGH confidence
  - If models agree on plant but not disease → MEDIUM confidence (use primary)
  - If models fully disagree → LOW confidence (flag for recheck)
"""

from loguru import logger

from app.core.config import settings
from app.schemas.detection import ClassificationResult, EnsembleResult


class EnsembleValidator:
    """Cross-validates predictions from multiple classification models."""

    def __init__(self):
        self.agreement_threshold = settings.ENSEMBLE_AGREEMENT_THRESHOLD
        logger.info("EnsembleValidator initialized")

    def validate(
        self,
        primary: ClassificationResult,
        secondary: ClassificationResult | None = None,
    ) -> EnsembleResult:
        """
        Validate predictions across models.
        
        Args:
            primary: EfficientNet prediction (main model).
            secondary: ResNet prediction (cross-check model), optional.
            
        Returns:
            EnsembleResult with final verdict and confidence assessment.
        """
        # If no secondary model, just pass through primary
        if secondary is None:
            return EnsembleResult(
                final_plant_name=primary.plant_name,
                final_disease_name=primary.disease_name,
                final_confidence=primary.confidence,
                is_healthy=primary.is_healthy,
                models_agree=True,
                primary_prediction=primary,
                secondary_prediction=None,
                confidence_level=self._confidence_level(primary.confidence, True),
            )

        # ── Check Agreement ──
        plant_agrees = primary.plant_name.lower() == secondary.plant_name.lower()
        disease_agrees = primary.disease_name.lower() == secondary.disease_name.lower()
        full_agreement = plant_agrees and disease_agrees

        # ── Determine Final Prediction ──
        if full_agreement:
            # Both models agree → average confidence, HIGH
            avg_confidence = (primary.confidence + secondary.confidence) / 2
            confidence_level = "high"
            final_disease = primary.disease_name
            final_plant = primary.plant_name
            final_healthy = primary.is_healthy

        elif plant_agrees:
            # Same plant, different disease → use higher confidence model, MEDIUM
            if primary.confidence >= secondary.confidence:
                final_disease = primary.disease_name
                final_healthy = primary.is_healthy
                avg_confidence = primary.confidence * 0.85  # Slight penalty
            else:
                final_disease = secondary.disease_name
                final_healthy = secondary.is_healthy
                avg_confidence = secondary.confidence * 0.85
            final_plant = primary.plant_name
            confidence_level = "medium"

        else:
            # Full disagreement → use primary with penalty, LOW
            avg_confidence = primary.confidence * 0.65
            confidence_level = "low"
            final_disease = primary.disease_name
            final_plant = primary.plant_name
            final_healthy = primary.is_healthy

        result = EnsembleResult(
            final_plant_name=final_plant,
            final_disease_name=final_disease,
            final_confidence=round(avg_confidence, 4),
            is_healthy=final_healthy,
            models_agree=full_agreement,
            primary_prediction=primary,
            secondary_prediction=secondary,
            confidence_level=confidence_level,
        )

        logger.info(
            f"Ensemble: agree={full_agreement}, level={confidence_level}, "
            f"final={final_plant} - {final_disease} ({avg_confidence:.2%})"
        )

        return result

    def _confidence_level(self, confidence: float, agreement: bool) -> str:
        """Determine confidence level label."""
        if agreement and confidence >= 0.85:
            return "high"
        elif confidence >= 0.6:
            return "medium"
        else:
            return "low"


# ── Singleton ──
ensemble_validator = EnsembleValidator()
