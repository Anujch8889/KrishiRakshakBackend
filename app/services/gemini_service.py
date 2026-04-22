"""
KrishiRakshak - Gemini Explanation Service
============================================
Uses Google Gemini API to generate user-friendly explanations.

Gemini does NOT do disease classification — only explanation, treatment, 
prevention after the ML pipeline has identified the disease.

Features:
  - Structured JSON output from Gemini
  - In-memory caching for repeated queries
  - Fallback to hardcoded responses if API unavailable
"""

import json
from typing import Optional, Dict

from loguru import logger

from app.core.config import settings
from app.core.exceptions import GeminiAPIError
from app.schemas.detection import GeminiExplanation


class GeminiService:
    """Generates disease explanations via Google Gemini API."""

    def __init__(self):
        self._client = None
        self._model = None
        self._is_configured = False
        self._cache: Dict[str, GeminiExplanation] = {}
        logger.info("GeminiService initialized")

    def _setup_client(self) -> None:
        """Lazy initialization of the Gemini client."""
        if self._is_configured:
            return

        if not settings.GEMINI_API_KEY:
            logger.warning("GEMINI_API_KEY not set — explanations will use fallback data")
            self._is_configured = True
            return

        try:
            import google.generativeai as genai
            genai.configure(api_key=settings.GEMINI_API_KEY)
            self._model = genai.GenerativeModel(settings.GEMINI_MODEL)
            self._is_configured = True
            logger.info(f"Gemini configured with model: {settings.GEMINI_MODEL}")
        except Exception as e:
            logger.error(f"Gemini setup failed: {e}")
            self._is_configured = True  # Don't retry, use fallback

    async def get_explanation(
        self,
        plant_name: str,
        disease_name: str,
        is_healthy: bool,
        confidence: float,
    ) -> GeminiExplanation:
        """
        Get a detailed explanation for the detected disease.
        
        Args:
            plant_name: Detected plant (e.g., "Tomato")
            disease_name: Detected disease (e.g., "Early Blight")
            is_healthy: Whether the leaf is healthy
            confidence: Detection confidence score
            
        Returns:
            GeminiExplanation with description, treatment, and prevention.
        """
        self._setup_client()

        # ── Check cache ──
        cache_key = f"{plant_name}:{disease_name}".lower()
        if cache_key in self._cache:
            logger.debug(f"Cache hit for: {cache_key}")
            return self._cache[cache_key]

        # ── Healthy leaf → simple response ──
        if is_healthy:
            explanation = GeminiExplanation(
                disease_description=f"The {plant_name} leaf appears healthy with no signs of disease.",
                causes=[],
                symptoms=["No disease symptoms detected"],
                treatment_steps=["No treatment needed — the plant is healthy!"],
                prevention_tips=[
                    "Continue regular watering and fertilization",
                    "Monitor regularly for early signs of disease",
                    "Ensure proper sunlight and air circulation",
                    "Practice crop rotation if applicable",
                ],
                recommended_products=[],
                severity="none",
            )
            self._cache[cache_key] = explanation
            return explanation

        # ── Try Gemini API ──
        if self._model is not None:
            try:
                explanation = await self._call_gemini(plant_name, disease_name, confidence)
                self._cache[cache_key] = explanation
                return explanation
            except Exception as e:
                logger.warning(f"Gemini API failed, using fallback: {e}")

        # ── Fallback ──
        explanation = self._fallback_explanation(plant_name, disease_name)
        self._cache[cache_key] = explanation
        return explanation

    async def _call_gemini(
        self, plant_name: str, disease_name: str, confidence: float
    ) -> GeminiExplanation:
        """Call Gemini API for structured disease explanation."""

        prompt = f"""You are an expert agricultural scientist. A plant disease detection system has identified the following:

Plant: {plant_name}
Disease: {disease_name}
Detection Confidence: {confidence:.1%}

Please provide a detailed, farmer-friendly explanation in the following JSON format:
{{
    "disease_description": "2-3 sentence description of this disease in simple language",
    "causes": ["cause 1", "cause 2", ...],
    "symptoms": ["symptom 1", "symptom 2", ...],
    "treatment_steps": ["step 1", "step 2", ...],
    "prevention_tips": ["tip 1", "tip 2", ...],
    "recommended_products": ["product 1", "product 2", ...],
    "severity": "mild/moderate/severe"
}}

IMPORTANT: 
- Keep language simple and practical for farmers
- Include both organic and chemical treatment options
- Provide at least 3 items for each list
- Return ONLY valid JSON, no markdown or extra text"""

        try:
            response = self._model.generate_content(prompt)
            text = response.text.strip()

            # Clean up markdown code blocks if present
            if text.startswith("```"):
                text = text.split("\n", 1)[1]  # Remove first line
                text = text.rsplit("```", 1)[0]  # Remove last ```
            text = text.strip()

            data = json.loads(text)

            return GeminiExplanation(
                disease_description=data.get("disease_description", f"{disease_name} detected on {plant_name}"),
                causes=data.get("causes", []),
                symptoms=data.get("symptoms", []),
                treatment_steps=data.get("treatment_steps", []),
                prevention_tips=data.get("prevention_tips", []),
                recommended_products=data.get("recommended_products", []),
                severity=data.get("severity", "moderate"),
            )

        except json.JSONDecodeError as e:
            logger.warning(f"Gemini returned invalid JSON: {e}")
            raise GeminiAPIError("Gemini returned invalid response format")
        except Exception as e:
            raise GeminiAPIError(f"Gemini API call failed: {str(e)}")

    def _fallback_explanation(self, plant_name: str, disease_name: str) -> GeminiExplanation:
        """Generate a basic fallback explanation when Gemini is unavailable."""

        return GeminiExplanation(
            disease_description=(
                f"{disease_name} has been detected on your {plant_name} plant. "
                f"This is a common plant disease that can affect crop yield if not treated promptly. "
                f"Please consult a local agricultural expert for personalized advice."
            ),
            causes=[
                "Fungal or bacterial infection",
                "Poor air circulation around plants",
                "Excessive moisture or humidity",
                "Contaminated soil or tools",
            ],
            symptoms=[
                "Discoloration on leaves",
                "Spots or lesions on leaf surface",
                "Wilting or curling of affected leaves",
                "Reduced plant growth",
            ],
            treatment_steps=[
                "Remove and destroy affected leaves immediately",
                "Apply appropriate fungicide or bactericide",
                "Improve air circulation around plants",
                "Avoid overhead watering — use drip irrigation",
                "Consult local agricultural extension office for specific treatment",
            ],
            prevention_tips=[
                "Practice crop rotation every season",
                "Use disease-resistant plant varieties",
                "Maintain proper plant spacing",
                "Keep garden tools clean and sanitized",
                "Monitor plants regularly for early signs of disease",
                "Ensure proper drainage in the field",
            ],
            recommended_products=[
                "Neem oil (organic option)",
                "Copper-based fungicide",
                "Mancozeb (broad-spectrum)",
                "Consult local agri-store for specific recommendations",
            ],
            severity="moderate",
        )

    async def analyze_unknown_plant(self, image) -> dict:
        """
        Send an image to Gemini 2.5 for full plant analysis.
        Used when ML model confidence is below threshold.
        
        Args:
            image: PIL Image of the plant leaf
            
        Returns:
            dict with plant_name, disease_name, is_healthy, explanation, 
            and is_identifiable flag
        """
        self._setup_client()

        if self._model is None:
            logger.warning("Gemini model not available for unknown plant analysis")
            return {
                "is_identifiable": False,
                "reason": "AI service unavailable. Please try again later.",
            }

        try:
            import io
            import base64
            from PIL import Image as PILImage

            # Convert PIL image to bytes for Gemini
            img_buffer = io.BytesIO()
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.save(img_buffer, format="JPEG", quality=85)
            img_bytes = img_buffer.getvalue()

            prompt = """You are an expert agricultural scientist and botanist. 
Analyze this plant leaf image carefully and provide a detailed diagnosis.

INSTRUCTIONS:
1. First, identify the plant species from the leaf
2. Check if the leaf shows any disease symptoms
3. If diseased, identify the disease and provide full treatment info
4. If you CANNOT identify the plant at all, set is_identifiable to false

Return ONLY valid JSON in this EXACT format:
{
    "is_identifiable": true,
    "plant_name": "Plant name (e.g., Tomato, Rice, Wheat, Mango)",
    "disease_name": "Disease name or 'Healthy' if no disease",
    "is_healthy": false,
    "confidence_note": "Brief note about your confidence level",
    "disease_description": "2-3 sentence description in simple farmer-friendly language",
    "causes": ["cause 1", "cause 2", "cause 3"],
    "symptoms": ["symptom 1", "symptom 2", "symptom 3"],
    "treatment_steps": ["step 1", "step 2", "step 3", "step 4"],
    "prevention_tips": ["tip 1", "tip 2", "tip 3"],
    "recommended_products": ["product 1", "product 2", "product 3"],
    "severity": "mild/moderate/severe/none"
}

If you CANNOT identify a plant (because the image is of something else like a room, person, animal, or object), return:
{
    "is_identifiable": false,
    "reason": "Explicitly tell the user what they uploaded instead of a plant. Example: 'You uploaded a picture of a room. We only analyze plant leaves. Please upload a clear photo of a plant leaf.'"
}

IMPORTANT:
- Keep language simple and practical for farmers
- Include both organic and chemical treatment options
- Be honest if you're unsure — don't make up information
- Return ONLY valid JSON, no markdown or extra text"""

            # Send image + prompt to Gemini 2.5
            import google.generativeai as genai

            # Upload image as inline data
            image_part = {
                "mime_type": "image/jpeg",
                "data": img_bytes,
            }

            response = self._model.generate_content([prompt, image_part])
            text = response.text.strip()

            # Clean markdown code blocks if present
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
                text = text.rsplit("```", 1)[0]
            text = text.strip()

            result = json.loads(text)

            logger.info(
                f"Gemini plant analysis: identifiable={result.get('is_identifiable')}, "
                f"plant={result.get('plant_name', 'N/A')}, "
                f"disease={result.get('disease_name', 'N/A')}"
            )

            return result

        except json.JSONDecodeError as e:
            logger.warning(f"Gemini returned invalid JSON for plant analysis: {e}")
            return {
                "is_identifiable": False,
                "reason": "AI could not process this image properly. Please try with a clearer photo.",
            }
        except Exception as e:
            logger.error(f"Gemini plant analysis failed: {e}", exc_info=True)
            return {
                "is_identifiable": False,
                "reason": f"AI analysis failed. Please try again later.",
            }

    def clear_cache(self) -> None:
        """Clear the explanation cache."""
        self._cache.clear()
        logger.info("Gemini explanation cache cleared")


# ── Singleton ──
gemini_service = GeminiService()
