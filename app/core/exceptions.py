"""
KrishiRakshak - Custom Exceptions & Global Handlers
=====================================================
Centralized error handling for the entire application.
"""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from loguru import logger


# ═══════════════════════════════════════════
#  Custom Exception Classes
# ═══════════════════════════════════════════

class KrishiRakshakException(Exception):
    """Base exception for all app errors."""

    def __init__(self, message: str = "An unexpected error occurred", status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class ImageProcessingError(KrishiRakshakException):
    """Raised when image preprocessing fails."""

    def __init__(self, message: str = "Failed to process the uploaded image"):
        super().__init__(message=message, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY)


class InvalidImageError(KrishiRakshakException):
    """Raised when uploaded file is not a valid image."""

    def __init__(self, message: str = "Invalid image file. Supported formats: JPG, PNG, WebP"):
        super().__init__(message=message, status_code=status.HTTP_400_BAD_REQUEST)


class FileTooLargeError(KrishiRakshakException):
    """Raised when uploaded file exceeds size limit."""

    def __init__(self, max_mb: int = 10):
        super().__init__(
            message=f"File size exceeds the maximum limit of {max_mb}MB",
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        )


class ModelNotLoadedError(KrishiRakshakException):
    """Raised when an ML model fails to load."""

    def __init__(self, model_name: str = "Unknown"):
        super().__init__(
            message=f"ML model '{model_name}' is not loaded or unavailable",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class ModelInferenceError(KrishiRakshakException):
    """Raised when model inference fails."""

    def __init__(self, message: str = "Model inference failed"):
        super().__init__(message=message, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)


class LeafNotDetectedError(KrishiRakshakException):
    """Raised when no leaf is detected in the image."""

    def __init__(self):
        super().__init__(
            message="No leaf detected in the image. Please upload a clear photo of a plant leaf.",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )


class GeminiAPIError(KrishiRakshakException):
    """Raised when Gemini API call fails."""

    def __init__(self, message: str = "Failed to get explanation from Gemini API"):
        super().__init__(message=message, status_code=status.HTTP_502_BAD_GATEWAY)


class RateLimitExceededError(KrishiRakshakException):
    """Raised when rate limit is exceeded."""

    def __init__(self):
        super().__init__(
            message="Rate limit exceeded. Please try again later.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )


# ═══════════════════════════════════════════
#  Global Exception Handlers
# ═══════════════════════════════════════════

def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI app."""

    @app.exception_handler(KrishiRakshakException)
    async def krishirakshak_exception_handler(request: Request, exc: KrishiRakshakException):
        logger.warning(f"App Error [{exc.status_code}]: {exc.message} | path={request.url.path}")
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": {
                    "type": type(exc).__name__,
                    "message": exc.message,
                },
            },
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled Error: {str(exc)} | path={request.url.path}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "error": {
                    "type": "InternalServerError",
                    "message": "An unexpected internal error occurred. Please try again later.",
                },
            },
        )

    @app.exception_handler(status.HTTP_404_NOT_FOUND)
    async def not_found_handler(request: Request, exc):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={
                "success": False,
                "error": {
                    "type": "NotFound",
                    "message": f"Resource not found: {request.url.path}",
                },
            },
        )
