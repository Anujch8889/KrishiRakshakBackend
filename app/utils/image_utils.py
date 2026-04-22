"""
KrishiRakshak - Image Utilities
=================================
Helper functions for image file handling.
"""

import os
import uuid
from pathlib import Path
from typing import Tuple, Optional

from PIL import Image
from loguru import logger

from app.core.config import settings
from app.core.exceptions import InvalidImageError, FileTooLargeError


def validate_image_file(filename: str, file_size: int) -> None:
    """Validate uploaded file extension and size."""
    # Check extension
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in settings.allowed_extensions_list:
        raise InvalidImageError(
            f"Invalid file format '.{ext}'. Supported: {', '.join(settings.allowed_extensions_list)}"
        )

    # Check size
    if file_size > settings.max_upload_bytes:
        raise FileTooLargeError(settings.MAX_UPLOAD_SIZE_MB)


def generate_unique_filename(original_filename: str) -> str:
    """Generate a unique filename preserving the extension."""
    ext = original_filename.rsplit(".", 1)[-1].lower() if "." in original_filename else "jpg"
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    return unique_name


async def save_upload_file(file_content: bytes, filename: str) -> str:
    """Save uploaded file to disk and return the stored path."""
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    stored_filename = generate_unique_filename(filename)
    file_path = upload_dir / stored_filename

    with open(file_path, "wb") as f:
        f.write(file_content)

    logger.info(f"Image saved: {file_path} ({len(file_content)} bytes)")
    return str(file_path)


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """Get image width and height."""
    try:
        with Image.open(image_path) as img:
            return img.size  # (width, height)
    except Exception as e:
        logger.warning(f"Could not read image dimensions: {e}")
        return (0, 0)


def load_image_pil(image_path: str) -> Image.Image:
    """Load image as PIL Image, converting to RGB."""
    try:
        img = Image.open(image_path).convert("RGB")
        return img
    except Exception as e:
        raise InvalidImageError(f"Could not open image file: {str(e)}")
