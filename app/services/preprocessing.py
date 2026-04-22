"""
KrishiRakshak - Image Preprocessing Service
=============================================
Prepares raw uploaded images for ML model inference.

Pipeline:
  1. Load image
  2. Resize to model input size (224×224)
  3. Noise reduction (optional Gaussian blur)
  4. Brightness/contrast auto-adjustment
  5. Normalize pixels to [0, 1]
  6. Convert to PyTorch tensor
"""

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from loguru import logger

from app.core.exceptions import ImageProcessingError


# ── Lazy imports for torch/torchvision ──
def _get_transforms():
    try:
        from torchvision import transforms
        return transforms
    except ImportError:
        return None


class ImagePreprocessor:
    """Handles all image preprocessing before ML inference."""

    # Standard ImageNet normalization values
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(self, target_size: int = 224):
        self.target_size = target_size
        self._transform = None
        logger.info(f"ImagePreprocessor initialized — target_size={target_size}")

    def _get_transform(self):
        """Lazy-build the torchvision transform pipeline."""
        if self._transform is not None:
            return self._transform

        transforms = _get_transforms()
        if transforms is None:
            return None

        self._transform = transforms.Compose([
            transforms.Resize((self.target_size, self.target_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD),
        ])
        return self._transform

    def preprocess_for_classification(self, image: Image.Image):
        """
        Full preprocessing pipeline for classification models.
        
        Returns:
            torch.Tensor of shape (1, 3, H, W) ready for model input.
        """
        try:
            # Step 1: Auto-enhance (brightness + contrast)
            image = self._auto_enhance(image)

            # Step 2: Denoise (gentle Gaussian blur)
            image = self._denoise(image)

            # Step 3: Apply torchvision transforms (resize, to tensor, normalize)
            transform = self._get_transform()
            if transform is None:
                raise ImageProcessingError("PyTorch/torchvision not available for preprocessing")

            tensor = transform(image)

            # Step 4: Add batch dimension
            tensor = tensor.unsqueeze(0)  # (1, 3, H, W)

            logger.debug(f"Preprocessed image tensor shape: {tensor.shape}")
            return tensor

        except ImageProcessingError:
            raise
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            raise ImageProcessingError(f"Failed to preprocess image: {str(e)}")

    def preprocess_for_yolo(self, image: Image.Image) -> Image.Image:
        """
        Minimal preprocessing for YOLOv8 (handles its own normalization).
        
        Returns:
            PIL Image resized for YOLO input.
        """
        try:
            image = image.convert("RGB")
            return image  # YOLO handles its own preprocessing
        except Exception as e:
            raise ImageProcessingError(f"YOLO pre-processing failed: {str(e)}")

    def crop_to_bbox(self, image: Image.Image, bbox: list) -> Image.Image:
        """
        Crop image to bounding box [x1, y1, x2, y2].
        
        Used to extract the leaf region detected by YOLO.
        """
        try:
            x1, y1, x2, y2 = [int(v) for v in bbox]

            # Add small padding (5%) to avoid cutting leaf edges
            w, h = image.size
            pad_x = int((x2 - x1) * 0.05)
            pad_y = int((y2 - y1) * 0.05)

            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)

            cropped = image.crop((x1, y1, x2, y2))
            logger.debug(f"Cropped to bbox: ({x1},{y1},{x2},{y2}) → {cropped.size}")
            return cropped

        except Exception as e:
            logger.warning(f"Crop failed, using full image: {e}")
            return image

    def _auto_enhance(self, image: Image.Image) -> Image.Image:
        """Auto-adjust brightness and contrast."""
        try:
            # Analyze current brightness
            grayscale = image.convert("L")
            pixels = np.array(grayscale)
            mean_brightness = pixels.mean()

            # Adjust brightness if too dark or too bright
            if mean_brightness < 100:
                factor = 1.3
            elif mean_brightness > 200:
                factor = 0.8
            else:
                factor = 1.0

            if factor != 1.0:
                image = ImageEnhance.Brightness(image).enhance(factor)

            # Slight contrast boost
            image = ImageEnhance.Contrast(image).enhance(1.1)

            return image
        except Exception:
            return image  # Return original if enhancement fails

    def _denoise(self, image: Image.Image) -> Image.Image:
        """Apply gentle Gaussian blur to reduce noise."""
        try:
            return image.filter(ImageFilter.GaussianBlur(radius=0.5))
        except Exception:
            return image


# ── Singleton ──
preprocessor = ImagePreprocessor()
