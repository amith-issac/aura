"""Classical image operations that need no model weights.
"""

import cv2
import numpy as np


def apply_gamma_correction(image: np.ndarray, gamma: float = 2.0/3.0) -> np.ndarray:
    """Gamma correction for low-light enhancement (from MAIR)."""
    img = image.astype(np.float32) / 255.0
    corrected = np.power(img, gamma)
    return (np.clip(corrected * 255, 0, 255)).astype(np.uint8)


def apply_constant_shift(image: np.ndarray, shift: int = 40) -> np.ndarray:
    """Constant shift for brightness adjustment (from MAIR)."""
    shifted = image.astype(np.int32) + shift
    return np.clip(shifted, 0, 255).astype(np.uint8)


def apply_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Histogram equalization (from MAIR)."""
    if len(image.shape) == 3:
        # YUV color space
        yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
    return cv2.equalizeHist(image)


class BasicImageProcessor:
    """Basic image processing tools that don't require ML models."""

    @staticmethod
    def enhance_low_light(image: np.ndarray, method: str = "gamma") -> np.ndarray:
        """Enhance low-light images using basic methods."""
        if method == "gamma":
            return apply_gamma_correction(image, gamma=2.0/3.0)
        elif method == "constant":
            return apply_constant_shift(image, shift=40)
        elif method == "histogram":
            return apply_histogram_equalization(image)
        elif method == "auto":
            # Try multiple methods and pick best (simple heuristic)
            results = [
                apply_gamma_correction(image, gamma=0.5),
                apply_gamma_correction(image, gamma=0.7),
                apply_histogram_equalization(image)
            ]
            # Pick result with best mean brightness near 128
            best = min(results, key=lambda x: abs(np.mean(x) - 128))
            return best
        return image

    @staticmethod
    def sharpen(image: np.ndarray, strength: float = 1.0, radius: float = 2.0) -> np.ndarray:
        """Unsharp-mask sharpening (zero-DC-gain, so brightness is preserved).

        sharp = img + amount * (img - gaussian(img, radius)).
        `strength` maps to amount; `radius` scales with image size.
        """
        amount = float(strength)
        # Scale radius mildly with resolution so large photos get real deblur
        h, w = image.shape[:2]
        r = max(1.0, float(radius) * max(h, w) / 768.0)
        # OpenCV needs odd kernel; derive from radius
        k = max(3, int(r * 2 + 1) | 1)
        img_f = image.astype(np.float32)
        blurred = cv2.GaussianBlur(img_f, (k, k), r)
        sharp = img_f + amount * (img_f - blurred)
        return np.clip(sharp, 0, 255).astype(np.uint8)

    @staticmethod
    def denoise_bilateral(image: np.ndarray) -> np.ndarray:
        """Bilateral filter for denoising."""
        return cv2.bilateralFilter(image, 9, 75, 75)

    @staticmethod
    def denoise_nlm(image: np.ndarray) -> np.ndarray:
        """Non-local means denoising."""
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
