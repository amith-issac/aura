"""Region-limited restoration.

Builds a mask from a bounding box or colour/brightness rules, then blends:
I_out = I_in * (1 - Mask) + F_expert(I_in) * Mask
"""

from typing import Tuple

import cv2
import numpy as np
from PIL import Image


class SpatialRefiner:
    """
    Handles localized image restoration by segmenting target regions
    and blending them using Hadamard products.
    """


    def execute_hadamard_blend(
        self,
        input_canvas: np.ndarray,
        restored_canvas: np.ndarray,
        binary_mask: np.ndarray
    ) -> np.ndarray:
        """
        Restores target zones while maintaining background characteristics.
        Formula: I_out = I_in * (1 - Mask) + F_expert(I_in) * Mask

        Args:
            input_canvas: Original input image (H, W, 3) numpy array [0-255].
            restored_canvas: Globally restored image (H, W, 3) numpy array [0-255].
            binary_mask: Binarized mask (H, W) or (H, W, 1) numpy array [0.0 - 1.0].

        Returns:
            Blended output image (H, W, 3) numpy array [0-255].
        """
        # Ensure correct mask shape (H, W, 1)
        if len(binary_mask.shape) == 2:
            mask = np.expand_dims(binary_mask, axis=-1)
        else:
            mask = binary_mask

        # Cast to float for calculations
        in_float = input_canvas.astype(np.float32)
        restored_float = restored_canvas.astype(np.float32)
        mask = mask.astype(np.float32)

        # Ensure mask is strictly in [0.0, 1.0]
        if mask.max() > 1.0:
            mask = mask / 255.0

        inverse_mask = 1.0 - mask

        # Hadamard product operations
        background_component = in_float * inverse_mask
        restored_component = restored_float * mask

        output_canvas = background_component + restored_component
        return np.clip(output_canvas, 0, 255).astype(np.uint8)

    def process_regional_refinement(
        self,
        image: Image.Image,
        restored_image: Image.Image,
        target_prompt: str,
        bbox: list = None
    ) -> Tuple[Image.Image, np.ndarray]:
        """
        Segment a target region by prompt/bbox and blend the original and restored images.
        Returns (blended_image, binary_mask).
        """
        # Get binary mask
        mask = self.get_mask(image, target_prompt, bbox)

        # Convert images to numpy
        img_np = np.array(image)
        restored_np = np.array(restored_image)

        # Super-resolution may have enlarged the result: bring the rest to its size.
        if img_np.shape[:2] != restored_np.shape[:2]:
            size = (restored_np.shape[1], restored_np.shape[0])
            img_np = cv2.resize(img_np, size, interpolation=cv2.INTER_CUBIC)
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)

        # Blend
        blended_np = self.execute_hadamard_blend(img_np, restored_np, mask)

        return Image.fromarray(blended_np), mask

    def get_mask(self, image: Image.Image, prompt: str, bbox: list = None) -> np.ndarray:
        """
        Extracts a binary mask based on prompt or bbox.
        """
        w, h = image.size

        # If user explicitly provides a bbox (e.g. from UI)
        if bbox and len(bbox) == 4:
            # bbox format: [x_min, y_min, x_max, y_max]
            mask = np.zeros((h, w), dtype=np.float32)
            x1, y1, x2, y2 = [int(val) for val in bbox]
            mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 1.0
            return mask

        return self._heuristic_mask(image, prompt)

    def _heuristic_mask(self, image: Image.Image, prompt: str) -> np.ndarray:
        """
        Heuristic semantic segmenter.
        Returns a binary numpy array of shape (H, W) in [0.0, 1.0].
        """
        img_np = np.array(image)
        h, w = img_np.shape[:2]
        prompt_lower = prompt.lower()

        # Face/Skin segmentation
        if "face" in prompt_lower or "skin" in prompt_lower or "person" in prompt_lower:
            # Convert to HSV color space
            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
            # Standard human skin HSV ranges
            lower_skin = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin = np.array([20, 255, 255], dtype=np.uint8)
            mask = cv2.inRange(hsv, lower_skin, upper_skin)

            # Apply morphological opening to clean noise
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.dilate(mask, kernel, iterations=1)
            return (mask > 0).astype(np.float32)

        # Sky segmentation
        elif "sky" in prompt_lower or "clouds" in prompt_lower:
            # Sky is typically bright, in the upper half of the image, and often bluish/white
            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
            # Accept bright blues and light whites
            lower_sky = np.array([90, 0, 150], dtype=np.uint8)
            upper_sky = np.array([140, 255, 255], dtype=np.uint8)
            mask = cv2.inRange(hsv, lower_sky, upper_sky)

            # Restrict mostly to upper 65% of the image
            vertical_mask = np.zeros_like(mask)
            vertical_mask[:int(h * 0.65), :] = 255
            mask = cv2.bitwise_and(mask, vertical_mask)

            return (mask > 0).astype(np.float32)

        # Shadow/Dark regions
        elif "shadow" in prompt_lower or "dark" in prompt_lower or "underexposed" in prompt_lower:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            # Threshold dark pixels (luminance < 60)
            mask = (gray < 60).astype(np.float32)
            # Smooth mask
            mask = cv2.GaussianBlur(mask, (5, 5), 0)
            return (mask > 0.1).astype(np.float32)

        # Text/Watermark regions
        elif "watermark" in prompt_lower or "text" in prompt_lower:
            # Watermarks are often very bright or white text overlays
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            mask = (gray > 220).astype(np.float32)
            # Find high-frequency lines
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
            mask_morph = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            return mask_morph

        # Default: full canvas (if prompt is general or unmatched)
        return np.ones((h, w), dtype=np.float32)
