"""Critique agent: scores image quality without a reference image.
"""

from typing import Any, Dict

import cv2
import numpy as np
import torch

from aura.config import DEVICE

try:
    import pyiqa
except ImportError:
    pyiqa = None


class CritiqueAgent:
    """Critique Agent - Quality assessment using NR-IQA metrics.
    Follows IAMAgent's critique role. Uses NIQE and BRISQUE when pyiqa is installed.
    """

    def __init__(self):
        self._metrics: Dict[str, Any] = {}

    def evaluate(self, image: np.ndarray) -> Dict[str, Any]:
        """Evaluate image quality using available metrics."""
        metrics = {}

        # Basic statistics (always available)
        metrics["mean_brightness"] = float(np.mean(image))
        metrics["std"] = float(np.std(image))

        if len(image.shape) == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image

        metrics["laplacian_var"] = float(cv2.Laplacian(
            gray.astype(np.uint8), cv2.CV_64F).var())

        # No-reference quality metrics, if pyiqa is installed
        if pyiqa is not None and image.ndim == 3:
            tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            for name in ("niqe", "brisque"):
                try:
                    if name not in self._metrics:
                        self._metrics[name] = pyiqa.create_metric(name, device=torch.device(DEVICE))
                    metrics[name] = float(self._metrics[name](tensor.to(DEVICE)))
                except Exception as e:
                    print(f"[Critique] {name} failed: {e}")
                    metrics[name] = None

        # Overall score (heuristic)
        brightness_score = 1.0 - abs(metrics["mean_brightness"] - 128) / 128.0
        sharpness_score = min(1.0, metrics["laplacian_var"] / 500.0)
        metrics["overall_score"] = float(0.4 * brightness_score + 0.6 * sharpness_score)

        return metrics
