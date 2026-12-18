"""Expert agents: each restores one type of degradation.
"""

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from aura.agents.llm import LLMInterface
from aura.config import DEVICE, ENABLE_DEEP_MODELS
from aura.memory import MemoryManager
from aura.prompts import EXPERT_SELECTION_PROMPT
from aura.tools.basic import (
    BasicImageProcessor,
    apply_constant_shift,
    apply_histogram_equalization,
)
from aura.tools.registry import ToolRegistry


class ExpertAgent:
    """Expert Agent - Handles a single degradation type.
    From MAIR paper: an expert picks a tool for its degradation and scores the result.
    """

    def __init__(
        self,
        degradation_type: str,
        llm: LLMInterface,
        tool_registry: ToolRegistry,
        threshold: float = 0.3
    ):
        self.degradation_type = degradation_type
        self.llm = llm
        self.registry = tool_registry
        self.threshold = threshold
        self.processor = BasicImageProcessor()
        self.tools = self.registry.get_tools_for_degradation(degradation_type)

    def restore(
        self,
        image: np.ndarray,
        image_pil: Image.Image,
        user_instruction: str = ""
    ) -> Tuple[np.ndarray, str]:
        """
        Restore image for this degradation type.
        Returns (restored_image, log_message).
        """
        if not self.tools:
            return image, f"[Expert:{self.degradation_type}] No tools available."

        # Select tools using LLM or heuristic
        if self.llm.available:
            selected_indices = self._llm_select_tools(image_pil, user_instruction)
        else:
            selected_indices = self._heuristic_select_tools(user_instruction)

        if not selected_indices:
            return image, f"[Expert:{self.degradation_type}] No suitable tool selected."

        # Apply tools sequentially
        best_image = image.copy()
        best_score = 0.0
        log = []

        for idx in selected_indices:
            if idx >= len(self.tools):
                continue

            tool_info = self.tools[idx]
            tool_name = tool_info["name"]

            try:
                result = self._apply_tool(image, tool_info)
                score = self._evaluate_quality(result, image)

                log.append(f"  Tool '{tool_name}': quality_score={score:.3f}")

                if score > best_score:
                    best_score = score
                    best_image = result

                # Evict model from cache and enforce strict VRAM purging
                cache_key = f"{tool_info['name']}:{tool_info.get('variant', '')}"
                if cache_key in self.registry.loaded_models:
                    model_instance = self.registry.loaded_models.pop(cache_key)
                    MemoryManager.enforce_strict_purge(model_instance)
                else:
                    MemoryManager.enforce_strict_purge()

            except Exception as e:
                log.append(f"  Tool '{tool_name}': ERROR - {e}")
                MemoryManager.enforce_strict_purge()

        log_msg = f"[Expert:{self.degradation_type}] " + " | ".join(log)
        return best_image, log_msg

    def _heuristic_select_tools(self, user_instruction: str) -> List[int]:
        """Pick tool variant from instruction keywords (heuristic/LLM-less mode)."""
        inst = (user_instruction or "").lower()
        names = [t.get("name", "").lower() for t in self.tools]

        def find(*keywords, default=0):
            for i, n in enumerate(names):
                if any(k in n for k in keywords):
                    return i
            return default

        if self.degradation_type == "super_resolution":
            if "4x" in inst or "4 x" in inst or "four" in inst:
                return [find("x4", default=0)]
            if "gan" in inst or "real-world" in inst or "realworld" in inst or "photo" in inst:
                idx = find("gan", default=0)
                return [idx]
            return [find("x2", default=0)]
        if self.degradation_type == "low_light_enhancement":
            if "histogram" in inst or "equaliz" in inst or "clahe" in inst:
                return [find("histogram", "equalization", default=0)]
            return [find("gamma", default=0)]
        return [0]

    def _llm_select_tools(self, image: Image.Image, instruction: str) -> List[int]:
        """Use LLM to select appropriate tools."""
        prompt = EXPERT_SELECTION_PROMPT.format(
            restoration_task=self.degradation_type,
            user_instruction=instruction or f"Remove {self.degradation_type} from this image",
            degradation_level="unknown",
            remaining_degradations=self.degradation_type,
            tool_registry=self.registry.format_for_llm(self.tools)
        )

        messages = [{"role": "user", "content": prompt}]
        response = self.llm.chat(messages, image=image)
        data = self.llm.extract_json(response)

        return data.get("selected_tools", [0])[:3]  # Max 3 tools

    def _apply_tool(self, image: np.ndarray, tool_info: Dict) -> np.ndarray:
        """Apply a restoration tool to the image."""
        tool_name = tool_info["name"]
        function = tool_info["function"]

        # 1. Try loading and running ML model first (if enabled and present)
        if ENABLE_DEEP_MODELS and tool_info.get("model_id"):
            try:
                model = self.registry.load_tool_model(tool_info)
                if model is not None and model != "basic_operation":
                    result = self._apply_ml_model(image, model, tool_info)
                    if result is not None and not np.array_equal(result, image):
                        print(f"[Expert:{self.degradation_type}] Successfully applied deep learning model: {tool_name}")
                        return result
            except Exception as e:
                print(f"[Expert:{self.degradation_type}] Deep model execution failed for {tool_name}: {e}. Falling back to basic operation.")

        # 2. Basic operations (always run locally without ML)
        if tool_name == "Gamma_Correction":
            return self.processor.enhance_low_light(image, method="gamma")
        elif tool_name == "Constant_Shift":
            return apply_constant_shift(image)
        elif tool_name == "Histogram_Equalization":
            return apply_histogram_equalization(image)

        # 3. OpenCV-based fallbacks
        if function == "denoising":
            return self.processor.denoise_nlm(image)
        elif function == "deblurring":
            return self.processor.sharpen(image, strength=1.2, radius=3.0)
        elif function == "low_light":
            return self.processor.enhance_low_light(image)
        elif function == "super_resolution":
            return self._basic_super_resolution(image)
        elif function == "dejpeg":
            return self.processor.denoise_bilateral(image)
        elif function == "deraining":
            return self._basic_derain(image)
        elif function == "dehazing":
            return self._basic_dehaze(image)

        return image

    def _basic_super_resolution(self, image: np.ndarray, scale: int = 2) -> np.ndarray:
        """Basic super-resolution using interpolation."""
        h, w = image.shape[:2]
        return cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    def _basic_derain(self, image: np.ndarray) -> np.ndarray:
        """Basic deraining using median filter."""
        return cv2.medianBlur(image, 3)

    def _basic_dehaze(self, image: np.ndarray) -> np.ndarray:
        """Single-image dehazing via dark channel prior (He et al. 2009).

        Estimates atmospheric light + transmission with guided-filter
        refinement, then recovers scene radiance. Falls back to CLAHE
        if anything goes wrong. Runs on CPU in well under a second.
        """
        try:
            img = image.astype(np.float32) / 255.0
            h, w = img.shape[:2]

            # 1. Dark channel: min over RGB, then min-filter (erosion)
            dark = np.min(img, axis=2)
            kernel_size = 15
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
            dark = cv2.erode(dark, kernel)

            # 2. Atmospheric light: brightest 0.1% pixels of the dark channel
            flat_dark = dark.ravel()
            n_top = max(1, int(flat_dark.size * 0.001))
            top_idx = np.argpartition(flat_dark, -n_top)[-n_top:]
            flat_img = img.reshape(-1, 3)
            A = np.max(flat_img[top_idx], axis=0)  # per-channel max
            A = np.maximum(A, 0.1)  # avoid division by zero

            # 3. Raw transmission: t = 1 - omega * dark(img / A)
            omega = 0.98
            normed = img / A
            raw_t = 1.0 - omega * cv2.erode(np.min(normed, axis=2), kernel)

            # 4. Refine transmission with a guided filter (guide = gray image)
            guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            t = self._guided_filter(guide, raw_t, radius=40, eps=1e-3)

            # 5. Recover scene radiance, then gentle contrast stretch
            t0 = 0.1
            t = np.maximum(t, t0)[..., None]
            recovered = (img - A) / t + A
            recovered = np.clip(recovered, 0, 1)
            out = (recovered * 255.0).astype(np.uint8)

            # 6. Mild CLAHE on L channel to restore local contrast
            lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            lab = cv2.merge([clahe.apply(l), a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        except Exception as e:
            print(f"[Expert] DCP dehaze failed ({e}); using CLAHE fallback.")
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    @staticmethod
    def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
        """Fast guided filter using box filters (He et al. 2013)."""
        r = radius
        mean_I = cv2.boxFilter(guide, -1, (r, r))
        mean_p = cv2.boxFilter(src, -1, (r, r))
        mean_Ip = cv2.boxFilter(guide * src, -1, (r, r))
        cov_Ip = mean_Ip - mean_I * mean_p
        mean_II = cv2.boxFilter(guide * guide, -1, (r, r))
        var_I = mean_II - mean_I * mean_I
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        mean_a = cv2.boxFilter(a, -1, (r, r))
        mean_b = cv2.boxFilter(b, -1, (r, r))
        return mean_a * guide + mean_b

    def _apply_ml_model(self, image: np.ndarray, model: Any, tool_info: Dict) -> np.ndarray:
        """Apply a loaded ML model."""
        try:
            if isinstance(model, dict):
                if model.get("type") == "transformers":
                    return self._apply_transformers_model(image, model, tool_info)

            # Check if it is a PyTorch Module (e.g. deepinv Restormer)
            if isinstance(model, torch.nn.Module):
                return self._apply_deepinv_model(image, model, tool_info)

            return image
        except Exception as e:
            print(f"[Expert] ML model error: {e}")
            return image

    def _apply_deepinv_model(self, image: np.ndarray, model: torch.nn.Module, tool_info: Dict) -> np.ndarray:
        """Apply a deepinv model (Restormer) with padding to multiples of 8."""

        h, w = image.shape[:2]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8

        if pad_h > 0 or pad_w > 0:
            padded_img = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        else:
            padded_img = image

        # Convert to tensor in [0, 1] range
        img_tensor = torch.from_numpy(padded_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        img_tensor = img_tensor.to(DEVICE)

        with torch.no_grad():
            output_tensor = model(img_tensor)

        # Convert back to numpy [0, 255]
        output_tensor = output_tensor.squeeze(0).permute(1, 2, 0).cpu()
        output_np = torch.clamp(output_tensor * 255.0, 0, 255).numpy().astype(np.uint8)

        # Crop back to original dimensions
        if pad_h > 0 or pad_w > 0:
            output_np = output_np[:h, :w]

        # Downsample back to original dimensions if function is not super_resolution
        if tool_info.get("function") != "super_resolution" and output_np.shape[:2] != image.shape[:2]:
            output_np = cv2.resize(output_np, (w, h), interpolation=cv2.INTER_CUBIC)

        return output_np

    def _apply_transformers_model(self, image: np.ndarray, model_data: Dict, tool_info: Dict) -> np.ndarray:
        """Apply a HuggingFace transformers model."""
        model = model_data["model"]
        processor = model_data["processor"]

        pil_img = Image.fromarray(image)
        inputs = processor(pil_img, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = model(**inputs)

        # Handle different output formats
        if hasattr(outputs, "reconstruction"):
            result = outputs.reconstruction
        elif isinstance(outputs, torch.Tensor):
            result = outputs
        elif isinstance(outputs, dict) and "reconstruction" in outputs:
            result = outputs["reconstruction"]
        else:
            result = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

        if isinstance(result, torch.Tensor):
            if result.dim() == 4:
                result = result.squeeze(0)
            if result.shape[0] in [1, 3]:
                result = result.permute(1, 2, 0)
            result = result.cpu().numpy()
            # Reconstructions are in [0, 1] but overshoot slightly on both sides.
            result = (np.clip(result, 0, 1) * 255.0).astype(np.uint8)
            # The processor pads the input, so crop the matching output padding.
            h, w = image.shape[:2]
            scale = getattr(model.config, "upscale", 1)
            result = result[: h * scale, : w * scale]

        # Ensure same size as input if not a super-resolution task
        h, w = image.shape[:2]
        if tool_info.get("function") != "super_resolution" and result.shape[:2] != (h, w):
            result = cv2.resize(result, (w, h), interpolation=cv2.INTER_CUBIC)

        return result


    def _evaluate_quality(self, restored: np.ndarray, original: np.ndarray) -> float:
        """Quick quality evaluation using image statistics."""
        # Prefer images with better brightness distribution
        mean_restored = np.mean(restored)

        # Reward for moving toward better exposure (target: 128)
        score = 1.0 - abs(mean_restored - 128) / 128.0

        # Reward for maintaining structure (correlation)
        if restored.shape == original.shape:
            try:
                flat_r = restored.ravel().astype(np.float64)
                flat_o = original.ravel().astype(np.float64)
                corr = np.corrcoef(flat_r[:10000], flat_o[:10000])[0, 1]
                score = 0.5 * score + 0.5 * max(0, corr)
            except (ValueError, FloatingPointError):
                pass

        return max(0.0, min(1.0, score))
