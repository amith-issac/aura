"""Scheduler agent: decides which degradations to fix and with which tools.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from aura.agents.llm import LLMInterface
from aura.config import EXPERIENCE, SPATIAL_TRIGGERS, STAGE_MAPPING
from aura.prompts import SCHEDULER_SYSTEM_PROMPT
from aura.tools.registry import ToolRegistry


@dataclass
class RestorationPlan:
    """A restoration plan following the three-stage framework."""
    thought: str
    degradations_detected: List[str]
    stage_1_compression: List[str] = field(default_factory=list)
    stage_2_imaging: List[str] = field(default_factory=list)
    stage_3_scene: List[str] = field(default_factory=list)
    requires_regional_refinement: bool = False
    target_prompt: str = ""
    bbox: Optional[List[int]] = None

    def to_dict(self) -> Dict:
        return {
            "thought": self.thought,
            "degradations_detected": self.degradations_detected,
            "plan": {
                "stage_1_compression": self.stage_1_compression,
                "stage_2_imaging": self.stage_2_imaging,
                "stage_3_scene": self.stage_3_scene
            },
            "spatial_constraints": {
                "requires_regional_refinement": self.requires_regional_refinement,
                "target_prompt": self.target_prompt,
                "bbox": self.bbox
            }
        }

    def is_empty(self) -> bool:
        return not any([self.stage_1_compression, self.stage_2_imaging, self.stage_3_scene])


class SchedulerAgent:
    """Scheduler/Manager Agent - Plans restoration following three-stage framework.
    From MAIR paper: one agent perceives degradations and plans the stages.
    From IAMAgent: Also interprets user natural language requests.
    """

    def __init__(self, llm: LLMInterface, tool_registry: ToolRegistry):
        self.llm = llm
        self.registry = tool_registry

    def analyze_and_plan(
        self,
        image: Image.Image,
        user_instruction: str = "Restore all degradations in this image."
    ) -> RestorationPlan:
        """Analyze image and create restoration plan."""

        # Build prompt
        system_msg = SCHEDULER_SYSTEM_PROMPT.format(experience=EXPERIENCE)
        user_msg = f"""User Instruction: {user_instruction}

Analyze the attached image and create a restoration plan following the three-stage framework.
Available tools per degradation type:
{self._format_available_tools()}

Determine which degradations are present and create a plan.
Also identify if user instruction targets a specific region (like 'face', 'sky', 'text', 'shadow') and return spatial constraints in JSON:
"spatial_constraints": {{
    "requires_regional_refinement": true/false,
    "target_prompt": "face/sky/etc"
}}"""

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ]

        response = self.llm.chat(messages, image=image)
        plan_data = self.llm.extract_json(response)

        plan = RestorationPlan(
            thought=plan_data.get("thought", "Heuristic analysis"),
            degradations_detected=plan_data.get("degradations_detected", []),
        )

        if "plan" in plan_data:
            plan.stage_1_compression = plan_data["plan"].get("stage_1_compression", [])
            plan.stage_2_imaging = plan_data["plan"].get("stage_2_imaging", [])
            plan.stage_3_scene = plan_data["plan"].get("stage_3_scene", [])

        spatial = plan_data.get("spatial_constraints", {})
        plan.requires_regional_refinement = spatial.get("requires_regional_refinement", False)
        plan.target_prompt = spatial.get("target_prompt", "")
        plan.bbox = spatial.get("bbox", None)

        return plan

    def heuristic_plan(
        self,
        image: np.ndarray,
        user_instruction: str = "Restore all degradations in this image."
    ) -> RestorationPlan:
        """Fallback heuristic degradation detection parsing user instructions and image statistics."""
        degradations = []
        plan = RestorationPlan(thought="NLP-driven heuristic image analysis", degradations_detected=[])

        inst_lower = user_instruction.lower()

        # 1. Parse Spatial Triggers (from config)
        for trigger in SPATIAL_TRIGGERS:
            if trigger in inst_lower:
                plan.requires_regional_refinement = True
                plan.target_prompt = trigger
                break

        # 2. Parse Instruction Keywords for Restoration Tasks
        has_keywords = False

        # Compression (Stage 1)
        if "jpeg" in inst_lower or "artifact" in inst_lower or "compress" in inst_lower:
            degradations.append("jpeg")
            plan.stage_1_compression.append("Swin2SR_dejpeg")
            has_keywords = True

        # Denoising (Stage 2)
        if "noise" in inst_lower or "grain" in inst_lower or "denoise" in inst_lower:
            degradations.append("denoising")
            plan.stage_2_imaging.append("Restormer_denoise")
            has_keywords = True

        # Deblurring (Stage 2)
        if "blur" in inst_lower or "fuzzy" in inst_lower or "sharpen" in inst_lower or "deblur" in inst_lower:
            degradations.append("deblurring")
            plan.stage_2_imaging.append("Restormer_deblur")
            has_keywords = True

        # Super-Resolution (Stage 2)
        if "resolution" in inst_lower or "upscale" in inst_lower or "low res" in inst_lower or "pixel" in inst_lower:
            degradations.append("super_resolution")
            plan.stage_2_imaging.append("Swin2SR_SR_x2")
            has_keywords = True

        # Deraining (Stage 3)
        if "rain" in inst_lower or "derain" in inst_lower or "streak" in inst_lower:
            degradations.append("deraining")
            plan.stage_3_scene.append("Restormer_derain")
            has_keywords = True

        # Dehazing (Stage 3)
        if "haze" in inst_lower or "fog" in inst_lower or "clear up" in inst_lower or "dehaze" in inst_lower:
            degradations.append("dehazing")
            plan.stage_3_scene.append("DehazeFormer_Outdoor")
            has_keywords = True

        # Low Light (Stage 3)
        if "dark" in inst_lower or "brighten" in inst_lower or "light" in inst_lower or "dim" in inst_lower:
            degradations.append("low_light_enhancement")
            plan.stage_3_scene.append("Gamma_Correction")
            has_keywords = True

        # 3. Fallback to Image Statistics if no keywords matched or user asked for "everything"
        if not has_keywords or "everything" in inst_lower or "all" in inst_lower:
            # Check brightness
            mean_brightness = np.mean(image)
            if mean_brightness < 65 and "low_light_enhancement" not in degradations:
                degradations.append("low_light_enhancement")
                plan.stage_3_scene.append("Gamma_Correction")
            elif mean_brightness > 200 and "overexposure" not in degradations:
                degradations.append("overexposure")

            # Check haze/fog: bright + low saturation + low contrast.
            # Heavy fog washes out color and compresses dynamic range.
            if len(image.shape) == 3 and image.shape[2] >= 3:
                rgb = image.astype(np.float32)
                saturation = float(np.mean(rgb.max(axis=2) - rgb.min(axis=2)))
                gray_std = float(np.std(np.mean(rgb, axis=2)))
            else:
                saturation, gray_std = 999.0, 999.0
            if (mean_brightness > 130 and saturation < 35 and gray_std < 50
                    and "dehazing" not in degradations):
                degradations.append("dehazing")
                plan.stage_3_scene.append("DehazeFormer_Outdoor")

            # Check noise (variance in flat regions)
            if len(image.shape) == 3:
                gray = np.mean(image, axis=2)
            else:
                gray = image
            local_var = np.var(gray[::4, ::4])  # Subsampled variance
            if local_var > 450 and "denoising" not in degradations:
                degradations.append("denoising")
                plan.stage_2_imaging.append("Restormer_denoise")

            # Check blur (Laplacian variance)
            laplacian_var = cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F).var()
            if laplacian_var < 110 and "deblurring" not in degradations:
                degradations.append("deblurring")
                plan.stage_2_imaging.append("Restormer_deblur")

        plan.degradations_detected = list(set(degradations))
        plan.thought = f"Detected: {', '.join(plan.degradations_detected)}"
        if plan.requires_regional_refinement:
            plan.thought += f" | Targeting region: '{plan.target_prompt}'"
        return plan

    def _format_available_tools(self) -> str:
        """Format available tools for LLM prompt."""
        lines = []
        for stage_name, degradations in STAGE_MAPPING.items():
            lines.append(f"\n--- {stage_name.upper()} ---")
            for d in degradations:
                tools = self.registry.get_tools_for_degradation(d)
                if tools:
                    lines.append(f"  {d}: {', '.join(t['name'] for t in tools)}")
        return "\n".join(lines)
