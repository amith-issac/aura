"""Three-stage restoration pipeline (MAIR, IJCV 2026).

Undoes degradations in reverse order of occurrence: compression, imaging, scene.
"""

import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from aura.agents.critique import CritiqueAgent
from aura.agents.expert import ExpertAgent
from aura.agents.llm import LLMInterface
from aura.agents.scheduler import SchedulerAgent
from aura.config import ENABLE_CRITIQUE_ROLLBACK, STAGE_MAPPING
from aura.tools.registry import ToolRegistry
from aura.tools.spatial_refiner import SpatialRefiner


class ThreeStagePipeline:
    """
    The Three-Stage Restoration Pipeline.

    From MAIR paper:
    "We propose a three-stage restoration framework based on our proposed
    real-world image degradation prior. The restoration should sequentially
    counteract compression, imaging, and scene degradations."

    R = R_scene ∘ R_imaging ∘ R_compression
    """

    def __init__(self, llm: LLMInterface, tool_registry: ToolRegistry):
        self.llm = llm
        self.registry = tool_registry
        self.critique = CritiqueAgent()
        self.scheduler = SchedulerAgent(llm, tool_registry)
        self.spatial_refiner = SpatialRefiner()

        # Create expert agents for each degradation type
        self.experts: Dict[str, ExpertAgent] = {}
        for stage_degs in STAGE_MAPPING.values():
            for deg_type in stage_degs:
                tools = tool_registry.get_tools_for_degradation(deg_type)
                if tools:
                    self.experts[deg_type] = ExpertAgent(
                        degradation_type=deg_type,
                        llm=llm,
                        tool_registry=tool_registry
                    )

    def restore(
        self,
        image: Image.Image,
        user_instruction: str = "Restore all degradations in this image.",
        use_llm: bool = True,
        progress_callback: Optional[Callable] = None
    ) -> Tuple[Image.Image, List[Dict]]:
        """
        Execute the full three-stage restoration pipeline.

        Returns (restored_image, execution_log).
        """
        log = []
        start_time = time.time()

        # Convert to numpy for processing
        img_np = np.array(image)

        # Step 1: Scheduler creates plan
        if progress_callback:
            progress_callback("Step 1/4: Analyzing image and creating restoration plan...")

        if use_llm and self.llm.available:
            plan = self.scheduler.analyze_and_plan(image, user_instruction)
        else:
            plan = self.scheduler.heuristic_plan(img_np, user_instruction)

        log.append({
            "step": "Planning",
            "thought": plan.thought,
            "degradations_detected": plan.degradations_detected,
            "plan": plan.to_dict()
        })

        if progress_callback:
            progress_callback(f"Step 2/4: Detected: {', '.join(plan.degradations_detected)}")

        # Step 2: Run the three stages in order
        stages = [
            ("compression", "Stage 1: Compression", plan.stage_1_compression),
            ("imaging", "Stage 2: Imaging", plan.stage_2_imaging),
            ("scene", "Stage 3: Scene", plan.stage_3_scene),
        ]
        for letter, (stage, title, tool_names) in zip("abc", stages):
            if progress_callback:
                progress_callback(f"Step 2{letter}/4: {title} restoration...")
            if tool_names:
                img_np, stage_log = self._run_stage(img_np, stage, title, tool_names, user_instruction)
                log.append({"step": title, "actions": stage_log})

        # Step 5: Handle Localized/Regional Refinement (Hadamard Blending)
        if plan.requires_regional_refinement:
            if progress_callback:
                progress_callback(f"Step 2d/4: Applying regional refinement for '{plan.target_prompt}'...")

            restored_pil = Image.fromarray(img_np)
            refined_pil, mask = self.spatial_refiner.process_regional_refinement(
                image, restored_pil, plan.target_prompt, plan.bbox
            )
            img_np = np.array(refined_pil)
            log.append({
                "step": "Spatial Refiner",
                "actions": [f"Successfully isolated region '{plan.target_prompt}' and applied Hadamard blending."]
            })

        # Quality assessment
        if progress_callback:
            progress_callback("Step 3/4: Quality assessment...")

        quality = self.critique.evaluate(img_np)
        log.append({
            "step": "Quality Assessment",
            "metrics": quality
        })

        elapsed = time.time() - start_time
        log.append({
            "step": "Complete",
            "elapsed_seconds": round(elapsed, 2)
        })

        if progress_callback:
            progress_callback(f"Step 4/4: Done! ({elapsed:.1f}s)")

        return Image.fromarray(img_np), log

    def _run_stage(
        self, img_np: np.ndarray, stage: str, title: str, tool_names: List[str], user_instruction: str
    ) -> Tuple[np.ndarray, List[str]]:
        """Run one stage, undoing it if the critique score drops noticeably."""
        before = self.critique.evaluate(img_np)["overall_score"]
        result, log = self._execute_stage(
            img_np, Image.fromarray(img_np), stage, tool_names, user_instruction
        )
        after = self.critique.evaluate(result)["overall_score"]
        if ENABLE_CRITIQUE_ROLLBACK and after < before - 0.05:
            log.append(
                f"  [Critique Rollback] Quality score dropped from {before:.3f} to {after:.3f}. "
                f"Reverted {title.split(':')[0]}."
            )
            return img_np, log
        return result, log

    def _execute_stage(
        self,
        image_np: np.ndarray,
        image_pil: Image.Image,
        stage: str,
        tool_names: List[str],
        user_instruction: str
    ) -> Tuple[np.ndarray, List[str]]:
        """Execute a single restoration stage. Supports result fusion."""
        log = []

        if not tool_names:
            return image_np, log

        # If multiple tools are specified, apply Result Fusion
        if len(tool_names) > 1:
            candidates = []
            for tool_name in tool_names:
                expert = self._find_expert_for_tool(tool_name)
                if expert is None:
                    log.append(f"  No expert found for tool: {tool_name}")
                    continue

                # Apply tool on the same initial input
                cand, msg = expert.restore(image_np.copy(), image_pil, user_instruction)
                log.append(msg + " (candidate)")
                candidates.append(cand)

            if candidates:
                fused = self._perceptual_fusion(candidates)
                log.append(f"  [Result Fusion] Performed weighted perceptual fusion of {len(candidates)} candidate outputs.")
                return fused, log
            else:
                return image_np, log
        else:
            # Single tool: run normally
            tool_name = tool_names[0]
            expert = self._find_expert_for_tool(tool_name)
            if expert is None:
                log.append(f"  No expert found for tool: {tool_name}")
                return image_np, log

            current, msg = expert.restore(image_np, image_pil, user_instruction)
            log.append(msg)
            return current, log

    def _perceptual_fusion(self, candidates: List[np.ndarray]) -> np.ndarray:
        """
        Perceptual weighted result fusion.
        Blends candidates based on local sharpness weights to preserve high-frequency details.
        """
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]

        # Super-resolution candidates are larger: fuse at the largest size.
        h, w = max(c.shape[:2] for c in candidates)
        candidates = [
            c if c.shape[:2] == (h, w) else cv2.resize(c, (w, h), interpolation=cv2.INTER_CUBIC)
            for c in candidates
        ]

        # Calculate local sharpness (Laplacian variance) as weight for each pixel
        weights = []
        for cand in candidates:
            # Convert to gray
            if len(cand.shape) == 3:
                gray = cv2.cvtColor(cand, cv2.COLOR_RGB2GRAY)
            else:
                gray = cand
            # Laplacian magnitude
            lap = cv2.Laplacian(gray, cv2.CV_32F)
            lap_abs = np.abs(lap)
            # Blur to get local weight map
            weight_map = cv2.GaussianBlur(lap_abs, (15, 15), 0)
            # Add a small epsilon to avoid division by zero
            weight_map = np.clip(weight_map, 1e-5, None)
            weights.append(weight_map)

        # Softmax-like normalization of weights across candidates
        weights = np.stack(weights, axis=0) # Shape: (K, H, W)
        sum_weights = np.sum(weights, axis=0, keepdims=True)
        norm_weights = weights / sum_weights # Shape: (K, H, W)

        # Blend candidates
        fused = np.zeros_like(candidates[0], dtype=np.float32)
        for i, cand in enumerate(candidates):
            w_map = np.expand_dims(norm_weights[i], axis=-1) # (H, W, 1)
            fused += cand.astype(np.float32) * w_map

        return np.clip(fused, 0, 255).astype(np.uint8)

    def _find_expert_for_tool(self, tool_name: str) -> Optional[ExpertAgent]:
        """Find the expert agent that has this tool."""
        for expert in self.experts.values():
            for tool in expert.tools:
                if tool["name"] == tool_name:
                    return expert

        # Try to match by degradation type
        for expert in self.experts.values():
            for tool in expert.tools:
                if tool_name.lower() in tool["name"].lower():
                    return expert

        return None
