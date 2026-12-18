"""Conversational front door to the restoration pipeline.
"""

from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image

from aura.agents.llm import OpenAILLM
from aura.config import DEVICE
from aura.pipeline.three_stage import ThreeStagePipeline
from aura.tools.registry import ToolRegistry


class MAIRSystem:
    """
    The full MAIR (Multi-Agent Image Restoration) System.

    Combines:
    - Three-stage restoration pipeline (MAIR)
    - Multi-agent architecture (Scheduler + Experts + Critique)
    - Tool registry mechanism (MAIR)
    - Interactive human-in-the-loop (IAMAgent)
    """

    def __init__(self):
        self.llm = OpenAILLM()
        self.registry = ToolRegistry()
        self.pipeline = ThreeStagePipeline(self.llm, self.registry)

        # Conversation history
        self.history: List[Dict] = []

        print("[MAIR] System initialized")
        print(f"[MAIR] Device: {DEVICE}")
        print(f"[MAIR] LLM: {self.llm.model if self.llm.available else 'Heuristic (fallback)'}")
        print(f"[MAIR] Registered tools for: {list(self.registry.tools.keys())}")
        print(f"[MAIR] Expert agents: {list(self.pipeline.experts.keys())}")

    def process_image(
        self,
        image: Image.Image,
        user_message: str = "Restore this image.",
        progress_callback: Optional[Callable] = None
    ) -> Tuple[Image.Image, str, Dict]:
        """
        Process a user request with an image.

        Returns (restored_image, response_text, debug_info).
        """
        self.history.append({"role": "user", "content": user_message, "has_image": True})

        # Run the three-stage pipeline
        restored, log = self.pipeline.restore(
            image=image,
            user_instruction=user_message,
            use_llm=self.llm.available,
            progress_callback=progress_callback
        )

        # Build response
        response = self._build_response(log)

        self.history.append({"role": "assistant", "content": response})

        return restored, response, {"log": log, "history": self.history}

    def refine_result(
        self,
        original_image: Image.Image,
        current_result: Image.Image,
        feedback: str,
        progress_callback: Optional[Callable] = None
    ) -> Tuple[Image.Image, str, Dict]:
        """
        Refine a previous restoration based on user feedback.
        From IAMAgent: Human-in-the-loop optimization.
        """
        self.history.append({"role": "user", "content": f"[REFINE] {feedback}"})

        # Analyze what to fix based on feedback
        if "still" in feedback.lower() or "remove" in feedback.lower():
            # Need more aggressive restoration
            if progress_callback:
                progress_callback("Refining based on feedback...")

            restored, log = self.pipeline.restore(
                image=current_result,
                user_instruction=f"Further improve: {feedback}",
                use_llm=self.llm.available,
                progress_callback=progress_callback
            )
        else:
            restored = current_result
            log = [{"step": "Refine", "note": "No additional processing needed"}]

        response = self._build_response(log, is_refinement=True)
        self.history.append({"role": "assistant", "content": response})

        return restored, response, {"log": log}

    def _build_response(self, log: List[Dict], is_refinement: bool = False) -> str:
        """Build a user-friendly response from the execution log."""
        if not log:
            return "No actions were performed."

        lines = []

        # Planning info
        planning = next((e for e in log if e["step"] == "Planning"), None)
        if planning:
            degs = planning.get("degradations_detected", [])
            if degs:
                lines.append(f"🔍 **Detected:** {', '.join(degs)}")
            if planning.get("thought"):
                lines.append(f"💭 {planning['thought']}")

        # Stage results
        for stage in log:
            if stage["step"].startswith("Stage"):
                lines.append(f"\n### {stage['step']}")
                for action in stage.get("actions", []):
                    lines.append(f"- {action}")

        # Quality
        quality = next((e for e in log if e["step"] == "Quality Assessment"), None)
        if quality:
            m = quality.get("metrics", {})
            score = m.get("overall_score", 0)
            lines.append(f"\n📊 **Quality Score:** {score:.2f}")
            if m.get("niqe"):
                lines.append(f"  NIQE: {m['niqe']:.2f}")
            if m.get("brisque"):
                lines.append(f"  BRISQUE: {m['brisque']:.2f}")
            lines.append(f"  Brightness: {m.get('mean_brightness', 0):.1f}")
            lines.append(f"  Sharpness: {m.get('laplacian_var', 0):.1f}")

        # Timing
        complete = next((e for e in log if e["step"] == "Complete"), None)
        if complete:
            lines.append(f"\n⏱️ Completed in {complete['elapsed_seconds']}s")

        if is_refinement:
            lines.insert(0, "🔄 **Refinement Applied**\n")

        return "\n".join(lines)
