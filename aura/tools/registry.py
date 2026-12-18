"""Tool registry and model loading, based on the MAIR tool registry.
"""

import copy
from typing import Any, Dict, List, Optional

import torch

from aura.config import DEVICE, TOOL_REGISTRY


class ToolRegistry:
    """Tool Registry mechanism from MAIR paper.
    Stores tool metadata and manages tool selection.
    """

    def __init__(self):
        self.tools: Dict[str, List[Dict]] = copy.deepcopy(TOOL_REGISTRY)
        self.loaded_models: Dict[str, Any] = {}
        self.tool_loader = ToolLoader()

    def get_tools_for_degradation(self, degradation: str) -> List[Dict]:
        """Get all tools registered for a specific degradation type."""
        return self.tools.get(degradation, [])


    def register_tool(self, degradation: str, tool_info: Dict):
        """Register a new tool (from MAIR paper's extensibility feature)."""
        if degradation not in self.tools:
            self.tools[degradation] = []
        self.tools[degradation].append(tool_info)
        print(f"[REGISTRY] Registered new tool '{tool_info['name']}' for {degradation}")

    def format_for_llm(self, tools: List[Dict]) -> str:
        """Format tool information for LLM input (GPT-4o prompt)."""
        lines = []
        for i, tool in enumerate(tools):
            lines.append(f"[{i}] {tool['name']}")
            lines.append(f"    Function: {tool['function']}")
            lines.append(f"    Scenario: {tool.get('scenario', 'general')}")
            lines.append(f"    Efficiency: {tool.get('efficiency', 'unknown')}")
            if tool.get('description'):
                lines.append(f"    Description: {tool['description']}")
            lines.append("")
        return "\n".join(lines) if lines else "No tools available."

    def load_tool_model(self, tool_info: Dict) -> Optional[Any]:
        """Load a tool model (with caching)."""
        cache_key = f"{tool_info['name']}:{tool_info.get('variant', '')}"
        if cache_key in self.loaded_models:
            return self.loaded_models[cache_key]

        model = self.tool_loader.load_model(tool_info)
        if model is not None:
            self.loaded_models[cache_key] = model
        return model


class ToolLoader:
    """Loads pretrained restoration models."""

    def load_model(self, tool_info: Dict) -> Optional[Any]:
        """Load a tool's model. Returns None if it is unavailable."""
        model_id = tool_info.get("model_id")
        if model_id is None:
            return "basic_operation"
        if model_id == "deepinv/Restormer":
            return self._load_restormer(tool_info.get("variant", "deraining"))
        if "swin2sr" in model_id.lower():
            return self._load_swin2sr(model_id)
        print(f"[TOOL] No loader for model '{model_id}'.")
        return None

    def _load_restormer(self, variant: str) -> Optional[Any]:
        try:
            import deepinv

            layer_norm = "WithBias" if variant in ("deraining", "defocus_deblurring") else "BiasFree"
            model = deepinv.models.Restormer(
                pretrained=variant,
                bias=False,
                LayerNorm_type=layer_norm,
                device=torch.device(DEVICE),
            )
            return model.eval()
        except Exception as e:
            print(f"[TOOL] Failed to load Restormer '{variant}': {e}")
            return None

    def _load_swin2sr(self, model_id: str) -> Optional[Dict]:
        try:
            from transformers import AutoImageProcessor, Swin2SRForImageSuperResolution

            processor = AutoImageProcessor.from_pretrained(model_id)
            model = Swin2SRForImageSuperResolution.from_pretrained(model_id).to(DEVICE)
            return {"model": model.eval(), "processor": processor, "type": "transformers"}
        except Exception as e:
            print(f"[TOOL] Failed to load {model_id}: {e}")
            return None
