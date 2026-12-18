"""LLM access for planning and tool selection.
"""

import base64
import io
import json
import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from PIL import Image

from aura.config import LLM_MODEL


class LLMInterface(ABC):
    """Abstract interface for LLM calls."""

    @abstractmethod
    def chat(self, messages: List[Dict], image: Optional[Image.Image] = None) -> str:
        pass

    @abstractmethod
    def extract_json(self, response: str) -> Dict:
        pass


class OpenAILLM(LLMInterface):
    """OpenAI chat interface. Unavailable (rules are used) without an API key."""

    def __init__(self, model: str = LLM_MODEL):
        self.model = model
        try:
            from openai import OpenAI
            self.client = OpenAI()
            self.available = True
        except Exception:
            self.available = False
            print("[LLM] OpenAI client not available. Using heuristic fallback.")

    def chat(self, messages: List[Dict], image: Optional[Image.Image] = None) -> str:
        if not self.available:
            return json.dumps(self._fallback_response(messages))

        try:
            if image:
                buffered = io.BytesIO()
                image.save(buffered, format="PNG")
                img_b64 = base64.b64encode(buffered.getvalue()).decode()

                # Add image to last message
                messages[-1]["content"] = [
                    {"type": "text", "text": messages[-1]["content"]},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
                ]

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=1000,
                response_format={"type": "json_object"}
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"[LLM] Error: {e}")
            return json.dumps(self._fallback_response(messages))

    def extract_json(self, response: str) -> Dict:
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            return {}

    def _fallback_response(self, messages: List[Dict]) -> Dict:
        """Rule-based fallback when LLM is unavailable."""
        if "plan" in str(messages).lower() or "restoration" in str(messages).lower():
            return {
                "thought": "Using heuristic analysis for restoration planning.",
                "degradations_detected": ["noise", "blur"],
                "plan": {
                    "stage_1_compression": [],
                    "stage_2_imaging": ["Restormer_denoise", "Restormer_deblur"],
                    "stage_3_scene": []
                }
            }
        return {"thought": "Heuristic fallback response.", "choice": "former"}
