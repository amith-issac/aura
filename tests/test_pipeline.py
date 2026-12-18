import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from aura.agents.expert import ExpertAgent
from aura.agents.llm import OpenAILLM
from aura.pipeline import MAIRSystem
from aura.tools.registry import ToolRegistry


@pytest.fixture(scope="module")
def system():
    return MAIRSystem()


@pytest.fixture
def scene():
    img = np.full((96, 128, 3), 200, np.uint8)
    img[10:40, 20:60] = [255, 100, 50]
    img[50:80, 30:110] = [50, 150, 255]
    cv2.circle(img, (100, 25), 12, (200, 50, 200), -1)
    return img


def actions(debug):
    return [a for entry in debug["log"] for a in entry.get("actions", [])]


def test_brightens_dark_image(system, scene):
    dark = (scene * 0.3).astype(np.uint8)
    out, reply, _ = system.process_image(Image.fromarray(dark), "Brighten this image")
    assert np.mean(out) > np.mean(dark)
    assert "low_light_enhancement" in reply


@pytest.mark.parametrize(
    "request_text",
    ["remove noise", "sharpen the blur", "derain", "dehaze", "fix JPEG artifacts",
     "brighten using histogram equalization", "Fix everything"],
)
def test_requests_run_without_tool_errors(system, scene, request_text):
    out, _, debug = system.process_image(Image.fromarray(scene), request_text)
    assert out.size == (128, 96)
    assert not any("ERROR" in a for a in actions(debug))


def test_region_edit_leaves_the_rest_unchanged(system, scene):
    scene = (scene * 0.5).astype(np.uint8)
    scene[:48] = 20
    out, _, _ = system.process_image(Image.fromarray(scene), "brighten the shadow region")
    out = np.array(out)
    assert out[:40].mean() > 20
    assert np.array_equal(out[90:, :20], scene[90:, :20])


def test_upscaling_combined_with_region_and_denoise(system):
    expert = system.pipeline.experts["super_resolution"]
    small = np.full((20, 30, 3), 100, np.uint8)
    big = expert._basic_super_resolution(small)
    assert system.pipeline._perceptual_fusion([small, big]).shape == (40, 60, 3)
    blended, _ = system.pipeline.spatial_refiner.process_regional_refinement(
        Image.fromarray(small), Image.fromarray(big), "shadow")
    assert blended.size == (60, 40)


def test_model_output_below_zero_is_not_black_and_padding_is_cropped():
    """Swin2SR output can dip below 0 and includes padding added by its processor."""

    class Batch(dict):
        def to(self, _device):
            return self

    class Output:
        reconstruction = torch.full((1, 3, 32, 32), 0.5)

    Output.reconstruction[0, 0, 0, 0] = -0.2

    def model(**_kwargs):
        return Output()

    model.config = type("Config", (), {"upscale": 2})
    expert = ExpertAgent("super_resolution", OpenAILLM(), ToolRegistry())
    out = expert._apply_transformers_model(
        np.zeros((12, 14, 3), np.uint8),
        {"model": model, "processor": lambda *_a, **_k: Batch()},
        {"function": "super_resolution"},
    )
    assert out.shape == (24, 28, 3)
    assert out.mean() > 120
