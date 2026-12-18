"""AURA configuration: device, tool registry and pipeline flags.

The three-stage ordering and the tool-registry idea come from MAIR (IJCV 2026);
the interactive refinement settings follow IAMAgent (IEEE TIP 2026).
"""

import os

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# The planner uses an OpenAI model when OPENAI_API_KEY is set, and rules otherwise.
LLM_MODEL = os.environ.get("AURA_LLM_MODEL", "gpt-4o-mini")

# Set AURA_DEEP_MODELS=0 to use only the classical OpenCV operations.
ENABLE_DEEP_MODELS = os.environ.get("AURA_DEEP_MODELS", "1") != "0"

# Undo a stage when the critique score drops noticeably.
ENABLE_CRITIQUE_ROLLBACK = True


# Degradations handled by each stage, in execution order.
STAGE_MAPPING = {
    "compression": ["jpeg"],
    "imaging": ["denoising", "deblurring", "super_resolution"],
    "scene": ["deraining", "dehazing", "low_light_enhancement"]
}


TOOL_REGISTRY = {
    # Stage 1: Compression
    "jpeg": [
        {
            "name": "Swin2SR_dejpeg",
            "function": "dejpeg",
            "model_id": "caidas/swin2SR-compressed-sr-x4-48",
            "variant": "compressed_sr",
            "description": "Swin2SR for compressed image restoration (JPEG artifacts)",
            "efficiency": "moderate",
            "scenario": "JPEG compression artifacts"
        }
    ],

    # Stage 2: Imaging
    "denoising": [
        {
            "name": "Restormer_denoise",
            "function": "denoising",
            "model_id": "deepinv/Restormer",
            "variant": "denoising",
            "description": "Restormer for color image denoising",
            "efficiency": "moderate",
            "scenario": "general image noise"
        },
        {
            "name": "Swin2SR_denoise",
            "function": "denoising",
            "model_id": "caidas/swin2SR-lightweight-x2-64",
            "variant": "lightweight_sr",
            "description": "Swin2SR lightweight model for mild noise suppression",
            "efficiency": "fast",
            "scenario": "mild noise"
        }
    ],

    "deblurring": [
        {
            "name": "Restormer_deblur",
            "function": "deblurring",
            "model_id": "deepinv/Restormer",
            "variant": "defocus_deblurring",
            "description": "Restormer for single-image deblurring",
            "efficiency": "moderate",
            "scenario": "defocus or motion blur"
        }
    ],

    "super_resolution": [
        {
            "name": "Swin2SR_SR_x2",
            "function": "super_resolution",
            "model_id": "caidas/swin2SR-classical-sr-x2-64",
            "variant": "classical_sr_x2",
            "description": "Swin2SR classical image super-resolution (2x)",
            "efficiency": "moderate",
            "scenario": "2x image upscaling"
        },
        {
            "name": "Swin2SR_SR_x4",
            "function": "super_resolution",
            "model_id": "caidas/swin2SR-classical-sr-x4-64",
            "variant": "classical_sr_x4",
            "description": "Swin2SR classical image super-resolution (4x)",
            "efficiency": "moderate",
            "scenario": "4x image upscaling"
        },
        {
            "name": "Swin2SR_SR_GAN",
            "function": "super_resolution",
            "model_id": "caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr",
            "variant": "realworld_sr",
            "description": "Swin2SR real-world super-resolution (4x, BSRGAN-pretrained)",
            "efficiency": "moderate",
            "scenario": "real-world photo upscaling"
        }
    ],

    # Stage 3: Scene
    "deraining": [
        {
            "name": "Restormer_derain",
            "function": "deraining",
            "model_id": "deepinv/Restormer",
            "variant": "deraining",
            "description": "Restormer for rain streak removal",
            "efficiency": "moderate",
            "scenario": "rain streaks"
        }
    ],

    "dehazing": [
        {
            "name": "DehazeFormer_Outdoor",
            "function": "dehazing",
            "model_id": None,
            "variant": "outdoor",
            "description": "Dark-channel-prior dehazing with CLAHE (classical, no learned weights)",
            "efficiency": "fast",
            "scenario": "outdoor haze"
        }
    ],

    "low_light_enhancement": [
        {
            "name": "Gamma_Correction",
            "function": "low_light",
            "model_id": None,
            "variant": "gamma",
            "description": "Gamma correction for basic contrast enhancement",
            "efficiency": "instant",
            "scenario": "mild low light"
        },
        {
            "name": "Histogram_Equalization",
            "function": "low_light",
            "model_id": None,
            "variant": "equalize",
            "description": "Global histogram equalization of the luminance channel",
            "efficiency": "instant",
            "scenario": "contrast improvement"
        }
    ]
}


# Planning hints passed to the LLM (from the MAIR paper).
EXPERIENCE = """
Stage 2: In tasks involving blur removal, noise removal, and low resolution,
it is often better to first perform deblurring, followed by super-resolution
and then denoising. However, when the task does not involve super-resolution,
denoising should be carried out first, followed by deblurring.

Stage 3: Deraining should be performed before dehazing and low-light enhancement.
"""


# Words in a request that limit the edit to one region.
SPATIAL_TRIGGERS = ["face", "skin", "sky", "shadow", "dark", "watermark", "text", "background", "foreground"]
