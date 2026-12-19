"""
TrafficAugment AI - Model & Generative AI Configuration
Defines model tiers, prompt templates, and execution parameters.
"""

import os
from enum import Enum
from pathlib import Path
from dotenv import load_dotenv

# Load environment configuration from .env
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class ModelTier(str, Enum):
    """Execution tiers designed for the student environment."""
    TIER_1_CLASSICAL = "classical_cv"      # Deterministic physical CV (OpenCV / Albumentations)
    TIER_2_CLOUD = "cloud_genai"            # Remote Cloud API (Gemini / HF Hub)
    TIER_3_SIMULATED = "simulated_genai"    # Fast parametric neural simulation (Offline Viva Guarantee)


# Active Generation Engine Configuration
# Default to TIER_1_CLASSICAL with TIER_3_SIMULATED fallback for offline zero-VRAM execution
DEFAULT_GENAI_TIER = ModelTier.TIER_3_SIMULATED

# Hardware Guardrails
ENABLE_LOCAL_DIFFUSION = False  # Disabled: machine has no NVIDIA GPU and 12 GB disk space
MAX_CPU_DIFFUSION_STEPS = 4     # Hard cap if local diffusion is explicitly enabled
MAX_IMAGE_RESOLUTION = (640, 640)

# Cloud Provider Settings
CLOUD_PROVIDER = os.environ.get("GENAI_PROVIDER", "huggingface")  # "huggingface" or "gemini"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
HF_API_TOKEN = (
    os.environ.get("HF_TOKEN")
    or os.environ.get("HUGGINGFACE_API_KEY")
    or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
)

# Default Model Selection & Supported Alternatives
DEFAULT_MODEL = os.environ.get("HF_MODEL", os.environ.get("GENAI_MODEL", "timbrooks/instruct-pix2pix"))
SUPPORTED_MODELS = [
    "timbrooks/instruct-pix2pix",
    "black-forest-labs/FLUX.1-Kontext-dev",
    "black-forest-labs/FLUX.1-dev",
    "stabilityai/stable-diffusion-xl-refiner-1.0",
]

# Standard Environmental Augmentation Prompts
WEATHER_PROMPTS = {
    "rain": (
        "surveillance camera view of traffic during heavy rain, wet asphalt "
        "with puddle reflections, realistic rain streaks, overcast storm sky"
    ),
    "fog": (
        "surveillance camera footage of road traffic in dense atmospheric fog, "
        "diffused vehicle headlights, low visibility, haze, realistic"
    ),
    "night": (
        "traffic surveillance camera at nighttime, dark ambient lighting, "
        "bright glowing vehicle headlights and red taillights reflecting on pavement"
    ),
    "shadow": (
        "sunny afternoon traffic camera view, harsh direct sunlight casting long "
        "distinct dark shadows from cars and trucks onto the asphalt road"
    ),
    "snow": (
        "traffic camera footage during winter snowfall, snow dusting on vehicle roofs, "
        "slush on pavement, cold blue-gray overcast lighting"
    ),
}

# Negative Prompts to preserve scene integrity
NEGATIVE_PROMPTS = (
    "blurry, distorted, deformed vehicles, disappearing cars, phantom objects, "
    "cartoon, CGI, illustration, low resolution, warped road, text, watermark"
)

# Conditioning Configuration
CONDITIONING_METHOD = "canny_edge"  # "canny_edge" or "depth"
CANNY_LOW_THRESHOLD = 100
CANNY_HIGH_THRESHOLD = 200
