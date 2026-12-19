"""
TrafficAugment AI - Application Configuration
Centralized configuration management for paths, thresholds, and server settings.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

# Base Directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
CONFIG_DIR = PROJECT_ROOT / "config"
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATA_DIR = PROJECT_ROOT / "data"

# Data Subdirectories
UPLOADS_DIR = DATA_DIR / "uploads"
ORIGINAL_IMG_DIR = DATA_DIR / "original" / "images"
ORIGINAL_LBL_DIR = DATA_DIR / "original" / "labels"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
SPLITS_DIR = DATA_DIR / "splits"
EXPORTS_DIR = DATA_DIR / "exports"
SAMPLES_DIR = DATA_DIR / "samples"

# Synthetic Condition Directories
SYNTHETIC_RAIN_DIR = SYNTHETIC_DIR / "rain"
SYNTHETIC_FOG_DIR = SYNTHETIC_DIR / "fog"
SYNTHETIC_NIGHT_DIR = SYNTHETIC_DIR / "night"
SYNTHETIC_PERSPECTIVE_DIR = SYNTHETIC_DIR / "perspective"
SYNTHETIC_GENAI_DIR = SYNTHETIC_DIR / "genai"

# Ensure all critical runtime directories exist
for directory in [
    UPLOADS_DIR,
    ORIGINAL_IMG_DIR,
    ORIGINAL_LBL_DIR,
    SYNTHETIC_RAIN_DIR,
    SYNTHETIC_FOG_DIR,
    SYNTHETIC_NIGHT_DIR,
    SYNTHETIC_PERSPECTIVE_DIR,
    SYNTHETIC_GENAI_DIR,
    SPLITS_DIR,
    EXPORTS_DIR,
    SAMPLES_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Application Settings
APP_NAME = "TrafficAugment AI"
VERSION = "1.0.0"
DEBUG = os.environ.get("FLASK_DEBUG", "True").lower() in ("true", "1")
PORT = int(os.environ.get("PORT", 5000))
SECRET_KEY = os.environ.get("SECRET_KEY", "trafficaugment-dev-secret-key-2026")

# Supported File Formats
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_CONTENT_LENGTH = 128 * 1024 * 1024  # 128 MB max request body (supports multi-image batches)

# Quality Control (QC) Gate Thresholds
QC_MIN_BLUR_VARIANCE = 50.0       # Minimum Laplacian variance (blur filter)
QC_MIN_BRIGHTNESS = 20.0          # Minimum mean pixel intensity (underexposure guard)
QC_MAX_BRIGHTNESS = 240.0         # Maximum mean pixel intensity (overexposure guard)
QC_MIN_CONTRAST_STD = 15.0        # Minimum standard deviation of pixel intensities
QC_PHASH_DUPLICATE_THRESHOLD = 5  # Hamming distance cutoff for perceptual duplicate detection
QC_MIN_BBOX_VISIBILITY_RATIO = 0.35  # Bounding box must retain >= 35% of original area after warp

# Dataset Split Defaults
DEFAULT_SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

# Standard UVH-26 / Traffic Vehicle Classes (YOLO format index mapping)
DEFAULT_VEHICLE_CLASSES = {
    0: "car",
    1: "bus",
    2: "truck",
    3: "motorcycle",
    4: "van",
}
