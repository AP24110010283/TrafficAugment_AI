"""
TrafficAugment AI - Unit Tests for Quality Control Engine
Module: tests.test_qc_metrics
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import cv2
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.qc_metrics import (
    QCThresholds,
    QCMetricResult,
    QCReport,
    compute_blur_variance,
    compute_brightness_contrast,
    compute_histogram_sanity,
    compute_perceptual_hash,
    are_perceptual_duplicates,
    find_duplicate_clusters,
    assess_image_quality,
)


@pytest.fixture
def sharp_traffic_image() -> np.ndarray:
    """Creates a high-contrast, high-sharpness synthetic traffic frame (200x200 RGB)."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    # Background road
    img[:, :] = [60, 60, 60]
    # Sharp white high-frequency stripes
    for x in range(20, 180, 20):
        img[50:150, x:x+6] = [255, 255, 255]
    # High-contrast vehicle block
    img[80:120, 80:120] = [220, 30, 30]
    return img


@pytest.fixture
def blurry_image(sharp_traffic_image) -> np.ndarray:
    """Applies heavy Gaussian blur to simulate severe out-of-focus camera."""
    return cv2.GaussianBlur(sharp_traffic_image, (31, 31), 10.0)


# ============================================================================
# 1. Blur & Sharpness Tests
# ============================================================================

def test_blur_variance_distinguishes_sharp_from_blurry(sharp_traffic_image, blurry_image):
    """Laplacian variance must be substantially higher on sharp images than blurred ones."""
    sharp_var = compute_blur_variance(sharp_traffic_image)
    blurry_var = compute_blur_variance(blurry_image)

    assert sharp_var > 500.0
    assert blurry_var < 30.0
    assert sharp_var > blurry_var * 10.0


# ============================================================================
# 2. Brightness, Contrast & Histogram Tests
# ============================================================================

def test_brightness_contrast_metrics():
    """Verify luminance and RMS contrast computation."""
    # 1. Dark image
    dark = np.full((100, 100, 3), 15, dtype=np.uint8)
    mean_d, std_d = compute_brightness_contrast(dark)
    assert pytest.approx(mean_d, abs=1.0) == 15.0
    assert std_d < 1.0

    # 2. Bright image
    bright = np.full((100, 100, 3), 245, dtype=np.uint8)
    mean_b, std_b = compute_brightness_contrast(bright)
    assert pytest.approx(mean_b, abs=1.0) == 245.0
    assert std_b < 1.0

    # 3. High-contrast step pattern
    contrast_img = np.zeros((100, 100, 3), dtype=np.uint8)
    contrast_img[:50, :] = 20
    contrast_img[50:, :] = 220
    mean_c, std_c = compute_brightness_contrast(contrast_img)
    assert pytest.approx(mean_c, abs=2.0) == 120.0
    assert std_c > 80.0


def test_histogram_sanity_clipping():
    """Detects clipped pixels in extreme highlights and shadows."""
    # Image with 40% blown-out white highlights
    img = np.full((100, 100, 3), 100, dtype=np.uint8)
    img[:40, :] = 255  # 40% highlight clipping

    stats = compute_histogram_sanity(img)
    assert stats["highlight_clipping_fraction"] == 0.40
    assert stats["shadow_clipping_fraction"] == 0.0
    assert stats["total_clipping_fraction"] == 0.40
    assert stats["dynamic_range"] == 155.0


# ============================================================================
# 3. Perceptual Hashing & Duplicate Detection
# ============================================================================

def test_perceptual_hash_exact_duplicate(sharp_traffic_image):
    """Identical images must yield Hamming distance of 0."""
    h1 = compute_perceptual_hash(sharp_traffic_image, hash_type="phash")
    h2 = compute_perceptual_hash(sharp_traffic_image.copy(), hash_type="phash")

    assert h1 == h2
    is_dup, dist = are_perceptual_duplicates(h1, h2, threshold=5)
    assert is_dup is True
    assert dist == 0


def test_perceptual_hash_near_duplicate(sharp_traffic_image):
    """Near-identical images (minor pixel perturbation) must be flagged as duplicates."""
    perturbed = sharp_traffic_image.copy()
    # Add minor noise / +2 pixel brightness shift
    perturbed = np.clip(perturbed.astype(int) + 2, 0, 255).astype(np.uint8)

    h1 = compute_perceptual_hash(sharp_traffic_image)
    h2 = compute_perceptual_hash(perturbed)

    is_dup, dist = are_perceptual_duplicates(h1, h2, threshold=5)
    assert is_dup is True
    assert dist <= 3


def test_perceptual_hash_distinct_images(sharp_traffic_image):
    """Completely different images must not be flagged as duplicates."""
    # Create entirely different image (checkerboard vs noise)
    different = np.zeros((200, 200, 3), dtype=np.uint8)
    different[::4, ::4] = [255, 0, 255]

    h1 = compute_perceptual_hash(sharp_traffic_image)
    h2 = compute_perceptual_hash(different)

    is_dup, dist = are_perceptual_duplicates(h1, h2, threshold=5)
    assert is_dup is False
    assert dist > 10


def test_find_duplicate_clusters():
    """Verify clustering groups duplicates together correctly."""
    # Create 2 distinct image base types
    base_a = np.zeros((64, 64, 3), dtype=np.uint8)
    base_a[10:30, 10:30] = 255

    base_b = np.full((64, 64, 3), 180, dtype=np.uint8)
    base_b[40:60, 40:60] = 20

    # 2 variants of A, 2 variants of B
    var_a1 = base_a.copy()
    var_a2 = np.clip(base_a.astype(int) + 1, 0, 255).astype(np.uint8)

    var_b1 = base_b.copy()
    var_b2 = np.clip(base_b.astype(int) + 1, 0, 255).astype(np.uint8)

    hashes = {
        "img_a1": compute_perceptual_hash(var_a1),
        "img_a2": compute_perceptual_hash(var_a2),
        "img_b1": compute_perceptual_hash(var_b1),
        "img_b2": compute_perceptual_hash(var_b2),
    }

    clusters = find_duplicate_clusters(hashes, threshold=5)
    assert len(clusters) == 2
    cluster_sets = [set(c) for c in clusters]
    assert {"img_a1", "img_a2"} in cluster_sets
    assert {"img_b1", "img_b2"} in cluster_sets


# ============================================================================
# 4. End-to-End QC Pipeline & Reporting
# ============================================================================

def test_assess_quality_pass(sharp_traffic_image):
    """High quality sharp traffic image must pass all QC checks."""
    report = assess_image_quality(sharp_traffic_image)

    assert report.is_valid is True
    assert report.overall_passed is True
    assert len(report.rejection_reasons) == 0
    assert report.checks["blur"].passed is True
    assert report.checks["brightness"].passed is True
    assert report.checks["contrast"].passed is True
    assert report.perceptual_hash is not None


def test_assess_quality_blurry_rejection(blurry_image):
    """Heavily blurred image must be rejected by blur check."""
    report = assess_image_quality(blurry_image)

    assert report.is_valid is True
    assert report.overall_passed is False
    assert report.checks["blur"].passed is False
    assert any("Blurry" in r for r in report.rejection_reasons)


def test_assess_quality_underexposure_rejection():
    """Severe underexposure image must be rejected."""
    dark_img = np.full((100, 100, 3), 10, dtype=np.uint8)
    report = assess_image_quality(dark_img)

    assert report.is_valid is True
    assert report.overall_passed is False
    assert report.checks["brightness"].passed is False
    assert any("underexposure" in r.lower() for r in report.rejection_reasons)


def test_assess_quality_corrupted_input():
    """Corrupted/invalid input must return is_valid=False."""
    report = assess_image_quality("non_existent_file_path.jpg")
    assert report.is_valid is False
    assert report.overall_passed is False
    assert len(report.rejection_reasons) > 0


def test_custom_qc_thresholds(blurry_image):
    """Custom thresholds allow relaxing blur threshold for specialized use cases."""
    # With min_blur_variance relaxed to 1.0, blurry image should pass blur check
    relaxed = QCThresholds(min_blur_variance=1.0)
    report = assess_image_quality(blurry_image, thresholds=relaxed)

    assert report.checks["blur"].passed is True
