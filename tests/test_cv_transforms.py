"""
TrafficAugment AI - Unit Tests for Deterministic CV Augmentations
Module: tests.test_cv_transforms
"""

import sys
from pathlib import Path
import pytest
import numpy as np
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.cv_augmenters import (
    AugmentationError,
    IntensityPreset,
    validate_and_load_image,
    apply_rain,
    apply_fog,
    apply_night,
    apply_brightness_contrast,
    apply_shadows,
)


@pytest.fixture
def synthetic_traffic_image() -> np.ndarray:
    """
    Creates a realistic synthetic traffic scene (256x256 RGB):
    - Top: Pale blue-gray sky (rows 0-70)
    - Middle: Dark asphalt highway road (rows 70-256)
    - Yellow and white dashed road lane markings
    - Simulated vehicle with headlights
    """
    img = np.zeros((256, 256, 3), dtype=np.uint8)

    # 1. Sky
    img[0:70, :] = [180, 200, 220]

    # 2. Asphalt Road
    img[70:256, :] = [55, 55, 60]

    # 3. Yellow Center Lane Marking
    img[70:256, 125:131] = [230, 200, 30]

    # 4. White Edge Lines
    img[70:256, 20:25] = [240, 240, 240]
    img[70:256, 230:235] = [240, 240, 240]

    # 5. Simulated Vehicle (Car Body)
    img[140:190, 80:120] = [30, 80, 180]  # Blue car
    # Headlights (High luminance)
    img[182:188, 83:90] = [255, 255, 240]
    img[182:188, 110:117] = [255, 255, 240]

    return img


# ============================================================================
# 1. Image Validation & Loading Tests
# ============================================================================

def test_validate_and_load_numpy(synthetic_traffic_image):
    """Test loading from standard 3-channel RGB numpy array."""
    loaded = validate_and_load_image(synthetic_traffic_image)
    assert isinstance(loaded, np.ndarray)
    assert loaded.shape == (256, 256, 3)
    assert loaded.dtype == np.uint8
    # Ensure defensive copy
    assert loaded is not synthetic_traffic_image


def test_validate_and_load_pil(synthetic_traffic_image):
    """Test loading from PIL Image."""
    pil_img = Image.fromarray(synthetic_traffic_image)
    loaded = validate_and_load_image(pil_img)
    assert loaded.shape == (256, 256, 3)
    assert loaded.dtype == np.uint8
    np.testing.assert_array_equal(loaded, synthetic_traffic_image)


def test_validate_and_load_file_path(tmp_path, synthetic_traffic_image):
    """Test loading from image file on disk."""
    file_path = tmp_path / "test_frame.png"
    Image.fromarray(synthetic_traffic_image).save(file_path)

    loaded = validate_and_load_image(file_path)
    assert loaded.shape == (256, 256, 3)
    assert loaded.dtype == np.uint8


def test_validate_and_load_rgba():
    """Test automatic conversion of 4-channel RGBA to 3-channel RGB."""
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    loaded = validate_and_load_image(rgba)
    assert loaded.shape == (32, 32, 3)


def test_validate_and_load_grayscale():
    """Test automatic conversion of 2D grayscale to 3-channel RGB."""
    gray = np.full((32, 32), 128, dtype=np.uint8)
    loaded = validate_and_load_image(gray)
    assert loaded.shape == (32, 32, 3)


def test_validate_and_load_errors():
    """Test rejection of invalid, missing, or corrupted inputs."""
    with pytest.raises(AugmentationError, match="cannot be None"):
        validate_and_load_image(None)

    with pytest.raises(AugmentationError, match="does not exist"):
        validate_and_load_image("non_existent_image_12345.png")

    with pytest.raises(AugmentationError, match="empty"):
        validate_and_load_image(np.array([]))

    with pytest.raises(AugmentationError, match="too small"):
        validate_and_load_image(np.zeros((4, 4, 3), dtype=np.uint8))

    with pytest.raises(AugmentationError, match="NaN or Inf"):
        nan_img = np.zeros((32, 32, 3), dtype=np.float32)
        nan_img[0, 0, 0] = np.nan
        validate_and_load_image(nan_img)


# ============================================================================
# 2. Rain Augmentation Tests
# ============================================================================

def test_apply_rain_dimensions_and_type(synthetic_traffic_image):
    """Ensure rain output retains exact shape, dtype, and validity."""
    orig_copy = synthetic_traffic_image.copy()
    augmented = apply_rain(synthetic_traffic_image, intensity=0.6, seed=42)

    assert augmented.shape == synthetic_traffic_image.shape
    assert augmented.dtype == np.uint8
    assert augmented.min() >= 0 and augmented.max() <= 255
    # Original image must be completely unchanged
    np.testing.assert_array_equal(synthetic_traffic_image, orig_copy)


def test_apply_rain_intensity_scaling(synthetic_traffic_image):
    """Verify light, moderate, and heavy rain produce progressive changes."""
    light = apply_rain(synthetic_traffic_image, intensity=IntensityPreset.LIGHT, seed=10)
    moderate = apply_rain(synthetic_traffic_image, intensity=IntensityPreset.MODERATE, seed=10)
    heavy = apply_rain(synthetic_traffic_image, intensity=IntensityPreset.HEAVY, seed=10)

    diff_light = np.abs(light.astype(int) - synthetic_traffic_image.astype(int)).mean()
    diff_moderate = np.abs(moderate.astype(int) - synthetic_traffic_image.astype(int)).mean()
    diff_heavy = np.abs(heavy.astype(int) - synthetic_traffic_image.astype(int)).mean()

    assert diff_light > 0.5
    assert diff_moderate > diff_light
    assert diff_heavy > diff_moderate


def test_apply_rain_zero_intensity(synthetic_traffic_image):
    """Zero intensity must return an identical image."""
    result = apply_rain(synthetic_traffic_image, intensity=0.0)
    np.testing.assert_array_equal(result, synthetic_traffic_image)


def test_apply_rain_seed_reproducibility(synthetic_traffic_image):
    """Identical seeds must yield bitwise-identical results."""
    run1 = apply_rain(synthetic_traffic_image, intensity=0.7, seed=999)
    run2 = apply_rain(synthetic_traffic_image, intensity=0.7, seed=999)
    np.testing.assert_array_equal(run1, run2)


# ============================================================================
# 3. Fog Augmentation Tests
# ============================================================================

def test_apply_fog_dimensions_and_type(synthetic_traffic_image):
    """Ensure fog output retains exact shape and valid range."""
    orig_copy = synthetic_traffic_image.copy()
    augmented = apply_fog(synthetic_traffic_image, intensity=0.5, seed=42)

    assert augmented.shape == synthetic_traffic_image.shape
    assert augmented.dtype == np.uint8
    np.testing.assert_array_equal(synthetic_traffic_image, orig_copy)


def test_apply_fog_intensity_attenuation(synthetic_traffic_image):
    """Dense fog should attenuate dark road contrast toward atmospheric airlight."""
    light_fog = apply_fog(synthetic_traffic_image, intensity=0.3, seed=7)
    dense_fog = apply_fog(synthetic_traffic_image, intensity=0.9, seed=7)

    # Road pixels (originally ~55) should be brightened toward airlight (220+)
    road_orig = synthetic_traffic_image[100:130, 40:80].mean()
    road_light = light_fog[100:130, 40:80].mean()
    road_dense = dense_fog[100:130, 40:80].mean()

    assert road_light > road_orig
    assert road_dense > road_light


def test_apply_fog_zero_intensity(synthetic_traffic_image):
    """Zero intensity fog returns identical image."""
    result = apply_fog(synthetic_traffic_image, intensity=0.0)
    np.testing.assert_array_equal(result, synthetic_traffic_image)


# ============================================================================
# 4. Night Transformation Tests
# ============================================================================

def test_apply_night_darkening_and_highlights(synthetic_traffic_image):
    """Verify night transformation darkens road while preserving headlights."""
    orig_copy = synthetic_traffic_image.copy()
    night_img = apply_night(
        synthetic_traffic_image,
        intensity=0.8,
        preserve_highlights=True,
        headlight_threshold=210,
        seed=42,
    )

    assert night_img.shape == synthetic_traffic_image.shape
    assert night_img.dtype == np.uint8
    np.testing.assert_array_equal(synthetic_traffic_image, orig_copy)

    # Road area (100:130, 40:80) must be substantially darkened
    road_day = synthetic_traffic_image[100:130, 40:80].mean()
    road_night = night_img[100:130, 40:80].mean()
    assert road_night < (road_day * 0.6)

    # Headlights (182:188, 83:90) should remain distinctly bright
    headlight_val = night_img[183:187, 84:89].mean()
    assert headlight_val > 150
    assert headlight_val > (road_night * 4.0)


def test_apply_night_zero_intensity(synthetic_traffic_image):
    """Zero intensity night returns identical image."""
    result = apply_night(synthetic_traffic_image, intensity=0.0)
    np.testing.assert_array_equal(result, synthetic_traffic_image)


# ============================================================================
# 5. Brightness and Exposure Tests
# ============================================================================

def test_apply_brightness_contrast(synthetic_traffic_image):
    """Verify brightness increase and decrease."""
    orig_copy = synthetic_traffic_image.copy()

    brighter = apply_brightness_contrast(synthetic_traffic_image, brightness=0.25)
    darker = apply_brightness_contrast(synthetic_traffic_image, brightness=-0.25)

    assert brighter.mean() > synthetic_traffic_image.mean()
    assert darker.mean() < synthetic_traffic_image.mean()
    np.testing.assert_array_equal(synthetic_traffic_image, orig_copy)


def test_apply_contrast_spread(synthetic_traffic_image):
    """Verify high contrast increases standard deviation of pixel values."""
    high_contrast = apply_brightness_contrast(synthetic_traffic_image, contrast=1.8)
    low_contrast = apply_brightness_contrast(synthetic_traffic_image, contrast=0.5)

    assert high_contrast.std() > synthetic_traffic_image.std()
    assert low_contrast.std() < synthetic_traffic_image.std()


def test_apply_brightness_contrast_bounds():
    """Verify out-of-bounds parameters raise AugmentationError."""
    dummy = np.full((32, 32, 3), 128, dtype=np.uint8)
    with pytest.raises(AugmentationError, match="Brightness"):
        apply_brightness_contrast(dummy, brightness=1.5)

    with pytest.raises(AugmentationError, match="Contrast"):
        apply_brightness_contrast(dummy, contrast=-0.5)

    with pytest.raises(AugmentationError, match="Gamma"):
        apply_brightness_contrast(dummy, gamma=0.0)


# ============================================================================
# 6. Shadow Augmentation Tests
# ============================================================================

def test_apply_shadows_polygon(synthetic_traffic_image):
    """Verify polygonal shadow darkens affected areas while preserving dimensions."""
    orig_copy = synthetic_traffic_image.copy()
    shadowed = apply_shadows(synthetic_traffic_image, intensity=0.7, shadow_type="polygon", seed=12)

    assert shadowed.shape == synthetic_traffic_image.shape
    assert shadowed.dtype == np.uint8
    np.testing.assert_array_equal(synthetic_traffic_image, orig_copy)
    assert shadowed.mean() < synthetic_traffic_image.mean()


def test_apply_shadows_linear_band(synthetic_traffic_image):
    """Verify linear shadow band works properly."""
    shadowed = apply_shadows(synthetic_traffic_image, intensity=0.5, shadow_type="linear", seed=34)
    assert shadowed.shape == synthetic_traffic_image.shape
    assert shadowed.mean() < synthetic_traffic_image.mean()


def test_apply_shadows_explicit_vertices(synthetic_traffic_image):
    """Verify user-defined explicit polygon vertices."""
    # Define a shadow covering upper-left rectangle [0,0] to [100,100]
    poly = [(0, 0), (100, 0), (100, 100), (0, 100)]
    shadowed = apply_shadows(
        synthetic_traffic_image,
        intensity=0.8,
        vertices=[poly],
    )
    # The upper-left quadrant must be significantly darker than original
    assert shadowed[20:80, 20:80].mean() < synthetic_traffic_image[20:80, 20:80].mean() * 0.7
    # The bottom-right quadrant must remain nearly untouched
    diff_unshadowed = np.abs(
        shadowed[180:240, 180:240].astype(int) - synthetic_traffic_image[180:240, 180:240].astype(int)
    ).mean()
    assert diff_unshadowed < 2.0


def test_apply_shadows_zero_intensity(synthetic_traffic_image):
    """Zero intensity shadow returns identical image."""
    result = apply_shadows(synthetic_traffic_image, intensity=0.0)
    np.testing.assert_array_equal(result, synthetic_traffic_image)
