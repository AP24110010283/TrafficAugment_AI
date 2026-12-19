"""
TrafficAugment AI - Unit Tests for YOLO Bounding Box & Geometric Homography Engine
Module: tests.test_bbox_transforms
"""

import sys
from pathlib import Path
import pytest
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.bbox_handler import (
    BBox,
    BBoxError,
    BBoxRejection,
    GeometricTransformationResult,
    load_yolo_annotations,
    save_yolo_annotations,
    apply_horizontal_flip,
    apply_rotation,
    apply_affine,
    apply_perspective,
)


@pytest.fixture
def synthetic_scene_with_bboxes():
    """
    Creates a 400x300 image with 3 distinct annotated vehicles:
    - Box 0 (Car, class 0): centered at (0.3, 0.5), w=0.15, h=0.20
    - Box 1 (Bus, class 1): centered at (0.7, 0.4), w=0.20, h=0.30
    - Box 2 (Truck, class 2): near right border at (0.9, 0.7), w=0.15, h=0.25
    """
    img = np.full((300, 400, 3), 100, dtype=np.uint8)

    b0 = BBox(class_id=0, x_center=0.30, y_center=0.50, width=0.15, height=0.20)
    b1 = BBox(class_id=1, x_center=0.70, y_center=0.40, width=0.20, height=0.30)
    b2 = BBox(class_id=2, x_center=0.90, y_center=0.70, width=0.15, height=0.25)

    return img, [b0, b1, b2]


# ============================================================================
# 1. YOLO Round-Trip & Format Validation Tests
# ============================================================================

def test_bbox_roundtrip_pixel_conversions():
    """Test pixel -> YOLO -> pixel coordinate round-trip fidelity."""
    img_w, img_h = 640, 480
    orig_xmin, orig_ymin, orig_xmax, orig_ymax = 100.0, 150.0, 300.0, 350.0

    bbox = BBox.from_pixels(
        xmin=orig_xmin,
        ymin=orig_ymin,
        xmax=orig_xmax,
        ymax=orig_ymax,
        img_w=img_w,
        img_h=img_h,
        class_id=0,
    )

    xmin, ymin, xmax, ymax = bbox.to_pixels(img_w, img_h)
    assert pytest.approx(xmin, abs=1e-3) == orig_xmin
    assert pytest.approx(ymin, abs=1e-3) == orig_ymin
    assert pytest.approx(xmax, abs=1e-3) == orig_xmax
    assert pytest.approx(ymax, abs=1e-3) == orig_ymax


def test_bbox_yolo_string_parsing():
    """Test YOLO string serialization and deserialization."""
    line = "2 0.500000 0.600000 0.200000 0.300000"
    bbox = BBox.from_yolo_str(line)

    assert bbox.class_id == 2
    assert bbox.x_center == 0.5
    assert bbox.y_center == 0.6
    assert bbox.width == 0.2
    assert bbox.height == 0.3

    assert bbox.to_yolo_str() == line


def test_bbox_corners_shape():
    """Test 4-corner polygon coordinate calculation."""
    bbox = BBox(class_id=0, x_center=0.5, y_center=0.5, width=0.2, height=0.4)
    corners = bbox.to_corners(img_w=100, img_h=100)

    assert corners.shape == (4, 2)
    # TL: (40, 30), TR: (60, 30), BR: (60, 70), BL: (40, 70)
    np.testing.assert_allclose(corners[0], [40.0, 30.0])
    np.testing.assert_allclose(corners[1], [60.0, 30.0])
    np.testing.assert_allclose(corners[2], [60.0, 70.0])
    np.testing.assert_allclose(corners[3], [40.0, 70.0])


def test_invalid_bbox_detection():
    """Ensure invalid coordinates and negative dimensions raise BBoxError."""
    # Negative class ID
    with pytest.raises(BBoxError, match="class_id"):
        BBox(class_id=-1, x_center=0.5, y_center=0.5, width=0.2, height=0.2).validate()

    # Out of bounds center
    with pytest.raises(BBoxError, match="x_center"):
        BBox(class_id=0, x_center=1.5, y_center=0.5, width=0.2, height=0.2).validate()

    # Negative / zero width
    with pytest.raises(BBoxError, match="width"):
        BBox(class_id=0, x_center=0.5, y_center=0.5, width=0.0, height=0.2).validate()

    # Malformed text lines
    with pytest.raises(BBoxError, match="Invalid YOLO line"):
        BBox.from_yolo_str("0 0.5 0.5")  # Missing width and height


def test_save_and_load_yolo_file(tmp_path):
    """Test saving to disk and reading back identical annotations."""
    orig_boxes = [
        BBox(class_id=0, x_center=0.2, y_center=0.3, width=0.1, height=0.15),
        BBox(class_id=3, x_center=0.7, y_center=0.8, width=0.25, height=0.18),
    ]

    target_file = tmp_path / "labels" / "sample.txt"
    save_yolo_annotations(orig_boxes, target_file)
    assert target_file.is_file()

    loaded_boxes = load_yolo_annotations(target_file)
    assert len(loaded_boxes) == 2
    for orig, loaded in zip(orig_boxes, loaded_boxes):
        assert orig.class_id == loaded.class_id
        assert pytest.approx(orig.x_center, abs=1e-5) == loaded.x_center
        assert pytest.approx(orig.y_center, abs=1e-5) == loaded.y_center
        assert pytest.approx(orig.width, abs=1e-5) == loaded.width
        assert pytest.approx(orig.height, abs=1e-5) == loaded.height


# ============================================================================
# 2. Horizontal Flip Tests
# ============================================================================

def test_horizontal_flip(synthetic_scene_with_bboxes):
    """Verify horizontal flip inverts X center while preserving class IDs and Y coordinates."""
    img, bboxes = synthetic_scene_with_bboxes
    orig_boxes_copy = [b.copy() for b in bboxes]

    result = apply_horizontal_flip(img, bboxes)

    assert result.image.shape == img.shape
    assert len(result.bboxes) == len(bboxes)
    assert len(result.rejected_bboxes) == 0

    for orig, flipped in zip(orig_boxes_copy, result.bboxes):
        # Strict class ID preservation
        assert flipped.class_id == orig.class_id
        # X center mirrored: x' = 1.0 - x
        assert pytest.approx(flipped.x_center, abs=1e-5) == (1.0 - orig.x_center)
        # Y center, width, height unchanged
        assert pytest.approx(flipped.y_center, abs=1e-5) == orig.y_center
        assert pytest.approx(flipped.width, abs=1e-5) == orig.width
        assert pytest.approx(flipped.height, abs=1e-5) == orig.height

    # Original list remains pristine
    for orig, current in zip(orig_boxes_copy, bboxes):
        assert orig.x_center == current.x_center


# ============================================================================
# 3. Rotation Tests
# ============================================================================

def test_rotation_180_degrees():
    """A 180-degree rotation around image center (W=100, H=100) flips box (0.2, 0.2) to (0.8, 0.8)."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    box = BBox(class_id=1, x_center=0.20, y_center=0.20, width=0.10, height=0.10)

    result = apply_rotation(img, [box], angle_deg=180.0)

    assert len(result.bboxes) == 1
    rotated = result.bboxes[0]
    assert rotated.class_id == 1  # Preserved
    assert pytest.approx(rotated.x_center, abs=0.02) == 0.80
    assert pytest.approx(rotated.y_center, abs=0.02) == 0.80


def test_rotation_small_angle(synthetic_scene_with_bboxes):
    """Small rotation (-5 degrees) retains all boxes and preserves class IDs."""
    img, bboxes = synthetic_scene_with_bboxes
    result = apply_rotation(img, bboxes, angle_deg=-5.0)

    assert len(result.bboxes) == 3
    for orig, rotated in zip(bboxes, result.bboxes):
        assert rotated.class_id == orig.class_id
        assert rotated.width > 0.0 and rotated.height > 0.0


# ============================================================================
# 4. Affine Scaling and Translation Tests
# ============================================================================

def test_affine_translation_and_clipping():
    """Translating an object to the right should increase x_center and clip to boundary."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    # Box at x_center=0.7 (px=140), w=0.2 (px=40). Range in x is [120, 160]
    box = BBox(class_id=0, x_center=0.70, y_center=0.50, width=0.20, height=0.20)

    # Shift right by 30 pixels (0.15 of width)
    result = apply_affine(img, [box], translate_dx=30.0, min_visibility=0.35)

    assert len(result.bboxes) == 1
    shifted = result.bboxes[0]
    assert shifted.class_id == 0
    # Original center px: 140 -> new center px: 170 / 200 = 0.85
    assert pytest.approx(shifted.x_center, abs=0.01) == 0.85


def test_visibility_rejection_when_pushed_offscreen():
    """When translation moves > 65% of an object outside canvas, it must be rejected."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Box located at x in [70, 90]
    box = BBox(class_id=4, x_center=0.80, y_center=0.50, width=0.20, height=0.20)

    # Translate right by +25 pixels: box now at [95, 115].
    # Only pixels [95, 100] (width 5px out of 20px = 25% visibility) are inside image!
    result = apply_affine(img, [box], translate_dx=25.0, min_visibility=0.35)

    assert len(result.bboxes) == 0
    assert len(result.rejected_bboxes) == 1
    rejection = result.rejected_bboxes[0]
    assert rejection.bbox.class_id == 4
    assert "below_visibility_threshold" in rejection.reason
    assert rejection.visibility < 0.35


def test_complete_offscreen_rejection():
    """An object translated completely offscreen must be rejected."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    box = BBox(class_id=2, x_center=0.50, y_center=0.50, width=0.20, height=0.20)

    result = apply_affine(img, [box], translate_dx=200.0)
    assert len(result.bboxes) == 0
    assert len(result.rejected_bboxes) == 1


# ============================================================================
# 5. Perspective Homography Tests
# ============================================================================

def test_perspective_homography_procedural_tilt(synthetic_scene_with_bboxes):
    """Parametric perspective tilt transforms boxes and retains class IDs."""
    img, bboxes = synthetic_scene_with_bboxes
    result = apply_perspective(img, bboxes, tilt_factor=0.3, pan_factor=-0.1)

    assert result.image.shape == img.shape
    assert len(result.bboxes) >= 2  # At least 2 remain in high-visibility view
    for b in result.bboxes:
        assert b.class_id in {0, 1, 2}
        assert 0.0 <= b.x_center <= 1.0
        assert 0.0 <= b.y_center <= 1.0
        assert b.width > 0.0 and b.height > 0.0


def test_perspective_homography_explicit_matrix():
    """Test application of explicit 3x3 homography matrix."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    box = BBox(class_id=0, x_center=0.50, y_center=0.50, width=0.20, height=0.20)

    # Identity homography matrix
    H_eye = np.eye(3, dtype=np.float32)
    result = apply_perspective(img, [box], homography_matrix=H_eye)

    assert len(result.bboxes) == 1
    b = result.bboxes[0]
    assert b.class_id == 0
    assert pytest.approx(b.x_center, abs=1e-4) == 0.50
    assert pytest.approx(b.y_center, abs=1e-4) == 0.50
    assert pytest.approx(b.width, abs=1e-4) == 0.20
    assert pytest.approx(b.height, abs=1e-4) == 0.20


def test_multi_class_preservation_across_pipeline(synthetic_scene_with_bboxes):
    """Ensures class IDs (0=car, 1=bus, 2=truck) are never corrupted or swapped."""
    img, bboxes = synthetic_scene_with_bboxes
    expected_classes = {b.class_id for b in bboxes}

    # Sequence of transformations
    res1 = apply_horizontal_flip(img, bboxes)
    assert {b.class_id for b in res1.bboxes} == expected_classes

    res2 = apply_rotation(res1.image, res1.bboxes, angle_deg=10.0)
    assert all(b.class_id in expected_classes for b in res2.bboxes)

    res3 = apply_perspective(res2.image, res2.bboxes, tilt_factor=0.2)
    assert all(b.class_id in expected_classes for b in res3.bboxes)
