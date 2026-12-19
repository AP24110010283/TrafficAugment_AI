"""
TrafficAugment AI - Unit Tests for Dataset Management & Zero-Leakage Splitting
Module: tests.test_dataset_manager
"""

import json
import sys
from pathlib import Path
import pytest
import numpy as np
import cv2

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.dataset_manager import (
    DatasetSample,
    DatasetManifest,
    DatasetSplitManifest,
    extract_sequence_id,
    scan_and_pair_dataset,
    split_dataset,
    export_split_manifests,
)
from backend.core.bbox_handler import BBox, save_yolo_annotations


@pytest.fixture
def mock_dataset_env(tmp_path):
    """
    Creates a temporary structured traffic surveillance dataset:
    - Sequence 01 (Camera A): 4 frames
    - Sequence 02 (Camera B): 4 frames
    - Sequence 03 (Highway North): 3 frames
    - Sequence 04 (Highway South): 3 frames
    Total: 14 frames across 4 sequences with valid YOLO labels.
    """
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    seq_specs = [
        ("seq01", 4),
        ("seq02", 4),
        ("seq03", 3),
        ("seq04", 3),
    ]

    for seq_name, num_frames in seq_specs:
        for f in range(1, num_frames + 1):
            stem = f"{seq_name}_frame{f:03d}"
            # Create synthetic 64x64 RGB image
            img = np.full((64, 64, 3), 120, dtype=np.uint8)
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)

            # Create corresponding YOLO label
            # Vehicle 0 (car), Vehicle 1 (bus)
            bboxes = [
                BBox(class_id=0, x_center=0.3, y_center=0.4, width=0.1, height=0.15),
                BBox(class_id=1, x_center=0.7, y_center=0.6, width=0.2, height=0.25),
            ]
            save_yolo_annotations(bboxes, lbl_dir / f"{stem}.txt")

    return img_dir, lbl_dir


# ============================================================================
# 1. Sequence ID Extraction Tests
# ============================================================================

def test_extract_sequence_id_patterns():
    """Verify sequence identifier detection across standard surveillance naming formats."""
    assert extract_sequence_id("seq01_frame0012.jpg") == "seq01"
    assert extract_sequence_id("camera3_0014.png") == "camera3"
    assert extract_sequence_id("cam02-005.jpg") == "cam02"
    assert extract_sequence_id("scene_A_002.jpg") == "scene_a"
    assert extract_sequence_id("randomimage.jpg") is None


# ============================================================================
# 2. Scanning & Pairing Tests
# ============================================================================

def test_scan_and_pair_dataset_complete(mock_dataset_env):
    """Inspecting a fully labeled dataset pairs all images and tallies classes accurately."""
    img_dir, lbl_dir = mock_dataset_env
    manifest = scan_and_pair_dataset(img_dir, lbl_dir, dataset_name="test_traffic")

    assert manifest.total_images == 14
    assert manifest.total_labeled == 14
    assert len(manifest.unlabeled_images) == 0
    assert len(manifest.orphaned_labels) == 0
    assert len(manifest.corrupted_images) == 0
    assert manifest.has_sequence_metadata is True
    assert len(manifest.sequences) == 4

    # 14 frames * 2 boxes = 28 total boxes
    assert manifest.total_boxes == 28
    assert manifest.class_distribution[0] == 14  # 14 cars
    assert manifest.class_distribution[1] == 14  # 14 buses


def test_scan_and_pair_missing_annotations_and_orphans(tmp_path):
    """Detects unpaired images (missing labels) and orphaned labels."""
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()

    # Create image 1 (with label)
    cv2.imwrite(str(img_dir / "img1.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))
    save_yolo_annotations([BBox(0, 0.5, 0.5, 0.2, 0.2)], lbl_dir / "img1.txt")

    # Create image 2 (without label)
    cv2.imwrite(str(img_dir / "img2.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))

    # Create orphaned label (without image)
    save_yolo_annotations([BBox(1, 0.3, 0.3, 0.1, 0.1)], lbl_dir / "orphaned_label.txt")

    manifest = scan_and_pair_dataset(img_dir, lbl_dir)
    assert manifest.total_images == 2
    assert manifest.total_labeled == 1
    assert "img2" in manifest.unlabeled_images
    assert "orphaned_label" in manifest.orphaned_labels


def test_corrupted_image_detection(tmp_path):
    """Detects truncated or corrupted image files without crashing."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    # Write truncated garbage bytes to an image file
    corrupt_file = img_dir / "corrupted_frame.jpg"
    corrupt_file.write_bytes(b"\x00\x01\x02\x03\x04")

    manifest = scan_and_pair_dataset(img_dir)
    assert manifest.total_images == 1
    assert "corrupted_frame" in manifest.corrupted_images
    assert manifest.samples["corrupted_frame"].is_corrupted is True


# ============================================================================
# 3. Sequence-Aware Zero-Leakage Splitting Tests
# ============================================================================

def test_sequence_aware_splitting_zero_leakage(mock_dataset_env):
    """
    CRITICAL TEST: Verifies sequence-aware splitting completely isolates video clips.
    No sequence can appear in more than one partition (Train, Val, or Test).
    """
    img_dir, lbl_dir = mock_dataset_env
    manifest = scan_and_pair_dataset(img_dir, lbl_dir)

    split = split_dataset(manifest, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)

    assert split.leakage_verified is True
    assert split.split_strategy == "sequence_aware_group_split"

    train_set = set(split.train_samples)
    val_set = set(split.val_samples)
    test_set = set(split.test_samples)

    # 1. No sample overlap
    assert len(train_set.intersection(val_set)) == 0
    assert len(train_set.intersection(test_set)) == 0
    assert len(val_set.intersection(test_set)) == 0
    assert len(train_set) + len(val_set) + len(test_set) == 14

    # 2. No sequence overlap across split groups
    train_seqs = set(split.sequence_assignments["train"])
    val_seqs = set(split.sequence_assignments["val"])
    test_seqs = set(split.sequence_assignments["test"])

    assert len(train_seqs.intersection(val_seqs)) == 0
    assert len(train_seqs.intersection(test_seqs)) == 0
    assert len(val_seqs.intersection(test_seqs)) == 0


def test_split_reproducibility(mock_dataset_env):
    """Running split_dataset with the same seed must produce identical assignments."""
    img_dir, lbl_dir = mock_dataset_env
    manifest = scan_and_pair_dataset(img_dir, lbl_dir)

    split1 = split_dataset(manifest, seed=123)
    split2 = split_dataset(manifest, seed=123)

    assert split1.train_samples == split2.train_samples
    assert split1.val_samples == split2.val_samples
    assert split1.test_samples == split2.test_samples


def test_split_fallback_when_no_sequences(tmp_path):
    """When sequence metadata is absent, documents the limitation and uses random fallback."""
    img_dir = tmp_path / "unsequenced_images"
    img_dir.mkdir()

    for i in range(10):
        cv2.imwrite(str(img_dir / f"frame{i:03d}.jpg"), np.zeros((32, 32, 3), dtype=np.uint8))

    manifest = scan_and_pair_dataset(img_dir)
    assert manifest.has_sequence_metadata is False

    split = split_dataset(manifest, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42)

    assert split.split_strategy == "random_fallback_no_sequence_metadata"
    assert len(split.warnings) > 0
    assert any("Sequence/camera identifiers unavailable" in w for w in split.warnings)
    assert len(split.train_samples) + len(split.val_samples) + len(split.test_samples) == 10


def test_export_split_manifests(mock_dataset_env, tmp_path):
    """Verifies train.json, val.json, test.json, and summary export to valid JSON files."""
    img_dir, lbl_dir = mock_dataset_env
    manifest = scan_and_pair_dataset(img_dir, lbl_dir)
    split = split_dataset(manifest, seed=42)

    export_dir = tmp_path / "splits_export"
    files = export_split_manifests(split, export_dir)

    for key in ["train", "val", "test", "summary"]:
        assert key in files
        assert files[key].is_file()

    # Validate JSON syntax
    train_data = json.loads(files["train"].read_text(encoding="utf-8"))
    assert isinstance(train_data, list)
    assert len(train_data) == len(split.train_samples)

    summary_data = json.loads(files["summary"].read_text(encoding="utf-8"))
    assert summary_data["leakage_verified"] is True
