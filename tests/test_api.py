"""
TrafficAugment AI - REST API Integration Unit Tests
Module: tests.test_api

Verifies Flask routing, file uploads, safe image retrieval, CV augmentation,
GenAI fallback handling, path-traversal prevention, and generation history.
"""

import io
import json
import os
import sys
from pathlib import Path
import zipfile
import pytest
import numpy as np
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import create_app
from backend.core.genai_pipeline import GenAIResult, StructuralAuditResult


@pytest.fixture
def app_instance(tmp_path):
    """Initializes a test Flask application instance with isolated temporary data directories."""
    uploads_dir = tmp_path / "uploads"
    synthetic_dir = tmp_path / "synthetic"
    metadata_dir = tmp_path / "metadata"

    uploads_dir.mkdir(parents=True)
    synthetic_dir.mkdir(parents=True)
    metadata_dir.mkdir(parents=True)

    test_config = {
        "TESTING": True,
        "UPLOADS_DIR": uploads_dir,
        "SYNTHETIC_DIR": synthetic_dir,
        "METADATA_DIR": metadata_dir,
    }
    app = create_app(test_config=test_config)
    return app


@pytest.fixture
def client(app_instance):
    """Returns Flask test client."""
    return app_instance.test_client()


@pytest.fixture
def sample_png_bytes() -> bytes:
    """Generates valid 128x128 synthetic traffic scene PNG bytes."""
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[0:40, :] = [180, 200, 220]      # Sky
    img[40:128, :] = [50, 50, 55]       # Road
    img[60:100, 50:78] = [220, 40, 40]  # Red vehicle

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


# ============================================================================
# 1. Health & System Telemetry Endpoint Tests
# ============================================================================

def test_health_endpoint(client):
    """GET /api/health returns HTTP 200 with engine telemetry and status."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()

    assert data["status"] == "healthy"
    assert data["app_name"] == "TrafficAugment AI"
    assert "cv_engine" in data
    assert "genai_engine" in data
    assert "environment" in data
    assert "rain" in data["cv_engine"]["supported_augmentations"]


def test_root_index_endpoint(client):
    """GET / serves the single-page application dashboard index.html."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"TrafficAugment AI" in resp.data
    assert "text/html" in resp.content_type


# ============================================================================
# 2. Upload Endpoint Tests
# ============================================================================

def test_upload_valid_image(client, sample_png_bytes):
    """POST /api/upload accepts valid PNG and returns image metadata and QC preview."""
    data = {
        "image": (io.BytesIO(sample_png_bytes), "surveillance_01.png"),
    }
    resp = client.post("/api/upload", data=data, content_type="multipart/form-data")
    assert resp.status_code == 201
    payload = resp.get_json()

    assert payload["status"] == "success"
    assert "image_id" in payload
    assert payload["filename"] == "surveillance_01.png"
    assert payload["width"] == 128
    assert payload["height"] == 128
    assert payload["channels"] == 3
    assert payload["has_label"] is False
    assert "qc_report" in payload


def test_upload_with_companion_yolo_label(client, sample_png_bytes):
    """POST /api/upload accepts both image and companion YOLO .txt label."""
    yolo_text = "0 0.500000 0.600000 0.200000 0.300000\n"
    data = {
        "image": (io.BytesIO(sample_png_bytes), "car_frame.png"),
        "label": (io.BytesIO(yolo_text.encode("utf-8")), "car_frame.txt"),
    }
    resp = client.post("/api/upload", data=data, content_type="multipart/form-data")
    assert resp.status_code == 201
    payload = resp.get_json()

    assert payload["has_label"] is True
    assert payload["num_boxes"] == 1
    assert payload["boxes"][0]["class_id"] == 0


def test_upload_missing_file(client):
    """POST /api/upload returns HTTP 400 when no file is supplied."""
    resp = client.post("/api/upload", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "No image file" in resp.get_json()["message"]


def test_upload_invalid_extension(client):
    """POST /api/upload rejects disallowed file extensions (.exe, .txt)."""
    data = {
        "image": (io.BytesIO(b"Hello world"), "script.exe"),
    }
    resp = client.post("/api/upload", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "Unsupported extension" in resp.get_json()["message"]


def test_upload_corrupted_binary(client):
    """POST /api/upload rejects corrupted image bytes with HTTP 422."""
    data = {
        "image": (io.BytesIO(b"\x00\x01\x02\x03\x04\x05"), "broken.png"),
    }
    resp = client.post("/api/upload", data=data, content_type="multipart/form-data")
    assert resp.status_code == 422
    assert "Corrupted or invalid" in resp.get_json()["message"]


# ============================================================================
# 3. Deterministic CV Augmentation Endpoint Tests
# ============================================================================

def test_augment_cv_rain_success(client, sample_png_bytes):
    """POST /api/augment executes rain transformation and returns QC report."""
    # 1. Upload initial image
    up_resp = client.post(
        "/api/upload",
        data={"image": (io.BytesIO(sample_png_bytes), "input.png")},
        content_type="multipart/form-data",
    )
    image_id = up_resp.get_json()["image_id"]

    # 2. Call augment endpoint
    aug_data = {
        "image_id": image_id,
        "augmentation_type": "rain",
        "intensity": 0.6,
        "seed": 42,
    }
    resp = client.post("/api/augment", json=aug_data)
    assert resp.status_code == 200
    res = resp.get_json()

    assert res["status"] == "success"
    assert "image_id" in res
    assert res["augmentation_type"] == "rain"
    assert "qc_report" in res
    assert res["qc_report"]["is_valid"] is True


def test_augment_cv_perspective_with_bboxes(client, sample_png_bytes):
    """POST /api/augment perspective transforms both image and companion YOLO boxes."""
    yolo_text = "0 0.500000 0.600000 0.200000 0.300000\n"
    up_resp = client.post(
        "/api/upload",
        data={
            "image": (io.BytesIO(sample_png_bytes), "input_persp.png"),
            "label": (io.BytesIO(yolo_text.encode("utf-8")), "input_persp.txt"),
        },
        content_type="multipart/form-data",
    )
    image_id = up_resp.get_json()["image_id"]

    resp = client.post("/api/augment", json={
        "image_id": image_id,
        "augmentation_type": "perspective",
        "tilt_factor": 0.3,
        "pan_factor": 0.0,
    })
    assert resp.status_code == 200
    res = resp.get_json()

    assert res["status"] == "success"
    assert len(res["bboxes"]) == 1
    assert res["bboxes"][0]["class_id"] == 0


def test_augment_missing_image_id(client):
    """POST /api/augment fails with HTTP 400 when image_id is missing."""
    resp = client.post("/api/augment", json={"augmentation_type": "rain"})
    assert resp.status_code == 400
    assert "Missing required parameter 'image_id'" in resp.get_json()["message"]


def test_augment_nonexistent_image(client):
    """POST /api/augment returns HTTP 404 when image_id does not exist."""
    resp = client.post("/api/augment", json={
        "image_id": "non_existent_frame_9999.png",
        "augmentation_type": "rain",
    })
    assert resp.status_code == 404


def test_augment_unsupported_type(client, sample_png_bytes):
    """POST /api/augment returns HTTP 400 for unsupported augmentation types."""
    up_resp = client.post(
        "/api/upload",
        data={"image": (io.BytesIO(sample_png_bytes), "input_type.png")},
        content_type="multipart/form-data",
    )
    image_id = up_resp.get_json()["image_id"]

    resp = client.post("/api/augment", json={
        "image_id": image_id,
        "augmentation_type": "unsupported_magic_filter",
    })
    assert resp.status_code == 400
    assert "Unsupported augmentation_type" in resp.get_json()["message"]


# ============================================================================
# 4. Safe Image Retrieval & Path Traversal Tests
# ============================================================================

def test_image_retrieval_success(client, sample_png_bytes):
    """GET /api/image/<image_id> retrieves the saved image with correct MIME type."""
    up_resp = client.post(
        "/api/upload",
        data={"image": (io.BytesIO(sample_png_bytes), "retrieve_test.png")},
        content_type="multipart/form-data",
    )
    image_id = up_resp.get_json()["image_id"]

    resp = client.get(f"/api/image/{image_id}")
    assert resp.status_code == 200
    assert resp.mimetype == "image/png"
    assert len(resp.data) > 0


def test_image_retrieval_not_found(client):
    """GET /api/image/<image_id> returns HTTP 404 for missing images."""
    resp = client.get("/api/image/missing_image_file.png")
    assert resp.status_code == 404


def test_path_traversal_prevention(client):
    """
    CRITICAL SECURITY TEST:
    Directory traversal attempts (e.g. ../../windows/win.ini) must be blocked!
    """
    resp = client.get("/api/image/../../../../windows/system32/calc.exe")
    assert resp.status_code == 404


# ============================================================================
# 5. Cloud Generative AI Endpoint Tests
# ============================================================================

def test_augment_genai_missing_credentials(client, sample_png_bytes, monkeypatch):
    """POST /api/augment/genai cleanly returns status='unavailable' when token is missing."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)

    up_resp = client.post(
        "/api/upload",
        data={"image": (io.BytesIO(sample_png_bytes), "genai_input.png")},
        content_type="multipart/form-data",
    )
    image_id = up_resp.get_json()["image_id"]

    resp = client.post("/api/augment/genai", json={
        "image_id": image_id,
        "instruction": "rain",
    })
    assert resp.status_code == 200
    payload = resp.get_json()

    assert payload["status"] == "unavailable"
    assert "Credentials error" in payload["error_message"]
    # Verify deterministic output was NOT substituted
    assert payload.get("image_saved_to") is None


def test_augment_genai_mocked_success(client, sample_png_bytes, monkeypatch):
    """POST /api/augment/genai returns status='success' and audit when mocked client succeeds."""
    up_resp = client.post(
        "/api/upload",
        data={"image": (io.BytesIO(sample_png_bytes), "genai_success.png")},
        content_type="multipart/form-data",
    )
    image_id = up_resp.get_json()["image_id"]

    # Mock the underlying generate_cloud_environmental_variation function
    fake_audit = StructuralAuditResult(
        ssim_score=0.72,
        edge_preservation_score=0.68,
        bbox_retention_ratio=1.0,
        aggregate_structural_score=0.74,
        flagged_for_manual_review=False,
        review_reasons=[],
    )
    fake_result = GenAIResult(
        status="success",
        image=np.zeros((128, 128, 3), dtype=np.uint8),
        image_path="synthetic/genai/mock_genai_001.png",
        model_name="timbrooks/instruct-pix2pix",
        provider="huggingface",
        instruction="fog",
        prompt_used="dense fog",
        metadata={"guidance_scale": 7.5},
        structural_audit=fake_audit,
        execution_time_seconds=1.25,
    )

    monkeypatch.setattr(
        "backend.app.generate_cloud_environmental_variation",
        lambda **kwargs: fake_result,
    )

    resp = client.post("/api/augment/genai", json={
        "image_id": image_id,
        "instruction": "fog",
    })
    assert resp.status_code == 200
    payload = resp.get_json()

    assert payload["status"] == "success"
    assert payload["model_name"] == "timbrooks/instruct-pix2pix"
    assert payload["structural_audit"]["aggregate_structural_score"] == 0.74
    assert payload["structural_audit"]["flagged_for_manual_review"] is False


# ============================================================================
# 6. Generation History Endpoint Tests
# ============================================================================

def test_generation_history_tracking(client, sample_png_bytes):
    """GET /api/history returns recent records after augmentations are executed."""
    # 1. Upload image
    up_resp = client.post(
        "/api/upload",
        data={"image": (io.BytesIO(sample_png_bytes), "hist_input.png")},
        content_type="multipart/form-data",
    )
    image_id = up_resp.get_json()["image_id"]

    # 2. Perform augmentation
    client.post("/api/augment", json={
        "image_id": image_id,
        "augmentation_type": "night",
        "intensity": 0.7,
    })

    # 3. Fetch history
    hist_resp = client.get("/api/history")
    assert hist_resp.status_code == 200
    history_data = hist_resp.get_json()

    assert history_data["status"] == "success"
    assert history_data["total_records"] >= 1
    recent = history_data["records"][0]
    assert recent["augmentation"] == "night"
    assert recent["source_image_id"] == image_id


# ============================================================================
# 7. Multi-Image Batch Upload, Batch Augmentation & ZIP Export Tests
# ============================================================================

def test_upload_batch_with_paired_labels(client, sample_png_bytes):
    """POST /api/upload/batch ingests multiple images and pairs .txt labels by filename stem."""
    lbl_cam1 = "0 0.5 0.5 0.2 0.2\n"
    lbl_cam2 = "1 0.3 0.4 0.2 0.3\n2 0.7 0.6 0.2 0.2\n"

    data = {
        "images": [
            (io.BytesIO(sample_png_bytes), "cam_01.png"),
            (io.BytesIO(sample_png_bytes), "cam_02.png"),
            (io.BytesIO(sample_png_bytes), "cam_03.png"),
        ],
        "labels": [
            (io.BytesIO(lbl_cam1.encode("utf-8")), "cam_01.txt"),
            (io.BytesIO(lbl_cam2.encode("utf-8")), "cam_02.txt"),
        ],
    }
    resp = client.post("/api/upload/batch", data=data, content_type="multipart/form-data")
    assert resp.status_code == 201
    payload = resp.get_json()

    assert payload["status"] == "success"
    assert payload["total_uploaded"] == 3
    assert payload["failed_count"] == 0
    by_name = {it["filename"]: it for it in payload["items"]}
    assert by_name["cam_01.png"]["num_boxes"] == 1
    assert by_name["cam_02.png"]["num_boxes"] == 2
    assert by_name["cam_03.png"]["num_boxes"] == 0


def test_upload_batch_mixed_valid_and_invalid(client, sample_png_bytes):
    """POST /api/upload/batch skips invalid files and returns valid items + errors."""
    data = {
        "images": [
            (io.BytesIO(sample_png_bytes), "valid_frame.png"),
            (io.BytesIO(b"not an image"), "malware.exe"),
        ],
    }
    resp = client.post("/api/upload/batch", data=data, content_type="multipart/form-data")
    assert resp.status_code == 201
    payload = resp.get_json()
    assert payload["total_uploaded"] == 1
    assert payload["failed_count"] == 1
    assert payload["items"][0]["filename"] == "valid_frame.png"
    assert payload["errors"][0]["filename"] == "malware.exe"


def test_augment_batch_cv_and_export_zip(client, sample_png_bytes):
    """POST /api/augment/batch augments multiple images & /api/export/zip packages outputs + labels."""
    yolo_txt = "0 0.5 0.6 0.25 0.20\n"
    up_resp = client.post(
        "/api/upload/batch",
        data={
            "images": [
                (io.BytesIO(sample_png_bytes), "frame_a.png"),
                (io.BytesIO(sample_png_bytes), "frame_b.png"),
            ],
            "labels": [
                (io.BytesIO(yolo_txt.encode("utf-8")), "frame_a.txt"),
                (io.BytesIO(yolo_txt.encode("utf-8")), "frame_b.txt"),
            ],
        },
        content_type="multipart/form-data",
    )
    assert up_resp.status_code == 201
    image_ids = [it["image_id"] for it in up_resp.get_json()["items"]]

    aug_resp = client.post("/api/augment/batch", json={
        "mode": "cv",
        "image_ids": image_ids,
        "augmentation_type": "rain",
        "intensity": 0.6,
        "seed": 42,
    })
    assert aug_resp.status_code == 200
    aug_data = aug_resp.get_json()
    assert aug_data["status"] == "success"
    assert aug_data["total_requested"] == 2
    assert aug_data["total_succeeded"] == 2
    assert len(aug_data["results"]) == 2
    out_ids = [r["image_id"] for r in aug_data["results"]]
    assert len(set(out_ids)) == 2
    assert all(len(r["bboxes"]) == 1 for r in aug_data["results"])

    # Verify each generated image can be fetched cleanly
    for oid in out_ids:
        img_resp = client.get(f"/api/image/{oid}")
        assert img_resp.status_code == 200

    # Verify ZIP archive export bundles both images + YOLO labels and ignores traversal paths
    zip_resp = client.post("/api/export/zip", json={
        "image_ids": [*out_ids, "../../../../windows/win.ini"],
        "include_labels": True,
    })
    assert zip_resp.status_code == 200
    assert "application/zip" in zip_resp.content_type
    with zipfile.ZipFile(io.BytesIO(zip_resp.data), "r") as zf:
        names = zf.namelist()
        for oid in out_ids:
            stem = Path(oid).stem
            assert f"images/{oid}" in names
            assert f"labels/{stem}.txt" in names
        assert len(names) == 4


def test_augment_batch_genai(client, sample_png_bytes, monkeypatch):
    """POST /api/augment/genai/batch synthesizes multiple frames and returns all outputs."""
    up_resp = client.post(
        "/api/upload/batch",
        data={
            "images": [
                (io.BytesIO(sample_png_bytes), "g1.png"),
                (io.BytesIO(sample_png_bytes), "g2.png"),
            ],
        },
        content_type="multipart/form-data",
    )
    image_ids = [it["image_id"] for it in up_resp.get_json()["items"]]

    counter = {"n": 0}

    def fake_genai(**kwargs):
        counter["n"] += 1
        idx = counter["n"]
        out_dir = Path(kwargs["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"mock_batch_genai_{idx}.png"
        arr = np.full((128, 128, 3), 120, dtype=np.uint8)
        Image.fromarray(arr).save(str(out_path))
        return GenAIResult(
            status="success",
            image=arr,
            image_path=str(out_path),
            model_name="timbrooks/instruct-pix2pix",
            provider="huggingface",
            instruction=kwargs["condition_instruction"],
            prompt_used="foggy road",
            metadata={"guidance_scale": 7.5},
            structural_audit=StructuralAuditResult(
                ssim_score=0.81,
                edge_preservation_score=0.76,
                bbox_retention_ratio=1.0,
                aggregate_structural_score=0.82,
                flagged_for_manual_review=False,
                review_reasons=[],
            ),
            execution_time_seconds=0.2,
        )

    monkeypatch.setattr("backend.app.generate_cloud_environmental_variation", fake_genai)

    resp = client.post("/api/augment/genai/batch", json={
        "image_ids": image_ids,
        "instruction": "fog",
    })
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["status"] == "success"
    assert payload["mode"] == "genai"
    assert payload["total_succeeded"] == 2
    assert len(payload["results"]) == 2
    assert all("qc_report" in r for r in payload["results"])

