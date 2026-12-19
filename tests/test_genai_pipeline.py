"""
TrafficAugment AI - Unit Tests for Cloud Generative AI Pipeline
Module: tests.test_genai_pipeline

Tests error handling, mock responses, credential safety, and structural preservation
without consuming external cloud API quotas.
"""

import io
import json
import os
import sys
from pathlib import Path
import pytest
import numpy as np
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.genai_pipeline import (
    GenAIError,
    GenAICredentialsError,
    GenAIRateLimitError,
    GenAITimeoutError,
    GenAIUnavailableError,
    BaseGenAIClient,
    HuggingFaceInstructPix2PixClient,
    StructuralAuditResult,
    GenAIResult,
    STANDARD_INSTRUCTIONS,
    audit_structural_preservation,
    generate_cloud_environmental_variation,
)
from backend.core.bbox_handler import BBox


# ============================================================================
# Mock Clients for Testing
# ============================================================================

class MockSuccessGenAIClient(BaseGenAIClient):
    """Simulates a successful cloud image-to-image response."""
    def __init__(self, mode: str = "realistic_weather"):
        self.mode = mode

    def get_provider_name(self) -> str:
        return "mock_cloud_provider"

    def get_model_name(self) -> str:
        return "mock/instruct-pix2pix"

    def edit_image(
        self,
        image_bytes: bytes,
        prompt: str,
        guidance_scale: float = 7.5,
        image_guidance_scale: float = 1.5,
        timeout: float = 30.0,
    ) -> bytes:
        # Load input image
        in_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        arr = np.array(in_pil, dtype=np.uint8)

        if self.mode == "realistic_weather":
            # Simulate realistic environmental edit (slightly darker road, wet reflection)
            edited = arr.copy()
            edited[70:, :] = (edited[70:, :].astype(float) * 0.85).astype(np.uint8)
        elif self.mode == "severe_distortion":
            # Simulate catastrophic distortion (solid blank/inverted noise)
            edited = np.full_like(arr, 240)
        else:
            edited = arr.copy()

        buf = io.BytesIO()
        Image.fromarray(edited).save(buf, format="PNG")
        return buf.getvalue()


class MockFailingGenAIClient(BaseGenAIClient):
    """Simulates various cloud API failure modes."""
    def __init__(self, failure_type: str):
        self.failure_type = failure_type

    def get_provider_name(self) -> str:
        return "mock_failing_provider"

    def get_model_name(self) -> str:
        return "mock/failing-model"

    def edit_image(
        self,
        image_bytes: bytes,
        prompt: str,
        guidance_scale: float = 7.5,
        image_guidance_scale: float = 1.5,
        timeout: float = 30.0,
    ) -> bytes:
        if self.failure_type == "credentials":
            raise GenAICredentialsError("Invalid or missing API key.")
        elif self.failure_type == "rate_limit":
            raise GenAIRateLimitError("Hugging Face API rate limit reached (HTTP 429).")
        elif self.failure_type == "timeout":
            raise GenAITimeoutError("Inference request timed out (30s).")
        elif self.failure_type == "unavailable":
            raise GenAIUnavailableError("Model is currently loading on server (HTTP 503).")
        elif self.failure_type == "corrupt_bytes":
            return b"THIS_IS_NOT_AN_IMAGE_BINARY"
        else:
            raise GenAIError(f"Simulated generic failure: {self.failure_type}")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def synthetic_traffic_frame():
    """Creates a 200x200 synthetic highway scene with 2 vehicle bounding boxes."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[0:60, :] = [180, 200, 220]      # Sky
    img[60:200, :] = [50, 50, 55]       # Road
    img[60:200, 98:102] = [230, 200, 30] # Lane line
    img[100:140, 40:80] = [200, 40, 40]  # Red car
    img[130:170, 120:160] = [30, 80, 190] # Blue car

    # YOLO BBoxes
    b0 = BBox(class_id=0, x_center=0.30, y_center=0.60, width=0.20, height=0.20)
    b1 = BBox(class_id=0, x_center=0.70, y_center=0.75, width=0.20, height=0.20)

    return img, [b0, b1]


# ============================================================================
# 1. Credential & Auth Safety Tests
# ============================================================================

def test_missing_credentials_raises_cleanly(synthetic_traffic_frame, monkeypatch):
    """Ensure missing API tokens return status='unavailable' with descriptive instructions."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    img, _ = synthetic_traffic_frame
    client = HuggingFaceInstructPix2PixClient(api_token=None)

    result = generate_cloud_environmental_variation(
        image=img,
        condition_instruction="rain",
        client=client,
    )

    assert result.status == "unavailable"
    assert "Credentials error" in result.error_message
    assert result.image is None


def test_token_masking_security():
    """Verify that private API tokens are never exposed in string outputs."""
    raw_token = "hf_secret_token_1234567890abcdef"
    client = HuggingFaceInstructPix2PixClient(api_token=raw_token)
    masked = client._mask_token()

    assert raw_token not in masked
    assert masked.startswith("hf_")
    assert masked.endswith("def")
    assert "****" in masked


# ============================================================================
# 2. Input Validation Tests
# ============================================================================

def test_invalid_image_input():
    """Corrupted or non-existent image paths fail gracefully."""
    result = generate_cloud_environmental_variation(
        image="non_existent_highway_frame_9999.png",
        condition_instruction="rain",
    )
    assert result.status == "failed"
    assert "Invalid input image" in result.error_message
    assert result.image is None


# ============================================================================
# 3. Successful Generation & Structural Preservation Tests
# ============================================================================

def test_successful_mocked_generation(synthetic_traffic_frame):
    """Verify end-to-end execution of a successful generative edit."""
    img, bboxes = synthetic_traffic_frame
    client = MockSuccessGenAIClient(mode="realistic_weather")

    result = generate_cloud_environmental_variation(
        image=img,
        condition_instruction="rain",
        bboxes=bboxes,
        client=client,
    )

    assert result.status == "success"
    assert result.image is not None
    assert result.image.shape == img.shape
    assert result.image.dtype == np.uint8
    assert result.execution_time_seconds > 0.0

    # Structural audit checks
    assert result.structural_audit is not None
    assert result.structural_audit.ssim_score > 0.60
    assert result.structural_audit.edge_preservation_score > 0.50
    assert result.structural_audit.flagged_for_manual_review is False


def test_output_saving_and_sidecar_metadata(synthetic_traffic_frame, tmp_path):
    """Ensure generated variations and sidecar JSON metadata are written to disk."""
    img, _ = synthetic_traffic_frame
    client = MockSuccessGenAIClient(mode="realistic_weather")
    out_dir = tmp_path / "genai_exports"

    result = generate_cloud_environmental_variation(
        image=img,
        condition_instruction="fog",
        client=client,
        output_dir=out_dir,
    )

    assert result.status == "success"
    assert result.image_path is not None
    assert Path(result.image_path).is_file()

    # Verify sidecar audit JSON exists
    json_files = list(out_dir.glob("*.json"))
    assert len(json_files) == 1
    meta_content = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert meta_content["instruction"] == "fog"
    assert "structural_audit" in meta_content


def test_structural_audit_flags_severe_distortion(synthetic_traffic_frame):
    """
    CRITICAL SAFETY TEST:
    A generative model that obliterates vehicles and road geometry must be
    detected and flagged for manual human review!
    """
    img, bboxes = synthetic_traffic_frame
    client = MockSuccessGenAIClient(mode="severe_distortion")

    result = generate_cloud_environmental_variation(
        image=img,
        condition_instruction="night",
        bboxes=bboxes,
        client=client,
    )

    assert result.status == "success"
    assert result.structural_audit is not None
    assert result.structural_audit.flagged_for_manual_review is True
    assert len(result.structural_audit.review_reasons) > 0


# ============================================================================
# 4. API Error Handling Tests
# ============================================================================

def test_api_rate_limit_handling(synthetic_traffic_frame):
    """HTTP 429 rate limit is captured and reported cleanly."""
    img, _ = synthetic_traffic_frame
    client = MockFailingGenAIClient("rate_limit")

    result = generate_cloud_environmental_variation(
        image=img,
        condition_instruction="rain",
        client=client,
    )
    assert result.status == "failed"
    assert "rate limit" in result.error_message.lower()


def test_api_timeout_handling(synthetic_traffic_frame):
    """Network timeouts are caught and reported cleanly."""
    img, _ = synthetic_traffic_frame
    client = MockFailingGenAIClient("timeout")

    result = generate_cloud_environmental_variation(
        image=img,
        condition_instruction="fog",
        client=client,
    )
    assert result.status == "failed"
    assert "timed out" in result.error_message.lower()


def test_api_unavailable_handling(synthetic_traffic_frame):
    """HTTP 503 model-loading state is captured gracefully."""
    img, _ = synthetic_traffic_frame
    client = MockFailingGenAIClient("unavailable")

    result = generate_cloud_environmental_variation(
        image=img,
        condition_instruction="night",
        client=client,
    )
    assert result.status == "failed"
    assert "currently loading" in result.error_message.lower()


def test_corrupted_response_bytes(synthetic_traffic_frame):
    """Non-image garbage returned from remote endpoint is caught safely."""
    img, _ = synthetic_traffic_frame
    client = MockFailingGenAIClient("corrupt_bytes")

    result = generate_cloud_environmental_variation(
        image=img,
        condition_instruction="snow",
        client=client,
    )
    assert result.status == "failed"
    assert "Failed to decode returned image" in result.error_message


# ============================================================================
# 5. Standard Prompts Mapping Test
# ============================================================================

def test_standard_prompts_dictionary():
    """Verify built-in environmental prompt dictionary."""
    for key in ["rain", "fog", "night", "shadow", "snow"]:
        assert key in STANDARD_INSTRUCTIONS
        assert len(STANDARD_INSTRUCTIONS[key]) > 20
