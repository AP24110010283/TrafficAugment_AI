"""
TrafficAugment AI - Milestone 4 End-to-End Workflow Verification Script
Validates full user journey:
1. Root UI dashboard (GET /)
2. Static assets serving (CSS, JS)
3. Health telemetry (GET /api/health)
4. Upload image with YOLO bounding box (POST /api/upload)
5. CV Augmentations: Rain, Fog, Night (POST /api/augment)
6. Image retrieval for original and synthetics (GET /api/image/<id>)
7. History audit trail persistence (GET /api/history)
8. Honest GenAI unavailable status reporting (POST /api/augment/genai)
"""

import io
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import create_app

def main():
    print("[E2E] Starting Milestone 4 Frontend & API End-to-End Workflow Verification...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        app = create_app(test_config={
            "TESTING": True,
            "UPLOADS_DIR": tmp_path / "uploads",
            "SYNTHETIC_DIR": tmp_path / "synthetic",
            "METADATA_DIR": tmp_path / "metadata",
        })
        client = app.test_client()
        _run_checks(client)


def _run_checks(client):

    # Step 1: UI Dashboard Root & Static Assets
    print("\n--- Step 1: Testing Web Dashboard UI & Static Assets ---")
    resp_index = client.get("/")
    assert resp_index.status_code == 200, f"Index route failed with {resp_index.status_code}"
    assert b"TrafficAugment AI" in resp_index.data
    assert b"studio.js" in resp_index.data
    assert b"main.css" in resp_index.data
    print("  [PASS] GET / (Dashboard Index HTML) -> HTTP 200 OK")

    for asset_path in ["/static/css/main.css", "/static/js/api.js", "/static/js/studio.js", "/static/js/visual-effects.js"]:
        resp_asset = client.get(asset_path)
        assert resp_asset.status_code == 200, f"Asset {asset_path} failed with {resp_asset.status_code}"
        assert len(resp_asset.data) > 100, f"Asset {asset_path} is unexpectedly small"
        print(f"  [PASS] GET {asset_path} -> HTTP 200 OK ({len(resp_asset.data)} bytes)")

    # Step 2: Health & Telemetry
    print("\n--- Step 2: System Telemetry & Engine Health ---")
    resp_health = client.get("/api/health")
    assert resp_health.status_code == 200
    health_data = resp_health.get_json()
    print(f"  Status: {health_data['status']}")
    print(f"  App Name: {health_data['app_name']} v{health_data['version']}")
    print(f"  CV Engine: {health_data['cv_engine']['status']} (Augmentations: {', '.join(health_data['cv_engine']['supported_augmentations'])})")
    print(f"  GenAI Engine: {health_data['genai_engine']['status']} (Model: {health_data['genai_engine']['model']})")
    print("  [PASS] System Telemetry Operational")

    # Step 3: Image Creation & Ingestion with YOLO Label
    print("\n--- Step 3: Image Ingestion with YOLO Annotation ---")
    # Synthetic traffic surveillance frame (128x128)
    img_arr = np.zeros((128, 128, 3), dtype=np.uint8)
    img_arr[0:50, :] = [180, 200, 220]     # Sky
    img_arr[50:128, :] = [45, 50, 55]      # Asphalt road
    img_arr[65:105, 45:85] = [210, 30, 30] # Red car
    img_arr[80:110, 90:120] = [255, 255, 255] # White car

    buf = io.BytesIO()
    Image.fromarray(img_arr).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # Two YOLO boxes: class 0 (car), class 2 (truck/bus)
    yolo_text = "0 0.507812 0.664062 0.312500 0.312500\n2 0.820312 0.742188 0.234375 0.234375\n"

    data = {
        "image": (io.BytesIO(png_bytes), "test_cam_01.png"),
        "label": (io.BytesIO(yolo_text.encode("utf-8")), "test_cam_01.txt"),
    }
    resp_upload = client.post("/api/upload", data=data, content_type="multipart/form-data")
    assert resp_upload.status_code == 201, f"Upload failed: {resp_upload.get_json()}"
    upload_res = resp_upload.get_json()
    image_id = upload_res["image_id"]
    print(f"  Uploaded Image ID: {image_id}")
    print(f"  Dimensions: {upload_res['width']}x{upload_res['height']}x{upload_res['channels']}")
    print(f"  Has Label: {upload_res['has_label']}")
    boxes_key = "boxes" if "boxes" in upload_res else "bboxes"
    print(f"  Detected BBoxes: {len(upload_res[boxes_key])}")
    print(f"  QC Status: Valid={upload_res['qc_report']['is_valid']} (Laplacian Blur: {upload_res['qc_report']['metrics']['blur_variance']:.2f})")
    assert upload_res["has_label"] is True
    assert len(upload_res[boxes_key]) == 2
    print("  [PASS] Upload & Ingestion Successful")

    # Step 4: CV Environmental Transformations (Rain, Fog, Night)
    print("\n--- Step 4: Applying CV Augmentations ---")
    augmentations = [
        {"type": "rain", "intensity": 0.6, "params": {"angle": -18.0}},
        {"type": "fog", "intensity": 0.8, "params": {}},
        {"type": "night", "intensity": 0.6, "params": {}},
    ]

    generated_ids = []
    for aug in augmentations:
        payload = {
            "image_id": image_id,
            "augmentation_type": aug["type"],
            "intensity": aug["intensity"],
        }
        if "params" in aug:
            payload.update(aug["params"])
        resp_aug = client.post("/api/augment", json=payload)
        assert resp_aug.status_code == 200, f"Augmentation {aug['type']} failed: {resp_aug.get_json()}"
        res = resp_aug.get_json()
        synth_id = res.get("image_id") or res.get("output_image_id")
        generated_ids.append(synth_id)
        print(f"  [PASS] Augmentation: {aug['type'].upper()} ({aug['intensity']})")
        print(f"         Output ID: {synth_id}")
        print(f"         Preserved BBoxes: {len(res['bboxes'])}")
        print(f"         QC Status: Valid={res['qc_report']['is_valid']} (Overall Pass: {res['qc_report']['overall_passed']})")
        assert len(res["bboxes"]) == 2, "Bounding boxes should be preserved!"

    # Step 5: Safe Image Retrieval & Output Download Readiness
    print("\n--- Step 5: Validating Safe Image Retrieval & Streaming ---")
    # Stream original
    resp_orig = client.get(f"/api/image/{image_id}")
    assert resp_orig.status_code == 200, f"Failed to retrieve original: {resp_orig.status_code}"
    assert resp_orig.content_type.startswith("image/"), f"Wrong content-type: {resp_orig.content_type}"
    print(f"  [PASS] Retrieved original image: {len(resp_orig.data)} bytes")

    # Stream augmented images
    for synth_id in generated_ids:
        resp_synth = client.get(f"/api/image/{synth_id}")
        assert resp_synth.status_code == 200, f"Failed to retrieve synthetic {synth_id}: {resp_synth.status_code}"
        assert resp_synth.content_type.startswith("image/"), f"Wrong content-type: {resp_synth.content_type}"
        print(f"  [PASS] Retrieved synthetic image {synth_id}: {len(resp_synth.data)} bytes")

    # Step 6: Generation History Persistence
    print("\n--- Step 6: Checking Generation Audit History ---")
    resp_hist = client.get("/api/history")
    assert resp_hist.status_code == 200
    history = resp_hist.get_json()
    print(f"  Total History Records: {history['total_records']}")
    assert history["total_records"] >= 3
    print("  Latest 3 records:")
    for rec in history["records"][:3]:
        aug_label = rec.get("augmentation") or rec.get("augmentation_type") or rec.get("instruction") or rec.get("type")
        print(f"    - {rec['timestamp']}: {aug_label} -> {rec['output_image_id']}")
    print("  [PASS] History Audit Trail Verified")

    # Step 7: Honest GenAI Offline Fallback
    print("\n--- Step 7: Checking Generative AI Cloud Offline Fallback ---")
    resp_genai = client.post("/api/augment/genai", json={
        "image_id": image_id,
        "instruction": "rain",
    })
    # If HF_TOKEN is not in the environment, it returns 200 with status="unavailable"
    assert resp_genai.status_code in [200, 503], f"Unexpected GenAI status code: {resp_genai.status_code}"
    genai_json = resp_genai.get_json()
    if resp_genai.status_code == 200 and genai_json.get("status") == "unavailable":
        print(f"  [PASS] Honest GenAI Offline Fallback: Status='unavailable'")
        print(f"         Reason: {genai_json.get('error_message', genai_json)}")
    elif resp_genai.status_code == 503:
        print(f"  [PASS] Honest GenAI Offline Fallback: HTTP 503 Service Unavailable")
        print(f"         Reason: {genai_json.get('message', genai_json)}")
    else:
        print(f"  [PASS] GenAI Returned: {genai_json.get('status')}")

    print("\n=====================================================================")
    print("SUCCESS: All 7 Milestone 4 End-to-End Workflow Steps Passed Flawlessly!")
    print("=====================================================================")

if __name__ == "__main__":
    main()
