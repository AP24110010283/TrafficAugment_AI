"""
TrafficAugment AI - Flask Application & REST API
Module: backend.app

Exposes production-ready RESTful API endpoints connecting:
- Deterministic CV Augmenters (Rain, Fog, Night, Exposure, Shadows)
- YOLO Bounding Box & Perspective Homography Engine
- Quality Control & Image Validation
- Dataset Management
- Cloud Generative AI Pipeline with Structural Preservation
"""

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple
import uuid
import zipfile

import cv2
from flask import Flask, jsonify, render_template, request, send_file
from flask_cors import CORS
import numpy as np
from PIL import Image
from werkzeug.utils import secure_filename

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from config import app_config, model_config
from backend.core.cv_augmenters import (
    AugmentationError,
    IntensityPreset,
    apply_rain,
    apply_fog,
    apply_night,
    apply_brightness_contrast,
    apply_shadows,
    validate_and_load_image,
)
from backend.core.bbox_handler import (
    BBox,
    BBoxError,
    load_yolo_annotations,
    save_yolo_annotations,
    apply_horizontal_flip,
    apply_rotation,
    apply_affine,
    apply_perspective,
)
from backend.core.qc_metrics import (
    QCThresholds,
    assess_image_quality,
    compute_perceptual_hash,
)
from backend.core.genai_pipeline import (
    GenAIError,
    GenAICredentialsError,
    generate_cloud_environmental_variation,
    STANDARD_INSTRUCTIONS,
)


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    """Application factory for TrafficAugment AI backend."""
    template_dir = PROJECT_ROOT / "frontend" / "templates"
    static_dir = PROJECT_ROOT / "frontend" / "static"
    app = Flask(
        __name__,
        template_folder=str(template_dir),
        static_folder=str(static_dir),
    )

    # Default Configuration
    app.config["SECRET_KEY"] = app_config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = app_config.MAX_CONTENT_LENGTH
    app.config["DATA_DIR"] = app_config.DATA_DIR
    app.config["UPLOADS_DIR"] = app_config.UPLOADS_DIR
    app.config["SYNTHETIC_DIR"] = app_config.SYNTHETIC_DIR
    app.config["ORIGINAL_IMG_DIR"] = app_config.ORIGINAL_IMG_DIR
    app.config["ORIGINAL_LBL_DIR"] = app_config.ORIGINAL_LBL_DIR
    app.config["METADATA_DIR"] = app_config.DATA_DIR / "metadata"

    if test_config:
        app.config.update(test_config)

    # Ensure runtime directories exist
    for dir_key in ["UPLOADS_DIR", "SYNTHETIC_DIR", "METADATA_DIR"]:
        Path(app.config[dir_key]).mkdir(parents=True, exist_ok=True)

    # Subdirectories within synthetic dir
    synth_base = Path(app.config["SYNTHETIC_DIR"])
    synth_subdirs = {
        "rain": synth_base / "rain",
        "fog": synth_base / "fog",
        "night": synth_base / "night",
        "perspective": synth_base / "perspective",
        "exposure": synth_base / "exposure",
        "shadows": synth_base / "shadows",
        "flip": synth_base / "flip",
        "genai": synth_base / "genai",
    }
    for sub in synth_subdirs.values():
        sub.mkdir(parents=True, exist_ok=True)

    # Enable Cross-Origin Resource Sharing (CORS) for API endpoints
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Path to persistent history file
    history_file = Path(app.config["METADATA_DIR"]) / "history.json"

    # =========================================================================
    # Safe Path Resolution Helper (Guards against Path Traversal)
    # =========================================================================
    def resolve_safe_image_path(image_id: str) -> Optional[Path]:
        """
        Safely locates an image file strictly within designated project data directories.
        Protects against directory traversal attacks (e.g. '../../etc/passwd').
        """
        if not image_id or not isinstance(image_id, str):
            return None

        # Sanitize filename by stripping directory separators
        clean_name = Path(image_id).name
        if not clean_name:
            return None

        candidate_directories = [
            Path(app.config["UPLOADS_DIR"]),
            Path(app.config["SYNTHETIC_DIR"]),
            Path(app.config["ORIGINAL_IMG_DIR"]),
            *synth_subdirs.values(),
        ]

        # 1. Check exact match
        for directory in candidate_directories:
            dir_res = directory.resolve()
            target = (directory / clean_name).resolve()
            if str(target).startswith(str(dir_res)) and target.is_file():
                return target

        # 2. Check stem match with allowed extensions
        for directory in candidate_directories:
            dir_res = directory.resolve()
            for ext in app_config.ALLOWED_IMAGE_EXTENSIONS:
                target_ext = (directory / f"{clean_name}{ext}").resolve()
                if str(target_ext).startswith(str(dir_res)) and target_ext.is_file():
                    return target_ext

        return None

    def find_companion_label_path(image_path: Path) -> Optional[Path]:
        """Looks for a companion .txt YOLO label file next to the image or in labels dir."""
        stem = image_path.stem
        # Check same directory
        same_dir_txt = image_path.parent / f"{stem}.txt"
        if same_dir_txt.is_file():
            return same_dir_txt
        # Check original labels dir
        orig_lbl_txt = Path(app.config["ORIGINAL_LBL_DIR"]) / f"{stem}.txt"
        if orig_lbl_txt.is_file():
            return orig_lbl_txt
        return None

    def log_history_entry(entry: Dict[str, Any]) -> None:
        """Appends a generation record to persistent JSON audit trail."""
        try:
            records = []
            if history_file.is_file():
                try:
                    records = json.loads(history_file.read_text(encoding="utf-8"))
                except Exception:
                    records = []
            records.insert(0, entry)
            # Keep the most recent 100 records
            records = records[:100]
            history_file.write_text(json.dumps(records, indent=2), encoding="utf-8")
        except Exception as e:
            app.logger.warning(f"Failed to record history audit: {e}")

    # =========================================================================
    # Error Handlers
    # =========================================================================
    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({"error": "Bad Request", "message": str(error)}), 400

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({"error": "Not Found", "message": str(error)}), 404

    @app.errorhandler(413)
    def request_entity_too_large(error):
        return jsonify({
            "error": "Payload Too Large",
            "message": f"File exceeds maximum allowed upload size ({app_config.MAX_CONTENT_LENGTH // (1024*1024)}MB)",
        }), 413

    @app.errorhandler(500)
    def internal_server_error(error):
        return jsonify({"error": "Internal Server Error", "message": "An unexpected server error occurred."}), 500

    # =========================================================================
    # Web UI Route: Dashboard Single Page Application
    # =========================================================================
    @app.route("/", methods=["GET"])
    def index():
        """Serves the TrafficAugment AI Dashboard single page application."""
        return render_template("index.html")

    # =========================================================================
    # Endpoint 1: Health & Engine Telemetry
    # =========================================================================
    @app.route("/api/health", methods=["GET"])
    def get_health():
        """Returns application status, version, and engine telemetry."""
        has_token = bool(
            os.environ.get("HF_TOKEN")
            or os.environ.get("HF_API_TOKEN")
            or os.environ.get("HUGGINGFACE_API_KEY")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        active_model = os.environ.get("HF_MODEL") or getattr(model_config, "DEFAULT_MODEL", "timbrooks/instruct-pix2pix")

        # Check free disk space safely
        free_gb = 0.0
        try:
            _, _, free_bytes = shutil.disk_usage(str(app.config["DATA_DIR"]))
            free_gb = round(free_bytes / (1024 ** 3), 2)
        except Exception:
            pass

        return jsonify({
            "status": "healthy",
            "app_name": app_config.APP_NAME,
            "version": app_config.VERSION,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cv_engine": {
                "status": "operational",
                "supported_augmentations": [
                    "rain", "fog", "night", "brightness",
                    "contrast", "shadows", "perspective", "horizontal_flip"
                ],
            },
            "genai_engine": {
                "status": "ready" if has_token else "unavailable_missing_token",
                "provider": "huggingface",
                "model": active_model,
                "supported_models": getattr(model_config, "SUPPORTED_MODELS", [active_model]),
                "has_api_token": has_token,
                "supported_conditions": list(STANDARD_INSTRUCTIONS.keys()),
            },
            "environment": {
                "hardware": "Intel i5 CPU / Intel Iris Xe Graphics (Zero VRAM Required)",
                "disk_free_gb": free_gb,
                "dataset": "UVH-26 Compatible",
            },
        }), 200

    # =========================================================================
    # Shared Single-Image Helpers (Reused by Single & Batch Endpoints)
    # =========================================================================
    def _ingest_single_file(file, label_file=None) -> Tuple[Dict[str, Any], int]:
        """Validates, stores, and assesses a single uploaded surveillance frame."""
        if not file or not file.filename:
            return {"error": "Bad Request", "message": "No image file provided in upload request."}, 400

        raw_name = file.filename
        suffix = Path(raw_name).suffix.lower()
        if suffix not in app_config.ALLOWED_IMAGE_EXTENSIONS:
            return {
                "error": "Unsupported Media Type",
                "message": f"Unsupported extension '{suffix}'. Allowed: {list(app_config.ALLOWED_IMAGE_EXTENSIONS)}",
                "filename": raw_name,
            }, 400

        file_bytes = file.read()
        if len(file_bytes) == 0:
            return {
                "error": "Bad Request",
                "message": "Uploaded file is empty (0 bytes).",
                "filename": raw_name,
            }, 400

        try:
            pil_img = Image.open(io.BytesIO(file_bytes))
            pil_img.verify()
            pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            img_arr = np.array(pil_img, dtype=np.uint8)
        except Exception as e:
            return {
                "error": "Unprocessable Entity",
                "message": f"Corrupted or invalid image binary: {e}",
                "filename": raw_name,
            }, 422

        h, w = img_arr.shape[:2]
        if h < 8 or w < 8:
            return {
                "error": "Bad Request",
                "message": f"Image resolution too small ({w}x{h}).",
                "filename": raw_name,
            }, 400

        unique_id = f"upload_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        clean_name = f"{unique_id}{suffix}"
        target_path = Path(app.config["UPLOADS_DIR"]) / clean_name
        pil_img.save(str(target_path))

        has_label = False
        num_boxes = 0
        boxes_data = []

        if label_file and getattr(label_file, "filename", ""):
            try:
                if hasattr(label_file, "seek"):
                    label_file.seek(0)
                label_text = label_file.read().decode("utf-8")
                bboxes = load_yolo_annotations(label_text)
                label_target = Path(app.config["UPLOADS_DIR"]) / f"{unique_id}.txt"
                save_yolo_annotations(bboxes, label_target)
                has_label = True
                num_boxes = len(bboxes)
                boxes_data = [
                    {
                        "class_id": b.class_id,
                        "x_center": b.x_center,
                        "y_center": b.y_center,
                        "width": b.width,
                        "height": b.height,
                    }
                    for b in bboxes
                ]
            except Exception as e:
                app.logger.warning(f"Failed to process companion label for {raw_name}: {e}")

        qc_report = assess_image_quality(img_arr)

        return {
            "status": "success",
            "image_id": clean_name,
            "filename": raw_name,
            "url": f"/api/image/{clean_name}",
            "width": w,
            "height": h,
            "channels": 3,
            "size_bytes": len(file_bytes),
            "has_label": has_label,
            "num_boxes": num_boxes,
            "boxes": boxes_data,
            "qc_report": qc_report.to_dict(),
        }, 201

    def _run_cv_augmentation_for_id(image_id: str, data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        """Executes deterministic CV augmentation for a single image_id."""
        img_path = resolve_safe_image_path(str(image_id))
        if not img_path:
            return {"error": "Not Found", "message": f"Image '{image_id}' not found."}, 404

        aug_type = str(data.get("augmentation_type", "")).lower().strip()
        intensity = data.get("intensity", 0.5)
        seed = data.get("seed")
        seed = int(seed) if seed is not None and str(seed).isdigit() else None

        try:
            img_rgb = validate_and_load_image(img_path)
        except Exception as e:
            return {"error": "Unprocessable Entity", "message": f"Cannot load image: {e}"}, 422

        lbl_path = find_companion_label_path(img_path)
        original_bboxes: List[BBox] = []
        if lbl_path:
            try:
                original_bboxes = load_yolo_annotations(lbl_path)
            except Exception:
                original_bboxes = []

        augmented_img: Optional[np.ndarray] = None
        output_bboxes: List[BBox] = original_bboxes
        rejected_boxes_data: List[Dict[str, Any]] = []
        category_dir = synth_subdirs.get(aug_type, synth_base)

        try:
            if aug_type == "rain":
                angle = float(data.get("angle", -18.0))
                augmented_img = apply_rain(img_rgb, intensity=intensity, angle=angle, seed=seed)
                category_dir = synth_subdirs["rain"]

            elif aug_type == "fog":
                augmented_img = apply_fog(img_rgb, intensity=intensity, seed=seed)
                category_dir = synth_subdirs["fog"]

            elif aug_type == "night":
                preserve_lights = str(data.get("preserve_highlights", "true")).lower() in ("true", "1")
                augmented_img = apply_night(img_rgb, intensity=intensity, preserve_highlights=preserve_lights, seed=seed)
                category_dir = synth_subdirs["night"]

            elif aug_type in ("brightness", "contrast", "exposure"):
                brightness = float(data.get("brightness", 0.0))
                contrast = float(data.get("contrast", 1.0))
                gamma = float(data.get("gamma", 1.0))
                augmented_img = apply_brightness_contrast(img_rgb, brightness=brightness, contrast=contrast, gamma=gamma)
                category_dir = synth_subdirs["exposure"]

            elif aug_type in ("shadow", "shadows"):
                shadow_type = str(data.get("shadow_type", "polygon")).lower()
                augmented_img = apply_shadows(img_rgb, intensity=intensity, shadow_type=shadow_type, seed=seed)
                category_dir = synth_subdirs["shadows"]

            elif aug_type in ("perspective", "homography"):
                tilt = float(data.get("tilt_factor", 0.3))
                pan = float(data.get("pan_factor", 0.0))
                res = apply_perspective(img_rgb, bboxes=original_bboxes, tilt_factor=tilt, pan_factor=pan)
                augmented_img = res.image
                output_bboxes = res.bboxes
                rejected_boxes_data = [
                    {"class_id": r.bbox.class_id, "reason": r.reason, "visibility": r.visibility}
                    for r in res.rejected_bboxes
                ]
                category_dir = synth_subdirs["perspective"]

            elif aug_type in ("flip", "horizontal_flip"):
                res = apply_horizontal_flip(img_rgb, bboxes=original_bboxes)
                augmented_img = res.image
                output_bboxes = res.bboxes
                category_dir = synth_subdirs["flip"]

            else:
                return {
                    "error": "Bad Request",
                    "message": (
                        f"Unsupported augmentation_type '{aug_type}'. Supported: "
                        "rain, fog, night, brightness, contrast, shadows, perspective, horizontal_flip"
                    ),
                }, 400

        except (AugmentationError, BBoxError, ValueError) as e:
            return {"error": "Unprocessable Entity", "message": str(e)}, 422
        except Exception as e:
            return {"error": "Internal Server Error", "message": f"Transformation failed: {e}"}, 500

        category_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        gen_id = f"cv_{aug_type}_{timestamp_str}_{uuid.uuid4().hex[:6]}"
        out_filename = f"{gen_id}.png"
        out_img_path = category_dir / out_filename
        Image.fromarray(augmented_img).save(str(out_img_path), format="PNG")

        if output_bboxes:
            out_lbl_path = category_dir / f"{gen_id}.txt"
            save_yolo_annotations(output_bboxes, out_lbl_path)

        qc_report = assess_image_quality(augmented_img)

        history_entry = {
            "id": gen_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "classical_cv",
            "augmentation": aug_type,
            "source_image_id": image_id,
            "output_image_id": out_filename,
            "url": f"/api/image/{out_filename}",
            "qc_passed": qc_report.overall_passed,
            "num_bboxes": len(output_bboxes),
        }
        log_history_entry(history_entry)

        return {
            "status": "success",
            "source_image_id": image_id,
            "image_id": out_filename,
            "url": f"/api/image/{out_filename}",
            "augmentation_type": aug_type,
            "qc_report": qc_report.to_dict(),
            "bboxes": [
                {
                    "class_id": b.class_id,
                    "x_center": b.x_center,
                    "y_center": b.y_center,
                    "width": b.width,
                    "height": b.height,
                }
                for b in output_bboxes
            ],
            "rejected_bboxes": rejected_boxes_data,
        }, 200

    def _run_genai_augmentation_for_id(image_id: str, data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        """Executes cloud/fallback Generative AI variation for a single image_id."""
        img_path = resolve_safe_image_path(str(image_id))
        if not img_path:
            return {"error": "Not Found", "message": f"Image '{image_id}' not found."}, 404

        instruction = str(data.get("instruction", "rain")).strip()
        model = str(data.get("model", "")).strip() or None
        fallback = str(data.get("fallback", "true")).lower() in ("true", "1")
        guidance_scale = float(data.get("guidance_scale", 7.5))
        image_guidance_scale = float(data.get("image_guidance_scale", 1.5))
        timeout = float(data.get("timeout", 30.0))

        lbl_path = find_companion_label_path(img_path)
        original_bboxes: Optional[List[BBox]] = None
        if lbl_path:
            try:
                original_bboxes = load_yolo_annotations(lbl_path)
            except Exception:
                original_bboxes = None

        gen_result = generate_cloud_environmental_variation(
            image=img_path,
            condition_instruction=instruction,
            bboxes=original_bboxes,
            model_name=model,
            guidance_scale=guidance_scale,
            image_guidance_scale=image_guidance_scale,
            timeout=timeout,
            output_dir=synth_subdirs["genai"],
            enable_fallback=fallback,
        )

        if gen_result.status == "success" and gen_result.image_path:
            saved_name = Path(gen_result.image_path).name
            history_entry = {
                "id": Path(saved_name).stem,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "type": "generative_ai",
                "model": gen_result.model_name,
                "provider": gen_result.provider,
                "instruction": instruction,
                "source_image_id": image_id,
                "output_image_id": saved_name,
                "url": f"/api/image/{saved_name}",
                "structural_score": (
                    gen_result.structural_audit.aggregate_structural_score
                    if gen_result.structural_audit else None
                ),
                "flagged_for_review": (
                    gen_result.structural_audit.flagged_for_manual_review
                    if gen_result.structural_audit else False
                ),
            }
            log_history_entry(history_entry)

        resp_dict = gen_result.to_dict()
        resp_dict["source_image_id"] = image_id
        if gen_result.image_path:
            img_filename = Path(gen_result.image_path).name
            resp_dict["url"] = f"/api/image/{img_filename}"
            resp_dict["image_id"] = img_filename

        if gen_result.status == "success" and gen_result.image is not None:
            qc_report = assess_image_quality(gen_result.image)
            resp_dict["qc_report"] = qc_report.to_dict()

            if original_bboxes and (
                gen_result.structural_audit is None
                or not gen_result.structural_audit.flagged_for_manual_review
            ):
                if gen_result.image_path:
                    lbl_out = Path(gen_result.image_path).with_suffix(".txt")
                    if lbl_out.parent.exists():
                        save_yolo_annotations(original_bboxes, lbl_out)
                resp_dict["bboxes"] = [
                    {
                        "class_id": b.class_id,
                        "x_center": b.x_center,
                        "y_center": b.y_center,
                        "width": b.width,
                        "height": b.height,
                    }
                    for b in original_bboxes
                ]

        return resp_dict, 200

    # =========================================================================
    # Endpoint 2: Image & Annotation Upload (Single + Batch)
    # =========================================================================
    @app.route("/api/upload", methods=["POST"])
    def upload_image():
        """
        Accepts multipart/form-data upload of a surveillance image and optional YOLO annotation.
        Validates image binary content, saves with safe UUID prefix, and runs QC preview.
        """
        file = request.files.get("image") or request.files.get("file")
        label_file = request.files.get("label") or request.files.get("annotation")
        payload, status_code = _ingest_single_file(file, label_file)
        return jsonify(payload), status_code

    @app.route("/api/upload/batch", methods=["POST"])
    def upload_images_batch():
        """
        Accepts multipart/form-data upload of multiple surveillance images and optional YOLO labels.
        Labels can be attached under 'labels'/'label' or mixed alongside images and are paired by filename stem.
        """
        raw_images = (
            request.files.getlist("images")
            or request.files.getlist("image")
            or request.files.getlist("files")
            or request.files.getlist("file")
        )
        raw_labels = (
            request.files.getlist("labels")
            or request.files.getlist("label")
            or request.files.getlist("annotations")
        )

        # Allow dropping .txt annotations directly alongside images in the multi-file input
        image_files = []
        label_map: Dict[str, Any] = {}
        for lf in raw_labels:
            if lf and lf.filename:
                label_map[Path(lf.filename).stem] = lf

        for f in raw_images:
            if not f or not f.filename:
                continue
            if Path(f.filename).suffix.lower() == ".txt":
                label_map[Path(f.filename).stem] = f
            else:
                image_files.append(f)

        if not image_files:
            return jsonify({"error": "Bad Request", "message": "No image files provided in batch upload."}), 400

        items: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []

        for img_file in image_files:
            stem = Path(img_file.filename).stem
            matched_lbl = label_map.get(stem)
            if not matched_lbl and len(image_files) == 1 and len(label_map) == 1:
                matched_lbl = next(iter(label_map.values()))
            res, code = _ingest_single_file(img_file, matched_lbl)
            if code == 201:
                items.append(res)
            else:
                errors.append(res)

        if not items:
            return jsonify({
                "status": "failed",
                "total_uploaded": 0,
                "failed_count": len(errors),
                "items": [],
                "errors": errors,
                "message": errors[0].get("message", "All uploaded files failed validation."),
            }), 422

        return jsonify({
            "status": "success",
            "total_uploaded": len(items),
            "failed_count": len(errors),
            "items": items,
            "errors": errors,
        }), 201

    # =========================================================================
    # Endpoint 3: Deterministic CV Augmentation (Single)
    # =========================================================================
    @app.route("/api/augment", methods=["POST"])
    @app.route("/api/augment/cv", methods=["POST"])
    def augment_image():
        """
        Executes deterministic CV augmentation (rain, fog, night, exposure, shadows, perspective, flip).
        Runs QC verification and updates companion YOLO annotations where applicable.
        """
        data = request.get_json(silent=True) or request.form.to_dict()
        if not data:
            return jsonify({"error": "Bad Request", "message": "Request body must be valid JSON."}), 400

        image_id = data.get("image_id")
        if not image_id:
            return jsonify({"error": "Bad Request", "message": "Missing required parameter 'image_id'."}), 400

        payload, status_code = _run_cv_augmentation_for_id(str(image_id), data)
        return jsonify(payload), status_code

    # =========================================================================
    # Endpoint 4: Cloud Generative AI Augmentation (Single)
    # =========================================================================
    @app.route("/api/augment/genai", methods=["POST"])
    def augment_genai():
        """
        Executes cloud-based image-to-image synthesis using InstructPix2Pix with structural auditing.
        Gracefully reports status if API credentials are missing.
        """
        data = request.get_json(silent=True) or request.form.to_dict()
        if not data:
            return jsonify({"error": "Bad Request", "message": "Request body must be valid JSON."}), 400

        image_id = data.get("image_id")
        if not image_id:
            return jsonify({"error": "Bad Request", "message": "Missing required parameter 'image_id'."}), 400

        payload, status_code = _run_genai_augmentation_for_id(str(image_id), data)
        return jsonify(payload), status_code

    # =========================================================================
    # Endpoint 4B: Batch Augmentation (CV & GenAI Multi-Image Pipeline)
    # =========================================================================
    @app.route("/api/augment/batch", methods=["POST"])
    @app.route("/api/augment/cv/batch", methods=["POST"])
    @app.route("/api/augment/genai/batch", methods=["POST"])
    def augment_images_batch():
        """
        Executes CV or GenAI augmentation across a list of uploaded image_ids and returns
        all augmented images, QC reports, structural audits, and transformed YOLO bboxes.
        """
        data = request.get_json(silent=True)
        if not data or not isinstance(data, dict):
            return jsonify({"error": "Bad Request", "message": "Request body must be valid JSON."}), 400

        image_ids = data.get("image_ids")
        if not isinstance(image_ids, list) or len(image_ids) == 0:
            return jsonify({"error": "Bad Request", "message": "Missing non-empty 'image_ids' list."}), 400

        if request.path.endswith("/genai/batch"):
            mode = "genai"
        elif request.path.endswith("/cv/batch"):
            mode = "cv"
        else:
            mode = str(data.get("mode", "cv")).lower().strip()

        base_seed = data.get("seed")
        has_seed = base_seed is not None and str(base_seed).lstrip("-").isdigit()

        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []

        for idx, img_id in enumerate(image_ids):
            item_params = dict(data)
            if has_seed:
                item_params["seed"] = int(base_seed) + idx

            if mode == "genai":
                res, code = _run_genai_augmentation_for_id(str(img_id), item_params)
            else:
                res, code = _run_cv_augmentation_for_id(str(img_id), item_params)

            if code == 200 and res.get("status") == "success":
                results.append(res)
            else:
                errors.append({
                    "image_id": img_id,
                    "status": res.get("status", "failed"),
                    "message": res.get("error_message") or res.get("message", "Augmentation failed."),
                })

        if not results:
            first_msg = errors[0].get("message", "Batch augmentation failed.") if errors else "No results produced."
            status_label = errors[0].get("status", "failed") if errors else "failed"
            return jsonify({
                "status": status_label,
                "mode": mode,
                "total_requested": len(image_ids),
                "total_succeeded": 0,
                "failed_count": len(errors),
                "results": [],
                "errors": errors,
                "error_message": first_msg,
                "message": first_msg,
            }), (200 if status_label == "unavailable" else 422)

        return jsonify({
            "status": "success",
            "mode": mode,
            "total_requested": len(image_ids),
            "total_succeeded": len(results),
            "failed_count": len(errors),
            "results": results,
            "errors": errors,
        }), 200

    # =========================================================================
    # Endpoint 4C: Batch ZIP Export (Images + Companion YOLO Annotations)
    # =========================================================================
    @app.route("/api/export/zip", methods=["POST"])
    def export_batch_zip():
        """Packages multiple augmented image IDs and companion YOLO labels into a ZIP archive."""
        data = request.get_json(silent=True)
        if not data or not isinstance(data.get("image_ids"), list) or len(data["image_ids"]) == 0:
            return jsonify({"error": "Bad Request", "message": "Missing non-empty 'image_ids' list."}), 400

        include_labels = bool(data.get("include_labels", True))
        zip_buf = io.BytesIO()
        added_count = 0

        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            seen_names = set()
            for raw_id in data["image_ids"]:
                resolved = resolve_safe_image_path(str(raw_id))
                if not resolved:
                    continue
                arc_name = resolved.name
                if arc_name in seen_names:
                    arc_name = f"{resolved.stem}_{added_count}{resolved.suffix}"
                seen_names.add(arc_name)
                zf.write(resolved, arcname=f"images/{arc_name}")
                added_count += 1

                if include_labels:
                    lbl = find_companion_label_path(resolved)
                    if lbl:
                        zf.write(lbl, arcname=f"labels/{Path(arc_name).stem}.txt")

        if added_count == 0:
            return jsonify({"error": "Not Found", "message": "None of the requested images could be found."}), 404

        zip_buf.seek(0)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        return send_file(
            zip_buf,
            mimetype="application/zip",
            as_attachment=True,
            download_name=f"trafficaugment_batch_{ts}.zip",
        )

    # =========================================================================
    # Endpoint 5: Safe Image Retrieval
    # =========================================================================
    @app.route("/api/image/<path:image_id>", methods=["GET"])
    def get_image(image_id: str):
        """Safely retrieves an uploaded or generated image file."""
        resolved = resolve_safe_image_path(image_id)
        if not resolved:
            return jsonify({"error": "Not Found", "message": f"Image '{image_id}' not found."}), 404

        suffix = resolved.suffix.lower()
        mime_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".bmp": "image/bmp",
            ".webp": "image/webp",
        }
        mimetype = mime_map.get(suffix, "application/octet-stream")
        return send_file(resolved, mimetype=mimetype)

    # =========================================================================
    # Endpoint 6: Generation History
    # =========================================================================
    @app.route("/api/history", methods=["GET"])
    def get_history():
        """Returns recent generation records and audit metadata."""
        limit = request.args.get("limit", 50)
        try:
            limit = max(1, min(100, int(limit)))
        except ValueError:
            limit = 50

        records = []
        if history_file.is_file():
            try:
                records = json.loads(history_file.read_text(encoding="utf-8"))
            except Exception:
                records = []

        return jsonify({
            "status": "success",
            "total_records": len(records),
            "limit": limit,
            "records": records[:limit],
        }), 200

    return app


# Application instance for execution via WSGI / development servers
app = create_app()


if __name__ == "__main__":
    print(f"Starting {app_config.APP_NAME} on port {app_config.PORT}...")
    app.run(host="0.0.0.0", port=app_config.PORT, debug=app_config.DEBUG)
