# TrafficAugment AI — Traffic Surveillance Augmentation & Robustness Platform

**TrafficAugment AI** is a specialized, production-ready computer vision data augmentation and evaluation platform designed for intelligent traffic surveillance systems (such as the UVH-26 dataset). It bridges the gap between clean daytime highway imagery and challenging real-world operating environments (monsoon rain, dense fog, night darkness, lens glare, cast shadows, and camera pitch/elevation variations).

---

## 1. Project Overview

Deep learning vehicle detection and traffic violation monitoring models frequently suffer performance degradation when deployed under adverse weather conditions, camera vantage changes, or low-light scenarios. 

TrafficAugment AI solves this with:
- **Physically-grounded deterministic augmentations** (Rain streaks, Koschmieder atmospheric fog, night illumination attenuation with highlight retention, shadow simulation).
- **Projective homography and 2D affine warping** with mathematical bounding box corner transformation and visibility gating.
- **Automated Quality Control (QC) gating** (Laplacian blur sharpness, RMS contrast, luminance bounds, perceptual hashing for deduplication).
- **Cloud Generative AI augmentation** (InstructPix2Pix text-guided environmental editing) with structural preservation auditing (SSIM, Canny Edge Dice score, bounding box retention).
- **Interactive Web Studio** for real-time before/after comparison via split sliders, side-by-side inspection, synchronized bounding box overlays, and persistent audit logging.

---

## 2. Key Features

### 🌧️ Deterministic Computer Vision Engine (Offline, CPU-Friendly)
- **Directional Rain Simulation:** Procedural raindrop velocity vectors, directional motion blur, and wet road mist softening.
- **Koschmieder Atmospheric Scattering Fog:** Depth-attenuated exponential transmission model reflecting highway horizon perspective.
- **Physically-Plausible Night Transformation:** Non-linear gamma curve attenuation, Purkinje blue shadow cast, CMOS sensor noise, and selective headlight/taillight preservation.
- **Exposure & Illumination:** Parametric linear contrast gain, additive luminance bias, and non-linear gamma curves.
- **Cast Shadows:** Polygonal gantry/overpass and diagonal beam linear shadow patterns with Gaussian penumbra diffusion.

### 📐 Synchronized YOLO Bounding Box & Geometric Homography
- **Projective Homography Engine:** Parametric camera tilt (pitch) and pan (yaw) simulation using $3 \times 3$ perspective transformation matrices.
- **4-Corner Coordinate Warping:** Every bounding box corner $[(x_{min}, y_{min}), (x_{max}, y_{min}), (x_{max}, y_{max}), (x_{min}, y_{max})]$ is transformed through the homography matrix $H$.
- **Enclosing AABB Calculation & Boundary Clipping:** Axis-Aligned Bounding Box enclosure with strict canvas boundary clipping $[0, W] \times [0, H]$.
- **Rejection Gating & Auditing:** Boxes with visibility ratio $< 35\%$ or area $< 16\text{px}^2$ are audited and rejected to prevent phantom training signals.
- **Horizontal Mirroring:** Exact mathematical coordinate symmetry ($x' = 1.0 - x$).

### 🛡️ Automated Quality Control (QC) Gate
- **Laplacian Blur Variance:** Sharpness evaluation ($\text{Var}(\nabla^2 I) \ge 50.0$) ensuring uncorrupted focus.
- **Exposure Bounds:** Mean luminance verification ($20.0 \le \mu \le 240.0$) preventing extreme underexposure or white clipping.
- **RMS Contrast Check:** Standard deviation of pixel luminance ($\sigma \ge 15.0$).
- **Perceptual Deduplication:** 64-bit DCT perceptual hash (pHash) with Hamming distance clustering to prevent near-duplicate leakage.

### ☁️ Cloud Generative AI Pipeline & Structural Preservation
- **InstructPix2Pix Integration:** Text-guided environmental variation through cloud serverless inference.
- **Structural Integrity Auditing:** Measures SSIM, Canny edge Dice overlap, and internal bounding box feature retention to detect hallucinated vehicles or distorted road layout.
- **Honest Offline Fallback:** When API credentials are not provided, system reports unavailable status gracefully while deterministic CV remains 100% operational.

### 🖥️ Surveillance Comparison Studio (Frontend Dashboard)
- **Interactive Split Slider:** Seamless before/after visual inspection with real-time clip masking.
- **Side-by-Side Dual View:** Synchronized dual-canvas display with color-coded YOLO bounding box overlays.
- **One-Click Export:** Instant download of transformed images and updated companion YOLO `.txt` annotations.
- **Persistent History Drawer:** Audited generation trail stored in local metadata and viewable across server restarts.

---

## 3. Architecture

```
TrafficAugment_AI/
├── config/
│   ├── app_config.py          # Centralized configuration, paths, thresholds, and ports
│   └── model_config.py        # GenAI model settings, prompts, and hardware guardrails
├── backend/
│   ├── app.py                 # Flask REST API factory & secure endpoint controllers
│   └── core/
│       ├── __init__.py        # Re-export of all public core interfaces
│       ├── cv_augmenters.py   # Deterministic physical CV transformations (Rain, Fog, Night, etc.)
│       ├── bbox_handler.py    # YOLO parsing, 4-corner homography warp, and visibility clipping
│       ├── qc_metrics.py      # Laplacian sharpness, brightness/contrast, and pHash deduplication
│       ├── dataset_manager.py # Zero-leakage sequence-aware train/val/test splitting
│       └── genai_pipeline.py  # InstructPix2Pix client, structural audit, and error handlers
├── frontend/
│   ├── templates/
│   │   └── index.html         # Single-Page Application dashboard interface
│   └── static/
│       ├── css/main.css       # Responsive dark surveillance UI design system
│       ├── js/api.js          # REST client wrapper
│       └── js/studio.js       # UI state coordinator, comparison viewer, and canvas renderer
├── tests/
│   ├── test_api.py            # Flask API integration tests (18 test cases)
│   ├── test_cv_transforms.py  # CV augmenter unit tests (22 test cases)
│   ├── test_bbox_transforms.py# Bounding box & homography tests (14 test cases)
│   ├── test_qc_metrics.py     # Quality control metric tests (12 test cases)
│   ├── test_dataset_manager.py# Dataset splitting & pairing tests (8 test cases)
│   ├── test_genai_pipeline.py # Cloud pipeline & structural audit tests (11 test cases)
│   └── verify_m4_e2e.py       # Full-stack end-to-end user workflow verification
├── data/                      # Dataset directories (original, synthetic, uploads, splits)
└── requirements.txt           # Lean Python dependencies (CPU-friendly, zero CUDA bloat)
```

---

## 4. Technologies Used

- **Language:** Python 3.13 (compatible with Python 3.10+)
- **Web Backend:** Flask, Flask-CORS, Werkzeug
- **Computer Vision & Image Processing:** OpenCV (`opencv-python-headless`), NumPy, Pillow, SciPy, Albumentations
- **Quality Control & Metrics:** `scikit-image` (SSIM), `imagehash` (pHash)
- **Networking:** Requests (cloud diffusion API client)
- **Testing:** Pytest
- **Frontend:** Vanilla HTML5, Modern CSS3 (CSS Grid & Flexbox, Custom Properties), Vanilla JavaScript ES6+ (Zero external npm/framework dependencies)

---

## 5. Installation Instructions

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 installed.
- Recommended tool: `uv` (fast Python package manager) or standard `pip`.

### Setup Steps
```bash
# Clone or extract repository
cd TrafficAugument_AI

# Option A: Fast setup using uv (Recommended)
uv venv
.venv\Scripts\activate   # On Windows
# source .venv/bin/activate  # On Linux/macOS
uv pip install -r requirements.txt

# Option B: Standard pip
python -m venv .venv
.venv\Scripts\activate   # On Windows
# source .venv/bin/activate  # On Linux/macOS
pip install -r requirements.txt
```

---

## 6. Startup Commands

### Run Web Application
```bash
# Using Python directly (with virtualenv active):
python backend/app.py

# Or using uv directly:
uv run --python 3.13 --with-requirements requirements.txt python backend/app.py
```

The application will start on:
```
http://localhost:5000
```
Open this address in any modern web browser (Chrome, Edge, Firefox, Safari).

---

## 7. API Overview

| Endpoint | Method | Description | Request Payload | Response |
|----------|:------:|-------------|-----------------|----------|
| `/` | `GET` | Serves dashboard SPA | None | HTML |
| `/api/health` | `GET` | Health telemetry and engine readiness | None | JSON status object |
| `/api/upload` | `POST` | Uploads surveillance image and optional YOLO label | `multipart/form-data` (`image`, `label`) | Image metadata, parsed boxes, QC preview |
| `/api/augment` | `POST` | Executes deterministic CV augmentation | JSON (`image_id`, `augmentation_type`, `intensity`, etc.) | Augmented image URL, QC report, transformed bboxes |
| `/api/augment/genai`| `POST` | Executes Cloud diffusion editing | JSON (`image_id`, `instruction`, `guidance_scale`) | Generated image URL, structural audit scores |
| `/api/image/<id>` | `GET` | Safe binary image retrieval | None | Binary image stream |
| `/api/history` | `GET` | Retrieves generation audit trail | Query param `?limit=50` | JSON list of generation records |

---

## 8. Testing Instructions

### Run Complete Unit Test Suite (67 tests)
```bash
uv run --python 3.13 --with-requirements requirements.txt pytest tests/test_cv_transforms.py tests/test_bbox_transforms.py tests/test_qc_metrics.py tests/test_dataset_manager.py tests/test_genai_pipeline.py -v
```

### Run Flask API Integration Tests (18 tests)
```bash
uv run --python 3.13 --with-requirements requirements.txt pytest tests/test_api.py -v
```

### Run All 85 Tests Combined
```bash
uv run --python 3.13 --with-requirements requirements.txt pytest tests/ -v
```

### Run Milestone 4 End-to-End Workflow Verification
```bash
uv run --python 3.13 --with-requirements requirements.txt python tests/verify_m4_e2e.py
```

---

## 9. Known Limitations

1. **Cloud Generative AI Token Requirement (`HF_TOKEN`):**
   - Cloud image-to-image synthesis requires a free Hugging Face User Access Token set as the environment variable `HF_TOKEN`.
   - When unconfigured, the application runs in **Honest Offline Mode**: `/api/health` reports `unavailable_missing_token`, the UI displays a helpful notice banner, and all deterministic CV augmentations remain 100% operational without internet connectivity.
2. **Zero-VRAM Architecture:**
   - Local diffusion models (e.g., Stable Diffusion weights) are deliberately disabled in `config/model_config.py` to prevent memory thrashing and CPU lockups on standard student laptops lacking dedicated NVIDIA GPUs.
3. **Perspective Transformation Clipping:**
   - At extreme camera tilt angles ($> 0.60$), vehicles pushed completely outside the camera field of view are automatically and correctly rejected by design, recording visibility metrics to prevent invalid label export.

---

## 10. License & Academic Attribution
Developed for academic presentation and research in Intelligent Transportation Systems (ITS) and Robust Computer Vision Data Engineering.
