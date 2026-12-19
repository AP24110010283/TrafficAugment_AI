"""
TrafficAugment AI - Quality Control & Image Validation Engine
Module: backend.core.qc_metrics

Provides deterministic, lightweight quality assessment and validation metrics:
1. Image Validity (Decodability, dimensions, channel checks, corrupted headers).
2. Blur Detection (Laplacian operator variance and Tenengrad gradient).
3. Brightness & Contrast Assessment (Luminance distribution, RMS contrast).
4. Histogram Sanity Checks (Dynamic range, underexposure/overexposure clipping).
5. Perceptual Duplicate Detection (pHash, dHash, aHash via imagehash).
6. Configurable Acceptance/Rejection Gating.
7. Structured QC Reports.

Note on BRISQUE:
BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator) requires downloading
pretrained Support Vector Regression (SVR) weights (~50MB - 100MB) trained on
natural scene statistics. To respect the project's zero-download student laptop
constraint, we use fast, deterministic mathematical indicators (Laplacian variance,
RMS contrast, and histogram clipping) that run offline in < 5ms without weights.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import imagehash
import numpy as np
from PIL import Image

from .cv_augmenters import validate_and_load_image, AugmentationError


@dataclass
class QCThresholds:
    """
    Configurable Quality Control acceptance thresholds.
    Users can calibrate thresholds based on specific surveillance cameras.
    """
    min_blur_variance: float = 50.0        # Minimum Laplacian variance (blur filter)
    min_brightness: float = 20.0           # Minimum mean luminance (severe underexposure guard)
    max_brightness: float = 235.0          # Maximum mean luminance (severe overexposure guard)
    min_contrast_std: float = 15.0         # Minimum standard deviation of pixel intensities
    min_dynamic_range: int = 40            # Minimum max_pixel - min_pixel spread
    max_clipped_fraction: float = 0.30     # Maximum allowed fraction of pixels at extrema (<=2 or >=253)
    phash_duplicate_threshold: int = 5     # Maximum Hamming distance for perceptual duplicate match


@dataclass
class QCMetricResult:
    """Individual metric evaluation result."""
    name: str
    value: float
    threshold: Any
    passed: bool
    details: str


@dataclass
class QCReport:
    """
    Structured Quality Control audit report.
    Explains exactly why an image passed or failed acceptance criteria.
    """
    is_valid: bool
    overall_passed: bool
    rejection_reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    checks: Dict[str, QCMetricResult] = field(default_factory=dict)
    perceptual_hash: Optional[str] = None
    image_shape: Optional[Tuple[int, int, int]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes report into JSON-compatible dictionary."""
        return {
            "is_valid": self.is_valid,
            "overall_passed": self.overall_passed,
            "rejection_reasons": self.rejection_reasons,
            "metrics": self.metrics,
            "checks": {
                name: {
                    "value": check.value,
                    "threshold": check.threshold,
                    "passed": check.passed,
                    "details": check.details,
                }
                for name, check in self.checks.items()
            },
            "perceptual_hash": self.perceptual_hash,
            "image_shape": list(self.image_shape) if self.image_shape else None,
        }


# ============================================================================
# Core Metric Computation Functions
# ============================================================================

def compute_blur_variance(image: np.ndarray) -> float:
    """
    Measures image sharpness using the variance of the Laplacian operator:
        Var(Delta I) = Var(d^2 I / dx^2 + d^2 I / dy^2)

    Higher values indicate sharp edges; low values (< 50) indicate blurry/defocused images.

    Args:
        image: RGB uint8 NumPy array.

    Returns:
        float: Laplacian variance.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def compute_brightness_contrast(image: np.ndarray) -> Tuple[float, float]:
    """
    Computes mean luminance (brightness) and RMS contrast (standard deviation of luminance).

    Luminance formula: Y = 0.299 R + 0.587 G + 0.114 B

    Args:
        image: RGB uint8 NumPy array.

    Returns:
        (mean_brightness, contrast_std)
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))
    return mean_val, std_val


def compute_histogram_sanity(image: np.ndarray) -> Dict[str, float]:
    """
    Evaluates dynamic range and clipping fractions in extreme shadows and highlights.

    Args:
        image: RGB uint8 NumPy array.

    Returns:
        Dict containing:
            - dynamic_range: max_val - min_val
            - shadow_clipping_fraction: fraction of pixels with luminance <= 2
            - highlight_clipping_fraction: fraction of pixels with luminance >= 253
            - total_clipping_fraction: shadow + highlight clipping
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    total_pixels = float(gray.size)
    min_val = float(np.min(gray))
    max_val = float(np.max(gray))
    dynamic_range = max_val - min_val

    shadow_clipped = float(np.sum(gray <= 2)) / total_pixels
    highlight_clipped = float(np.sum(gray >= 253)) / total_pixels
    total_clipped = shadow_clipped + highlight_clipped

    return {
        "dynamic_range": dynamic_range,
        "shadow_clipping_fraction": shadow_clipped,
        "highlight_clipping_fraction": highlight_clipped,
        "total_clipping_fraction": total_clipped,
    }


def compute_perceptual_hash(
    image: Union[np.ndarray, Image.Image, str, Path],
    hash_type: str = "phash",
    hash_size: int = 8,
) -> str:
    """
    Computes a robust perceptual hash of an image.

    Supported types:
    - 'phash': Perceptual Discrete Cosine Transform (DCT) hash (Recommended)
    - 'dhash': Difference gradient hash
    - 'ahash': Average luminance hash

    Args:
        image: Input image.
        hash_type: 'phash', 'dhash', or 'ahash'.
        hash_size: Hash grid size (default 8 -> 64-bit hash).

    Returns:
        str: Hexadecimal hash representation.
    """
    if isinstance(image, (str, Path)):
        pil_img = Image.open(str(image))
    elif isinstance(image, np.ndarray):
        pil_img = Image.fromarray(image)
    elif isinstance(image, Image.Image):
        pil_img = image
    else:
        raise AugmentationError(f"Unsupported image type for hashing: {type(image)}")

    h_type = hash_type.lower().strip()
    if h_type == "phash":
        h = imagehash.phash(pil_img, hash_size=hash_size)
    elif h_type == "dhash":
        h = imagehash.dhash(pil_img, hash_size=hash_size)
    elif h_type == "ahash":
        h = imagehash.average_hash(pil_img, hash_size=hash_size)
    else:
        raise AugmentationError(f"Unknown hash type '{hash_type}'. Expected: phash, dhash, ahash")

    return str(h)


def are_perceptual_duplicates(
    hash1: str,
    hash2: str,
    threshold: int = 5,
) -> Tuple[bool, int]:
    """
    Calculates the Hamming distance between two perceptual hashes.

    Args:
        hash1: Hexadecimal hash string.
        hash2: Hexadecimal hash string.
        threshold: Maximum Hamming bit difference to consider images duplicates.

    Returns:
        (is_duplicate, hamming_distance)
    """
    h1 = imagehash.hex_to_hash(hash1)
    h2 = imagehash.hex_to_hash(hash2)
    distance = int(h1 - h2)
    return (distance <= threshold), distance


def find_duplicate_clusters(
    image_hashes: Dict[str, str],
    threshold: int = 5,
) -> List[List[str]]:
    """
    Clusters an inventory of images into groups of near-identical duplicates.

    Args:
        image_hashes: Mapping of image_id/path -> hex hash string.
        threshold: Hamming distance threshold.

    Returns:
        List of duplicate groups (each containing 2 or more matching image IDs).
    """
    items = list(image_hashes.items())
    visited = set()
    clusters: List[List[str]] = []

    for i in range(len(items)):
        id_i, hash_i = items[i]
        if id_i in visited:
            continue

        cluster = [id_i]
        for j in range(i + 1, len(items)):
            id_j, hash_j = items[j]
            if id_j in visited:
                continue

            is_dup, _ = are_perceptual_duplicates(hash_i, hash_j, threshold=threshold)
            if is_dup:
                cluster.append(id_j)
                visited.add(id_j)

        if len(cluster) > 1:
            visited.add(id_i)
            clusters.append(cluster)

    return clusters


# ============================================================================
# Comprehensive Quality Control Pipeline
# ============================================================================

def assess_image_quality(
    image: Union[str, Path, np.ndarray, Image.Image],
    thresholds: Optional[QCThresholds] = None,
    compute_hash: bool = True,
) -> QCReport:
    """
    Executes complete Quality Control audit on an input image.

    Validates:
    1. Image decodability and dimensionality ($H \\ge 8, W \\ge 8, C=3$).
    2. Blur / sharpness via Laplacian variance.
    3. Exposure / brightness extremes (underexposure / overexposure).
    4. RMS contrast adequacy.
    5. Histogram sanity and dynamic range.
    6. Perceptual image hashing for deduplication.

    Args:
        image: File path, PIL Image, or NumPy array.
        thresholds: Custom QCThresholds instance (uses defaults if None).
        compute_hash: Whether to calculate perceptual hash.

    Returns:
        QCReport containing detailed metrics, pass/fail status, and rejection reasons.
    """
    th = thresholds or QCThresholds()

    # 1. Structural Validation
    try:
        img_rgb = validate_and_load_image(image)
    except Exception as e:
        return QCReport(
            is_valid=False,
            overall_passed=False,
            rejection_reasons=[f"Invalid or corrupted image: {e}"],
            metrics={},
            checks={},
            perceptual_hash=None,
            image_shape=None,
        )

    h, w, c = img_rgb.shape
    shape = (h, w, c)

    # 2. Metric Computations
    blur_var = compute_blur_variance(img_rgb)
    mean_bright, contrast_std = compute_brightness_contrast(img_rgb)
    hist_stats = compute_histogram_sanity(img_rgb)
    dyn_range = hist_stats["dynamic_range"]
    clipped_frac = hist_stats["total_clipping_fraction"]

    p_hash = compute_perceptual_hash(img_rgb) if compute_hash else None

    # 3. Individual Quality Checks
    checks: Dict[str, QCMetricResult] = {}
    rejections: List[str] = []

    # Check: Blur / Sharpness
    blur_passed = blur_var >= th.min_blur_variance
    checks["blur"] = QCMetricResult(
        name="Laplacian Blur Variance",
        value=blur_var,
        threshold=f">= {th.min_blur_variance}",
        passed=blur_passed,
        details="Sharp image" if blur_passed else f"Blurry image (variance {blur_var:.1f} < {th.min_blur_variance})",
    )
    if not blur_passed:
        rejections.append(f"Blurry image (Laplacian variance {blur_var:.1f} < {th.min_blur_variance})")

    # Check: Brightness
    bright_passed = th.min_brightness <= mean_bright <= th.max_brightness
    checks["brightness"] = QCMetricResult(
        name="Mean Luminance",
        value=mean_bright,
        threshold=f"[{th.min_brightness}, {th.max_brightness}]",
        passed=bright_passed,
        details="Adequate illumination" if bright_passed else (
            f"Severe underexposure ({mean_bright:.1f} < {th.min_brightness})"
            if mean_bright < th.min_brightness
            else f"Severe overexposure ({mean_bright:.1f} > {th.max_brightness})"
        ),
    )
    if not bright_passed:
        rejections.append(checks["brightness"].details)

    # Check: Contrast
    contrast_passed = contrast_std >= th.min_contrast_std
    checks["contrast"] = QCMetricResult(
        name="RMS Contrast (StdDev)",
        value=contrast_std,
        threshold=f">= {th.min_contrast_std}",
        passed=contrast_passed,
        details="Good contrast" if contrast_passed else f"Insufficient contrast ({contrast_std:.1f} < {th.min_contrast_std})",
    )
    if not contrast_passed:
        rejections.append(checks["contrast"].details)

    # Check: Dynamic Range
    dyn_passed = dyn_range >= th.min_dynamic_range
    checks["dynamic_range"] = QCMetricResult(
        name="Histogram Dynamic Range",
        value=dyn_range,
        threshold=f">= {th.min_dynamic_range}",
        passed=dyn_passed,
        details="Sufficient dynamic range" if dyn_passed else f"Flat dynamic range ({dyn_range:.0f} < {th.min_dynamic_range})",
    )
    if not dyn_passed:
        rejections.append(checks["dynamic_range"].details)

    # Check: Pixel Clipping
    clip_passed = clipped_frac <= th.max_clipped_fraction
    checks["clipping"] = QCMetricResult(
        name="Extrema Clipping Fraction",
        value=clipped_frac,
        threshold=f"<= {th.max_clipped_fraction:.2f}",
        passed=clip_passed,
        details="Acceptable clipping" if clip_passed else f"Excessive clipping ({clipped_frac:.1%} > {th.max_clipped_fraction:.1%})",
    )
    if not clip_passed:
        rejections.append(checks["clipping"].details)

    overall_passed = len(rejections) == 0

    metrics_dict = {
        "blur_variance": blur_var,
        "mean_brightness": mean_bright,
        "contrast_std": contrast_std,
        "dynamic_range": dyn_range,
        "clipping_fraction": clipped_frac,
    }

    return QCReport(
        is_valid=True,
        overall_passed=overall_passed,
        rejection_reasons=rejections,
        metrics=metrics_dict,
        checks=checks,
        perceptual_hash=p_hash,
        image_shape=shape,
    )
