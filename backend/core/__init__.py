"""TrafficAugment AI - Core Package"""

# Photometric CV Augmenters
from .cv_augmenters import (
    AugmentationError,
    IntensityPreset,
    apply_rain,
    apply_fog,
    apply_night,
    apply_brightness_contrast,
    apply_shadows,
    validate_and_load_image,
)

# BBox & Geometric Homography Engine
from .bbox_handler import (
    BBox,
    BBoxError,
    BBoxRejection,
    GeometricTransformationResult,
    load_yolo_annotations,
    save_yolo_annotations,
    copy_bboxes,
    apply_horizontal_flip,
    apply_rotation,
    apply_affine,
    apply_perspective,
)

# Quality Control & Image Validation
from .qc_metrics import (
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

# Dataset Management & Zero-Leakage Splitting
from .dataset_manager import (
    DatasetSample,
    DatasetManifest,
    DatasetSplitManifest,
    extract_sequence_id,
    scan_and_pair_dataset,
    split_dataset,
    export_split_manifests,
)

# Cloud Generative AI Pipeline & Structural Preservation
from .genai_pipeline import (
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

__all__ = [
    # CV Augmenters
    "AugmentationError",
    "IntensityPreset",
    "apply_rain",
    "apply_fog",
    "apply_night",
    "apply_brightness_contrast",
    "apply_shadows",
    "validate_and_load_image",
    # BBox & Geometric Homography
    "BBox",
    "BBoxError",
    "BBoxRejection",
    "GeometricTransformationResult",
    "load_yolo_annotations",
    "save_yolo_annotations",
    "copy_bboxes",
    "apply_horizontal_flip",
    "apply_rotation",
    "apply_affine",
    "apply_perspective",
    # Quality Control
    "QCThresholds",
    "QCMetricResult",
    "QCReport",
    "compute_blur_variance",
    "compute_brightness_contrast",
    "compute_histogram_sanity",
    "compute_perceptual_hash",
    "are_perceptual_duplicates",
    "find_duplicate_clusters",
    "assess_image_quality",
    # Dataset Management
    "DatasetSample",
    "DatasetManifest",
    "DatasetSplitManifest",
    "extract_sequence_id",
    "scan_and_pair_dataset",
    "split_dataset",
    "export_split_manifests",
    # GenAI Pipeline
    "GenAIError",
    "GenAICredentialsError",
    "GenAIRateLimitError",
    "GenAITimeoutError",
    "GenAIUnavailableError",
    "BaseGenAIClient",
    "HuggingFaceInstructPix2PixClient",
    "StructuralAuditResult",
    "GenAIResult",
    "STANDARD_INSTRUCTIONS",
    "audit_structural_preservation",
    "generate_cloud_environmental_variation",
]
