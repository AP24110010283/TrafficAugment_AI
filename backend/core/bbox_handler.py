"""
TrafficAugment AI - YOLO Bounding Box & Geometric Homography Engine
Module: backend.core.bbox_handler

Handles standard YOLO annotations (class_id x_center y_center width height)
and synchronized geometric transformations:
- Horizontal Flip
- 2D Rotation (with custom or image-center origin)
- Affine Scaling & Translation
- Perspective Homography (Camera pitch, roll, yaw / tilt and arbitrary homographies)

All transformations guarantee:
- Synchronous image and bounding box geometric warping.
- Transformation of all 4 corners of each bounding box.
- Enclosing Axis-Aligned Bounding Box (AABB) calculation and image boundary clipping.
- Visibility validation and configurable rejection gating.
- Strict class ID preservation.
- Full rejection auditing (capturing rejected boxes and specific failure reasons).

Note: Annotations represent physical object detections (e.g. car, bus, truck),
not traffic violation status.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from .cv_augmenters import validate_and_load_image


class BBoxError(ValueError):
    """Custom exception raised for bounding box parsing, format, or validation errors."""
    pass


@dataclass
class BBox:
    """
    Represents a single bounding box annotation in normalized YOLO format.

    Attributes:
        class_id: Non-negative integer representing the object class.
        x_center: Normalized center X coordinate in [0.0, 1.0].
        y_center: Normalized center Y coordinate in [0.0, 1.0].
        width: Normalized width in (0.0, 1.0].
        height: Normalized height in (0.0, 1.0].
        confidence: Optional detection confidence score in [0.0, 1.0].
    """
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float
    confidence: Optional[float] = None

    def __post_init__(self):
        self.class_id = int(self.class_id)
        self.x_center = float(self.x_center)
        self.y_center = float(self.y_center)
        self.width = float(self.width)
        self.height = float(self.height)
        if self.confidence is not None:
            self.confidence = float(self.confidence)

    def validate(self, eps: float = 1e-4) -> None:
        """
        Validates coordinate ranges and constraints.

        Raises:
            BBoxError: If class_id is negative or coordinates fall outside [0, 1].
        """
        if self.class_id < 0:
            raise BBoxError(f"class_id must be non-negative, got {self.class_id}")
        if not (-eps <= self.x_center <= 1.0 + eps):
            raise BBoxError(f"x_center must be in [0, 1], got {self.x_center:.6f}")
        if not (-eps <= self.y_center <= 1.0 + eps):
            raise BBoxError(f"y_center must be in [0, 1], got {self.y_center:.6f}")
        if self.width <= 0.0:
            raise BBoxError(f"width must be strictly positive, got {self.width:.6f}")
        if self.height <= 0.0:
            raise BBoxError(f"height must be strictly positive, got {self.height:.6f}")
        if self.width > 1.0 + eps or self.height > 1.0 + eps:
            raise BBoxError(
                f"Normalized dimensions exceed 1.0 (width={self.width:.4f}, height={self.height:.4f})"
            )

    def to_pixels(self, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
        """Converts normalized YOLO coordinates to pixel [xmin, ymin, xmax, ymax]."""
        xmin = (self.x_center - self.width / 2.0) * img_w
        ymin = (self.y_center - self.height / 2.0) * img_h
        xmax = (self.x_center + self.width / 2.0) * img_w
        ymax = (self.y_center + self.height / 2.0) * img_h
        return xmin, ymin, xmax, ymax

    def to_corners(self, img_w: int, img_h: int) -> np.ndarray:
        """
        Computes 4 corner vertices in pixel coordinates:
        [top-left, top-right, bottom-right, bottom-left].
        Shape: (4, 2)
        """
        xmin, ymin, xmax, ymax = self.to_pixels(img_w, img_h)
        return np.array([
            [xmin, ymin],  # TL
            [xmax, ymin],  # TR
            [xmax, ymax],  # BR
            [xmin, ymax],  # BL
        ], dtype=np.float32)

    def to_yolo_str(self, precision: int = 6) -> str:
        """Serializes annotation to standard YOLO text line."""
        base = (
            f"{self.class_id} "
            f"{self.x_center:.{precision}f} "
            f"{self.y_center:.{precision}f} "
            f"{self.width:.{precision}f} "
            f"{self.height:.{precision}f}"
        )
        if self.confidence is not None:
            base += f" {self.confidence:.{precision}f}"
        return base

    def copy(self) -> "BBox":
        """Returns an independent deep copy of this bounding box."""
        return BBox(
            class_id=self.class_id,
            x_center=self.x_center,
            y_center=self.y_center,
            width=self.width,
            height=self.height,
            confidence=self.confidence,
        )

    @classmethod
    def from_pixels(
        cls,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        img_w: int,
        img_h: int,
        class_id: int,
        confidence: Optional[float] = None,
    ) -> "BBox":
        """Constructs a normalized BBox from absolute pixel coordinates."""
        if img_w <= 0 or img_h <= 0:
            raise BBoxError(f"Image dimensions must be positive, got {img_w}x{img_h}")
        if xmax <= xmin:
            raise BBoxError(f"xmax ({xmax}) must be greater than xmin ({xmin})")
        if ymax <= ymin:
            raise BBoxError(f"ymax ({ymax}) must be greater than ymin ({ymin})")

        box_w = xmax - xmin
        box_h = ymax - ymin
        x_center = (xmin + box_w / 2.0) / float(img_w)
        y_center = (ymin + box_h / 2.0) / float(img_h)
        norm_w = box_w / float(img_w)
        norm_h = box_h / float(img_h)

        bbox = cls(
            class_id=class_id,
            x_center=np.clip(x_center, 0.0, 1.0),
            y_center=np.clip(y_center, 0.0, 1.0),
            width=np.clip(norm_w, 1e-6, 1.0),
            height=np.clip(norm_h, 1e-6, 1.0),
            confidence=confidence,
        )
        return bbox

    @classmethod
    def from_yolo_str(cls, line: str) -> "BBox":
        """Parses a single line of YOLO annotation text."""
        tokens = line.strip().split()
        if len(tokens) not in (5, 6):
            raise BBoxError(
                f"Invalid YOLO line format. Expected 5 or 6 tokens, got {len(tokens)}: '{line.strip()}'"
            )
        try:
            class_id = int(tokens[0])
            x_center = float(tokens[1])
            y_center = float(tokens[2])
            width = float(tokens[3])
            height = float(tokens[4])
            conf = float(tokens[5]) if len(tokens) == 6 else None
        except ValueError as e:
            raise BBoxError(f"Failed to parse numeric values from line '{line.strip()}': {e}")

        bbox = cls(
            class_id=class_id,
            x_center=x_center,
            y_center=y_center,
            width=width,
            height=height,
            confidence=conf,
        )
        bbox.validate()
        return bbox


@dataclass
class BBoxRejection:
    """Audit record for a bounding box rejected during geometric transformation."""
    bbox: BBox
    reason: str
    visibility: float
    transformed_pixel_bounds: Optional[Tuple[float, float, float, float]] = None


@dataclass
class GeometricTransformationResult:
    """Result package returned by all synchronized geometric augmenters."""
    image: np.ndarray
    bboxes: List[BBox]
    rejected_bboxes: List[BBoxRejection]
    transformation_name: str
    metadata: Dict[str, Any]


# ============================================================================
# Annotation Loading, Validation, and Saving
# ============================================================================

def load_yolo_annotations(
    source: Union[str, Path, Sequence[str]]
) -> List[BBox]:
    """
    Loads and validates YOLO annotations from a file path, raw text string, or list of strings.

    Args:
        source: File path (str/Path) or raw string content or list of lines.

    Returns:
        List of validated BBox instances.
    """
    lines: List[str] = []

    if isinstance(source, (str, Path)) and Path(source).is_file():
        text = Path(source).read_text(encoding="utf-8")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
    elif isinstance(source, str):
        lines = [line.strip() for line in source.splitlines() if line.strip()]
    elif isinstance(source, (list, tuple)):
        lines = [str(line).strip() for line in source if str(line).strip()]
    else:
        raise BBoxError(f"Unsupported annotation source type: {type(source).__name__}")

    bboxes: List[BBox] = []
    for idx, line in enumerate(lines, start=1):
        try:
            bbox = BBox.from_yolo_str(line)
            bboxes.append(bbox)
        except BBoxError as e:
            raise BBoxError(f"Error parsing line {idx}: {e}")

    return bboxes


def save_yolo_annotations(
    bboxes: Sequence[BBox],
    output_path: Union[str, Path],
    precision: int = 6,
) -> Path:
    """
    Saves a sequence of BBox annotations to disk in standard YOLO format.

    Args:
        bboxes: Sequence of BBox instances.
        output_path: Target .txt file path.
        precision: Decimal float precision for coordinates.

    Returns:
        Path of written file.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(b.to_yolo_str(precision=precision) for b in bboxes)
    if content:
        content += "\n"
    target.write_text(content, encoding="utf-8")
    return target


def copy_bboxes(bboxes: Sequence[BBox]) -> List[BBox]:
    """Guarantees defensive copies of bounding box lists."""
    return [b.copy() for b in bboxes]


# ============================================================================
# Coordinate Transformation & Clipping Utilities
# ============================================================================

def _warp_bbox_and_clip(
    bbox: BBox,
    warp_fn,
    img_w: int,
    img_h: int,
    min_visibility: float = 0.35,
    min_area_pixels: float = 16.0,
) -> Tuple[Optional[BBox], Optional[BBoxRejection]]:
    """
    Warps all 4 corners of a bounding box, calculates enclosing AABB,
    clips to image boundaries, and tests against visibility threshold.

    Args:
        bbox: Original BBox to transform.
        warp_fn: Callable taking (4, 2) corner points and returning transformed (4, 2).
        img_w: Image width in pixels.
        img_h: Image height in pixels.
        min_visibility: Minimum ratio of visible area inside frame vs transformed area.
        min_area_pixels: Minimum acceptable pixel area.

    Returns:
        (transformed_bbox, None) if valid.
        (None, rejection_record) if invalid or below visibility threshold.
    """
    # 1. Obtain 4 corners in original pixel coordinates
    corners = bbox.to_corners(img_w, img_h)

    # 2. Warp corners using the matrix function
    transformed_corners = warp_fn(corners)

    # 3. Calculate enclosing Axis-Aligned Bounding Box (AABB)
    xmin = float(np.min(transformed_corners[:, 0]))
    xmax = float(np.max(transformed_corners[:, 0]))
    ymin = float(np.min(transformed_corners[:, 1]))
    ymax = float(np.max(transformed_corners[:, 1]))

    transformed_w = max(0.0, xmax - xmin)
    transformed_h = max(0.0, ymax - ymin)
    transformed_area = transformed_w * transformed_h

    # Check if object projected entirely outside image or collapsed
    if transformed_area <= 1e-4:
        rejection = BBoxRejection(
            bbox=bbox.copy(),
            reason="transformed_box_collapsed (area <= 0)",
            visibility=0.0,
            transformed_pixel_bounds=(xmin, ymin, xmax, ymax),
        )
        return None, rejection

    # 4. Clip enclosing AABB to image canvas boundaries [0, img_w] x [0, img_h]
    clip_xmin = max(0.0, min(float(img_w), xmin))
    clip_xmax = max(0.0, min(float(img_w), xmax))
    clip_ymin = max(0.0, min(float(img_h), ymin))
    clip_ymax = max(0.0, min(float(img_h), ymax))

    clipped_w = max(0.0, clip_xmax - clip_xmin)
    clipped_h = max(0.0, clip_ymax - clip_ymin)
    clipped_area = clipped_w * clipped_h

    # 5. Visibility Ratio = visible clipped area / total transformed AABB area
    visibility = clipped_area / max(1e-6, transformed_area)

    # Test visibility criteria
    if clipped_area < min_area_pixels:
        rejection = BBoxRejection(
            bbox=bbox.copy(),
            reason=f"clipped_area_too_small ({clipped_area:.1f}px < {min_area_pixels}px)",
            visibility=visibility,
            transformed_pixel_bounds=(clip_xmin, clip_ymin, clip_xmax, clip_ymax),
        )
        return None, rejection

    if visibility < min_visibility:
        rejection = BBoxRejection(
            bbox=bbox.copy(),
            reason=f"below_visibility_threshold (vis={visibility:.3f} < min={min_visibility:.3f})",
            visibility=visibility,
            transformed_pixel_bounds=(clip_xmin, clip_ymin, clip_xmax, clip_ymax),
        )
        return None, rejection

    # 6. Construct valid transformed BBox with preserved class_id
    new_bbox = BBox.from_pixels(
        xmin=clip_xmin,
        ymin=clip_ymin,
        xmax=clip_xmax,
        ymax=clip_ymax,
        img_w=img_w,
        img_h=img_h,
        class_id=bbox.class_id,  # STRICT CLASS PRESERVATION
        confidence=bbox.confidence,
    )
    return new_bbox, None


# ============================================================================
# Synchronized Geometric Transformations
# ============================================================================

def apply_horizontal_flip(
    image: Union[str, Path, np.ndarray, Image.Image],
    bboxes: Sequence[BBox],
) -> GeometricTransformationResult:
    """
    Horizontally mirrors an image and inverts normalized X coordinates:
        x_center' = 1.0 - x_center

    Preserves 100% of bounding box areas with exact mathematical symmetry.
    """
    img = validate_and_load_image(image)
    boxes = copy_bboxes(bboxes)

    # Flip image horizontally
    flipped_img = cv2.flip(img, 1)

    transformed_boxes: List[BBox] = []
    for b in boxes:
        new_x = 1.0 - b.x_center
        flipped_box = BBox(
            class_id=b.class_id,
            x_center=np.clip(new_x, 0.0, 1.0),
            y_center=b.y_center,
            width=b.width,
            height=b.height,
            confidence=b.confidence,
        )
        transformed_boxes.append(flipped_box)

    return GeometricTransformationResult(
        image=flipped_img,
        bboxes=transformed_boxes,
        rejected_bboxes=[],
        transformation_name="horizontal_flip",
        metadata={"flip_code": 1},
    )


def apply_rotation(
    image: Union[str, Path, np.ndarray, Image.Image],
    bboxes: Sequence[BBox],
    angle_deg: float,
    center: Optional[Tuple[float, float]] = None,
    scale: float = 1.0,
    min_visibility: float = 0.35,
    min_area_pixels: float = 16.0,
    border_value: Tuple[int, int, int] = (0, 0, 0),
) -> GeometricTransformationResult:
    """
    Rotates an image and synchronously warps all 4 corners of each bounding box.

    Args:
        image: Input image.
        bboxes: Sequence of original BBox annotations.
        angle_deg: Rotation angle in degrees (counter-clockwise).
        center: Pivot point (x, y) in pixels. Default is image center.
        scale: Optional isotropic scaling factor applied during rotation.
        min_visibility: Minimum ratio of visible box inside frame after clipping.
        min_area_pixels: Minimum pixel area required.
        border_value: Background color for exposed margins.

    Returns:
        GeometricTransformationResult containing transformed image, kept boxes, and rejected boxes.
    """
    img = validate_and_load_image(image)
    boxes = copy_bboxes(bboxes)
    h, w = img.shape[:2]

    if center is None:
        pivot = (w / 2.0, h / 2.0)
    else:
        pivot = (float(center[0]), float(center[1]))

    # Compute 2x3 affine rotation matrix
    M = cv2.getRotationMatrix2D(pivot, angle_deg, scale)

    # Warp image
    warped_img = cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value
    )

    def warp_corners_affine(corners: np.ndarray) -> np.ndarray:
        # corners shape: (4, 2) -> (1, 4, 2)
        warped = cv2.transform(corners.reshape(1, -1, 2), M)
        return warped.reshape(-1, 2)

    kept_boxes: List[BBox] = []
    rejected_boxes: List[BBoxRejection] = []

    for b in boxes:
        new_b, rejection = _warp_bbox_and_clip(
            b,
            warp_corners_affine,
            img_w=w,
            img_h=h,
            min_visibility=min_visibility,
            min_area_pixels=min_area_pixels,
        )
        if new_b is not None:
            kept_boxes.append(new_b)
        else:
            assert rejection is not None
            rejected_boxes.append(rejection)

    return GeometricTransformationResult(
        image=warped_img,
        bboxes=kept_boxes,
        rejected_bboxes=rejected_boxes,
        transformation_name="rotation",
        metadata={"angle_deg": angle_deg, "center": pivot, "scale": scale},
    )


def apply_affine(
    image: Union[str, Path, np.ndarray, Image.Image],
    bboxes: Sequence[BBox],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    translate_dx: float = 0.0,
    translate_dy: float = 0.0,
    shear_deg: float = 0.0,
    min_visibility: float = 0.35,
    min_area_pixels: float = 16.0,
    border_value: Tuple[int, int, int] = (0, 0, 0),
) -> GeometricTransformationResult:
    """
    Applies an affine transformation (scaling, translation, and shearing)
    to image and bounding boxes synchronously.

    Args:
        image: Input image.
        bboxes: Sequence of original BBox annotations.
        scale_x: Horizontal scale factor (>0).
        scale_y: Vertical scale factor (>0).
        translate_dx: Horizontal pixel translation.
        translate_dy: Vertical pixel translation.
        shear_deg: Horizontal shear angle in degrees.
        min_visibility: Minimum visibility threshold for boundary clipping.
        min_area_pixels: Minimum pixel area required.
        border_value: Margin fill color.

    Returns:
        GeometricTransformationResult.
    """
    img = validate_and_load_image(image)
    boxes = copy_bboxes(bboxes)
    h, w = img.shape[:2]

    if scale_x <= 0 or scale_y <= 0:
        raise BBoxError(f"Scale factors must be positive, got sx={scale_x}, sy={scale_y}")

    # Build 2x3 affine matrix: M = Translate * Shear * Scale
    shear_rad = np.radians(shear_deg)
    tan_shear = np.tan(shear_rad)

    M = np.array([
        [scale_x, tan_shear * scale_y, translate_dx],
        [0.0,     scale_y,             translate_dy],
    ], dtype=np.float32)

    warped_img = cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value
    )

    def warp_corners(corners: np.ndarray) -> np.ndarray:
        warped = cv2.transform(corners.reshape(1, -1, 2), M)
        return warped.reshape(-1, 2)

    kept_boxes: List[BBox] = []
    rejected_boxes: List[BBoxRejection] = []

    for b in boxes:
        new_b, rejection = _warp_bbox_and_clip(
            b,
            warp_corners,
            img_w=w,
            img_h=h,
            min_visibility=min_visibility,
            min_area_pixels=min_area_pixels,
        )
        if new_b is not None:
            kept_boxes.append(new_b)
        else:
            assert rejection is not None
            rejected_boxes.append(rejection)

    return GeometricTransformationResult(
        image=warped_img,
        bboxes=kept_boxes,
        rejected_bboxes=rejected_boxes,
        transformation_name="affine",
        metadata={
            "scale_x": scale_x,
            "scale_y": scale_y,
            "translate_dx": translate_dx,
            "translate_dy": translate_dy,
            "shear_deg": shear_deg,
        },
    )


def apply_perspective(
    image: Union[str, Path, np.ndarray, Image.Image],
    bboxes: Sequence[BBox],
    homography_matrix: Optional[np.ndarray] = None,
    src_points: Optional[Sequence[Tuple[float, float]]] = None,
    dst_points: Optional[Sequence[Tuple[float, float]]] = None,
    tilt_factor: float = 0.0,
    pan_factor: float = 0.0,
    min_visibility: float = 0.35,
    min_area_pixels: float = 16.0,
    border_value: Tuple[int, int, int] = (0, 0, 0),
) -> GeometricTransformationResult:
    """
    Applies perspective homography transformation ($3 \\times 3$) to simulate
    varying camera pitch, roll, and elevation angles.

    Supports three specification modes:
    1. Direct 3x3 Homography Matrix (`homography_matrix`).
    2. 4 source points & 4 destination points (`src_points` and `dst_points`).
    3. Parametric surveillance tilt/pan factors (`tilt_factor`, `pan_factor` in [-1.0, 1.0]).

    Corners are transformed using projective coordinates:
        [x', y', w']^T = H * [x, y, 1]^T,  x_final = x'/w', y_final = y'/w'

    Args:
        image: Input image.
        bboxes: Sequence of original BBox annotations.
        homography_matrix: 3x3 float matrix.
        src_points: 4 source (x, y) corners.
        dst_points: 4 destination (x, y) corners.
        tilt_factor: Downward/upward pitch shift in [-1.0, 1.0].
        pan_factor: Lateral yaw shift in [-1.0, 1.0].
        min_visibility: Visibility cutoff for partial off-screen boxes.
        min_area_pixels: Minimum acceptable pixel area.
        border_value: Background margin color.

    Returns:
        GeometricTransformationResult.
    """
    img = validate_and_load_image(image)
    boxes = copy_bboxes(bboxes)
    h, w = img.shape[:2]

    # Resolve 3x3 Homography Matrix H
    if homography_matrix is not None:
        H = np.array(homography_matrix, dtype=np.float32)
        if H.shape != (3, 3):
            raise BBoxError(f"homography_matrix must have shape (3, 3), got {H.shape}")
    elif src_points is not None and dst_points is not None:
        src = np.array(src_points, dtype=np.float32)
        dst = np.array(dst_points, dtype=np.float32)
        if src.shape != (4, 2) or dst.shape != (4, 2):
            raise BBoxError("src_points and dst_points must each contain exactly 4 (x, y) coordinates.")
        H = cv2.getPerspectiveTransform(src, dst)
    else:
        # Procedural camera elevation / angle tilt model
        # Simulates surveillance pole height and angle variation
        tilt = np.clip(tilt_factor, -1.0, 1.0)
        pan = np.clip(pan_factor, -1.0, 1.0)

        # Baseline rectangle
        src = np.array([
            [0.0, 0.0],
            [float(w), 0.0],
            [float(w), float(h)],
            [0.0, float(h)],
        ], dtype=np.float32)

        # Apply trapezoidal perspective warping (tilt narrows horizon, pan shears left/right)
        dx_top = (w * 0.18) * tilt
        dy_pan = (h * 0.12) * pan

        dst = np.array([
            [0.0 + dx_top, 0.0 + dy_pan],
            [float(w) - dx_top, 0.0 - dy_pan],
            [float(w), float(h)],
            [0.0, float(h)],
        ], dtype=np.float32)

        H = cv2.getPerspectiveTransform(src, dst)

    # Warp image with projective perspective
    warped_img = cv2.warpPerspective(
        img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value
    )

    def warp_corners_perspective(corners: np.ndarray) -> np.ndarray:
        # corners: (4, 2) -> (1, 4, 2)
        warped = cv2.perspectiveTransform(corners.reshape(1, -1, 2), H)
        return warped.reshape(-1, 2)

    kept_boxes: List[BBox] = []
    rejected_boxes: List[BBoxRejection] = []

    for b in boxes:
        new_b, rejection = _warp_bbox_and_clip(
            b,
            warp_corners_perspective,
            img_w=w,
            img_h=h,
            min_visibility=min_visibility,
            min_area_pixels=min_area_pixels,
        )
        if new_b is not None:
            kept_boxes.append(new_b)
        else:
            assert rejection is not None
            rejected_boxes.append(rejection)

    return GeometricTransformationResult(
        image=warped_img,
        bboxes=kept_boxes,
        rejected_bboxes=rejected_boxes,
        transformation_name="perspective",
        metadata={
            "homography_matrix": H.tolist(),
            "tilt_factor": tilt_factor,
            "pan_factor": pan_factor,
        },
    )
