"""
TrafficAugment AI - Core Computer Vision Augmentation Engine
Module: backend.core.cv_augmenters

Provides deterministic, physically-motivated environmental transformations
for traffic surveillance imagery using OpenCV, Albumentations, NumPy, and Pillow.

Key transformations:
- Rain (Light, Moderate, Heavy with directional streaks, droplet density & splash blur)
- Fog (Koschmieder atmospheric scattering model with perspective depth gradients)
- Night (Non-linear gamma attenuation, light source preservation, CMOS low-light noise)
- Brightness & Exposure (Parametric linear gain, bias, and non-linear gamma curves)
- Shadows (Polygonal and linear cast shadows with realistic penumbra diffusion)
"""

from enum import Enum
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image


class AugmentationError(ValueError):
    """Custom exception raised when an invalid image or augmentation parameter is encountered."""
    pass


class IntensityPreset(str, Enum):
    """Standardized preset intensity levels."""
    LIGHT = "light"
    MODERATE = "moderate"
    HEAVY = "heavy"


# Numeric intensity mapping for presets
PRESET_MAPPING = {
    "light": 0.3,
    "low": 0.3,
    "moderate": 0.6,
    "medium": 0.6,
    "heavy": 0.9,
    "high": 0.9,
}


def _resolve_intensity(intensity: Union[float, int, str, IntensityPreset]) -> float:
    """
    Normalizes an intensity parameter to a float in the range [0.0, 1.0].

    Args:
        intensity: Float/int in [0.0, 1.0] or preset string ('light', 'moderate', 'heavy').

    Returns:
        Float in [0.0, 1.0].

    Raises:
        AugmentationError: If intensity is outside [0.0, 1.0] or unrecognized string.
    """
    if isinstance(intensity, (int, float)):
        val = float(intensity)
        if not (0.0 <= val <= 1.0):
            raise AugmentationError(f"Intensity value must be between 0.0 and 1.0, got {val}")
        return val
    elif isinstance(intensity, IntensityPreset):
        return PRESET_MAPPING[intensity.value]
    elif isinstance(intensity, str):
        s = intensity.lower().strip()
        if s in PRESET_MAPPING:
            return PRESET_MAPPING[s]
        try:
            val = float(s)
            if not (0.0 <= val <= 1.0):
                raise AugmentationError(f"Numeric string intensity must be between 0.0 and 1.0, got {val}")
            return val
        except ValueError:
            raise AugmentationError(
                f"Unknown intensity preset '{intensity}'. Expected one of: "
                f"{list(PRESET_MAPPING.keys())} or a float in [0.0, 1.0]."
            )
    else:
        raise AugmentationError(f"Unsupported intensity type: {type(intensity).__name__}")


def validate_and_load_image(
    image: Union[str, Path, np.ndarray, Image.Image]
) -> np.ndarray:
    """
    Validates, loads, and converts an input image into a standardized RGB uint8 NumPy array.
    Guarantees the returned array is an independent copy (defensive copy).

    Args:
        image: File path (str/Path), PIL Image, or NumPy array.

    Returns:
        np.ndarray: 3-channel RGB image with dtype uint8.

    Raises:
        AugmentationError: If image is missing, corrupt, empty, or has an invalid shape.
    """
    if image is None:
        raise AugmentationError("Input image cannot be None.")

    # 1. Handle file paths
    if isinstance(image, (str, Path)):
        path_obj = Path(image)
        if not path_obj.is_file():
            raise AugmentationError(f"Image file does not exist: {path_obj}")
        
        valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if path_obj.suffix.lower() not in valid_suffixes:
            raise AugmentationError(
                f"Unsupported image extension '{path_obj.suffix}'. Supported: {valid_suffixes}"
            )
        
        # Read with OpenCV and convert BGR to RGB
        img_bgr = cv2.imread(str(path_obj), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise AugmentationError(f"Failed to decode or corrupted image file: {path_obj}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return img_rgb.copy()

    # 2. Handle PIL Image
    if isinstance(image, Image.Image):
        try:
            if image.mode != "RGB":
                image = image.convert("RGB")
            arr = np.array(image, dtype=np.uint8)
            return arr.copy()
        except Exception as e:
            raise AugmentationError(f"Failed to convert PIL Image to NumPy array: {e}")

    # 3. Handle NumPy array
    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise AugmentationError("Input NumPy image array is empty (size 0).")
        
        if image.ndim == 2:
            # Grayscale: convert to 3-channel RGB
            img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.ndim == 3:
            h, w, c = image.shape
            if c == 1:
                img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif c == 3:
                img_rgb = image.copy()
            elif c == 4:
                # RGBA: convert to RGB
                img_rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            else:
                raise AugmentationError(f"Invalid channel count ({c}). Expected 1, 3, or 4 channels.")
        else:
            raise AugmentationError(f"Invalid array dimensions ({image.ndim}D). Expected 2D or 3D array.")

        # Validate dimensions
        h, w = img_rgb.shape[:2]
        if h < 8 or w < 8:
            raise AugmentationError(f"Image dimensions too small ({w}x{h}). Minimum required: 8x8.")

        # Ensure correct dtype and valid pixel range
        if np.isnan(img_rgb).any() or np.isinf(img_rgb).any():
            raise AugmentationError("Image contains NaN or Inf pixel values.")

        if img_rgb.dtype != np.uint8:
            if np.issubdtype(img_rgb.dtype, np.floating):
                # Float in [0.0, 1.0] or [0.0, 255.0]
                if img_rgb.max() <= 1.0 and img_rgb.min() >= 0.0:
                    img_rgb = (img_rgb * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    img_rgb = img_rgb.clip(0, 255).astype(np.uint8)
            else:
                img_rgb = img_rgb.clip(0, 255).astype(np.uint8)

        return img_rgb.copy()

    raise AugmentationError(f"Unsupported image type: {type(image).__name__}")


def apply_rain(
    image: Union[str, Path, np.ndarray, Image.Image],
    intensity: Union[float, str, IntensityPreset] = 0.5,
    angle: Optional[float] = None,
    streak_length: Optional[int] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Applies realistic directional rain streaks and atmospheric wet mist.

    Simulates:
    - Slanted directional rain streaks with random motion blur.
    - Droplet density and length scaled according to the intensity parameter.
    - Atmospheric mist / contrast attenuation typical of heavy rainfall.

    Args:
        image: Input image (Path, PIL Image, or RGB NumPy array).
        intensity: Rain severity in [0.0, 1.0] or preset ('light', 'moderate', 'heavy').
        angle: Wind tilt angle in degrees (-45.0 to 45.0). Default is random or -15 to -25.
        streak_length: Custom length of rain streaks in pixels. Default scales with intensity.
        seed: Random seed for reproducible generation.

    Returns:
        np.ndarray: Augmented RGB image (uint8), matching input dimensions.
    """
    img = validate_and_load_image(image)
    alpha = _resolve_intensity(intensity)

    if alpha == 0.0:
        return img.copy()

    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)

    # Parametric scaling by intensity
    num_streaks = int((w * h / 1200) * (0.3 + 1.7 * alpha))
    if streak_length is None:
        length = int(10 + alpha * 28)
    else:
        length = max(3, int(streak_length))

    if angle is None:
        # Default camera downward perspective has slight cross-wind slant (-30 to -10 deg)
        slant = rng.uniform(-25.0, -10.0)
    else:
        slant = float(angle)

    rad = np.radians(slant)
    dx = int(length * np.sin(rad))
    dy = int(length * np.cos(rad))

    # Generate transparent rain layer
    rain_layer = np.zeros((h, w), dtype=np.uint8)

    # Sample random droplet start points
    x_coords = rng.integers(0, w, size=num_streaks)
    y_coords = rng.integers(0, h, size=num_streaks)

    for x1, y1 in zip(x_coords, y_coords):
        x2 = int(x1 + dx)
        y2 = int(y1 + dy)
        brightness = int(rng.integers(160, 255))
        thickness = 1 if alpha < 0.7 else (2 if rng.random() > 0.6 else 1)
        cv2.line(rain_layer, (x1, y1), (x2, y2), brightness, thickness, lineType=cv2.LINE_AA)

    # Apply directional motion blur / diffusion to simulate camera shutter exposure
    ksize = max(3, (length // 4) * 2 + 1)
    rain_blurred = cv2.GaussianBlur(rain_layer, (ksize, ksize), 0)

    # Merge rain streaks onto RGB canvas
    rain_rgb = cv2.cvtColor(rain_blurred, cv2.COLOR_GRAY2RGB)
    streak_weight = 0.25 + 0.35 * alpha
    augmented = cv2.addWeighted(img, 1.0, rain_rgb, streak_weight, 0)

    # Moderate and heavy rain introduces atmospheric wet mist & contrast softening
    if alpha > 0.35:
        mist_intensity = (alpha - 0.35) * 0.4
        mist_color = np.array([195, 205, 215], dtype=np.float32)
        mist_layer = np.full_like(img, mist_color, dtype=np.float32)
        augmented = (
            augmented.astype(np.float32) * (1.0 - mist_intensity)
            + mist_layer * mist_intensity
        )
        augmented = np.clip(augmented, 0, 255).astype(np.uint8)

    return augmented


def apply_fog(
    image: Union[str, Path, np.ndarray, Image.Image],
    intensity: Union[float, str, IntensityPreset] = 0.5,
    fog_color: Tuple[int, int, int] = (220, 225, 230),
    depth_gradient: bool = True,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Applies atmospheric scattering fog based on Koschmieder's transmission model.

    Formula:
        I(x) = J(x) * t(x) + A * (1 - t(x))
    where J(x) is original radiance, A is atmospheric airlight, and t(x) is transmission.

    Features:
    - Vertical perspective depth gradient (road further in horizon has denser fog).
    - Multi-scale spatial frequency variation (realistic organic haze, not a flat gray tint).

    Args:
        image: Input image.
        intensity: Fog density in [0.0, 1.0] or preset ('light', 'moderate', 'heavy').
        fog_color: RGB tuple for atmospheric airlight (default is slight cool haze: (220, 225, 230)).
        depth_gradient: If True, simulates camera perspective where top pixels have higher depth.
        seed: Random seed for spatial haze perturbation.

    Returns:
        np.ndarray: Fog-augmented RGB image (uint8).
    """
    img = validate_and_load_image(image)
    alpha = _resolve_intensity(intensity)

    if alpha == 0.0:
        return img.copy()

    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)

    # 1. Base scattering coefficient beta
    # alpha=0.3 -> light haze, alpha=0.6 -> moderate fog, alpha=0.9 -> dense fog
    beta = 0.5 + 2.8 * alpha

    # 2. Compute depth map d(y, x)
    if depth_gradient:
        # Surveillance cameras look down/forward: y=0 (top) is far away (d=1.0), y=h (bottom) is close (d=0.2)
        y_coords = np.linspace(1.0, 0.25, h, dtype=np.float32).reshape(h, 1)
        depth_map = np.tile(y_coords, (1, w))
    else:
        depth_map = np.ones((h, w), dtype=np.float32) * 0.7

    # 3. Add low-frequency spatial noise to simulate swirling atmospheric variation
    noise_h, noise_w = max(4, h // 32), max(4, w // 32)
    raw_noise = rng.uniform(0.85, 1.15, size=(noise_h, noise_w)).astype(np.float32)
    smooth_noise = cv2.resize(raw_noise, (w, h), interpolation=cv2.INTER_CUBIC)
    depth_map = np.clip(depth_map * smooth_noise, 0.1, 1.5)

    # 4. Koschmieder transmission map: t(x) = exp(-beta * d)
    transmission = np.exp(-beta * depth_map)
    transmission = np.clip(transmission, 0.05, 0.98)[..., np.newaxis]

    # 5. Atmospheric airlight vector A
    airlight = np.array(fog_color, dtype=np.float32).reshape(1, 1, 3)

    # 6. Synthesize final radiance
    img_f = img.astype(np.float32)
    fogged = img_f * transmission + airlight * (1.0 - transmission)

    return np.clip(fogged, 0, 255).astype(np.uint8)


def apply_night(
    image: Union[str, Path, np.ndarray, Image.Image],
    intensity: Union[float, str, IntensityPreset] = 0.7,
    preserve_highlights: bool = True,
    headlight_threshold: int = 210,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Transforms daytime traffic surveillance footage into realistic nighttime conditions.

    Features:
    - Non-linear gamma expansion to attenuate ambient background and road lighting.
    - Purkinje color shift (slight desaturation and cool blue/cyan ambient tone in shadows).
    - Highlight preservation: preserves headlights, streetlamps, and taillights from being crushed.
    - Low-light CMOS sensor noise simulation (shot & readout noise in underexposed regions).

    Args:
        image: Input image.
        intensity: Night darkness level in [0.0, 1.0] or preset ('light', 'moderate', 'heavy').
        preserve_highlights: Whether to protect high-intensity light sources (headlights, signs).
        headlight_threshold: Luminance cutoff [0, 255] above which lights are preserved.
        seed: Random seed for sensor noise generation.

    Returns:
        np.ndarray: Night-transformed RGB image (uint8).
    """
    img = validate_and_load_image(image)
    alpha = _resolve_intensity(intensity)

    if alpha == 0.0:
        return img.copy()

    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)

    # Convert to HSV to separate luminance from chromaticity
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    h_chan, s_chan, v_chan = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 1. Non-linear gamma darkening curve for the V (Value) channel
    # alpha=0.3 -> gamma ~ 1.5, alpha=0.7 -> gamma ~ 2.4, alpha=1.0 -> gamma ~ 3.2
    gamma = 1.0 + 2.2 * alpha
    v_normalized = v_chan / 255.0
    v_darkened = np.power(v_normalized, gamma) * 255.0

    # Overall ambient scaling factor
    ambient_scale = 0.65 - 0.45 * alpha
    v_darkened = v_darkened * ambient_scale

    # 2. Highlight Preservation Mask (Headlights, Taillights, Streetlamps)
    if preserve_highlights:
        # Detect bright regions in original image
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        highlight_mask = np.clip((gray.astype(np.float32) - headlight_threshold) / (255 - headlight_threshold), 0.0, 1.0)
        # Smooth mask slightly to give realistic light bloom/glow
        highlight_mask = cv2.GaussianBlur(highlight_mask, (7, 7), 0)
        v_darkened = v_darkened * (1.0 - highlight_mask) + v_chan * highlight_mask

    # 3. Chromaticity Shift (Desaturate and cool-tint shadows)
    # Night vision reduces color saturation
    s_darkened = s_chan * (1.0 - 0.45 * alpha)

    hsv_night = np.stack([h_chan, s_darkened, v_darkened], axis=-1)
    rgb_night = cv2.cvtColor(np.clip(hsv_night, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)

    # 4. Color Cast: Apply subtle blue/cyan ambient tone to shadows (Purkinje effect)
    rgb_f = rgb_night.astype(np.float32)
    blue_tint = 1.0 + 0.12 * alpha
    red_attenuation = 1.0 - 0.15 * alpha
    rgb_f[:, :, 0] *= red_attenuation  # Red channel
    rgb_f[:, :, 2] *= blue_tint         # Blue channel

    # 5. CMOS Low-light Sensor Noise (Shot noise increases with ISO gain in dark areas)
    if alpha > 0.4:
        noise_sigma = 4.0 + 12.0 * alpha
        noise = rng.normal(0, noise_sigma, size=(h, w, 3)).astype(np.float32)
        # Noise is prominent in dark areas, masked in bright spots
        dark_weight = (1.0 - np.clip(v_chan / 255.0, 0.0, 1.0))[:, :, np.newaxis]
        rgb_f += noise * dark_weight * 0.75

    return np.clip(rgb_f, 0, 255).astype(np.uint8)


def apply_brightness_contrast(
    image: Union[str, Path, np.ndarray, Image.Image],
    brightness: float = 0.0,
    contrast: float = 1.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    Adjusts the brightness, contrast, and gamma of an image.

    Linear transformation formula:
        Output = np.clip(contrast * Input + brightness * 255.0, 0, 255)
    Followed by optional gamma correction:
        Output = 255 * (Output / 255) ** (1 / gamma)

    Args:
        image: Input image.
        brightness: Additive offset in [-1.0, 1.0] (0.0 = unchanged, +0.3 = 30% brighter).
        contrast: Multiplicative gain factor in [0.1, 3.0] (1.0 = unchanged, 1.5 = high contrast).
        gamma: Non-linear gamma factor in [0.2, 5.0] (1.0 = neutral, <1.0 = darker midtones).

    Returns:
        np.ndarray: Adjusted RGB image (uint8).
    """
    img = validate_and_load_image(image)

    # Range validation
    if not (-1.0 <= brightness <= 1.0):
        raise AugmentationError(f"Brightness must be between -1.0 and 1.0, got {brightness}")
    if not (0.05 <= contrast <= 5.0):
        raise AugmentationError(f"Contrast must be between 0.05 and 5.0, got {contrast}")
    if not (0.1 <= gamma <= 10.0):
        raise AugmentationError(f"Gamma must be between 0.1 and 10.0, got {gamma}")

    if brightness == 0.0 and contrast == 1.0 and gamma == 1.0:
        return img.copy()

    # Apply linear contrast and brightness
    img_f = img.astype(np.float32)
    adjusted = contrast * (img_f - 128.0) + 128.0 + (brightness * 255.0)
    adjusted = np.clip(adjusted, 0.0, 255.0)

    # Apply non-linear gamma curve if specified
    if gamma != 1.0:
        inv_gamma = 1.0 / gamma
        adjusted = 255.0 * np.power(adjusted / 255.0, inv_gamma)
        adjusted = np.clip(adjusted, 0.0, 255.0)

    return adjusted.astype(np.uint8)


def apply_shadows(
    image: Union[str, Path, np.ndarray, Image.Image],
    intensity: Union[float, str, IntensityPreset] = 0.5,
    num_shadows: int = 1,
    shadow_type: str = "polygon",
    vertices: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Simulates realistic cast shadows across roads and vehicles.

    Simulates:
    - Shadow regions cast by highway overpasses, buildings, or gantry structures.
    - Soft penumbra edges via Gaussian diffusion (realistic optical attenuation).
    - Preservation of underlying road surface details and lane markings.

    Args:
        image: Input image.
        intensity: Shadow darkness/opacity in [0.0, 1.0] or preset ('light', 'moderate', 'heavy').
        num_shadows: Number of shadow patches to generate (1 to 5).
        shadow_type: 'polygon' (geometric cast shadow) or 'linear' (diagonal gradient band).
        vertices: Optional list of explicit polygon vertex coordinates [(x1, y1), (x2, y2), ...].
        seed: Random seed for reproducible shadow geometry.

    Returns:
        np.ndarray: Shadow-augmented RGB image (uint8).
    """
    img = validate_and_load_image(image)
    alpha = _resolve_intensity(intensity)

    if alpha == 0.0:
        return img.copy()

    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)

    # Attenuation factor: alpha=0.3 -> retains 75% light, alpha=0.9 -> retains 35% light
    shadow_factor = 1.0 - (0.2 + 0.55 * alpha)

    # 1. Create a shadow attenuation mask (1.0 = fully lit, shadow_factor = in shadow)
    mask = np.ones((h, w), dtype=np.float32)

    if vertices is not None:
        # Use user-specified explicit polygon vertices
        for poly in vertices:
            poly_np = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            poly_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [poly_np], 255)
            # Penumbra blur
            poly_mask_f = cv2.GaussianBlur(poly_mask.astype(np.float32) / 255.0, (21, 21), 0)
            mask = np.minimum(mask, 1.0 - poly_mask_f * (1.0 - shadow_factor))
    else:
        # Procedurally generate realistic traffic shadows
        num_shadows = max(1, min(5, int(num_shadows)))

        for _ in range(num_shadows):
            poly_mask = np.zeros((h, w), dtype=np.uint8)

            if shadow_type == "linear":
                # Diagonal band across the road (e.g. shadow from a bridge beam)
                x_start = rng.integers(-w // 4, w // 2)
                band_width = rng.integers(int(w * 0.15), int(w * 0.45))
                pts = np.array([
                    [x_start, 0],
                    [x_start + band_width, 0],
                    [x_start + band_width + int(w * 0.3), h],
                    [x_start + int(w * 0.3), h],
                ], dtype=np.int32)
                cv2.fillConvexPoly(poly_mask, pts, 255)
            else:
                # Random realistic polygon (overpass / building / roadside tree shadow)
                num_vertices = rng.integers(4, 7)
                cx = rng.integers(int(w * 0.2), int(w * 0.8))
                cy = rng.integers(int(h * 0.2), int(h * 0.8))
                radius_x = rng.integers(int(w * 0.2), int(w * 0.55))
                radius_y = rng.integers(int(h * 0.2), int(h * 0.55))

                angles = np.sort(rng.uniform(0, 2 * np.pi, num_vertices))
                pts_x = np.clip(cx + radius_x * np.cos(angles) * rng.uniform(0.7, 1.2, num_vertices), 0, w - 1)
                pts_y = np.clip(cy + radius_y * np.sin(angles) * rng.uniform(0.7, 1.2, num_vertices), 0, h - 1)
                pts = np.column_stack([pts_x, pts_y]).astype(np.int32)
                cv2.fillConvexPoly(poly_mask, pts, 255)

            # Soft penumbra edge (diffuse optical transition)
            blur_size = max(15, (min(h, w) // 25) * 2 + 1)
            poly_mask_f = cv2.GaussianBlur(poly_mask.astype(np.float32) / 255.0, (blur_size, blur_size), 0)
            mask = np.minimum(mask, 1.0 - poly_mask_f * (1.0 - shadow_factor))

    # Apply shadow mask across all 3 channels
    mask_3c = mask[:, :, np.newaxis]
    img_f = img.astype(np.float32)
    shadowed = img_f * mask_3c

    # Slightly cool the shadowed areas (sky ambient skylight is cooler than direct sun)
    shadow_area = (1.0 - mask_3c)
    shadowed[:, :, 2] += shadow_area[:, :, 0] * 4.0 * alpha  # Subtle blue lift
    shadowed[:, :, 0] -= shadow_area[:, :, 0] * 3.0 * alpha  # Subtle red dip

    return np.clip(shadowed, 0, 255).astype(np.uint8)
