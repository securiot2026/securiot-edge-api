"""Adaptive image enhancement (IMAGE_ENHANCE).

The ESP32-CAM on this rig works in low light, so frames arrive dark and noisy
and YOLO confidence on a seated person drops to 0.11-0.43. With
IMAGE_ENHANCE=auto each frame is analysed (Lab lightness statistics on a
downscaled copy) and, only when it is dark or low contrast, improved with:

1. a bilateral denoise on the L channel, ONLY for dark frames and BEFORE the
   gamma and CLAHE steps, so noise is not amplified;
2. a bounded gamma computed to bring the mean lightness toward
   IMAGE_ENHANCE_TARGET_MEAN, smoothed between frames with a per-device
   exponential moving average (no flicker);
3. CLAHE (local contrast) on the L channel.

A well-exposed frame returns the very same bytes (no re-encode). Enhancement
never rejects or drops a frame: any failure logs and returns the input.

This module imports only the stdlib at module level: app/config.py imports the
parsers from here, so it must not import from app.config or from the app
package namespace. numpy, cv2 and PIL are imported lazily inside the functions
that need them (cv2 is always called through the module object so tests can
spy on it).
"""

import io
import logging
import math
from dataclasses import dataclass

logger = logging.getLogger(__name__)

VALID_MODES = ("off", "auto")

# Same decode-bomb ceiling as the rotation step (4096 per side); checked from
# the PIL header BEFORE cv2.imdecode.
MAX_ENHANCE_PIXELS = 4096 * 4096

# High quality: the ESP32 source is already compressed and the rotation step
# re-encodes at 90, so a second lossy pass should add as little as possible.
JPEG_QUALITY = 92

STATS_MAX_WIDTH = 160
# A frame is dark when its L mean is below DARK_RATIO * target mean.
DARK_RATIO = 0.9
# p98 minus p2 of L below this is low contrast.
LOW_CONTRAST_RANGE = 80

# Edge-preserving denoise on L. fastNlMeansDenoising is far above the budget.
DENOISE_DIAMETER = 5
DENOISE_SIGMA_COLOR = 25
DENOISE_SIGMA_SPACE = 5

DEFAULT_TARGET_MEAN = 110.0
DEFAULT_GAMMA_MIN = 0.4
DEFAULT_GAMMA_MAX = 1.0
DEFAULT_GAMMA_ALPHA = 0.3
DEFAULT_CLAHE_CLIP = 2.0
DEFAULT_CLAHE_TILE = 8

# device_id -> smoothed gamma (in-memory, resets on restart; same pattern as
# app/debounce.py and app/frame_cache.py).
_gamma_state = {}


# ---------------------------------------------------------------------- parsers


def parse_enhance_mode(value, name="IMAGE_ENHANCE"):
    """Return "off" or "auto" (whitespace and case ignored) or raise ValueError."""
    message = f"{name} must be one of off, auto (got {value!r})"
    if not isinstance(value, str):
        raise ValueError(message)
    mode = value.strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(message)
    return mode


def parse_float_range(value, name, low, high, low_inclusive=True, high_inclusive=True):
    """Return value as a finite float inside the bounds, or raise ValueError."""
    left = "[" if low_inclusive else "("
    right = "]" if high_inclusive else ")"
    message = (
        f"{name} must be a finite number in {left}{low}, {high}{right} (got {value!r})"
    )
    if isinstance(value, bool) or value is None:
        raise ValueError(message)
    try:
        number = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(number):
        raise ValueError(message)
    if number < low or (number == low and not low_inclusive):
        raise ValueError(message)
    if number > high or (number == high and not high_inclusive):
        raise ValueError(message)
    return number


def parse_int_range(value, name, low, high):
    """Return value as an int in [low, high], or raise ValueError."""
    message = f"{name} must be an integer from {low} to {high} (got {value!r})"
    if isinstance(value, bool) or value is None:
        raise ValueError(message)
    if isinstance(value, str):
        try:
            number = int(value.strip())
        except ValueError:
            raise ValueError(message) from None
    elif isinstance(value, int):
        number = value
    else:
        raise ValueError(message)
    if number < low or number > high:
        raise ValueError(message)
    return number


def validate_gamma_bounds(gamma_min, gamma_max):
    """Require 0 < gamma_min <= gamma_max <= 1.0."""
    if not (0 < gamma_min <= gamma_max <= 1.0):
        raise ValueError(
            "IMAGE_ENHANCE_GAMMA_MIN and IMAGE_ENHANCE_GAMMA_MAX must satisfy "
            f"0 < min <= max <= 1.0 (got {gamma_min!r} and {gamma_max!r})"
        )


@dataclass(frozen=True)
class EnhanceSettings:
    target_mean: float = DEFAULT_TARGET_MEAN
    gamma_min: float = DEFAULT_GAMMA_MIN
    gamma_max: float = DEFAULT_GAMMA_MAX
    gamma_alpha: float = DEFAULT_GAMMA_ALPHA
    clahe_clip: float = DEFAULT_CLAHE_CLIP
    clahe_tile: int = DEFAULT_CLAHE_TILE


def settings_from_config(config):
    """Build EnhanceSettings from a mapping (Flask config), neutral defaults."""
    return EnhanceSettings(
        target_mean=config.get("IMAGE_ENHANCE_TARGET_MEAN", DEFAULT_TARGET_MEAN),
        gamma_min=config.get("IMAGE_ENHANCE_GAMMA_MIN", DEFAULT_GAMMA_MIN),
        gamma_max=config.get("IMAGE_ENHANCE_GAMMA_MAX", DEFAULT_GAMMA_MAX),
        gamma_alpha=config.get("IMAGE_ENHANCE_GAMMA_ALPHA", DEFAULT_GAMMA_ALPHA),
        clahe_clip=config.get("IMAGE_ENHANCE_CLAHE_CLIP", DEFAULT_CLAHE_CLIP),
        clahe_tile=config.get("IMAGE_ENHANCE_CLAHE_TILE", DEFAULT_CLAHE_TILE),
    )


# ------------------------------------------------------------------- statistics


def luminance_stats(frame_bgr):
    """(mean, p2, p98) of the Lab L channel (0-255) of a downscaled copy."""
    import cv2
    import numpy as np

    height, width = frame_bgr.shape[:2]
    if width > STATS_MAX_WIDTH:
        scale = STATS_MAX_WIDTH / width
        small = cv2.resize(
            frame_bgr,
            (STATS_MAX_WIDTH, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = frame_bgr
    lightness = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0]
    p2, p98 = np.percentile(lightness, [2, 98])
    return float(lightness.mean()), float(p2), float(p98)


def compute_raw_gamma(mean, target_mean, gamma_min, gamma_max):
    """Gamma that maps the mean lightness onto the target (1.0 when not dark)."""
    if mean >= DARK_RATIO * target_mean:
        return 1.0
    gamma = math.log(target_mean / 255.0) / math.log(max(mean, 1.0) / 255.0)
    return max(gamma_min, min(gamma_max, gamma))


def smooth_gamma(device_id, raw, alpha, gamma_min=DEFAULT_GAMMA_MIN):
    """Per-device exponential moving average of the gamma."""
    previous = _gamma_state.get(device_id)
    if previous is None:
        value = raw
    else:
        value = alpha * raw + (1.0 - alpha) * previous
        value = max(gamma_min, min(1.0, value))
    _gamma_state[device_id] = value
    return value


def get_gamma_state(device_id):
    return _gamma_state.get(device_id)


def reset_state(device_id=None):
    if device_id is None:
        _gamma_state.clear()
    else:
        _gamma_state.pop(device_id, None)


# ------------------------------------------------------------------ enhancement


def enhance_frame(frame_bgr, device_id, settings):
    """Return an enhanced copy of frame_bgr, or None when it needs nothing."""
    import cv2
    import numpy as np

    mean, p2, p98 = luminance_stats(frame_bgr)
    dark = mean < DARK_RATIO * settings.target_mean
    low_contrast = (p98 - p2) < LOW_CONTRAST_RANGE
    raw_gamma = (
        compute_raw_gamma(
            mean, settings.target_mean, settings.gamma_min, settings.gamma_max
        )
        if dark
        else 1.0
    )
    # Always update the average (neutral 1.0 for good frames) so it decays
    # toward neutral when the scene brightens.
    gamma = smooth_gamma(
        device_id, raw_gamma, settings.gamma_alpha, settings.gamma_min
    )
    if not dark and not low_contrast:
        return None

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0]
    if dark:
        lightness = cv2.bilateralFilter(
            lightness, DENOISE_DIAMETER, DENOISE_SIGMA_COLOR, DENOISE_SIGMA_SPACE
        )
    if gamma < 0.999:
        table = np.array(
            [255.0 * (i / 255.0) ** gamma for i in range(256)]
        ).round().astype(np.uint8)
        lightness = cv2.LUT(lightness, table)
    clahe = cv2.createCLAHE(
        clipLimit=settings.clahe_clip,
        tileGridSize=(settings.clahe_tile, settings.clahe_tile),
    )
    lightness = clahe.apply(lightness)
    lab[:, :, 0] = lightness
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance_jpeg_bytes(data, device_id, settings=None):
    """Return enhanced JPEG bytes, or data itself when nothing changes.

    Never raises: undecodable, oversized or failing input is returned as is.
    """
    if settings is None:
        settings = EnhanceSettings()
    try:
        import cv2
        import numpy as np
        from PIL import Image

        try:
            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
        except Exception:
            logger.warning("image enhancement skipped: cannot read image header")
            return data
        if width * height > MAX_ENHANCE_PIXELS:
            logger.warning("image enhancement skipped: image too large")
            return data

        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            logger.warning("image enhancement skipped: cannot decode image")
            return data
        enhanced = enhance_frame(frame, device_id, settings)
        if enhanced is None:
            return data
        ok, encoded = cv2.imencode(
            ".jpg", enhanced, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        if not ok:
            logger.warning("image enhancement skipped: cannot encode image")
            return data
        return encoded.tobytes()
    except Exception as exc:
        logger.warning("image enhancement failed, using original frame: %s", exc)
        return data


def enhance_file_in_place(path, device_id, settings=None):
    """Enhance the JPEG at path, rewriting it only when it changed."""
    with open(path, "rb") as source:
        data = source.read()
    result = enhance_jpeg_bytes(data, device_id, settings)
    if result is not data:
        with open(path, "wb") as target:
            target.write(result)
