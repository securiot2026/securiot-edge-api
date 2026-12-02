"""Camera frame rotation (CAMERA_ROTATION).

The ESP32-CAM on this rig is mounted rotated, so its frames arrive lying on
their side. Rotating the frame before YOLO, face recognition and the live
feed cache makes every consumer see a vertical image.

Rotation is counterclockwise: 90 turns the image 90 degrees counterclockwise
(cv2.ROTATE_90_COUNTERCLOCKWISE), 270 turns it 90 degrees clockwise.

This module imports only stdlib, numpy, cv2 and PIL; it must never import
from app.config or from the app package namespace, because app/config.py
imports parse_rotation from here. cv2 is imported lazily inside the functions
that need it so that importing app.config stays cheap.
"""

import io

VALID_ROTATIONS = (0, 90, 180, 270)

# Same 4096-per-side ceiling /frames already enforces on declared dimensions.
# Defends the CPU-bound decode against a small JPEG that expands to a huge raster.
MAX_ROTATE_PIXELS = 4096 * 4096

JPEG_QUALITY = 90


def parse_rotation(value, name="CAMERA_ROTATION"):
    """Return value as an int in VALID_ROTATIONS or raise ValueError.

    Accepts ints and numeric strings (surrounding whitespace allowed). Anything
    else is rejected, never normalized, so a typo cannot silently apply a
    wrong rotation.
    """
    message = f"{name} must be one of 0, 90, 180, 270 (got {value!r})"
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
    if number not in VALID_ROTATIONS:
        raise ValueError(message)
    return number


def rotate_frame(frame, rotation):
    """Rotate a numpy image array counterclockwise by rotation degrees."""
    if rotation == 0:
        return frame
    import cv2

    code = {
        90: cv2.ROTATE_90_COUNTERCLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_CLOCKWISE,
    }[rotation]
    return cv2.rotate(frame, code)


def rotated_dimensions(width, height, rotation):
    """(width, height) of an image of the given size after rotation."""
    if rotation in (90, 270):
        return height, width
    return width, height


def rotate_jpeg_bytes(data, rotation):
    """Return JPEG bytes rotated by rotation degrees.

    rotation 0 returns data unchanged (no decode, no re-encode). Raises
    ValueError for undecodable data or a raster above MAX_ROTATE_PIXELS.
    """
    if rotation == 0:
        return data

    import cv2
    import numpy as np
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
    except Exception as exc:
        raise ValueError("cannot read image header") from exc
    if width * height > MAX_ROTATE_PIXELS:
        raise ValueError("image too large to rotate")

    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("cannot decode image")
    rotated = rotate_frame(frame, rotation)
    ok, encoded = cv2.imencode(
        ".jpg", rotated, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not ok:
        raise ValueError("cannot encode rotated image")
    return encoded.tobytes()


def rotate_file_in_place(path, rotation):
    """Rotate the JPEG at path, rewriting the same path (filename preserved)."""
    if rotation == 0:
        return
    with open(path, "rb") as source:
        data = source.read()
    rotated = rotate_jpeg_bytes(data, rotation)
    with open(path, "wb") as target:
        target.write(rotated)
