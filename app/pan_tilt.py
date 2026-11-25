"""Pan/tilt delta calculation from a detection bounding box.

Neutral mapping (default TRACK_* values): negative pan_delta means the target
is left of frame center (camera should pan left to re-center it); negative
tilt_delta means the target is above frame center (camera should tilt up).
Both values are normalized to [-1.0, 1.0] and clamped to that range.

With TRACK_SWAP_AXES / TRACK_PAN_SIGN / TRACK_TILT_SIGN / TRACK_GAIN set, the
deltas follow whatever convention makes THIS rig re-center the target: the
sign convention above only describes the neutral mapping, which is why the
signs are calibrated with a live test (see README.md).

Pipeline: normalized offsets on the supplied (already rotated) frame, swap
axes, multiply by signs, multiply by gain, clamp. This is a simple
proportional calculation, not a PID controller.

This module imports only the stdlib: app/config.py imports the parsers from
here, so it must not import from app.config or the app package namespace.
"""

import math


def compute_pan_tilt(
    bbox,
    frame_width,
    frame_height,
    swap_axes=False,
    pan_sign=1,
    tilt_sign=1,
    gain=1.0,
):
    x1, y1, x2, y2 = bbox
    bbox_center_x = (x1 + x2) / 2
    bbox_center_y = (y1 + y2) / 2

    frame_center_x = frame_width / 2
    frame_center_y = frame_height / 2

    pan_delta = (bbox_center_x - frame_center_x) / (frame_width / 2)
    tilt_delta = (bbox_center_y - frame_center_y) / (frame_height / 2)

    # The servo named pan moves the image axis that is vertical after rotation.
    if swap_axes:
        pan_delta, tilt_delta = tilt_delta, pan_delta

    pan_delta = pan_delta * pan_sign * gain
    tilt_delta = tilt_delta * tilt_sign * gain

    pan_delta = max(-1.0, min(1.0, pan_delta))
    tilt_delta = max(-1.0, min(1.0, tilt_delta))

    # Adding 0.0 turns a negative-signed zero into +0.0 so JSON never shows -0.0.
    return {"pan_delta": pan_delta + 0.0, "tilt_delta": tilt_delta + 0.0}


def parse_sign(value, name):
    """Return value as int +1 or -1, or raise ValueError naming the variable."""
    message = f"{name} must be +1 or -1 (got {value!r})"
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
    if number not in (1, -1):
        raise ValueError(message)
    return number


def parse_gain(value, name):
    """Return value as a finite float greater than 0, or raise ValueError."""
    message = f"{name} must be a finite number greater than 0 (got {value!r})"
    if isinstance(value, bool) or value is None:
        raise ValueError(message)
    try:
        number = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(message)
    return number
