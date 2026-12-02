"""Pan/tilt delta calculation from a detection bounding box.

Neutral mapping (default TRACK_* values): negative pan_delta means the target
is left of frame center (camera should pan left to re-center it); negative
tilt_delta means the target is above frame center (camera should tilt up).
Both values are normalized to [-1.0, 1.0] and clamped to that range.

With TRACK_SWAP_AXES / TRACK_PAN_SIGN / TRACK_TILT_SIGN / TRACK_GAIN set, the
deltas follow whatever convention makes THIS rig re-center the target: the
sign convention above only describes the neutral mapping, which is why the
signs are calibrated with a live test (see README.md).

Target selection: by default the target is the highest-confidence person (or
allowed-object) detection chosen in app/frames.py. With TRACK_MERGE_BOXES the
person boxes whose IoU is above 0.3 are fused into one union box (torso plus
full body of one person) and the target is the largest fused box.

Tracking chain (compute_tracked_delta), in this exact order:
fused box -> smoothing or alpha-beta filter -> prediction -> dead band -> swap
axes -> signs -> gain -> slew limiter -> clamp to [-1.0, 1.0]. The dead band
threshold is in half-frame units and acts before swap and gain. The slew
limiter compares with the previous SENT delta of the device (0.0 after a reset
or on the first tracked frame). This is a proportional calculation, not a PID
controller. Defaults (dead band 0, smoothing alpha 1.0, filter off, no
prediction, no slew, merge off) keep the exact previous output and create no
per-device state.

TRACK_FILTER=alphabeta REPLACES the EMA smoothing (TRACK_SMOOTHING_ALPHA is not
applied while the filter is on). The filter estimates position and velocity of
the target center with real dt from server timestamps and outputs the position
predicted TRACK_PREDICT_LATENCY_S ahead, which compensates the loop delay of
capture + POST + YOLO + servo ramp. Prediction needs the velocity estimate, so
TRACK_PREDICT_LATENCY_S above 0 requires TRACK_FILTER=alphabeta.

Reset criterion for ALL per-device tracking state (EMA, alpha-beta filter, slew
memory): more than TRACK_RESET_SECONDS elapsed since the previous tracked
frame of that device. The filter dt is clamped to [0.02 s, reset_seconds] so
near-simultaneous frames cannot create velocity spikes. Filtering works on the
target center in rotated-frame pixels, which is equivalent to filtering the
normalized center because normalization is a linear scale per axis.

This module imports only the stdlib: app/config.py imports the parsers from
here, so it must not import from app.config or the app package namespace.
"""

import math
from dataclasses import dataclass

MERGE_IOU_THRESHOLD = 0.3
VALID_FILTER_MODES = ("off", "alphabeta")
MIN_FILTER_DT = 0.02  # seconds

# device_id -> {"cx", "cy", "at"}: EMA smoothing state (in-memory, resets on
# restart; same pattern as app/debounce.py).
_smoothing_state = {}
# device_id -> {"x", "y", "vx", "vy", "at"}: alpha-beta filter state.
_filter_state = {}
# device_id -> {"pan", "tilt", "at"}: previous sent delta (slew limiter).
_delta_state = {}


def compute_pan_tilt(
    bbox,
    frame_width,
    frame_height,
    swap_axes=False,
    pan_sign=1,
    tilt_sign=1,
    gain=1.0,
    deadband=0.0,
    max_delta_step=0.0,
    prev_delta=None,
):
    x1, y1, x2, y2 = bbox
    bbox_center_x = (x1 + x2) / 2
    bbox_center_y = (y1 + y2) / 2

    frame_center_x = frame_width / 2
    frame_center_y = frame_height / 2

    pan_delta = (bbox_center_x - frame_center_x) / (frame_width / 2)
    tilt_delta = (bbox_center_y - frame_center_y) / (frame_height / 2)

    # Dead band: an offset smaller than the threshold (half-frame units, so
    # independent of gain) is zero. Runs before swap and gain; with 0.0 nothing
    # can change.
    if abs(pan_delta) < deadband:
        pan_delta = 0.0
    if abs(tilt_delta) < deadband:
        tilt_delta = 0.0

    # The servo named pan moves the image axis that is vertical after rotation.
    if swap_axes:
        pan_delta, tilt_delta = tilt_delta, pan_delta

    pan_delta = pan_delta * pan_sign * gain
    tilt_delta = tilt_delta * tilt_sign * gain

    # Slew limiter: the sent delta may change by at most max_delta_step from
    # the previous sent delta (0.0 when there is none). Runs after dead band
    # and gain, before the final clamp (prev is inside [-1, 1], so the clamp
    # cannot break the step bound).
    if max_delta_step > 0:
        prev_pan, prev_tilt = prev_delta if prev_delta is not None else (0.0, 0.0)
        pan_delta = max(
            prev_pan - max_delta_step, min(prev_pan + max_delta_step, pan_delta)
        )
        tilt_delta = max(
            prev_tilt - max_delta_step, min(prev_tilt + max_delta_step, tilt_delta)
        )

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


def parse_deadband(value, name):
    """Return value as a finite float in [0, 1), or raise ValueError."""
    message = (
        f"{name} must be a finite number from 0 up to (not including) 1 "
        f"(got {value!r})"
    )
    if isinstance(value, bool) or value is None:
        raise ValueError(message)
    try:
        number = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(number) or number < 0 or number >= 1:
        raise ValueError(message)
    return number


def parse_alpha(value, name):
    """Return value as a finite float in (0, 1], or raise ValueError."""
    message = (
        f"{name} must be a finite number greater than 0 and at most 1 "
        f"(got {value!r})"
    )
    if isinstance(value, bool) or value is None:
        raise ValueError(message)
    try:
        number = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(number) or number <= 0 or number > 1:
        raise ValueError(message)
    return number


def parse_filter_mode(value, name="TRACK_FILTER"):
    """Return "off" or "alphabeta" (whitespace and case ignored) or raise."""
    message = f"{name} must be one of off, alphabeta (got {value!r})"
    if not isinstance(value, str):
        raise ValueError(message)
    mode = value.strip().lower()
    if mode not in VALID_FILTER_MODES:
        raise ValueError(message)
    return mode


def parse_nonneg_float(value, name, maximum):
    """Return value as a finite float in [0, maximum], or raise ValueError."""
    message = f"{name} must be a finite number from 0 to {maximum} (got {value!r})"
    if isinstance(value, bool) or value is None:
        raise ValueError(message)
    try:
        number = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(number) or number < 0 or number > maximum:
        raise ValueError(message)
    return number


def validate_filter_combination(mode, latency_s):
    """Prediction needs the velocity estimate of the alpha-beta filter."""
    if latency_s > 0 and mode == "off":
        raise ValueError(
            "TRACK_PREDICT_LATENCY_S above 0 requires TRACK_FILTER=alphabeta "
            f"(got TRACK_FILTER={mode!r}, TRACK_PREDICT_LATENCY_S={latency_s!r})"
        )


# ------------------------------------------------------------------ box helpers


def box_iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = _area(a) + _area(b) - inter
    if union <= 0:
        return 0.0
    return inter / union


def _area(bbox):
    return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])


def merge_person_boxes(detections, iou_threshold=MERGE_IOU_THRESHOLD):
    """Fuse person detections whose IoU is strictly above the threshold.

    Groups are transitive (union-find). Each group becomes one person
    detection: union box, highest confidence, ordered by first member.
    Non-person detections are ignored.
    """
    persons = [d for d in detections if d["class_name"] == "person"]
    parent = list(range(len(persons)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(len(persons)):
        for j in range(i + 1, len(persons)):
            if box_iou(persons[i]["bbox"], persons[j]["bbox"]) > iou_threshold:
                root_i, root_j = find(i), find(j)
                if root_i != root_j:
                    parent[max(root_i, root_j)] = min(root_i, root_j)

    groups = {}
    for index in range(len(persons)):
        groups.setdefault(find(index), []).append(persons[index])

    merged = []
    for root in sorted(groups):
        members = groups[root]
        boxes = [m["bbox"] for m in members]
        merged.append(
            {
                "class_name": "person",
                "confidence": max(m["confidence"] for m in members),
                "bbox": (
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                ),
            }
        )
    return merged


def select_track_bbox(detections):
    """Bbox of the largest fused person box, or None when there is no person.

    Ties on area go to the higher confidence, then to the first box.
    """
    best = None
    for candidate in merge_person_boxes(detections):
        if best is None:
            best = candidate
            continue
        key = (_area(candidate["bbox"]), candidate["confidence"])
        if key > (_area(best["bbox"]), best["confidence"]):
            best = candidate
    return None if best is None else best["bbox"]


# ---------------------------------------------------------------- EMA smoothing


def _translate_to_center(bbox, cx, cy):
    half_w = (bbox[2] - bbox[0]) / 2
    half_h = (bbox[3] - bbox[1]) / 2
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def smooth_bbox(device_id, bbox, alpha, now, reset_after_seconds=1.0):
    """Exponential moving average of the bbox center, size kept.

    alpha >= 1.0 returns the bbox unchanged and keeps no state. The average
    restarts from the raw center on the first call or when more than
    reset_after_seconds passed since the previous call of the device.
    """
    if alpha >= 1.0:
        _smoothing_state.pop(device_id, None)
        return bbox
    raw_x = (bbox[0] + bbox[2]) / 2
    raw_y = (bbox[1] + bbox[3]) / 2
    previous = _smoothing_state.get(device_id)
    if previous is None or (now - previous["at"]).total_seconds() > reset_after_seconds:
        cx, cy = raw_x, raw_y
    else:
        cx = alpha * raw_x + (1 - alpha) * previous["cx"]
        cy = alpha * raw_y + (1 - alpha) * previous["cy"]
    _smoothing_state[device_id] = {"cx": cx, "cy": cy, "at": now}
    return _translate_to_center(bbox, cx, cy)


def alphabeta_bbox(
    device_id, bbox, now, alpha, beta, latency_s, reset_after_seconds=1.0
):
    """Alpha-beta filter on the bbox center with prediction latency_s ahead.

    The first call, or a call more than reset_after_seconds after the previous
    one, starts from the raw center with zero velocity. dt is clamped to
    [MIN_FILTER_DT, reset_after_seconds]. The returned bbox keeps its size.
    """
    raw_x = (bbox[0] + bbox[2]) / 2
    raw_y = (bbox[1] + bbox[3]) / 2
    previous = _filter_state.get(device_id)
    elapsed = None if previous is None else (now - previous["at"]).total_seconds()
    if previous is None or elapsed > reset_after_seconds:
        state = {"x": raw_x, "y": raw_y, "vx": 0.0, "vy": 0.0, "at": now}
    else:
        dt = max(MIN_FILTER_DT, min(reset_after_seconds, elapsed))
        state = {"at": now}
        for axis, measured in (("x", raw_x), ("y", raw_y)):
            velocity = previous["v" + axis]
            predicted = previous[axis] + velocity * dt
            residual = measured - predicted
            state[axis] = predicted + alpha * residual
            state["v" + axis] = velocity + (beta / dt) * residual
    _filter_state[device_id] = state
    return _translate_to_center(
        bbox,
        state["x"] + state["vx"] * latency_s,
        state["y"] + state["vy"] * latency_s,
    )


def remember_delta(device_id, delta, now):
    """Store the (pan, tilt) pair sent for this device (slew limiter memory)."""
    _delta_state[device_id] = {"pan": delta[0], "tilt": delta[1], "at": now}


def previous_delta(device_id, now, reset_after_seconds):
    """Previous sent (pan, tilt), or None when absent or older than the window."""
    entry = _delta_state.get(device_id)
    if entry is None or (now - entry["at"]).total_seconds() > reset_after_seconds:
        return None
    return entry["pan"], entry["tilt"]


def _all_state_dicts():
    return (_smoothing_state, _filter_state, _delta_state)


def reset_tracking_state(device_id=None):
    """Clear the per-device tracking state (one device or all)."""
    for state in _all_state_dicts():
        if device_id is None:
            state.clear()
        else:
            state.pop(device_id, None)


def has_tracking_state(device_id):
    return any(device_id in state for state in _all_state_dicts())


# -------------------------------------------------------------- tracking chain


@dataclass(frozen=True)
class TrackingSettings:
    swap_axes: bool = False
    pan_sign: int = 1
    tilt_sign: int = 1
    gain: float = 1.0
    deadband: float = 0.0
    smoothing_alpha: float = 1.0
    merge_boxes: bool = False
    reset_seconds: float = 1.0
    filter_mode: str = "off"
    filter_alpha: float = 0.5
    filter_beta: float = 0.15
    predict_latency_s: float = 0.0
    max_delta_step: float = 0.0


def tracking_settings_from_config(config):
    """Build TrackingSettings from a mapping (Flask config), neutral defaults."""
    return TrackingSettings(
        swap_axes=config.get("TRACK_SWAP_AXES", False),
        pan_sign=config.get("TRACK_PAN_SIGN", 1),
        tilt_sign=config.get("TRACK_TILT_SIGN", 1),
        gain=config.get("TRACK_GAIN", 1.0),
        deadband=config.get("TRACK_DEADBAND", 0.0),
        smoothing_alpha=config.get("TRACK_SMOOTHING_ALPHA", 1.0),
        merge_boxes=config.get("TRACK_MERGE_BOXES", False),
        reset_seconds=config.get("TRACK_RESET_SECONDS", 1.0),
        filter_mode=config.get("TRACK_FILTER", "off"),
        filter_alpha=config.get("TRACK_FILTER_ALPHA", 0.5),
        filter_beta=config.get("TRACK_FILTER_BETA", 0.15),
        predict_latency_s=config.get("TRACK_PREDICT_LATENCY_S", 0.0),
        max_delta_step=config.get("TRACK_MAX_DELTA_STEP", 0.0),
    )


def compute_tracked_delta(
    device_id, target_bbox, detections, frame_width, frame_height, now, settings
):
    """Run the tracking chain and return {"pan_delta", "tilt_delta"}.

    Order: fused box (when merge_boxes, falling back to target_bbox) ->
    smoothing or alpha-beta filter (alphabeta REPLACES the EMA and includes the
    prediction) -> compute_pan_tilt (dead band, swap, signs, gain, slew
    limiter, clamp). The previous sent delta is only remembered when the slew
    limiter is on, so with every default no state is created.
    """
    bbox = target_bbox
    if settings.merge_boxes:
        fused = select_track_bbox(detections)
        if fused is not None:
            bbox = fused
    if settings.filter_mode == "alphabeta":
        bbox = alphabeta_bbox(
            device_id,
            bbox,
            now,
            settings.filter_alpha,
            settings.filter_beta,
            settings.predict_latency_s,
            settings.reset_seconds,
        )
    else:
        bbox = smooth_bbox(
            device_id, bbox, settings.smoothing_alpha, now, settings.reset_seconds
        )
    slew = settings.max_delta_step > 0
    prev = previous_delta(device_id, now, settings.reset_seconds) if slew else None
    result = compute_pan_tilt(
        bbox,
        frame_width,
        frame_height,
        swap_axes=settings.swap_axes,
        pan_sign=settings.pan_sign,
        tilt_sign=settings.tilt_sign,
        gain=settings.gain,
        deadband=settings.deadband,
        max_delta_step=settings.max_delta_step,
        prev_delta=prev,
    )
    if slew:
        remember_delta(device_id, (result["pan_delta"], result["tilt_delta"]), now)
    return result
