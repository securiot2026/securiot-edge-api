import io
import math
import os
import subprocess
import sys

import pytest
from PIL import Image

from app import create_app
from app.pan_tilt import compute_pan_tilt, parse_gain, parse_sign

EDGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _legacy(bbox, width, height):
    """Inline reference implementation of the pre-calibration formula."""
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    pan = (cx - width / 2) / (width / 2)
    tilt = (cy - height / 2) / (height / 2)
    return {
        "pan_delta": max(-1.0, min(1.0, pan)),
        "tilt_delta": max(-1.0, min(1.0, tilt)),
    }


def _offsets(bbox, width, height):
    x1, y1, x2, y2 = bbox
    horizontal = ((x1 + x2) / 2 - width / 2) / (width / 2)
    vertical = ((y1 + y2) / 2 - height / 2) / (height / 2)
    return horizontal, vertical


# ------------------------------------------------------------------ defaults

LEGACY_BBOXES = [
    (40, 120, 240, 460),  # left
    (400, 120, 600, 460),  # right
    (270, 120, 470, 460),  # roughly centered
    (270, 20, 370, 100),  # vertically offset (above)
    (-300, 200, 40, 300),  # partly outside, left -> clamp -1.0
    (600, 200, 1200, 300),  # partly outside, right -> clamp 1.0
    (320 - 50, 240 - 50, 320 + 50, 240 + 50),  # exactly centered
]


@pytest.mark.parametrize("bbox", LEGACY_BBOXES)
def test_defaults_match_legacy_formula(bbox):
    assert compute_pan_tilt(bbox, 640, 480) == _legacy(bbox, 640, 480)
    assert compute_pan_tilt(bbox, 480, 640) == _legacy(bbox, 480, 640)


def test_partly_outside_bbox_clamps_exactly():
    left = compute_pan_tilt((-300, 200, 40, 300), 640, 480)
    right = compute_pan_tilt((600, 200, 1200, 300), 640, 480)
    assert left["pan_delta"] == -1.0
    assert right["pan_delta"] == 1.0


# ---------------------------------------------------------------- swap_axes


def test_swap_axes_exchanges_normalized_offsets():
    bbox = (40, 120, 240, 460)
    horizontal, vertical = _offsets(bbox, 480, 640)
    result = compute_pan_tilt(bbox, 480, 640, swap_axes=True)
    assert result["pan_delta"] == pytest.approx(vertical)
    assert result["tilt_delta"] == pytest.approx(horizontal)


# --------------------------------------------------------------------- signs


def test_pan_sign_flips_only_pan():
    bbox = (40, 120, 240, 460)
    base = compute_pan_tilt(bbox, 640, 480)
    result = compute_pan_tilt(bbox, 640, 480, pan_sign=-1)
    assert result["pan_delta"] == pytest.approx(-base["pan_delta"])
    assert result["tilt_delta"] == pytest.approx(base["tilt_delta"])


def test_tilt_sign_flips_only_tilt():
    bbox = (40, 120, 240, 460)
    base = compute_pan_tilt(bbox, 640, 480)
    result = compute_pan_tilt(bbox, 640, 480, tilt_sign=-1)
    assert result["pan_delta"] == pytest.approx(base["pan_delta"])
    assert result["tilt_delta"] == pytest.approx(-base["tilt_delta"])


@pytest.mark.parametrize("swap_axes", [False, True])
def test_signs_are_independent_of_swap(swap_axes):
    bbox = (40, 120, 240, 460)
    base = compute_pan_tilt(bbox, 480, 640, swap_axes=swap_axes)
    result = compute_pan_tilt(
        bbox, 480, 640, swap_axes=swap_axes, pan_sign=-1, tilt_sign=-1
    )
    assert result["pan_delta"] == pytest.approx(-base["pan_delta"])
    assert result["tilt_delta"] == pytest.approx(-base["tilt_delta"])


def test_centered_target_with_negative_sign_is_positive_zero():
    bbox = (320 - 50, 240 - 50, 320 + 50, 240 + 50)
    result = compute_pan_tilt(bbox, 640, 480, pan_sign=-1, tilt_sign=-1)
    assert result["pan_delta"] == 0.0
    assert result["tilt_delta"] == 0.0
    assert math.copysign(1, result["pan_delta"]) == 1
    assert math.copysign(1, result["tilt_delta"]) == 1


# ---------------------------------------------------------------------- gain


def test_gain_multiplies_and_clamps():
    # center x = 320 + 0.2 * 320 = 384; vertically centered.
    result = compute_pan_tilt((384 - 5, 235, 384 + 5, 245), 640, 480, gain=2.5)
    assert result["pan_delta"] == pytest.approx(0.5)

    # 0.5 * 2.5 -> clamped to 1.0
    result = compute_pan_tilt((480 - 5, 235, 480 + 5, 245), 640, 480, gain=2.5)
    assert result["pan_delta"] == 1.0

    # -0.6 * 2.5 -> clamped to -1.0
    result = compute_pan_tilt((128 - 5, 235, 128 + 5, 245), 640, 480, gain=2.5)
    assert result["pan_delta"] == -1.0


def test_gain_keeps_out_of_frame_bbox_within_bounds():
    result = compute_pan_tilt(
        (-900, -900, 2000, 2000), 640, 480, gain=10.0, pan_sign=-1
    )
    for value in result.values():
        assert -1.0 <= value <= 1.0


def test_order_is_swap_then_sign_then_gain_then_clamp():
    bbox = (40, 120, 240, 460)
    horizontal, vertical = _offsets(bbox, 480, 640)
    result = compute_pan_tilt(
        bbox, 480, 640, swap_axes=True, pan_sign=-1, tilt_sign=1, gain=2.0
    )
    assert result["pan_delta"] == pytest.approx(-2 * vertical)
    assert result["tilt_delta"] == pytest.approx(2 * horizontal)


# ------------------------------------------------------------------- parsers


@pytest.mark.parametrize(
    "value,expected", [(1, 1), (-1, -1), ("1", 1), ("+1", 1), ("-1", -1), (" -1 ", -1)]
)
def test_parse_sign_accepts_valid_values(value, expected):
    result = parse_sign(value, "TRACK_PAN_SIGN")
    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize("value", [0, 2, "x", "", None, True, False])
def test_parse_sign_rejects_invalid_values(value):
    with pytest.raises(ValueError) as exc:
        parse_sign(value, "TRACK_PAN_SIGN")
    assert "TRACK_PAN_SIGN" in str(exc.value)
    assert "+1 or -1" in str(exc.value)


@pytest.mark.parametrize("value,expected", [(1, 1.0), ("2.5", 2.5), (" 0.5 ", 0.5)])
def test_parse_gain_accepts_valid_values(value, expected):
    result = parse_gain(value, "TRACK_GAIN")
    assert result == expected
    assert type(result) is float


@pytest.mark.parametrize(
    "value", [0, -1, -0.5, "nan", "inf", "-inf", "abc", "", None, float("nan")]
)
def test_parse_gain_rejects_invalid_values(value):
    with pytest.raises(ValueError) as exc:
        parse_gain(value, "TRACK_GAIN")
    assert "TRACK_GAIN" in str(exc.value)
    assert "greater than 0" in str(exc.value)


# -------------------------------------------------------------------- Config


def _config_subprocess(**overrides):
    env = dict(os.environ)
    env.update(
        {
            "CAMERA_ROTATION": "0",
            "TRACK_SWAP_AXES": "false",
            "TRACK_PAN_SIGN": "1",
            "TRACK_TILT_SIGN": "1",
            "TRACK_GAIN": "1.0",
        }
    )
    env.update(overrides)
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from app.config import Config as C; "
            "print(repr((C.TRACK_SWAP_AXES, C.TRACK_PAN_SIGN, "
            "C.TRACK_TILT_SIGN, C.TRACK_GAIN)))",
        ],
        cwd=EDGE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_config_loads_track_values_with_expected_types():
    result = _config_subprocess(
        TRACK_SWAP_AXES="true",
        TRACK_PAN_SIGN="-1",
        TRACK_TILT_SIGN="+1",
        TRACK_GAIN="2.5",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "(True, -1, 1, 2.5)"


def test_config_rejects_zero_pan_sign():
    result = _config_subprocess(TRACK_PAN_SIGN="0")
    assert result.returncode != 0
    assert "TRACK_PAN_SIGN" in result.stderr


def test_config_rejects_zero_gain():
    result = _config_subprocess(TRACK_GAIN="0")
    assert result.returncode != 0
    assert "TRACK_GAIN" in result.stderr


# ------------------------------------------------------------ /frames wiring


class FakeConfig:
    EDGE_DB_PATH = ":memory:"
    DEVICE_SHARED_SECRET = "testsecret"
    EDGE_ADMIN_API_KEY = "adminsecret"
    CLOUD_API_URL = "http://cloud.example"
    CLOUD_DEVICE_API_KEY = "cloudkey"
    RELAY_INTERVAL_SECONDS = 3600

    DETECTION_BACKEND = "mock"
    YOLO_MODEL_PATH = "yolov8n.pt"
    ALLOWED_OBJECT_CLASS = "backpack"
    DETECTION_CONFIDENCE_THRESHOLD = 0.5
    DETECTION_DEBOUNCE_COUNT = 2
    DOOR_ACTION_COOLDOWN_SECONDS = 30
    COMMAND_EXPIRY_SECONDS = 8


class CalibratedConfig(FakeConfig):
    CAMERA_ROTATION = 90
    TRACK_SWAP_AXES = True
    TRACK_PAN_SIGN = -1
    TRACK_TILT_SIGN = 1
    TRACK_GAIN = 2.0


def _jpeg_bytes():
    output = io.BytesIO()
    Image.new("RGB", (640, 480), (30, 30, 30)).save(output, format="JPEG")
    return output.getvalue()


def _post_person_twice(config, device_id):
    client = create_app(config_object=config, start_relay=False).test_client()
    last = None
    with client.application.app_context():
        for _ in range(2):
            last = client.post(
                "/frames",
                data={
                    "device_id": device_id,
                    "zone_id": "zone-1",
                    "frame": (io.BytesIO(_jpeg_bytes()), "person_left.jpg"),
                },
                headers={"X-Device-Key": "testsecret"},
                content_type="multipart/form-data",
            )
    return last.get_json()


def test_frames_applies_rotation_swap_sign_and_gain():
    body = _post_person_twice(CalibratedConfig, "map-calibrated")
    assert body["pan_delta"] == pytest.approx(0.1875, abs=1e-4)
    assert body["tilt_delta"] == pytest.approx(-0.83333, abs=1e-4)
    assert -1.0 <= body["pan_delta"] <= 1.0
    assert -1.0 <= body["tilt_delta"] <= 1.0


def test_frames_without_track_keys_keeps_legacy_values():
    body = _post_person_twice(FakeConfig, "map-legacy")
    assert body["pan_delta"] == pytest.approx(-0.5625, abs=1e-4)
    assert body["tilt_delta"] == pytest.approx(0.20833, abs=1e-4)
