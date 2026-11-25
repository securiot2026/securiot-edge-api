import io
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from app import create_app
from app import frame_rotation
from app.frame_cache import get_latest_frame
from app.frame_rotation import (
    parse_rotation,
    rotate_file_in_place,
    rotate_frame,
    rotate_jpeg_bytes,
    rotated_dimensions,
)

EDGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- parse_rotation


@pytest.mark.parametrize(
    "value,expected",
    [(0, 0), (90, 90), (180, 180), (270, 270), ("0", 0), ("90", 90), (" 270 ", 270)],
)
def test_parse_rotation_accepts_valid_values(value, expected):
    result = parse_rotation(value)
    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize(
    "value", [45, -90, 360, 90.5, "90.5", "abc", "", None, True, False]
)
def test_parse_rotation_rejects_invalid_values(value):
    with pytest.raises(ValueError) as exc:
        parse_rotation(value)
    message = str(exc.value)
    assert "CAMERA_ROTATION" in message
    for valid in ("0", "90", "180", "270"):
        assert valid in message


# ----------------------------------------------------------------- rotate_frame


def _tiny():
    # 2 rows x 3 columns, six distinct pixel values.
    return np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)


def test_rotate_frame_zero_returns_same_pixels():
    assert np.array_equal(rotate_frame(_tiny(), 0), _tiny())


def test_rotate_frame_90_is_counterclockwise():
    expected = np.array([[3, 6], [2, 5], [1, 4]], dtype=np.uint8)
    result = rotate_frame(_tiny(), 90)
    assert result.shape == (3, 2)
    assert np.array_equal(result, expected)


def test_rotate_frame_180_reverses_both_axes():
    expected = np.array([[6, 5, 4], [3, 2, 1]], dtype=np.uint8)
    assert np.array_equal(rotate_frame(_tiny(), 180), expected)


def test_rotate_frame_270_is_clockwise():
    expected = np.array([[4, 1], [5, 2], [6, 3]], dtype=np.uint8)
    result = rotate_frame(_tiny(), 270)
    assert result.shape == (3, 2)
    assert np.array_equal(result, expected)


@pytest.mark.parametrize(
    "rotation,expected",
    [(0, (640, 480)), (180, (640, 480)), (90, (480, 640)), (270, (480, 640))],
)
def test_rotated_dimensions(rotation, expected):
    assert rotated_dimensions(640, 480, rotation) == expected


# -------------------------------------------------------------- rotate_jpeg_bytes


def _red_blue_jpeg(width=640, height=480):
    """Left half red, right half blue."""
    image = Image.new("RGB", (width, height), (255, 0, 0))
    image.paste((0, 0, 255), (width // 2, 0, width, height))
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=95)
    return output.getvalue()


def _open(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def _is_blue(pixel):
    return pixel[2] > 150 and pixel[0] < 100


def _is_red(pixel):
    return pixel[0] > 150 and pixel[2] < 100


def test_rotate_jpeg_bytes_zero_returns_identical_bytes():
    data = _red_blue_jpeg()
    assert rotate_jpeg_bytes(data, 0) is data


def test_rotate_jpeg_bytes_90_puts_blue_on_top_red_at_bottom():
    result = _open(rotate_jpeg_bytes(_red_blue_jpeg(), 90))
    assert result.size == (480, 640)
    assert _is_blue(result.getpixel((240, 20)))
    assert _is_red(result.getpixel((240, 620)))


def test_rotate_jpeg_bytes_180_keeps_size_and_blue_on_left():
    result = _open(rotate_jpeg_bytes(_red_blue_jpeg(), 180))
    assert result.size == (640, 480)
    assert _is_blue(result.getpixel((20, 240)))
    assert _is_red(result.getpixel((620, 240)))


def test_rotate_jpeg_bytes_270_puts_red_on_top():
    result = _open(rotate_jpeg_bytes(_red_blue_jpeg(), 270))
    assert result.size == (480, 640)
    assert _is_red(result.getpixel((240, 20)))
    assert _is_blue(result.getpixel((240, 620)))


def test_rotate_jpeg_bytes_rejects_undecodable_bytes():
    with pytest.raises(ValueError):
        rotate_jpeg_bytes(b"not an image at all", 90)


def test_rotate_jpeg_bytes_rejects_oversized_raster_before_decode(monkeypatch):
    monkeypatch.setattr(frame_rotation, "MAX_ROTATE_PIXELS", 100)

    def explode(*args, **kwargs):
        raise AssertionError("cv2 decode must not run for an oversized raster")

    import cv2

    monkeypatch.setattr(cv2, "imdecode", explode)
    with pytest.raises(ValueError):
        rotate_jpeg_bytes(_red_blue_jpeg(), 90)


def test_rotate_file_in_place_rewrites_same_path(tmp_path):
    path = tmp_path / "person_left.jpg"
    path.write_bytes(_red_blue_jpeg())
    rotate_file_in_place(str(path), 90)
    assert path.exists()
    assert _open(path.read_bytes()).size == (480, 640)


def test_rotate_file_in_place_zero_does_not_touch_file(tmp_path):
    data = _red_blue_jpeg()
    path = tmp_path / "frame.jpg"
    path.write_bytes(data)
    rotate_file_in_place(str(path), 0)
    assert path.read_bytes() == data


# ----------------------------------------------------------------------- Config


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
            "from app.config import Config; "
            "print(repr(Config.CAMERA_ROTATION))",
        ],
        cwd=EDGE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_config_rejects_invalid_camera_rotation():
    result = _config_subprocess(CAMERA_ROTATION="45")
    assert result.returncode != 0
    assert "CAMERA_ROTATION" in result.stderr


def test_config_loads_camera_rotation_as_int():
    result = _config_subprocess(CAMERA_ROTATION="90")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "90"


# --------------------------------------------------------------- /frames wiring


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


class RotatedConfig(FakeConfig):
    CAMERA_ROTATION = 90


class ZeroRotationConfig(FakeConfig):
    CAMERA_ROTATION = 0


def _client(config):
    return create_app(config_object=config, start_relay=False).test_client()


def _post(client, device_id, filename="frame.jpg", data=None, extra=None):
    form = {
        "device_id": device_id,
        "zone_id": "zone-1",
        "frame": (io.BytesIO(data if data is not None else _red_blue_jpeg()), filename),
    }
    if extra:
        form.update(extra)
    return client.post(
        "/frames",
        data=form,
        headers={"X-Device-Key": "testsecret"},
        content_type="multipart/form-data",
    )


class _SizeRecordingDetector:
    def __init__(self):
        self.sizes = []

    def detect(self, path):
        with Image.open(path) as img:
            self.sizes.append(img.size)
        self.last_basename = os.path.basename(path)
        return []


def test_frames_rotation_90_reaches_detector_recognizer_and_cache(monkeypatch):
    class FaceRotatedConfig(RotatedConfig):
        FACE_RECOGNITION_ENABLED = True

    detector = _SizeRecordingDetector()
    recognizer_sizes = []

    class Recognizer:
        def recognize_path(self, path):
            with Image.open(path) as img:
                recognizer_sizes.append(img.size)
            return []

    monkeypatch.setattr("app.frames.get_detector", lambda config: detector)
    monkeypatch.setattr(
        "app.frames.get_face_recognizer", lambda config: Recognizer()
    )
    client = _client(FaceRotatedConfig)
    device = "rot-all-stages"

    with client.application.app_context():
        response = _post(client, device, filename="my_frame.jpg")

    assert response.status_code == 200
    assert detector.sizes == [(480, 640)]
    assert detector.last_basename == "my_frame.jpg"
    assert recognizer_sizes == [(480, 640)]
    cached = _open(get_latest_frame(device)["jpeg_bytes"])
    assert cached.size == (480, 640)
    assert _is_blue(cached.getpixel((240, 20)))
    assert _is_red(cached.getpixel((240, 620)))


@pytest.mark.parametrize("config", [FakeConfig, ZeroRotationConfig])
def test_frames_without_rotation_keeps_bytes_identical(monkeypatch, config):
    detector = _SizeRecordingDetector()
    monkeypatch.setattr("app.frames.get_detector", lambda cfg: detector)
    client = _client(config)
    device = "rot-none-%s" % config.__name__
    data = _red_blue_jpeg()

    with client.application.app_context():
        response = _post(client, device, data=data)

    assert response.status_code == 200
    assert detector.sizes == [(640, 480)]
    assert get_latest_frame(device)["jpeg_bytes"] == data


def test_frames_rotation_90_tracking_uses_rotated_dimensions():
    client = _client(RotatedConfig)
    device = "rot-tracking"

    with client.application.app_context():
        _post(client, device, filename="person_left.jpg")
        second = _post(client, device, filename="person_left.jpg")

    body = second.get_json()
    assert body["pan_delta"] == pytest.approx(-0.41667, abs=1e-4)
    assert body["tilt_delta"] == pytest.approx(-0.09375, abs=1e-4)


def test_frames_rotation_failure_returns_400_and_cleans_temp_dir(monkeypatch):
    created = []
    real_mkdtemp = __import__("tempfile").mkdtemp

    def tracking_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    def boom(path, rotation):
        raise ValueError("cannot rotate")

    monkeypatch.setattr("app.frames.tempfile.mkdtemp", tracking_mkdtemp)
    monkeypatch.setattr("app.frames.rotate_file_in_place", boom)
    client = _client(RotatedConfig)

    with client.application.app_context():
        response = _post(client, "rot-failure")

    assert response.status_code == 400
    assert response.get_json() == {"error": "invalid image data"}
    assert created and not any(os.path.exists(path) for path in created)
