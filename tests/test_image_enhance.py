import hashlib
import io
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest
from PIL import Image

from app import create_app, image_enhance
from app.frame_cache import get_latest_frame
from app.image_enhance import (
    EnhanceSettings,
    compute_raw_gamma,
    enhance_file_in_place,
    enhance_frame,
    enhance_jpeg_bytes,
    get_gamma_state,
    luminance_stats,
    parse_enhance_mode,
    parse_float_range,
    parse_int_range,
    reset_state,
    settings_from_config,
    smooth_gamma,
    validate_gamma_bounds,
)

EDGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SETTINGS = EnhanceSettings()


@pytest.fixture(autouse=True)
def _reset_enhance_state():
    reset_state()
    yield
    reset_state()


# ------------------------------------------------------------ synthetic frames


def _lab_mean(frame):
    import cv2

    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 0].mean())


def _lab_range(frame):
    import cv2

    lightness = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 0]
    p2, p98 = np.percentile(lightness, [2, 98])
    return float(p98 - p2)


def _dark_noisy_frame(width=640, height=480, low=20, high=50, sigma=7.0, seed=0):
    rng = np.random.default_rng(seed)
    row = np.linspace(low, high, width)
    base = np.tile(row, (height, 1))
    base[height // 3 : 2 * height // 3, width // 3 : 2 * width // 3] += 25
    noise = rng.normal(0, sigma, (height, width))
    gray = np.clip(base + noise, 0, 255).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def _very_dark_frame(width=640, height=480, seed=1):
    rng = np.random.default_rng(seed)
    gray = np.clip(rng.normal(8, 2, (height, width)), 0, 255).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def _well_exposed_frame(width=640, height=480, seed=2):
    rng = np.random.default_rng(seed)
    row = np.linspace(30, 225, width)
    base = np.tile(row, (height, 1))
    noise = rng.normal(0, 4, (height, width))
    gray = np.clip(base + noise, 0, 255).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def _low_contrast_frame(width=640, height=480, seed=3):
    rng = np.random.default_rng(seed)
    gray = rng.integers(100, 141, (height, width)).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def _jpeg(frame_bgr, quality=95):
    rgb = frame_bgr[:, :, ::-1]
    output = io.BytesIO()
    Image.fromarray(rgb).save(output, format="JPEG", quality=quality)
    return output.getvalue()


def _decode(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))[:, :, ::-1].copy()


def _mean_brightness_of_bytes(data):
    return float(np.asarray(Image.open(io.BytesIO(data)).convert("L")).mean())


# -------------------------------------------------------------------- parsers


@pytest.mark.parametrize(
    "value,expected",
    [("off", "off"), ("auto", "auto"), (" AUTO ", "auto"), ("Off", "off")],
)
def test_parse_enhance_mode_accepts_valid(value, expected):
    assert parse_enhance_mode(value) == expected


@pytest.mark.parametrize("value", [None, True, False, "on", "bright", "", 1])
def test_parse_enhance_mode_rejects_invalid(value):
    with pytest.raises(ValueError) as exc:
        parse_enhance_mode(value)
    message = str(exc.value)
    assert "IMAGE_ENHANCE" in message
    assert "off" in message and "auto" in message


@pytest.mark.parametrize("value", ["0.5", 0.5, 1, "1", " 0.9 "])
def test_parse_float_range_accepts(value):
    assert 0 < parse_float_range(value, "X", 0, 1, False, True) <= 1


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), "nan", "inf", True, False, None, "abc", 0, -1, 1.5],
)
def test_parse_float_range_rejects(value):
    with pytest.raises(ValueError) as exc:
        parse_float_range(value, "MY_VAR", 0, 1, False, True)
    assert "MY_VAR" in str(exc.value)


def test_parse_float_range_inclusive_flags():
    assert parse_float_range(0, "X", 0, 1, True, True) == 0.0
    with pytest.raises(ValueError):
        parse_float_range(1, "X", 0, 1, True, False)


@pytest.mark.parametrize("value", [1, "8", 32, " 4 "])
def test_parse_int_range_accepts(value):
    result = parse_int_range(value, "T", 1, 32)
    assert type(result) is int


@pytest.mark.parametrize("value", [0, 33, "8.5", 8.5, "abc", None, True, ""])
def test_parse_int_range_rejects(value):
    with pytest.raises(ValueError) as exc:
        parse_int_range(value, "MY_TILE", 1, 32)
    assert "MY_TILE" in str(exc.value)


def test_validate_gamma_bounds():
    validate_gamma_bounds(0.4, 1.0)
    validate_gamma_bounds(0.5, 0.5)
    for low, high in [(0.9, 0.5), (0.0, 1.0), (-0.1, 1.0), (0.4, 1.2)]:
        with pytest.raises(ValueError):
            validate_gamma_bounds(low, high)


# ------------------------------------------------------------- gamma and stats


def test_compute_raw_gamma_neutral_at_or_above_threshold():
    assert compute_raw_gamma(99.0, 110.0, 0.4, 1.0) == 1.0
    assert compute_raw_gamma(200.0, 110.0, 0.4, 1.0) == 1.0


def test_compute_raw_gamma_reference_value():
    assert compute_raw_gamma(55.0, 110.0, 0.4, 1.0) == pytest.approx(0.548, abs=0.002)


def test_compute_raw_gamma_clamps_to_min():
    assert compute_raw_gamma(5.0, 110.0, 0.4, 1.0) == 0.4


def test_compute_raw_gamma_monotonic_and_bounded():
    previous = None
    for mean in range(0, 200, 3):
        value = compute_raw_gamma(float(mean), 110.0, 0.4, 1.0)
        assert 0.4 <= value <= 1.0
        if previous is not None:
            assert value >= previous - 1e-12
        previous = value


def test_luminance_stats_solid_gray():
    frame = np.full((480, 640, 3), 128, np.uint8)
    mean, p2, p98 = luminance_stats(frame)
    # OpenCV 8-bit Lab maps sRGB gray 128 to L = 137 on the 0-255 scale.
    assert 119 <= mean <= 140
    assert p98 - p2 < 3


def test_luminance_stats_black():
    mean, p2, p98 = luminance_stats(np.zeros((480, 640, 3), np.uint8))
    assert mean == 0
    assert p98 == 0


def test_smooth_gamma_first_call_returns_raw():
    assert smooth_gamma("g-first", 0.55, 0.3) == 0.55
    assert get_gamma_state("g-first") == 0.55


def test_smooth_gamma_alternating_sequence_is_damped():
    alpha = 0.3
    previous = smooth_gamma("g-alt", 0.45, alpha)
    for index in range(1, 30):
        raw = 0.80 if index % 2 else 0.45
        current = smooth_gamma("g-alt", raw, alpha)
        assert abs(current - previous) <= alpha * abs(raw - previous) + 1e-12
        assert abs(current - previous) <= alpha * 0.35 + 1e-12
        assert 0.45 - 1e-12 <= current <= 0.80 + 1e-12
        previous = current


def test_smooth_gamma_devices_are_independent_and_reset():
    smooth_gamma("g-a", 0.5, 0.3)
    smooth_gamma("g-b", 0.9, 0.3)
    assert get_gamma_state("g-a") == 0.5
    assert get_gamma_state("g-b") == 0.9
    reset_state("g-a")
    assert get_gamma_state("g-a") is None
    assert get_gamma_state("g-b") == 0.9
    reset_state()
    assert get_gamma_state("g-b") is None


# ----------------------------------------------------------------- enhance_frame


def test_enhance_frame_brightens_dark_noisy_frame_toward_target(monkeypatch):
    import cv2

    frame = _dark_noisy_frame()
    assert _lab_mean(frame) < 50
    calls = []
    real = cv2.bilateralFilter
    monkeypatch.setattr(
        cv2, "bilateralFilter", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    result = enhance_frame(frame, "enh-dark", SETTINGS)
    assert result is not None
    assert result is not frame
    assert result.shape == frame.shape
    assert abs(_lab_mean(result) - 110.0) <= 25
    assert len(calls) == 1


def test_enhance_frame_very_dark_clamps_gamma_and_stays_below_target():
    frame = _very_dark_frame()
    before = _lab_mean(frame)
    result = enhance_frame(frame, "enh-vdark", SETTINGS)
    assert result is not None
    assert get_gamma_state("enh-vdark") == pytest.approx(0.4)
    assert _lab_mean(result) >= 2 * before


def test_enhance_frame_well_exposed_returns_none_and_updates_neutral_gamma():
    result = enhance_frame(_well_exposed_frame(), "enh-good", SETTINGS)
    assert result is None
    assert get_gamma_state("enh-good") == 1.0


def test_enhance_frame_decays_gamma_back_toward_neutral():
    enhance_frame(_dark_noisy_frame(), "enh-decay", SETTINGS)
    dark_gamma = get_gamma_state("enh-decay")
    assert dark_gamma < 0.9
    enhance_frame(_well_exposed_frame(), "enh-decay", SETTINGS)
    assert get_gamma_state("enh-decay") > dark_gamma


def test_enhance_frame_low_contrast_uses_clahe_only(monkeypatch):
    import cv2

    frame = _low_contrast_frame()
    mean, p2, p98 = luminance_stats(frame)
    assert mean > 0.9 * SETTINGS.target_mean
    assert p98 - p2 < 80
    calls = []
    real = cv2.bilateralFilter
    monkeypatch.setattr(
        cv2, "bilateralFilter", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    result = enhance_frame(frame, "enh-lowc", SETTINGS)
    assert result is not None
    assert _lab_range(result) > _lab_range(frame)
    assert get_gamma_state("enh-lowc") == 1.0
    assert calls == []


# ------------------------------------------------------- enhance_jpeg_bytes


def test_enhance_jpeg_bytes_well_exposed_returns_same_object():
    data = _jpeg(_well_exposed_frame())
    assert enhance_jpeg_bytes(data, "jb-good", SETTINGS) is data


def test_enhance_jpeg_bytes_undecodable_returns_same_object():
    data = b"definitely not a jpeg"
    assert enhance_jpeg_bytes(data, "jb-bad", SETTINGS) is data


def test_enhance_jpeg_bytes_oversized_header_skips_decode(monkeypatch):
    import cv2

    monkeypatch.setattr(image_enhance, "MAX_ENHANCE_PIXELS", 100)

    def explode(*args, **kwargs):
        raise AssertionError("cv2 decode must not run for an oversized raster")

    monkeypatch.setattr(cv2, "imdecode", explode)
    data = _jpeg(_dark_noisy_frame())
    assert enhance_jpeg_bytes(data, "jb-big", SETTINGS) is data


def test_enhance_jpeg_bytes_dark_frame_is_brighter_with_same_size():
    data = _jpeg(_dark_noisy_frame())
    result = enhance_jpeg_bytes(data, "jb-dark", SETTINGS)
    assert result is not data
    assert result != data
    assert Image.open(io.BytesIO(result)).size == (640, 480)
    assert _mean_brightness_of_bytes(result) > _mean_brightness_of_bytes(data) + 30


def test_jpeg_quality_is_high():
    assert image_enhance.JPEG_QUALITY >= 90


def test_enhance_jpeg_bytes_never_raises(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(image_enhance, "enhance_frame", boom)
    data = _jpeg(_dark_noisy_frame())
    assert enhance_jpeg_bytes(data, "jb-boom", SETTINGS) is data


def test_enhance_file_in_place_rewrites_dark_and_keeps_name(tmp_path):
    data = _jpeg(_dark_noisy_frame())
    path = tmp_path / "person_left.jpg"
    path.write_bytes(data)
    enhance_file_in_place(str(path), "fp-dark", SETTINGS)
    assert path.exists()
    assert path.read_bytes() != data


def test_enhance_file_in_place_leaves_good_frame_untouched(tmp_path):
    data = _jpeg(_well_exposed_frame())
    path = tmp_path / "frame.jpg"
    path.write_bytes(data)
    before = path.stat().st_mtime_ns
    enhance_file_in_place(str(path), "fp-good", SETTINGS)
    assert path.read_bytes() == data
    assert path.stat().st_mtime_ns == before


# ------------------------------------------------------------------- time budget


def test_enhancement_time_budget_is_loose():
    frame = _dark_noisy_frame()
    data = _jpeg(frame)
    enhance_frame(frame, "t-frame", SETTINGS)
    enhance_jpeg_bytes(data, "t-bytes", SETTINGS)

    def median_ms(function):
        samples = []
        for _ in range(10):
            start = time.perf_counter()
            function()
            samples.append((time.perf_counter() - start) * 1000.0)
        return statistics.median(samples)

    assert median_ms(lambda: enhance_frame(frame, "t-frame", SETTINGS)) < 60
    assert median_ms(lambda: enhance_jpeg_bytes(data, "t-bytes", SETTINGS)) < 100


# ------------------------------------------------------------------------ Config


_ALL_ENV = {
    "CAMERA_ROTATION": "0",
    "TRACK_SWAP_AXES": "false",
    "TRACK_PAN_SIGN": "1",
    "TRACK_TILT_SIGN": "1",
    "TRACK_GAIN": "1.0",
    "TRACK_DEADBAND": "0.0",
    "TRACK_SMOOTHING_ALPHA": "1.0",
    "TRACK_MERGE_BOXES": "false",
    "TRACK_RESET_SECONDS": "1.0",
    "TRACK_FILTER": "off",
    "TRACK_FILTER_ALPHA": "0.5",
    "TRACK_FILTER_BETA": "0.15",
    "TRACK_PREDICT_LATENCY_S": "0.0",
    "TRACK_MAX_DELTA_STEP": "0.0",
    "IMAGE_ENHANCE": "off",
    "IMAGE_ENHANCE_TARGET_MEAN": "110",
    "IMAGE_ENHANCE_GAMMA_MIN": "0.4",
    "IMAGE_ENHANCE_GAMMA_MAX": "1.0",
    "IMAGE_ENHANCE_GAMMA_ALPHA": "0.3",
    "IMAGE_ENHANCE_CLAHE_CLIP": "2.0",
    "IMAGE_ENHANCE_CLAHE_TILE": "8",
}


def _config_subprocess(**overrides):
    env = dict(os.environ)
    env.update(_ALL_ENV)
    env.update(overrides)
    code = (
        "from app.config import Config as C; "
        "print([C.IMAGE_ENHANCE, C.IMAGE_ENHANCE_TARGET_MEAN, "
        "C.IMAGE_ENHANCE_GAMMA_MIN, C.IMAGE_ENHANCE_GAMMA_MAX, "
        "C.IMAGE_ENHANCE_GAMMA_ALPHA, C.IMAGE_ENHANCE_CLAHE_CLIP, "
        "C.IMAGE_ENHANCE_CLAHE_TILE])"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=EDGE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_config_rejects_invalid_image_enhance():
    result = _config_subprocess(IMAGE_ENHANCE="bright")
    assert result.returncode != 0
    assert "IMAGE_ENHANCE" in result.stderr


def test_config_loads_image_enhance_values_with_types():
    result = _config_subprocess(
        IMAGE_ENHANCE="auto",
        IMAGE_ENHANCE_TARGET_MEAN="120",
        IMAGE_ENHANCE_GAMMA_MIN="0.5",
        IMAGE_ENHANCE_GAMMA_MAX="0.9",
        IMAGE_ENHANCE_GAMMA_ALPHA="0.25",
        IMAGE_ENHANCE_CLAHE_CLIP="3.0",
        IMAGE_ENHANCE_CLAHE_TILE="6",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['auto', 120.0, 0.5, 0.9, 0.25, 3.0, 6]"


def test_settings_from_config_defaults_when_keys_absent():
    settings = settings_from_config({})
    assert settings == EnhanceSettings()
    assert settings.target_mean == 110.0 and settings.clahe_tile == 8
    custom = settings_from_config({"IMAGE_ENHANCE_TARGET_MEAN": 90.0})
    assert custom.target_mean == 90.0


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
    FACE_RECOGNITION_ENABLED = True


class AutoConfig(FakeConfig):
    IMAGE_ENHANCE = "auto"


class OffConfig(FakeConfig):
    IMAGE_ENHANCE = "off"


class AutoRotatedConfig(AutoConfig):
    CAMERA_ROTATION = 90


def _client(config):
    return create_app(config_object=config, start_relay=False).test_client()


def _post(client, device_id, data, filename="frame.jpg"):
    return client.post(
        "/frames",
        data={
            "device_id": device_id,
            "zone_id": "zone-1",
            "frame": (io.BytesIO(data), filename),
        },
        headers={"X-Device-Key": "testsecret"},
        content_type="multipart/form-data",
    )


class _Probe:
    """Records, at call time, what the detector or recognizer is given."""

    def __init__(self):
        self.digests = []
        self.means = []
        self.sizes = []
        self.basenames = []

    def _look(self, path):
        with open(path, "rb") as handle:
            raw = handle.read()
        self.digests.append(hashlib.sha256(raw).hexdigest())
        self.means.append(_mean_brightness_of_bytes(raw))
        self.sizes.append(Image.open(io.BytesIO(raw)).size)
        self.basenames.append(os.path.basename(path))


class _Detector(_Probe):
    def detect(self, path):
        self._look(path)
        return []


class _Recognizer(_Probe):
    def recognize_path(self, path):
        self._look(path)
        return []


def _install(monkeypatch):
    detector = _Detector()
    recognizer = _Recognizer()
    monkeypatch.setattr("app.frames.get_detector", lambda config: detector)
    monkeypatch.setattr("app.frames.get_face_recognizer", lambda config: recognizer)
    return detector, recognizer


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def test_frames_auto_dark_frame_same_enhanced_bytes_everywhere(monkeypatch):
    detector, recognizer = _install(monkeypatch)
    client = _client(AutoConfig)
    device = "fr-auto-dark"
    data = _jpeg(_dark_noisy_frame())

    with client.application.app_context():
        response = _post(client, device, data, filename="my_dark.jpg")

    assert response.status_code == 200
    assert len(detector.digests) == 1 and len(recognizer.digests) == 1
    assert detector.digests[0] == recognizer.digests[0]
    assert detector.digests[0] != _sha(data)
    assert detector.means[0] > _mean_brightness_of_bytes(data) + 30
    cached = get_latest_frame(device)["jpeg_bytes"]
    assert _sha(cached) == detector.digests[0]
    assert detector.basenames == ["my_dark.jpg"]
    assert recognizer.basenames == ["my_dark.jpg"]


@pytest.mark.parametrize("config", [FakeConfig, OffConfig])
def test_frames_without_enhancement_keeps_bytes_identical(monkeypatch, config):
    detector, recognizer = _install(monkeypatch)
    client = _client(config)
    device = "fr-off-%s" % config.__name__
    data = _jpeg(_dark_noisy_frame())

    with client.application.app_context():
        response = _post(client, device, data)

    assert response.status_code == 200
    assert detector.digests == [_sha(data)]
    assert recognizer.digests == [_sha(data)]
    assert get_latest_frame(device)["jpeg_bytes"] == data


def test_frames_auto_well_exposed_frame_is_identical(monkeypatch):
    detector, recognizer = _install(monkeypatch)
    client = _client(AutoConfig)
    device = "fr-auto-good"
    data = _jpeg(_well_exposed_frame())

    with client.application.app_context():
        response = _post(client, device, data)

    assert response.status_code == 200
    assert detector.digests == [_sha(data)]
    assert get_latest_frame(device)["jpeg_bytes"] == data


def test_frames_auto_with_rotation_enhances_the_rotated_image(monkeypatch):
    detector, recognizer = _install(monkeypatch)
    client = _client(AutoRotatedConfig)
    device = "fr-auto-rot"
    data = _jpeg(_dark_noisy_frame())

    with client.application.app_context():
        response = _post(client, device, data)

    assert response.status_code == 200
    assert detector.sizes == [(480, 640)]
    assert detector.means[0] > _mean_brightness_of_bytes(data) + 30
    assert _sha(get_latest_frame(device)["jpeg_bytes"]) == detector.digests[0]


def _record_mkdtemp(monkeypatch):
    created = []
    real = __import__("tempfile").mkdtemp

    def tracking(*args, **kwargs):
        path = real(*args, **kwargs)
        created.append(path)
        return path

    monkeypatch.setattr("app.frames.tempfile.mkdtemp", tracking)
    return created


def test_frames_fire_heuristic_reads_pre_enhancement_frame(monkeypatch):
    detector, recognizer = _install(monkeypatch)
    created = _record_mkdtemp(monkeypatch)
    import app.frames as frames_module

    real_evaluate = frames_module.evaluate
    fire_digests = []

    def spy_evaluate(*args, **kwargs):
        path = kwargs.get("image_path")
        if path is not None:
            with open(path, "rb") as handle:
                fire_digests.append(_sha(handle.read()))
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr("app.frames.evaluate", spy_evaluate)
    client = _client(AutoConfig)
    data = _jpeg(_dark_noisy_frame())

    with client.application.app_context():
        response = _post(client, "fr-fire", data)

    assert response.status_code == 200
    assert fire_digests == [_sha(data)]
    assert detector.digests[0] != _sha(data)
    assert created and not any(os.path.exists(path) for path in created)


def test_frames_temp_dir_removed_on_detector_error(monkeypatch):
    created = _record_mkdtemp(monkeypatch)

    class Exploding:
        def detect(self, path):
            raise RuntimeError("boom")

    monkeypatch.setattr("app.frames.get_detector", lambda config: Exploding())
    client = _client(AutoConfig)

    with client.application.app_context():
        response = _post(client, "fr-detector-error", _jpeg(_dark_noisy_frame()))

    assert response.status_code == 400
    assert created and not any(os.path.exists(path) for path in created)
