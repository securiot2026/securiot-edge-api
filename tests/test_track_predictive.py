import datetime
import io
import math
import os
import random
import subprocess
import sys
import types

import pytest
from PIL import Image

from app import create_app
from app.pan_tilt import (
    TrackingSettings,
    alphabeta_bbox,
    compute_pan_tilt,
    compute_tracked_delta,
    has_tracking_state,
    parse_filter_mode,
    parse_nonneg_float,
    previous_delta,
    remember_delta,
    reset_tracking_state,
    smooth_bbox,
    tracking_settings_from_config,
    validate_filter_combination,
)

EDGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T0 = datetime.datetime(2026, 1, 1, 12, 0, 0)
LEFT = (40, 120, 240, 460)


def _at(seconds):
    return T0 + datetime.timedelta(seconds=seconds)


@pytest.fixture(autouse=True)
def _reset_state():
    reset_tracking_state()
    yield
    reset_tracking_state()


def _box(cx, cy=240, width=40, height=80):
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


def _cx(bbox):
    return (bbox[0] + bbox[2]) / 2


def _cy(bbox):
    return (bbox[1] + bbox[3]) / 2


def _legacy(bbox, width, height):
    x1, y1, x2, y2 = bbox
    pan = ((x1 + x2) / 2 - width / 2) / (width / 2)
    tilt = ((y1 + y2) / 2 - height / 2) / (height / 2)
    return {
        "pan_delta": max(-1.0, min(1.0, pan)) + 0.0,
        "tilt_delta": max(-1.0, min(1.0, tilt)) + 0.0,
    }


# ------------------------------------------------------------- alpha-beta filter


def _run_constant_velocity(device_id, latency, steps=40):
    output = None
    measured = None
    for step in range(steps):
        measured = 100 + 200 * (0.2 * step)
        output = alphabeta_bbox(
            device_id, _box(measured), _at(0.2 * step), 0.5, 0.15, latency, 1.0
        )
    return measured, output


def test_alphabeta_converges_on_constant_velocity_without_latency():
    measured, output = _run_constant_velocity("ab-conv-0", 0.0)
    assert abs(_cx(output) - measured) <= 1.0
    assert _cy(output) == pytest.approx(240.0)


def test_alphabeta_output_leads_by_velocity_times_latency():
    measured, output = _run_constant_velocity("ab-conv-lat", 0.25)
    assert abs(_cx(output) - (measured + 50.0)) <= 2.0
    assert _cy(output) == pytest.approx(240.0)


def test_alphabeta_fresh_device_starts_from_measurement():
    output = alphabeta_bbox("ab-fresh", _box(321), _at(0), 0.5, 0.15, 0.25, 1.0)
    assert _cx(output) == 321


def test_alphabeta_gap_resets_but_short_gap_continues():
    alphabeta_bbox("ab-gap", _box(100), _at(0), 0.5, 0.15, 0.25, 1.0)
    alphabeta_bbox("ab-gap", _box(120), _at(0.2), 0.5, 0.15, 0.25, 1.0)
    continued = alphabeta_bbox("ab-gap", _box(140), _at(0.7), 0.5, 0.15, 0.25, 1.0)
    assert _cx(continued) != 140
    restarted = alphabeta_bbox("ab-gap", _box(500), _at(5.7), 0.5, 0.15, 0.25, 1.0)
    assert _cx(restarted) == 500


def test_alphabeta_dt_is_clamped_to_minimum():
    alphabeta_bbox("ab-dt", _box(100), _at(0), 0.5, 0.15, 0.25, 1.0)
    output = alphabeta_bbox("ab-dt", _box(110), _at(0.001), 0.5, 0.15, 0.25, 1.0)
    assert _cx(output) == pytest.approx(123.75, abs=1e-6)
    assert _cx(output) < 140


def test_alphabeta_dt_is_clamped_to_reset_window():
    # 0.9 s gap with a 0.5 s window is a reset, not a huge dt.
    alphabeta_bbox("ab-dtmax", _box(100), _at(0), 0.5, 0.15, 0.0, 0.5)
    output = alphabeta_bbox("ab-dtmax", _box(300), _at(0.9), 0.5, 0.15, 0.0, 0.5)
    assert _cx(output) == 300


def test_alphabeta_keeps_bbox_size():
    alphabeta_bbox("ab-size", _box(100, width=100, height=200), _at(0), 0.5, 0.15, 0.0, 1.0)
    output = alphabeta_bbox(
        "ab-size", _box(130, width=100, height=200), _at(0.2), 0.5, 0.15, 0.25, 1.0
    )
    assert output[2] - output[0] == pytest.approx(100)
    assert output[3] - output[1] == pytest.approx(200)


def test_alphabeta_devices_independent_and_reset_clears_state():
    alphabeta_bbox("ab-a", _box(100), _at(0), 0.5, 0.15, 0.0, 1.0)
    other = alphabeta_bbox("ab-b", _box(400), _at(0), 0.5, 0.15, 0.0, 1.0)
    assert _cx(other) == 400
    assert has_tracking_state("ab-a") and has_tracking_state("ab-b")
    reset_tracking_state("ab-a")
    assert not has_tracking_state("ab-a") and has_tracking_state("ab-b")
    reset_tracking_state()
    assert not has_tracking_state("ab-b")


def test_alphabeta_zero_latency_has_no_extrapolation():
    alphabeta_bbox("ab-nolat", _box(100), _at(0), 0.5, 0.15, 0.0, 1.0)
    output = alphabeta_bbox("ab-nolat", _box(120), _at(0.2), 0.5, 0.15, 0.0, 1.0)
    # position after update: predicted 100, residual 20, alpha 0.5 -> 110
    assert _cx(output) == pytest.approx(110.0)


# ---------------------------------------------------------------- slew limiter


def test_slew_limits_first_frame_from_rest():
    result = compute_pan_tilt(LEFT, 640, 480, max_delta_step=0.35)
    assert result["pan_delta"] == pytest.approx(-0.35)
    assert result["tilt_delta"] == pytest.approx(0.20833, abs=1e-4)


def test_slew_uses_previous_delta():
    right = (400, 120, 600, 460)  # raw pan +0.5625
    result = compute_pan_tilt(right, 640, 480, max_delta_step=0.35, prev_delta=(-0.35, 0.0))
    assert result["pan_delta"] == 0.0


def test_slew_disabled_equals_legacy():
    assert compute_pan_tilt(LEFT, 640, 480) == _legacy(LEFT, 640, 480)
    assert compute_pan_tilt(LEFT, 640, 480, max_delta_step=0.0, prev_delta=(0.9, 0.9)) == _legacy(
        LEFT, 640, 480
    )


def test_slew_acts_after_deadband():
    inside = (310, 230, 330, 250)
    result = compute_pan_tilt(
        inside, 640, 480, deadband=0.15, max_delta_step=0.1, prev_delta=(0.3, 0.0)
    )
    assert result["pan_delta"] == pytest.approx(0.2)
    assert result["tilt_delta"] == 0.0


def test_slew_then_clamp_for_huge_preclamp_value():
    bbox = (694, 230, 714, 250)  # horizontal offset 1.2
    result = compute_pan_tilt(
        bbox, 640, 480, gain=2.5, max_delta_step=0.35, prev_delta=(0.9, 0.0)
    )
    assert result["pan_delta"] == 1.0


def test_slew_property_bounded_and_clamped():
    rng = random.Random(0)
    for _ in range(200):
        x1 = rng.uniform(-400, 900)
        y1 = rng.uniform(-300, 700)
        bbox = (x1, y1, x1 + rng.uniform(10, 500), y1 + rng.uniform(10, 400))
        step = rng.uniform(0.01, 2.0)
        prev = (rng.uniform(-1, 1), rng.uniform(-1, 1))
        result = compute_pan_tilt(
            bbox,
            640,
            480,
            swap_axes=rng.random() < 0.5,
            pan_sign=rng.choice([1, -1]),
            tilt_sign=rng.choice([1, -1]),
            gain=rng.uniform(0.2, 3.0),
            deadband=rng.uniform(0, 0.5),
            max_delta_step=step,
            prev_delta=prev,
        )
        for axis, previous in (("pan_delta", prev[0]), ("tilt_delta", prev[1])):
            assert -1.0 <= result[axis] <= 1.0
            assert abs(result[axis] - previous) <= step + 1e-9


# ---------------------------------------------------------------- delta memory


def test_delta_memory_roundtrip_and_expiry():
    assert previous_delta("dm-none", _at(0), 1.0) is None
    remember_delta("dm-a", (0.25, -0.5), _at(0))
    assert previous_delta("dm-a", _at(0.9), 1.0) == (0.25, -0.5)
    assert previous_delta("dm-a", _at(1.5), 1.0) is None
    remember_delta("dm-b", (0.1, 0.2), _at(0))
    assert has_tracking_state("dm-b")
    reset_tracking_state("dm-b")
    assert previous_delta("dm-b", _at(0.1), 1.0) is None


# --------------------------------------------------------------------- parsers


@pytest.mark.parametrize("value,expected", [("off", "off"), ("alphabeta", "alphabeta"), (" AlphaBeta ", "alphabeta")])
def test_parse_filter_mode_accepts(value, expected):
    assert parse_filter_mode(value) == expected


@pytest.mark.parametrize("value", ["kalman", "", None, True, False, 1])
def test_parse_filter_mode_rejects(value):
    with pytest.raises(ValueError) as exc:
        parse_filter_mode(value)
    assert "TRACK_FILTER" in str(exc.value)


@pytest.mark.parametrize("value", [0, "0", "0.25", 2.0, " 1 "])
def test_parse_nonneg_float_accepts(value):
    assert 0 <= parse_nonneg_float(value, "X", 2.0) <= 2.0


@pytest.mark.parametrize(
    "value", [-0.1, 2.5, float("nan"), float("inf"), "nan", "inf", True, False, None, "abc", ""]
)
def test_parse_nonneg_float_rejects(value):
    with pytest.raises(ValueError) as exc:
        parse_nonneg_float(value, "TRACK_MAX_DELTA_STEP", 2.0)
    assert "TRACK_MAX_DELTA_STEP" in str(exc.value)


def test_validate_filter_combination():
    validate_filter_combination("alphabeta", 0.25)
    validate_filter_combination("alphabeta", 0.0)
    validate_filter_combination("off", 0.0)
    with pytest.raises(ValueError) as exc:
        validate_filter_combination("off", 0.25)
    assert "TRACK_PREDICT_LATENCY_S" in str(exc.value)
    assert "TRACK_FILTER" in str(exc.value)


# ------------------------------------------------------------ compute_tracked_delta


def test_alphabeta_replaces_ema_smoothing():
    ab = TrackingSettings(
        smoothing_alpha=0.5, filter_mode="alphabeta", filter_alpha=0.5, filter_beta=0.15
    )
    ema = TrackingSettings(smoothing_alpha=0.5)
    first = compute_tracked_delta("ch-ab", _box(100), [], 640, 480, _at(0), ab)
    assert first == _legacy(_box(100), 640, 480)
    second_ab = compute_tracked_delta("ch-ab", _box(200), [], 640, 480, _at(0.2), ab)
    compute_tracked_delta("ch-ema", _box(100), [], 640, 480, _at(0), ema)
    second_ema = compute_tracked_delta("ch-ema", _box(200), [], 640, 480, _at(0.2), ema)
    # EMA centre would be 150; alpha-beta position is 150 as well here (alpha 0.5,
    # velocity 0 at the first prediction) but its velocity term is kept, so a
    # third frame separates the two filters.
    third_ab = compute_tracked_delta("ch-ab", _box(300), [], 640, 480, _at(0.4), ab)
    third_ema = compute_tracked_delta("ch-ema", _box(300), [], 640, 480, _at(0.4), ema)
    assert second_ab["pan_delta"] == pytest.approx(second_ema["pan_delta"])
    assert third_ab["pan_delta"] != pytest.approx(third_ema["pan_delta"])
    # With the filter off the EMA still applies exactly as configured.
    assert third_ema["pan_delta"] == pytest.approx(((0.5 * 300 + 0.5 * 150) - 320) / 320)


def test_filter_off_latency_zero_step_zero_equals_stability_behaviour():
    settings = TrackingSettings(smoothing_alpha=0.5, deadband=0.1)
    bboxes = [_box(100), _box(200), _box(330)]
    for index, bbox in enumerate(bboxes):
        result = compute_tracked_delta("ch-off", bbox, [], 640, 480, _at(0.2 * index), settings)
        assert set(result) == {"pan_delta", "tilt_delta"}
    assert has_tracking_state("ch-off")  # EMA state only
    assert previous_delta("ch-off", _at(0.6), 1.0) is None  # no slew memory


@pytest.mark.parametrize("bbox", [LEFT, (400, 120, 600, 460), (270, 120, 470, 460), (-300, 200, 40, 300)])
def test_defaults_equal_legacy_and_create_no_state(bbox):
    result = compute_tracked_delta("ch-default", bbox, [], 640, 480, T0, TrackingSettings())
    assert result == _legacy(bbox, 640, 480)
    assert not has_tracking_state("ch-default")


def test_slew_chain_uses_and_remembers_previous_delta():
    settings = TrackingSettings(max_delta_step=0.35)
    first = compute_tracked_delta("ch-slew", LEFT, [], 640, 480, _at(0), settings)
    assert first["pan_delta"] == pytest.approx(-0.35)
    second = compute_tracked_delta("ch-slew", LEFT, [], 640, 480, _at(0.2), settings)
    # prev -0.35 allows down to -0.7, so the raw -0.5625 passes unchanged.
    assert second["pan_delta"] == pytest.approx(-0.5625)
    # After the reset window the memory is gone and the ramp restarts from rest.
    third = compute_tracked_delta("ch-slew", LEFT, [], 640, 480, _at(5.0), settings)
    assert third["pan_delta"] == pytest.approx(-0.35)


def test_tracking_settings_from_config_neutral_and_explicit():
    neutral = tracking_settings_from_config({})
    assert neutral.filter_mode == "off"
    assert neutral.filter_alpha == 0.5 and neutral.filter_beta == 0.15
    assert neutral.predict_latency_s == 0.0 and neutral.max_delta_step == 0.0
    explicit = tracking_settings_from_config(
        {
            "TRACK_FILTER": "alphabeta",
            "TRACK_FILTER_ALPHA": 0.6,
            "TRACK_FILTER_BETA": 0.2,
            "TRACK_PREDICT_LATENCY_S": 0.25,
            "TRACK_MAX_DELTA_STEP": 0.35,
        }
    )
    assert explicit.filter_mode == "alphabeta"
    assert explicit.filter_alpha == 0.6 and explicit.filter_beta == 0.2
    assert explicit.predict_latency_s == 0.25 and explicit.max_delta_step == 0.35


def test_ema_still_available_when_filter_off():
    out = smooth_bbox("ch-x", _box(100), 0.5, _at(0), 1.0)
    assert _cx(out) == 100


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
        "print([C.TRACK_FILTER, C.TRACK_FILTER_ALPHA, C.TRACK_FILTER_BETA, "
        "C.TRACK_PREDICT_LATENCY_S, C.TRACK_MAX_DELTA_STEP])"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=EDGE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_config_loads_predictive_values_with_types():
    result = _config_subprocess(
        TRACK_FILTER="alphabeta",
        TRACK_FILTER_ALPHA="0.5",
        TRACK_FILTER_BETA="0.15",
        TRACK_PREDICT_LATENCY_S="0.25",
        TRACK_MAX_DELTA_STEP="0.35",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['alphabeta', 0.5, 0.15, 0.25, 0.35]"


def test_config_rejects_latency_without_filter():
    result = _config_subprocess(TRACK_FILTER="off", TRACK_PREDICT_LATENCY_S="0.25")
    assert result.returncode != 0
    assert "TRACK_PREDICT_LATENCY_S" in result.stderr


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


class SlewConfig(FakeConfig):
    TRACK_MAX_DELTA_STEP = 0.35


class PredictiveConfig(FakeConfig):
    TRACK_FILTER = "alphabeta"
    TRACK_FILTER_ALPHA = 0.5
    TRACK_FILTER_BETA = 0.15
    TRACK_PREDICT_LATENCY_S = 0.25


class FilterNoLatencyConfig(PredictiveConfig):
    TRACK_PREDICT_LATENCY_S = 0.0


class FilterOffConfig(FakeConfig):
    TRACK_FILTER = "off"


def _client(config):
    return create_app(config_object=config, start_relay=False).test_client()


def _jpeg():
    output = io.BytesIO()
    Image.new("RGB", (64, 48), (90, 90, 90)).save(output, format="JPEG")
    return output.getvalue()


def _post(client, device_id, filename):
    return client.post(
        "/frames",
        data={
            "device_id": device_id,
            "zone_id": "zone-1",
            "frame": (io.BytesIO(_jpeg()), filename),
        },
        headers={"X-Device-Key": "testsecret"},
        content_type="multipart/form-data",
    )


def test_frames_slew_limiter_ramps_the_sent_delta():
    client = _client(SlewConfig)
    control = _client(FakeConfig)
    sequence = ["person_left.jpg", "person_left.jpg", "person_right.jpg", "person_right.jpg"]
    with client.application.app_context():
        bodies = [_post(client, "pr-slew", name).get_json() for name in sequence]
        raw = [_post(control, "pr-slew-control", name).get_json() for name in sequence]
    assert [b["pan_delta"] for b in bodies[1:]] == pytest.approx([-0.35, 0.0, 0.35])
    assert [b["tilt_delta"] for b in bodies[1:]] == pytest.approx([0.20833] * 3, abs=1e-4)
    assert [b["pan_delta"] for b in raw[1:]] == pytest.approx([-0.5625, 0.5625, 0.5625])


class _Clock:
    """Stand-in for the datetime module: utcnow advances 0.2 s per call."""

    def __init__(self):
        self.calls = 0
        base = datetime.datetime(2026, 1, 1, 12, 0, 0)
        clock = self

        class _Datetime(datetime.datetime):
            @classmethod
            def utcnow(cls):
                value = base + datetime.timedelta(seconds=0.2 * clock.calls)
                clock.calls += 1
                return value

        self.datetime = _Datetime


def _moving_detector():
    state = {"call": 0}

    class Detector:
        def detect(self, path):
            cx = 100 + 10 * state["call"]
            state["call"] += 1
            return [
                {
                    "class_name": "person",
                    "confidence": 0.9,
                    "bbox": (cx - 50, 140, cx + 50, 340),
                }
            ]

    detector = Detector()
    return lambda config: detector


def _last_body(monkeypatch, config, device_id, posts=30):
    clock = _Clock()
    monkeypatch.setattr("app.frames.datetime", types.SimpleNamespace(datetime=clock.datetime))
    monkeypatch.setattr("app.frames.get_detector", _moving_detector())
    client = _client(config)
    body = None
    with client.application.app_context():
        for _ in range(posts):
            body = _post(client, device_id, "frame.jpg").get_json()
    return body


def test_frames_predictive_filter_leads_the_target(monkeypatch):
    body = _last_body(monkeypatch, PredictiveConfig, "pr-lead")
    assert body["pan_delta"] == pytest.approx(0.2578, abs=0.01)
    assert body["tilt_delta"] == pytest.approx(0.0, abs=0.01)


def test_frames_filter_off_tracks_raw_center(monkeypatch):
    body = _last_body(monkeypatch, FilterOffConfig, "pr-off")
    assert body["pan_delta"] == pytest.approx(0.21875, abs=1e-4)


def test_frames_filter_without_latency_follows_measurement(monkeypatch):
    body = _last_body(monkeypatch, FilterNoLatencyConfig, "pr-nolat")
    assert body["pan_delta"] == pytest.approx(0.21875, abs=0.01)
    assert math.isfinite(body["tilt_delta"])
