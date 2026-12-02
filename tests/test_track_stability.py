import datetime
import io
import math
import os
import subprocess
import sys

import pytest
from PIL import Image

from app import create_app, pan_tilt
from app.pan_tilt import (
    MERGE_IOU_THRESHOLD,
    TrackingSettings,
    box_iou,
    compute_pan_tilt,
    compute_tracked_delta,
    has_tracking_state,
    merge_person_boxes,
    parse_alpha,
    parse_deadband,
    reset_tracking_state,
    select_track_bbox,
    smooth_bbox,
    tracking_settings_from_config,
)

EDGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T0 = datetime.datetime(2026, 1, 1, 12, 0, 0)


@pytest.fixture(autouse=True)
def _reset_state():
    reset_tracking_state()
    yield
    reset_tracking_state()


def _legacy(bbox, width, height):
    x1, y1, x2, y2 = bbox
    pan = ((x1 + x2) / 2 - width / 2) / (width / 2)
    tilt = ((y1 + y2) / 2 - height / 2) / (height / 2)
    return {
        "pan_delta": max(-1.0, min(1.0, pan)) + 0.0,
        "tilt_delta": max(-1.0, min(1.0, tilt)) + 0.0,
    }


LEGACY_BBOXES = [
    (40, 120, 240, 460),
    (400, 120, 600, 460),
    (270, 120, 470, 460),
    (270, 20, 370, 100),
    (-300, 200, 40, 300),
    (600, 200, 1200, 300),
    (270, 190, 370, 290),
]


def _person(bbox, confidence=0.9):
    return {"class_name": "person", "confidence": confidence, "bbox": bbox}


# ------------------------------------------------------------------- dead band


def test_deadband_zeroes_small_offsets_only():
    inside = (350, 230, 370, 250)  # center x = 360 -> offset 0.125
    outside = (370, 230, 390, 250)  # center x = 380 -> offset 0.1875
    assert compute_pan_tilt(inside, 640, 480, deadband=0.15)["pan_delta"] == 0.0
    assert compute_pan_tilt(outside, 640, 480, deadband=0.15)[
        "pan_delta"
    ] == pytest.approx(0.1875)


def test_deadband_comparison_is_strictly_less_than():
    bbox = (350, 230, 370, 250)
    assert compute_pan_tilt(bbox, 640, 480, deadband=0.125)["pan_delta"] == 0.125


def test_deadband_axes_are_independent():
    bbox = (350, 340, 370, 380)  # horizontal 0.125, vertical 0.5
    result = compute_pan_tilt(bbox, 640, 480, deadband=0.15)
    assert result["pan_delta"] == 0.0
    assert result["tilt_delta"] == pytest.approx(0.5)


def test_deadband_acts_before_gain():
    bbox = (350, 230, 370, 250)
    result = compute_pan_tilt(bbox, 640, 480, gain=2.5, deadband=0.15)
    assert result["pan_delta"] == 0.0


def test_deadband_acts_before_swap():
    bbox = (350, 340, 370, 380)  # horizontal 0.125 zeroed, vertical 0.5 kept
    result = compute_pan_tilt(bbox, 640, 480, swap_axes=True, deadband=0.15)
    assert result["tilt_delta"] == 0.0
    assert result["pan_delta"] == pytest.approx(0.5)


def test_deadband_never_produces_negative_zero():
    bbox = (270, 230, 290, 250)  # center x = 280 -> offset -0.125
    result = compute_pan_tilt(bbox, 640, 480, pan_sign=-1, deadband=0.15)
    assert result["pan_delta"] == 0.0
    assert math.copysign(1.0, result["pan_delta"]) == 1.0
    assert math.copysign(1.0, result["tilt_delta"]) == 1.0


@pytest.mark.parametrize("bbox", LEGACY_BBOXES)
def test_default_deadband_equals_legacy_formula(bbox):
    assert compute_pan_tilt(bbox, 640, 480) == _legacy(bbox, 640, 480)
    assert compute_pan_tilt(bbox, 640, 480, deadband=0.0) == _legacy(bbox, 640, 480)


# --------------------------------------------------------------------- parsers


@pytest.mark.parametrize("value", [0, "0", "0.12", 0.5, " 0.3 "])
def test_parse_deadband_accepts(value):
    assert 0 <= parse_deadband(value, "TRACK_DEADBAND") < 1


@pytest.mark.parametrize(
    "value", [-0.1, 1.0, 1.5, "nan", "inf", "abc", "", None, True, False]
)
def test_parse_deadband_rejects(value):
    with pytest.raises(ValueError) as exc:
        parse_deadband(value, "TRACK_DEADBAND")
    assert "TRACK_DEADBAND" in str(exc.value)


@pytest.mark.parametrize("value", [1, "1", "0.5", 0.01])
def test_parse_alpha_accepts(value):
    assert 0 < parse_alpha(value, "TRACK_SMOOTHING_ALPHA") <= 1


@pytest.mark.parametrize(
    "value", [0, -0.5, 1.01, "nan", "inf", "", "abc", None, True, False]
)
def test_parse_alpha_rejects(value):
    with pytest.raises(ValueError) as exc:
        parse_alpha(value, "TRACK_SMOOTHING_ALPHA")
    assert "TRACK_SMOOTHING_ALPHA" in str(exc.value)


# ----------------------------------------------------------------------- boxes

A = (100, 100, 300, 300)
B = (120, 140, 320, 440)


def test_box_iou_cases():
    assert box_iou(A, A) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert box_iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0
    assert box_iou(A, B) == pytest.approx(28800 / 71200)


def test_merge_threshold_constant():
    assert MERGE_IOU_THRESHOLD == 0.3


def test_merge_overlapping_pair_into_union_with_max_confidence():
    merged = merge_person_boxes([_person(A, 0.43), _person(B, 0.29)])
    assert len(merged) == 1
    assert merged[0]["bbox"] == (100, 100, 320, 440)
    assert merged[0]["confidence"] == 0.43
    assert merged[0]["class_name"] == "person"


def test_merge_keeps_disjoint_persons_separate():
    c, d = (10, 100, 110, 400), (480, 80, 620, 420)
    merged = merge_person_boxes([_person(c), _person(d)])
    assert [m["bbox"] for m in merged] == [c, d]


def test_merge_chain_is_transitive():
    chain = [
        _person((0, 0, 100, 100)),
        _person((50, 0, 150, 100)),
        _person((100, 0, 200, 100)),
    ]
    merged = merge_person_boxes(chain)
    assert [m["bbox"] for m in merged] == [(0, 0, 200, 100)]


def test_merge_iou_exactly_at_threshold_is_not_merged():
    pair = [_person((0, 0, 10, 10)), _person((0, 0, 10, 3))]
    assert len(merge_person_boxes(pair)) == 2


def test_merge_ignores_non_person_detections():
    detections = [
        {"class_name": "backpack", "confidence": 0.9, "bbox": A},
        _person(B, 0.5),
    ]
    merged = merge_person_boxes(detections)
    assert len(merged) == 1 and merged[0]["bbox"] == B


def test_select_track_bbox_prefers_larger_of_separate_persons():
    c, d = (10, 100, 110, 400), (480, 80, 620, 420)
    assert select_track_bbox([_person(c, 0.9), _person(d, 0.5)]) == d


def test_select_track_bbox_returns_union_for_merged_pair():
    small = (500, 10, 520, 40)
    selected = select_track_bbox(
        [_person(A, 0.43), _person(B, 0.29), _person(small, 0.8)]
    )
    assert selected == (100, 100, 320, 440)


def test_select_track_bbox_none_without_person():
    assert select_track_bbox([]) is None
    assert (
        select_track_bbox([{"class_name": "backpack", "confidence": 1, "bbox": A}])
        is None
    )


# ------------------------------------------------------------------ EMA smoothing


def _centered(cx, cy=10):
    return (cx - 10, cy - 10, cx + 10, cy + 10)


def _center_x(bbox):
    return (bbox[0] + bbox[2]) / 2


def test_smooth_bbox_ema_sequence():
    outputs = []
    for index, cx in enumerate((100, 200, 300)):
        now = T0 + datetime.timedelta(seconds=0.2 * index)
        outputs.append(smooth_bbox("s-ema", _centered(cx), 0.5, now, 1.0))
    assert [_center_x(b) for b in outputs] == [100, 150, 225]
    assert all(b[2] - b[0] == 20 and b[3] - b[1] == 20 for b in outputs)


def test_smooth_bbox_resets_after_gap_but_not_within_window():
    smooth_bbox("s-gap", _centered(100), 0.5, T0, 1.0)
    within = smooth_bbox("s-gap", _centered(200), 0.5, T0 + datetime.timedelta(seconds=0.9), 1.0)
    assert _center_x(within) == 150
    after = smooth_bbox("s-gap", _centered(400), 0.5, T0 + datetime.timedelta(seconds=2.5), 1.0)
    assert _center_x(after) == 400


def test_smooth_bbox_alpha_one_is_identity_and_keeps_no_state():
    bbox = _centered(123)
    assert smooth_bbox("s-one", bbox, 1.0, T0, 1.0) == bbox
    assert not has_tracking_state("s-one")
    first = smooth_bbox("s-one", _centered(100), 0.5, T0, 1.0)
    assert _center_x(first) == 100


def test_smooth_bbox_devices_do_not_share_state_and_reset_clears():
    smooth_bbox("s-a", _centered(100), 0.5, T0, 1.0)
    out_b = smooth_bbox("s-b", _centered(300), 0.5, T0, 1.0)
    assert _center_x(out_b) == 300
    assert has_tracking_state("s-a") and has_tracking_state("s-b")
    reset_tracking_state("s-a")
    assert not has_tracking_state("s-a") and has_tracking_state("s-b")
    reset_tracking_state()
    assert not has_tracking_state("s-b")


# --------------------------------------------------- compute_tracked_delta defaults


@pytest.mark.parametrize("bbox", LEGACY_BBOXES)
def test_tracked_delta_defaults_equal_legacy_and_keep_no_state(bbox):
    result = compute_tracked_delta(
        "d-default", bbox, [_person(bbox)], 640, 480, T0, TrackingSettings()
    )
    assert result == _legacy(bbox, 640, 480)
    assert not has_tracking_state("d-default")


def test_tracking_settings_from_config_without_keys_is_neutral():
    settings = tracking_settings_from_config({})
    assert settings == TrackingSettings()
    assert settings.deadband == 0.0
    assert settings.smoothing_alpha == 1.0
    assert settings.merge_boxes is False
    assert settings.reset_seconds == 1.0
    assert settings.gain == 1.0 and settings.pan_sign == 1 and settings.swap_axes is False


def test_tracking_settings_from_config_reads_keys():
    settings = tracking_settings_from_config(
        {
            "TRACK_DEADBAND": 0.12,
            "TRACK_SMOOTHING_ALPHA": 0.5,
            "TRACK_MERGE_BOXES": True,
            "TRACK_RESET_SECONDS": 1.5,
        }
    )
    assert settings.deadband == 0.12
    assert settings.smoothing_alpha == 0.5
    assert settings.merge_boxes is True
    assert settings.reset_seconds == 1.5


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
        "print([C.TRACK_DEADBAND, C.TRACK_SMOOTHING_ALPHA, "
        "C.TRACK_MERGE_BOXES, C.TRACK_RESET_SECONDS])"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=EDGE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_config_loads_stability_values_with_types():
    result = _config_subprocess(
        TRACK_DEADBAND="0.12",
        TRACK_SMOOTHING_ALPHA="0.5",
        TRACK_MERGE_BOXES="true",
        TRACK_RESET_SECONDS="1.5",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[0.12, 0.5, True, 1.5]"


def test_config_rejects_invalid_deadband():
    result = _config_subprocess(TRACK_DEADBAND="1.5")
    assert result.returncode != 0
    assert "TRACK_DEADBAND" in result.stderr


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


class DeadbandConfig(FakeConfig):
    TRACK_DEADBAND = 0.25


class SmoothConfig(FakeConfig):
    TRACK_SMOOTHING_ALPHA = 0.5


class NoSmoothConfig(FakeConfig):
    TRACK_SMOOTHING_ALPHA = 1.0


class MergeConfig(FakeConfig):
    TRACK_MERGE_BOXES = True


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


def test_frames_default_tracking_is_unchanged():
    client = _client(FakeConfig)
    with client.application.app_context():
        _post(client, "st-default", "person_left.jpg")
        second = _post(client, "st-default", "person_left.jpg")
    body = second.get_json()
    assert body["pan_delta"] == pytest.approx(-0.5625)
    assert body["tilt_delta"] == pytest.approx(0.20833, abs=1e-4)
    assert not has_tracking_state("st-default")


def test_frames_deadband_zeroes_small_errors():
    client = _client(DeadbandConfig)
    control = _client(FakeConfig)
    with client.application.app_context():
        _post(client, "st-dead", "person.jpg")
        second = _post(client, "st-dead", "person.jpg")
        _post(control, "st-dead-control", "person.jpg")
        reference = _post(control, "st-dead-control", "person.jpg")
    assert second.get_json()["pan_delta"] == 0.0
    assert second.get_json()["tilt_delta"] == 0.0
    assert reference.get_json()["pan_delta"] == pytest.approx(0.15625)
    assert reference.get_json()["tilt_delta"] == pytest.approx(0.20833, abs=1e-4)


def test_frames_smoothing_averages_the_target_center():
    client = _client(SmoothConfig)
    control = _client(NoSmoothConfig)
    with client.application.app_context():
        _post(client, "st-ema", "person_left.jpg")
        second = _post(client, "st-ema", "person_left.jpg")
        third = _post(client, "st-ema", "person_right.jpg")
        _post(control, "st-ema-control", "person_left.jpg")
        _post(control, "st-ema-control", "person_left.jpg")
        raw = _post(control, "st-ema-control", "person_right.jpg")
    assert second.get_json()["pan_delta"] == pytest.approx(-0.5625)
    assert third.get_json()["pan_delta"] == pytest.approx(0.0)
    assert raw.get_json()["pan_delta"] == pytest.approx(0.5625)


def _fixed_detector(detections):
    class Detector:
        def detect(self, path):
            return [dict(d) for d in detections]

    return lambda config: Detector()


PAIR = [_person(A, 0.43), _person(B, 0.29)]
SEPARATE = [_person((10, 100, 110, 400), 0.9), _person((480, 80, 620, 420), 0.5)]


def test_frames_merge_targets_union_center(monkeypatch):
    monkeypatch.setattr("app.frames.get_detector", _fixed_detector(PAIR))
    client = _client(MergeConfig)
    with client.application.app_context():
        _post(client, "st-merge", "frame.jpg")
        second = _post(client, "st-merge", "frame.jpg")
    body = second.get_json()
    assert body["pan_delta"] == pytest.approx(-0.34375)
    assert body["tilt_delta"] == pytest.approx(0.125)


def test_frames_without_merge_targets_highest_confidence(monkeypatch):
    monkeypatch.setattr("app.frames.get_detector", _fixed_detector(PAIR))
    client = _client(FakeConfig)
    with client.application.app_context():
        _post(client, "st-nomerge", "frame.jpg")
        second = _post(client, "st-nomerge", "frame.jpg")
    body = second.get_json()
    assert body["pan_delta"] == pytest.approx(-0.375)
    assert body["tilt_delta"] == pytest.approx(-0.16667, abs=1e-4)


def test_frames_merge_separate_persons_targets_larger(monkeypatch):
    monkeypatch.setattr("app.frames.get_detector", _fixed_detector(SEPARATE))
    client = _client(MergeConfig)
    with client.application.app_context():
        _post(client, "st-sep-merge", "frame.jpg")
        second = _post(client, "st-sep-merge", "frame.jpg")
    body = second.get_json()
    assert body["pan_delta"] == pytest.approx(0.71875)
    assert body["tilt_delta"] == pytest.approx(0.04167, abs=1e-4)


def test_frames_separate_persons_without_merge_targets_highest_confidence(monkeypatch):
    monkeypatch.setattr("app.frames.get_detector", _fixed_detector(SEPARATE))
    client = _client(FakeConfig)
    with client.application.app_context():
        _post(client, "st-sep-off", "frame.jpg")
        second = _post(client, "st-sep-off", "frame.jpg")
    body = second.get_json()
    assert body["pan_delta"] == pytest.approx(-0.8125)
    assert body["tilt_delta"] == pytest.approx(0.04167, abs=1e-4)
