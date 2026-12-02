import io

import pytest
from PIL import Image

from app import create_app
from app.commands import _manual_command_delivered, _pending_commands
from app.frame_cache import get_latest_frame
from app.models import DeviceSetting, Reading
from app.relay import relay_cycle
from app.vision import VisionError
from app.vision.service import FaceRecognition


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


@pytest.fixture(autouse=True)
def _clear_command_state():
    _pending_commands.clear()
    _manual_command_delivered.clear()
    yield
    _pending_commands.clear()
    _manual_command_delivered.clear()


@pytest.fixture
def app():
    return create_app(config_object=FakeConfig, start_relay=False)


@pytest.fixture
def client(app):
    return app.test_client()


def _fixture_bytes(name):
    output = io.BytesIO()
    Image.new("RGB", (640, 480), (30, 30, 30)).save(output, format="JPEG")
    return output.getvalue()


def _post_frame(client, fixture_name, device_id, zone_id="zone-1", headers=None):
    headers = headers if headers is not None else {"X-Device-Key": "testsecret"}
    data = {
        "device_id": device_id,
        "zone_id": zone_id,
        "frame": (io.BytesIO(_fixture_bytes(fixture_name)), fixture_name),
    }
    return client.post(
        "/frames", data=data, headers=headers, content_type="multipart/form-data"
    )


def test_frames_without_device_key_returns_401(app, client):
    with app.app_context():
        response = _post_frame(
            client, "person_left.jpg", device_id="dev-401", headers={}
        )

        assert response.status_code == 401


def test_frames_requires_metadata_and_file(client):
    response = client.post("/frames", headers={"X-Device-Key": "testsecret"})
    assert response.status_code == 400


def test_unknown_face_alert_and_alarm_have_separate_conditions(app, client, monkeypatch):
    app.config.update(
        FACE_RECOGNITION_ENABLED=True, UNKNOWN_FACE_RESPONSE_ENABLED=True,
        UNKNOWN_FACE_LEGACY_BUZZER=False,
    )
    device = "face-alarm-test"
    unknown = FaceRecognition((10, 20, 50, 60), 0.9, "unknown", None, False)
    known = FaceRecognition((70, 20, 110, 60), 0.9, "Enrolled", 0.9, True)

    class Recognizer:
        faces = []

        def recognize_path(self, _path):
            return self.faces

    recognizer = Recognizer()
    monkeypatch.setattr("app.frames.get_face_recognizer", lambda _config: recognizer)
    for condition, action in (
        ("unknown_face_alert", {"type": "alert", "message": "Persona desconocida"}),
        ("unknown_face_only", {"type": "presence_alarm"}),
    ):
        result = client.post("/rules", headers={"X-Admin-Key": "adminsecret"}, json={
            "device_id": device, "name": condition, "condition_type": condition,
            "actions": [action],
        })
        assert result.status_code == 201

    def frame():
        response = _post_frame(client, "empty.jpg", device)
        assert response.status_code == 200
        return response.json

    for face_set in ([], [known], [unknown, known]):
        recognizer.faces = face_set
        for _ in range(3):
            assert "presence_alarm" not in frame()
    readings = Reading.select().where(
        (Reading.device_id == device) & (Reading.sensor_type == "rule_alert")
    )
    assert readings.count() == 1
    assert "Persona desconocida" in readings.get().value
    recognizer.faces = [unknown]
    assert "presence_alarm" not in frame()
    assert "presence_alarm" not in frame()
    assert frame()["presence_alarm"] is True
    assert "presence_alarm" not in frame()
    assert readings.count() == 1


def test_unknown_face_tracks_and_buzzes_once_without_a_person_detection(app, client, monkeypatch):
    app.config.update(FACE_RECOGNITION_ENABLED=True, UNKNOWN_FACE_RESPONSE_ENABLED=True)
    nearby = FaceRecognition((50, 130, 120, 200), 0.91, "unknown", 0.2, False)
    known = FaceRecognition((520, 130, 600, 200), 0.99, "Enrolled", 0.9, True)

    class Recognizer:
        faces = [nearby, known]
        database = type("Roster", (), {"names": ("Enrolled", "Off camera")})()

        def recognize_path(self, _path):
            return self.faces

    recognizer = Recognizer()
    monkeypatch.setattr("app.frames.get_face_recognizer", lambda _config: recognizer)
    rule = client.post("/rules", headers={"X-Admin-Key": "adminsecret"}, json={
        "device_id": "unknown-face-policy-test",
        "name": "Lock on unknown face",
        "condition_type": "unknown_face",
        "actions": [{"type": "door_lock"}],
    })
    assert rule.status_code == 201

    def next_frame():
        response = _post_frame(client, "empty.jpg", "unknown-face-policy-test")
        assert response.status_code == 200
        return response.get_json()

    for _ in range(2):
        pending = next_frame()
        assert pending["pan_delta"] is None
        assert pending["manual_command"] is None
        assert pending["door_action"] is None
    confirmed = next_frame()
    assert confirmed["pan_delta"] < 0
    assert confirmed["manual_command"]["actuator"] == "buzzer"
    assert confirmed["manual_command"]["action"] == {"on": True, "duration_s": 1}
    assert confirmed["door_action"] == "lock"
    cached = get_latest_frame("unknown-face-policy-test")["diagnostics"]
    assert cached["faces"] == [
        nearby.to_dict() | {"tracked": True},
        known.to_dict() | {"tracked": False},
    ]
    snapshot = client.get("/frames/latest/unknown-face-policy-test", headers={"X-Admin-Key": "adminsecret"})
    assert snapshot.status_code == 200
    assert snapshot.json["faces"] == cached["faces"]
    assert snapshot.json["presence"] == {
        "recognized": ["Enrolled"], "not_visible": ["Off camera"], "unknown_count": 1,
    }
    assert cached["buzzer_sent_at"] == confirmed["manual_command"]["issued_at"]
    still_present = next_frame()
    assert still_present["manual_command"] is None
    assert still_present["door_action"] is None

    recognizer.faces = [known]
    known_only = next_frame()
    assert known_only["pan_delta"] is None
    assert known_only["manual_command"] is None
    assert known_only["alert"] is False
    assert known_only["door_action"] is None

    recognizer.faces = [nearby]
    for _ in range(3):
        during_cooldown = next_frame()
        assert during_cooldown["manual_command"] is None
    assert during_cooldown["pan_delta"] < 0


@pytest.mark.parametrize("dimension", ["invalid", "0", "5000"])
def test_frames_rejects_invalid_dimensions(client, dimension):
    response = client.post(
        "/frames", headers={"X-Device-Key": "testsecret"},
        data={"device_id": "camera", "zone_id": "zone", "frame_width": dimension,
              "frame": (io.BytesIO(_fixture_bytes("empty.jpg")), "frame.jpg")},
    )
    assert response.status_code == 400


def test_frames_sanitizes_untrusted_filename(client, monkeypatch):
    seen = []

    class Detector:
        def detect(self, path):
            seen.append(path)
            return []

    monkeypatch.setattr("app.frames.get_detector", lambda config: Detector())
    response = _post_frame(client, "../../outside.jpg", "safe-filename-test")
    assert response.status_code == 200
    assert len(seen) == 1
    assert ".." not in seen[0]


def test_confirmed_person_detection_buffers_readings_and_returns_servo_command(
    app, client
):
    with app.app_context():
        first = _post_frame(client, "person_left.jpg", device_id="dev-person")
        assert first.status_code == 200
        assert first.get_json()["door_action"] is None

        second = _post_frame(client, "person_left.jpg", device_id="dev-person")

        assert second.status_code == 200
        body = second.get_json()
        assert body["pan_delta"] is not None
        assert body["tilt_delta"] is not None
        assert body["door_action"] == "lock"
        assert body["alert"] is True

        readings = list(Reading.select().where(Reading.device_id == "dev-person"))
        assert len(readings) == 2

        sensor_types = {r.sensor_type for r in readings}
        assert sensor_types == {"camera_detection", "door_contact"}

        door_reading = next(r for r in readings if r.sensor_type == "door_contact")
        assert door_reading.value == "open"

        for reading in readings:
            assert reading.synced is False


def test_door_action_cooldown_suppresses_repeat_lock_but_keeps_tracking(app, client):
    with app.app_context():
        # Build the streak up to the debounce threshold (frame 2 escalates
        # and fires the door lock, starting the cooldown window).
        _post_frame(client, "person_left.jpg", device_id="dev-cooldown")
        triggering = _post_frame(client, "person_left.jpg", device_id="dev-cooldown")
        assert triggering.get_json()["door_action"] == "lock"

        # A further frame while the person remains in view, still within
        # the cooldown window: pan/tilt keeps tracking, but the door does
        # not re-lock and no second door_contact Reading is created.
        continued = _post_frame(client, "person_left.jpg", device_id="dev-cooldown")

        assert continued.status_code == 200
        body = continued.get_json()
        assert body["pan_delta"] is not None
        assert body["tilt_delta"] is not None
        assert body["door_action"] is None

        readings = list(Reading.select().where(Reading.device_id == "dev-cooldown"))
        door_readings = [r for r in readings if r.sensor_type == "door_contact"]
        camera_readings = [r for r in readings if r.sensor_type == "camera_detection"]

        assert len(door_readings) == 1
        assert len(camera_readings) == 2


def test_empty_frame_returns_no_command_and_creates_no_readings(app, client):
    with app.app_context():
        response = _post_frame(client, "empty.jpg", device_id="dev-empty")

        assert response.status_code == 200
        body = response.get_json()
        assert body["pan_delta"] is None
        assert body["tilt_delta"] is None
        assert body["door_action"] is None
        assert body["alert"] is False
        assert "faces" not in body

        readings = list(Reading.select().where(Reading.device_id == "dev-empty"))
        assert len(readings) == 0


class FakeCloudResponse:
    def __init__(self, status_code):
        self.status_code = status_code


def test_frames_readings_are_picked_up_by_the_unmodified_relay_cycle(
    app, client, monkeypatch
):
    with app.app_context():
        _post_frame(client, "person_left.jpg", device_id="dev-relay")
        _post_frame(client, "person_left.jpg", device_id="dev-relay")

        readings = list(Reading.select().where(Reading.device_id == "dev-relay"))
        assert len(readings) == 2
        assert all(r.synced is False for r in readings)

        monkeypatch.setattr(
            "app.relay.requests.post", lambda *a, **k: FakeCloudResponse(201)
        )
        relay_cycle()

        refreshed = list(Reading.select().where(Reading.device_id == "dev-relay"))
        assert len(refreshed) == 2
        assert all(r.synced is True for r in refreshed)


def test_frames_includes_face_recognition_when_enabled(monkeypatch):
    class FaceConfig(FakeConfig):
        FACE_RECOGNITION_ENABLED = True

    recognizer = type(
        "Recognizer",
        (),
        {
            "recognize_path": lambda self, path: [
                FaceRecognition((10, 20, 60, 80), 0.92, "Ada", 0.81, True)
            ]
        },
    )()
    monkeypatch.setattr("app.frames.get_face_recognizer", lambda config: recognizer)
    app = create_app(config_object=FaceConfig, start_relay=False)
    client = app.test_client()

    with app.app_context():
        response = _post_frame(client, "empty.jpg", device_id="dev-face")

    assert response.status_code == 200
    assert response.get_json()["faces"] == [
        {
            "bbox": [10, 20, 60, 80],
            "detection_confidence": 0.92,
            "identity": "Ada",
            "similarity": 0.81,
            "known": True,
        }
    ]


def test_per_device_override_enables_recognition_over_global_default(monkeypatch):
    class FaceConfig(FakeConfig):
        FACE_RECOGNITION_ENABLED = False

    recognizer = type(
        "Recognizer",
        (),
        {
            "recognize_path": lambda self, path: [
                FaceRecognition((10, 20, 60, 80), 0.92, "Ada", 0.81, True)
            ]
        },
    )()
    monkeypatch.setattr("app.frames.get_face_recognizer", lambda config: recognizer)
    app = create_app(config_object=FaceConfig, start_relay=False)
    client = app.test_client()

    with app.app_context():
        DeviceSetting.create(device_id="dev-override-on", face_recognition_enabled=True)
        response = _post_frame(client, "empty.jpg", device_id="dev-override-on")

    assert response.status_code == 200
    assert "faces" in response.get_json()


def test_per_device_override_disables_recognition_over_global_default(monkeypatch):
    class FaceConfig(FakeConfig):
        FACE_RECOGNITION_ENABLED = True

    app = create_app(config_object=FaceConfig, start_relay=False)
    client = app.test_client()

    with app.app_context():
        DeviceSetting.create(device_id="dev-override-off", face_recognition_enabled=False)
        response = _post_frame(client, "empty.jpg", device_id="dev-override-off")

    assert response.status_code == 200
    assert "faces" not in response.get_json()


def test_frames_returns_503_when_enabled_recognition_is_unavailable(monkeypatch):
    class FaceConfig(FakeConfig):
        FACE_RECOGNITION_ENABLED = True

    def unavailable(config):
        raise VisionError("missing local model")

    monkeypatch.setattr("app.frames.get_face_recognizer", unavailable)
    app = create_app(config_object=FaceConfig, start_relay=False)
    client = app.test_client()

    with app.app_context():
        response = _post_frame(client, "empty.jpg", device_id="dev-face-error")

    assert response.status_code == 503
    assert response.get_json() == {"error": "face recognition unavailable"}


def test_manual_command_delivered_even_on_non_qualifying_frame(app, client):
    with app.app_context():
        import datetime

        _pending_commands["dev-manual-empty"] = {
            "light": {
                "action": {"on": True},
                "issued_at": datetime.datetime.utcnow(),
            }
        }

        response = _post_frame(client, "empty.jpg", device_id="dev-manual-empty")

        assert response.status_code == 200
        body = response.get_json()
        assert body["manual_command"]["actuator"] == "light"
        assert body["manual_command"]["action"] == {"on": True}
        # Delivered once: the pending slot is now empty for this device.
        assert "dev-manual-empty" not in _pending_commands or not _pending_commands[
            "dev-manual-empty"
        ]


def test_manual_command_expires_silently_after_ttl(app, client):
    with app.app_context():
        import datetime

        stale_issued_at = datetime.datetime.utcnow() - datetime.timedelta(seconds=30)
        _pending_commands["dev-manual-expired"] = {
            "buzzer": {"action": {"on": True}, "issued_at": stale_issued_at}
        }

        response = _post_frame(client, "empty.jpg", device_id="dev-manual-expired")

        assert response.status_code == 200
        assert response.get_json()["manual_command"] is None
        assert not _pending_commands.get("dev-manual-expired")


def test_manual_pan_tilt_command_overrides_automatic_tracking_delta(app, client):
    with app.app_context():
        import datetime

        # Build an active tracking episode first (matches the existing
        # cooldown test's setup), then queue a manual pan/tilt command for
        # the next poll — it must prevail over that poll's own automatic
        # tracking delta, not blend with it.
        _post_frame(client, "person_left.jpg", device_id="dev-manual-override")
        _post_frame(client, "person_left.jpg", device_id="dev-manual-override")

        _pending_commands["dev-manual-override"] = {
            "pan_tilt": {
                "action": {"pan_delta": -5.0, "tilt_delta": 2.0},
                "issued_at": datetime.datetime.utcnow(),
            }
        }

        response = _post_frame(
            client, "person_left.jpg", device_id="dev-manual-override"
        )

        assert response.status_code == 200
        body = response.get_json()
        assert body["manual_command"]["actuator"] == "pan_tilt"
        assert body["manual_command"]["action"] == {
            "pan_delta": -5.0,
            "tilt_delta": 2.0,
        }
        # The automatic delta is suppressed this cycle — firmware applies
        # the manual command instead, never both.
        assert body["pan_delta"] is None
        assert body["tilt_delta"] is None


def test_manual_command_on_other_actuator_does_not_suppress_automatic_tracking(
    app, client
):
    with app.app_context():
        import datetime

        _post_frame(client, "person_left.jpg", device_id="dev-manual-light")
        _post_frame(client, "person_left.jpg", device_id="dev-manual-light")

        _pending_commands["dev-manual-light"] = {
            "light": {
                "action": {"on": True},
                "issued_at": datetime.datetime.utcnow(),
            }
        }

        response = _post_frame(
            client, "person_left.jpg", device_id="dev-manual-light"
        )

        body = response.get_json()
        assert body["manual_command"]["actuator"] == "light"
        assert body["pan_delta"] is not None
        assert body["tilt_delta"] is not None


def test_manual_command_suppresses_automatic_door_action_during_cooldown(
    app, client
):
    with app.app_context():
        import datetime

        # Directly stamp the internal suppression-state dict, per
        # 07-CONTEXT.md's D-R2: CTRL-06 is verified at the unit level
        # against app/commands.py's suppression check by stamping the state
        # directly. The real POST /commands -> /frames delivery path is
        # covered by test_door_command_delivery_arms_suppression_end_to_end.
        _manual_command_delivered["dev-manual-door"] = {
            "door": datetime.datetime.utcnow()
        }

        _post_frame(client, "person_left.jpg", device_id="dev-manual-door")
        triggering = _post_frame(
            client, "person_left.jpg", device_id="dev-manual-door"
        )

        assert triggering.status_code == 200
        assert triggering.get_json()["door_action"] is None

        readings = list(
            Reading.select().where(Reading.device_id == "dev-manual-door")
        )
        door_readings = [r for r in readings if r.sensor_type == "door_contact"]
        assert door_readings == []


def test_door_command_delivery_arms_suppression_end_to_end(app, client):
    with app.app_context():
        device_id = "dev-door-e2e"
        queued = client.post(
            "/commands",
            json={
                "device_id": device_id,
                "actuator": "door",
                "action": {"state": "open"},
            },
            headers={"X-Admin-Key": "adminsecret"},
        )
        assert queued.status_code == 201

        delivery = _post_frame(client, "person_left.jpg", device_id=device_id)
        assert delivery.status_code == 200
        manual = delivery.get_json()["manual_command"]
        assert manual["actuator"] == "door"
        assert manual["action"] == {"state": "open"}

        triggering = _post_frame(client, "person_left.jpg", device_id=device_id)
        assert triggering.status_code == 200
        assert triggering.get_json()["door_action"] is None

        readings = list(Reading.select().where(Reading.device_id == device_id))
        assert [r for r in readings if r.sensor_type == "door_contact"] == []
