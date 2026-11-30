import datetime
import json
import os
import shutil
import tempfile
import uuid

from flask import Blueprint, current_app, jsonify, request
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from app import debounce, occupancy
from app.commands import manual_suppression_active, pop_deliverable_command
from app.detection import DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH, get_detector
from app.device_settings import get_face_recognition_enabled
from app.frame_cache import store_latest_frame
from app.frame_rotation import parse_rotation, rotate_file_in_place, rotated_dimensions
from app.heartbeat import record_seen
from app.image_enhance import (
    enhance_file_in_place,
    parse_enhance_mode,
    settings_from_config,
)
from app.pan_tilt import compute_tracked_delta, reset_tracking_state, tracking_settings_from_config
from app.reading_buffer import buffer_reading
from app.rules_engine import dispatch, evaluate
from app.vision import VisionError, get_face_recognizer

frames_bp = Blueprint("frames", __name__)

# device_id -> bool, True once app/debounce.py has confirmed a detection
# episode for this device and until a non-qualifying frame ends it. This
# lets pan/tilt tracking and reading history continue on every frame of a
# confirmed episode, not just the single frame where debounce.record()
# reports escalate=True (debounce only reports that once per episode, by
# design; see app/debounce.py).
_active_episode = {}
_unknown_face_episodes = {}
_UNKNOWN_FACE_CONFIRM_FRAMES = 3
_UNKNOWN_FACE_MAX_GAP_SECONDS = 2
_UNKNOWN_FACE_BUZZER_COOLDOWN_SECONDS = 15


def _unknown_face_output(device_id, faces, width, height, now, manual_command, rule_command):
    tracking_id = (device_id, "unknown-face")
    episode = _unknown_face_episodes.setdefault(device_id, {
        "last_seen": None, "frames": 0, "unknown_only_frames": 0,
        "buzzed": False, "last_buzz": None, "locked": False, "alerted": False,
    })
    unknown = [face for face in faces if not face.known]
    last_seen = episode["last_seen"]
    if not unknown or (last_seen and (now - last_seen).total_seconds() > _UNKNOWN_FACE_MAX_GAP_SECONDS):
        episode.update(last_seen=None, frames=0, unknown_only_frames=0,
                       buzzed=False, locked=False, alerted=False)
        reset_tracking_state(tracking_id)
    if not unknown:
        return None, None, manual_command, None

    episode["last_seen"] = now
    episode["frames"] = min(episode["frames"] + 1, _UNKNOWN_FACE_CONFIRM_FRAMES)
    episode["unknown_only_frames"] = (
        0 if any(face.known for face in faces) else
        min(episode["unknown_only_frames"] + 1, _UNKNOWN_FACE_CONFIRM_FRAMES)
    )
    if episode["frames"] < _UNKNOWN_FACE_CONFIRM_FRAMES:
        return None, None, manual_command, None

    pan = tilt = None
    target = None
    if not manual_command or manual_command["actuator"] != "pan_tilt":
        target = max(unknown, key=lambda face: face.detection_confidence)
        delta = compute_tracked_delta(
            tracking_id, target.bbox, (), width, height, now,
            tracking_settings_from_config(current_app.config),
        )
        pan, tilt = delta["pan_delta"], delta["tilt_delta"]

    last_buzz = episode["last_buzz"]
    cooldown = _UNKNOWN_FACE_BUZZER_COOLDOWN_SECONDS
    if (
        current_app.config.get("UNKNOWN_FACE_LEGACY_BUZZER", True)
        and not episode["buzzed"]
        and not manual_command
        and (not rule_command or rule_command["actuator"] != "buzzer")
        and not manual_suppression_active(device_id, "buzzer", now, cooldown)
        and (last_buzz is None or (now - last_buzz).total_seconds() >= cooldown)
    ):
        episode.update(buzzed=True, last_buzz=now)
        manual_command = {
            "actuator": "buzzer",
            "action": {"on": True, "duration_s": 1},
            "issued_at": now.isoformat() + "Z",
        }
    return pan, tilt, manual_command, target


def _response_payload(
    pan_delta,
    tilt_delta,
    door_action,
    alert,
    faces=None,
    manual_command=None,
    rule_command=None,
):
    payload = {
        "pan_delta": pan_delta,
        "tilt_delta": tilt_delta,
        "door_action": door_action,
        "alert": alert,
        "manual_command": manual_command,
        "rule_command": rule_command,
    }
    if faces is not None:
        payload["faces"] = [face.to_dict() for face in faces]
    return payload


@frames_bp.route("/frames", methods=["POST"])
def frames():
    device_key = request.headers.get("X-Device-Key")
    if not device_key or device_key != current_app.config["DEVICE_SHARED_SECRET"]:
        return jsonify({"error": "unauthorized"}), 401

    device_id = request.form.get("device_id")
    zone_id = request.form.get("zone_id")
    frame_file = request.files.get("frame")
    if not device_id or not zone_id or frame_file is None:
        return jsonify({"error": "device_id, zone_id and frame are required"}), 400
    try:
        frame_width = int(request.form.get("frame_width", DEFAULT_FRAME_WIDTH))
        frame_height = int(request.form.get("frame_height", DEFAULT_FRAME_HEIGHT))
        if not (1 <= frame_width <= 4096 and 1 <= frame_height <= 4096):
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "invalid frame dimensions"}), 400

    now = datetime.datetime.utcnow()

    # D-06: the device proved it is alive, whatever the frame contains (empty
    # scene, undecodable image). Recorded before any decoding/detection.
    record_seen(device_id, zone_id, now)

    # A misconfigured CAMERA_ROTATION is a server error, not a client error,
    # so it is parsed outside any 400 handling. frame_width/frame_height
    # describe the unrotated capture; tracking deltas must use the rotated
    # dimensions.
    rotation = parse_rotation(current_app.config.get("CAMERA_ROTATION", 0))
    tracking_width, tracking_height = rotated_dimensions(
        frame_width, frame_height, rotation
    )
    # Same rule for IMAGE_ENHANCE: a bad value is a server error, not a 400.
    enhance_mode = parse_enhance_mode(current_app.config.get("IMAGE_ENHANCE", "off"))

    # Preserve the uploaded filename on disk (not a random tempfile name):
    # MockDetector's test-only filename convention (used by automated tests
    # and scripts/run_test_folder.py) inspects the basename, not the bytes.
    tmp_dir = tempfile.mkdtemp()
    filename = secure_filename(frame_file.filename or "frame.jpg") or "frame.jpg"
    tmp_path = os.path.join(tmp_dir, filename)
    # The fire heuristic reads this path. It is the frame itself unless
    # enhancement is on, in which case it is the pre-enhancement copy.
    fire_path = tmp_path
    face_recognitions = None
    enrolled_names = ()
    detections = []
    try:
        frame_file.save(tmp_path)

        # T-04-06 (DoS): reject undecodable image data with 400 before it
        # ever reaches a CPU-bound YOLO inference call.
        try:
            with Image.open(tmp_path) as img:
                img.verify()
        except (OSError, UnidentifiedImageError):
            return jsonify({"error": "invalid image data"}), 400

        # CAMERA_ROTATION: rotate intentionally BEFORE the frame cache, YOLO
        # and face recognition so the live feed and every detection see the
        # vertical image. Face bboxes in the response are therefore in
        # rotated coordinates. Same filename is kept (MockDetector).
        try:
            rotate_file_in_place(tmp_path, rotation)
        except ValueError:
            return jsonify({"error": "invalid image data"}), 400

        # IMAGE_ENHANCE: enhancement intentionally follows rotation and
        # precedes the frame cache, the general detector and face
        # recognition, so the live feed and every detector see the enhanced
        # image. The fire heuristic keeps the unenhanced copy: its thresholds
        # are absolute brightness values, and brightening a dark room (or skin
        # tones) must not create a false fire alert.
        if enhance_mode == "auto":
            fire_path = os.path.join(tmp_dir, "raw_" + filename)
            shutil.copyfile(tmp_path, fire_path)
            enhance_file_in_place(
                tmp_path, device_id, settings_from_config(current_app.config)
            )

        # Keep the processed JPEG in memory until the same frame's diagnostics
        # are ready. The request arrival time is the capture-time proxy.
        with open(tmp_path, "rb") as cached_frame:
            jpeg_bytes = cached_frame.read()

        detector = get_detector(current_app.config)
        try:
            detections = detector.detect(tmp_path)
        except Exception:
            return jsonify({"error": "invalid image data"}), 400

        if get_face_recognition_enabled(device_id):
            try:
                recognizer = get_face_recognizer(current_app.config)
                face_recognitions = recognizer.recognize_path(tmp_path)
                enrolled_names = getattr(getattr(recognizer, "database", None), "names", ())
            except VisionError as exc:
                current_app.logger.error("Face recognition unavailable: %s", exc)
                store_latest_frame(device_id, jpeg_bytes, now, diagnostics={"state": "unavailable"})
                return (
                    jsonify({"error": "face recognition unavailable"}),
                    503,
                )

        # RULE-07/08: weapon and fire are severity conditions, evaluated on
        # every frame independent of the person/object presence debounce
        # below — a visible knife or fire is not something worth waiting
        # two frames to react to. image_path must be read here, before the
        # `finally` block below deletes it.
        severity_matches = evaluate(
            device_id,
            now,
            ("weapon", "fire"),
            detections=detections,
            image_path=fire_path,
        )
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        if fire_path != tmp_path and os.path.exists(fire_path):
            os.unlink(fire_path)
        os.rmdir(tmp_dir)

    # Manual commands are delivered on the very next /frames poll regardless
    # of detection state (CTRL-04) — pop before any early-return path so an
    # operator's pan/tilt/light/buzzer command is never gated on a person
    # being in view.
    manual_command = pop_deliverable_command(device_id, now)
    unknown_face_mode = (
        face_recognitions is not None
        and current_app.config.get("UNKNOWN_FACE_RESPONSE_ENABLED", False)
    )

    def respond(pan=None, tilt=None, door_action=None, alert=False, rule_command=None):
        command = manual_command
        target = last_buzz = None
        presence_alarm = False
        if unknown_face_mode:
            pan, tilt, command, target = _unknown_face_output(
                device_id, face_recognitions, tracking_width, tracking_height, now,
                command, rule_command,
            )
            episode = _unknown_face_episodes[device_id]
            if not episode["alerted"] and episode["frames"] >= _UNKNOWN_FACE_CONFIRM_FRAMES:
                alerts = evaluate(device_id, now, ("unknown_face_alert",), unknown_face_confirmed=True)
                if alerts:
                    dispatch(device_id, zone_id, alerts, now)
                    episode["alerted"] = True
            if (
                not episode["buzzed"]
                and episode["unknown_only_frames"] >= _UNKNOWN_FACE_CONFIRM_FRAMES
                and not manual_suppression_active(device_id, "buzzer", now, 15)
            ):
                alarms = evaluate(device_id, now, ("unknown_face_only",), unknown_face_confirmed=True)
                if alarms:
                    effect = dispatch(device_id, zone_id, alarms, now)
                    presence_alarm = effect.get("presence_alarm", False)
                    if presence_alarm:
                        episode.update(buzzed=True, last_buzz=now)
            last_buzz = episode["last_buzz"]
            cooldown = current_app.config.get("DOOR_ACTION_COOLDOWN_SECONDS", 30)
            if (
                not episode["locked"]
                and episode["frames"] >= _UNKNOWN_FACE_CONFIRM_FRAMES
                and door_action is None
                and not manual_suppression_active(device_id, "door", now, cooldown)
            ):
                face_rules = evaluate(device_id, now, ("unknown_face",), unknown_face_confirmed=True)
                # Only lock actions are accepted here. The buzzer already has
                # its own timed policy and a face can never unlock the door.
                if face_rules:
                    result = dispatch(device_id, zone_id, face_rules, now, manual_command=command)
                    door_action = result["door_action"]
                    episode["locked"] = door_action == "lock"
                    rule_command = rule_command or result["rule_command"]
            # The legacy alert bit also pulses the buzzer. In face mode,
            # do not let ordinary person detections bypass the face policy.
            alert = alert and bool(severity_matches)
        store_latest_frame(device_id, jpeg_bytes, now, diagnostics={
            "state": "active" if face_recognitions is not None else "off",
            "width": tracking_width,
            "height": tracking_height,
            "faces": [
                face.to_dict() | {"tracked": face is target}
                for face in (face_recognitions or ())
            ],
            "enrolled_names": list(enrolled_names),
            "buzzer_sent_at": last_buzz.isoformat() + "Z" if last_buzz else None,
        })
        payload = _response_payload(
            pan, tilt, door_action, alert, face_recognitions, command, rule_command,
        )
        if presence_alarm:
            payload["presence_alarm"] = True
        return jsonify(payload), 200

    allowed_object_class = current_app.config.get("ALLOWED_OBJECT_CLASS", "backpack")
    qualifying = [
        d for d in detections if d["class_name"] in ("person", allowed_object_class)
    ]
    top_detection = (
        max(qualifying, key=lambda d: d["confidence"]) if qualifying else None
    )
    qualifying_frame = bool(top_detection)
    result = debounce.record(device_id, qualifying=qualifying_frame)

    object_matches = []
    if qualifying_frame:
        if result["escalate"]:
            _active_episode[device_id] = True
            occupancy.record_entry_and_get_count(device_id, now)

        if _active_episode.get(device_id, False):
            object_matches = evaluate(
                device_id,
                now,
                ("object_class", "occupancy"),
                detections=detections,
                occupancy_count=occupancy.get_count(device_id, now),
            )
    else:
        _active_episode[device_id] = False

    matched_rules = sorted(
        severity_matches + object_matches, key=lambda r: r.priority
    )

    if not matched_rules and not qualifying_frame:
        # Nothing matched and nothing is in view: identical to the old
        # early-return shape, still honoring any manual command/pending
        # weapon-fire dispatch (there is none here, matched_rules is empty).
        return respond()

    # CTRL-06: "door" is a public actuator (manual open/close, see
    # app/commands.py). Delivering a door command opens the manual
    # suppression window that mutes the rules engine's automatic door lock
    # for DOOR_ACTION_COOLDOWN_SECONDS. The internal door_lock actuator no
    # longer exists as a queue key. Checked before dispatch so a suppressed
    # rule never buffers a door_contact Reading or consumes its own per-rule
    # cooldown.
    suppress_door = manual_suppression_active(
        device_id,
        "door",
        now,
        current_app.config.get("DOOR_ACTION_COOLDOWN_SECONDS", 30),
    )
    dispatch_result = dispatch(
        device_id,
        zone_id,
        matched_rules,
        now,
        manual_command=manual_command,
        suppress_door=suppress_door,
    )
    door_action = dispatch_result["door_action"]
    rule_command = dispatch_result["rule_command"]

    if not qualifying_frame:
        # Weapon/fire matched on a frame with no person/object in view:
        # still dispatch (door lock / alert / rule_command above), but there
        # is no pan/tilt tracking or camera_detection Reading to buffer.
        return respond(rule_command=rule_command, alert=bool(matched_rules), door_action=door_action)

    if not _active_episode.get(device_id, False):
        return respond(rule_command=rule_command)

    pan_delta = tilt_delta = None
    # A manual pan/tilt command prevails over the same-cycle automatic
    # tracking delta (CTRL-06) — never blend the two into a combined/jittery
    # servo move. The firmware applies whichever one is present.
    if not unknown_face_mode and (manual_command is None or manual_command["actuator"] != "pan_tilt"):
        if top_detection["class_name"] == "person":
            delta = compute_tracked_delta(
                device_id,
                top_detection["bbox"],
                detections,
                tracking_width,
                tracking_height,
                now,
                tracking_settings_from_config(current_app.config),
            )
            pan_delta = delta["pan_delta"]
            tilt_delta = delta["tilt_delta"]

    buffer_reading(
        reading_id=str(uuid.uuid4()),
        device_id=device_id,
        zone_id=zone_id,
        sensor_type="camera_detection",
        value=json.dumps(
            {
                "class_name": top_detection["class_name"],
                "confidence": top_detection["confidence"],
            }
        ),
        recorded_at=now,
    )

    return respond(pan_delta, tilt_delta, door_action, True, rule_command)
