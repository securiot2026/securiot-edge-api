import os

from dotenv import load_dotenv

from app.frame_rotation import parse_rotation
from app.image_enhance import (
    parse_enhance_mode,
    parse_float_range,
    parse_int_range,
    validate_gamma_bounds,
)
from app.pan_tilt import (
    parse_alpha,
    parse_deadband,
    parse_filter_mode,
    parse_gain,
    parse_nonneg_float,
    parse_sign,
    validate_filter_combination,
)

load_dotenv()


def _env_bool(name, default=False):
    raw = os.environ.get(name, str(default)).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


class Config:
    EDGE_DB_PATH = os.environ.get("EDGE_DB_PATH", "edge.db")
    DEVICE_SHARED_SECRET = os.environ.get("DEVICE_SHARED_SECRET", "")
    EDGE_ADMIN_API_KEY = os.environ.get("EDGE_ADMIN_API_KEY", "")
    FACE_ENROLLMENT_MAX_CONTENT_LENGTH = int(
        os.environ.get("FACE_ENROLLMENT_MAX_CONTENT_LENGTH", str(10 * 1024 * 1024))
    )
    CLOUD_API_URL = os.environ.get("CLOUD_API_URL", "http://localhost:5000")
    CLOUD_DEVICE_API_KEY = os.environ.get("CLOUD_DEVICE_API_KEY", "")
    RELAY_INTERVAL_SECONDS = int(os.environ.get("RELAY_INTERVAL_SECONDS", "10"))
    # D-06: max one heartbeat per device per interval, driven by /frames requests.
    HEARTBEAT_INTERVAL_SECONDS = int(os.environ.get("HEARTBEAT_INTERVAL_SECONDS", "30"))

    DETECTION_BACKEND = os.environ.get("DETECTION_BACKEND", "mock")
    YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "yolov8n.pt")
    ALLOWED_OBJECT_CLASS = os.environ.get("ALLOWED_OBJECT_CLASS", "backpack")
    DETECTION_CONFIDENCE_THRESHOLD = float(
        os.environ.get("DETECTION_CONFIDENCE_THRESHOLD", "0.5")
    )
    DETECTION_DEBOUNCE_COUNT = int(os.environ.get("DETECTION_DEBOUNCE_COUNT", "2"))
    DOOR_ACTION_COOLDOWN_SECONDS = int(
        os.environ.get("DOOR_ACTION_COOLDOWN_SECONDS", "30")
    )
    COMMAND_EXPIRY_SECONDS = int(os.environ.get("COMMAND_EXPIRY_SECONDS", "8"))
    # Counterclockwise rotation (0/90/180/270) applied to each frame before
    # detection, face recognition and the live-feed cache. Fails fast on a
    # bad value.
    CAMERA_ROTATION = parse_rotation(
        os.environ.get("CAMERA_ROTATION", "0"), "CAMERA_ROTATION"
    )
    # Pan/tilt tracking calibration: swap axes, per-axis sign, proportional
    # gain. Defaults reproduce the uncalibrated behavior exactly.
    TRACK_SWAP_AXES = _env_bool("TRACK_SWAP_AXES", False)
    TRACK_PAN_SIGN = parse_sign(
        os.environ.get("TRACK_PAN_SIGN", "1"), "TRACK_PAN_SIGN"
    )
    TRACK_TILT_SIGN = parse_sign(
        os.environ.get("TRACK_TILT_SIGN", "1"), "TRACK_TILT_SIGN"
    )
    TRACK_GAIN = parse_gain(os.environ.get("TRACK_GAIN", "1.0"), "TRACK_GAIN")
    # Tracking stability: dead band (half-frame units), EMA smoothing of the
    # target center, fusion of overlapping person boxes, and the idle time
    # after which all per-device tracking state restarts. Defaults reproduce
    # the previous behavior exactly.
    TRACK_DEADBAND = parse_deadband(
        os.environ.get("TRACK_DEADBAND", "0.0"), "TRACK_DEADBAND"
    )
    TRACK_SMOOTHING_ALPHA = parse_alpha(
        os.environ.get("TRACK_SMOOTHING_ALPHA", "1.0"), "TRACK_SMOOTHING_ALPHA"
    )
    TRACK_MERGE_BOXES = _env_bool("TRACK_MERGE_BOXES", False)
    TRACK_RESET_SECONDS = parse_gain(
        os.environ.get("TRACK_RESET_SECONDS", "1.0"), "TRACK_RESET_SECONDS"
    )
    # Predictive alpha-beta filter and slew limiter for smooth servo motion.
    # alphabeta replaces TRACK_SMOOTHING_ALPHA; prediction needs the filter.
    TRACK_FILTER = parse_filter_mode(
        os.environ.get("TRACK_FILTER", "off"), "TRACK_FILTER"
    )
    TRACK_FILTER_ALPHA = parse_alpha(
        os.environ.get("TRACK_FILTER_ALPHA", "0.5"), "TRACK_FILTER_ALPHA"
    )
    TRACK_FILTER_BETA = parse_alpha(
        os.environ.get("TRACK_FILTER_BETA", "0.15"), "TRACK_FILTER_BETA"
    )
    TRACK_PREDICT_LATENCY_S = parse_nonneg_float(
        os.environ.get("TRACK_PREDICT_LATENCY_S", "0.0"),
        "TRACK_PREDICT_LATENCY_S",
        2.0,
    )
    TRACK_MAX_DELTA_STEP = parse_nonneg_float(
        os.environ.get("TRACK_MAX_DELTA_STEP", "0.0"), "TRACK_MAX_DELTA_STEP", 2.0
    )
    validate_filter_combination(TRACK_FILTER, TRACK_PREDICT_LATENCY_S)
    # Adaptive image enhancement applied after rotation and before the frame
    # cache and every detector. off (default) leaves frames untouched. Invalid
    # values fail fast at import naming the variable.
    IMAGE_ENHANCE = parse_enhance_mode(
        os.environ.get("IMAGE_ENHANCE", "off"), "IMAGE_ENHANCE"
    )
    IMAGE_ENHANCE_TARGET_MEAN = parse_float_range(
        os.environ.get("IMAGE_ENHANCE_TARGET_MEAN", "110"),
        "IMAGE_ENHANCE_TARGET_MEAN",
        0,
        255,
        False,
        False,
    )
    IMAGE_ENHANCE_GAMMA_MIN = parse_float_range(
        os.environ.get("IMAGE_ENHANCE_GAMMA_MIN", "0.4"),
        "IMAGE_ENHANCE_GAMMA_MIN",
        0,
        1,
        False,
        True,
    )
    IMAGE_ENHANCE_GAMMA_MAX = parse_float_range(
        os.environ.get("IMAGE_ENHANCE_GAMMA_MAX", "1.0"),
        "IMAGE_ENHANCE_GAMMA_MAX",
        0,
        1,
        False,
        True,
    )
    validate_gamma_bounds(IMAGE_ENHANCE_GAMMA_MIN, IMAGE_ENHANCE_GAMMA_MAX)
    IMAGE_ENHANCE_GAMMA_ALPHA = parse_float_range(
        os.environ.get("IMAGE_ENHANCE_GAMMA_ALPHA", "0.3"),
        "IMAGE_ENHANCE_GAMMA_ALPHA",
        0,
        1,
        False,
        True,
    )
    IMAGE_ENHANCE_CLAHE_CLIP = parse_float_range(
        os.environ.get("IMAGE_ENHANCE_CLAHE_CLIP", "2.0"),
        "IMAGE_ENHANCE_CLAHE_CLIP",
        0,
        40,
        False,
        True,
    )
    IMAGE_ENHANCE_CLAHE_TILE = parse_int_range(
        os.environ.get("IMAGE_ENHANCE_CLAHE_TILE", "8"),
        "IMAGE_ENHANCE_CLAHE_TILE",
        1,
        32,
    )
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", str(2 * 1024 * 1024)))

    FACE_RECOGNITION_ENABLED = _env_bool("FACE_RECOGNITION_ENABLED", False)
    UNKNOWN_FACE_RESPONSE_ENABLED = _env_bool("UNKNOWN_FACE_RESPONSE_ENABLED", False)
    UNKNOWN_FACE_LEGACY_BUZZER = _env_bool("UNKNOWN_FACE_LEGACY_BUZZER", True)
    FACE_YOLO_MODEL_PATH = os.environ.get(
        "FACE_YOLO_MODEL_PATH", "models/yolov8n-face.pt"
    )
    FACE_YOLO_CONFIDENCE_THRESHOLD = float(
        os.environ.get("FACE_YOLO_CONFIDENCE_THRESHOLD", "0.5")
    )
    FACE_YOLO_IOU_THRESHOLD = float(
        os.environ.get("FACE_YOLO_IOU_THRESHOLD", "0.45")
    )
    FACE_YOLO_INPUT_SIZE = int(os.environ.get("FACE_YOLO_INPUT_SIZE", "640"))
    FACE_YOLO_MAX_DETECTIONS = int(
        os.environ.get("FACE_YOLO_MAX_DETECTIONS", "10")
    )
    FACE_YOLO_CLASS_ID = int(os.environ.get("FACE_YOLO_CLASS_ID", "0"))
    FACE_YOLO_DEVICE = os.environ.get("FACE_YOLO_DEVICE", "cpu")

    ARCFACE_MODEL_PATH = os.environ.get(
        "ARCFACE_MODEL_PATH", "models/w600k_r50.onnx"
    )
    ARCFACE_DEVICE = os.environ.get("ARCFACE_DEVICE", "cpu")
    FACE_IDENTITY_DIR = os.environ.get("FACE_IDENTITY_DIR", "data/faces")
    FACE_SIMILARITY_THRESHOLD = float(
        os.environ.get("FACE_SIMILARITY_THRESHOLD", "0.45")
    )
    FACE_CROP_MARGIN = float(os.environ.get("FACE_CROP_MARGIN", "0.2"))
    FACE_MINIMUM_ENROLLMENT_IMAGES = int(
        os.environ.get("FACE_MINIMUM_ENROLLMENT_IMAGES", "3")
    )
    FACE_BLUR_THRESHOLD = float(os.environ.get("FACE_BLUR_THRESHOLD", "100.0"))
    FACE_MINIMUM_FACE_SIZE = int(os.environ.get("FACE_MINIMUM_FACE_SIZE", "80"))

    # RULE-08: fire condition heuristic thresholds (no trained model, no new
    # sensor — see app/fire_detection.py).
    FIRE_MIN_PIXEL_RATIO = float(os.environ.get("FIRE_MIN_PIXEL_RATIO", "0.12"))
    FIRE_MIN_BRIGHTNESS = float(os.environ.get("FIRE_MIN_BRIGHTNESS", "140.0"))
