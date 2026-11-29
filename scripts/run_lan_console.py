"""Run the LAN Edge and a loopback-only operator console in the same process."""

import argparse
import datetime
import io
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import sys
import threading

from flask import Flask, Response, abort, jsonify, request, send_file
from werkzeug.serving import make_server

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OMP_NUM_THREADS", "4")

from app.frame_cache import cached_device_ids, get_latest_frame
from wsgi import app as edge


def create_console(edge_server_url, port, camera_stream_ip=None):
    console = Flask(__name__)
    console.config["MAX_CONTENT_LENGTH"] = edge.config["FACE_ENROLLMENT_MAX_CONTENT_LENGTH"]
    console.config["TRUSTED_HOSTS"] = ["127.0.0.1"]
    origin = f"http://127.0.0.1:{port}"
    admin = {"X-Admin-Key": edge.config["EDGE_ADMIN_API_KEY"]}
    if not admin["X-Admin-Key"]:
        raise RuntimeError("EDGE_ADMIN_API_KEY must be configured")

    @console.before_request
    def only_local_browser():
        if request.host_url != origin + "/":
            abort(400)
        if request.method == "POST" and request.headers.get("Origin") != origin:
            abort(403)

    @console.after_request
    def privacy_headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "img-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; form-action 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return response

    @console.get("/")
    def home():
        return send_file(Path(__file__).with_name("lan_console.html"))

    @console.get("/devices")
    def devices():
        return jsonify(sorted(cached_device_ids()))

    @console.get("/frame")
    def frame():
        cached = get_latest_frame(request.args.get("device"))
        if cached is None:
            abort(404)
        response = send_file(io.BytesIO(cached["jpeg_bytes"]), mimetype="image/jpeg")
        response.headers["X-Captured-At"] = cached["captured_at"].isoformat() + "Z"
        if cached.get("diagnostics") is not None:
            response.headers["X-Frame-Diagnostics"] = json.dumps(cached["diagnostics"], separators=(",", ":"))
        return response

    @console.get("/preview-config")
    def preview_config():
        return jsonify(stream=bool(camera_stream_ip), rotation=edge.config["CAMERA_ROTATION"])

    @console.get("/stream")
    def stream():
        import requests

        if camera_stream_ip is None:
            abort(404)
        session = requests.Session()
        session.trust_env = False
        try:
            upstream = session.get(
                f"http://{camera_stream_ip}:81/stream",
                headers={"X-Device-Key": edge.config["DEVICE_SHARED_SECRET"]},
                stream=True, timeout=(2, 3), allow_redirects=False,
            )
        except requests.RequestException:
            session.close()
            abort(502)
        content_type = upstream.headers.get("Content-Type", "")
        if upstream.status_code != 200 or not content_type.startswith("multipart/x-mixed-replace;"):
            upstream.close()
            session.close()
            abort(502)

        def chunks():
            with session, upstream:
                try:
                    yield from upstream.iter_content(chunk_size=4096)
                except requests.RequestException:
                    return

        response = Response(chunks(), content_type=content_type)
        response.call_on_close(session.close)
        response.call_on_close(upstream.close)
        return response

    def queue_command(payload, actuator, action):
        import requests

        if not isinstance(payload, dict) or not isinstance(payload.get("device"), str):
            return jsonify(error="Select a camera."), 400
        device = payload["device"]
        cached = get_latest_frame(device)
        now = datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
        if cached is None or now - cached["captured_at"] > datetime.timedelta(seconds=5):
            return jsonify(error="The camera has not sent a recent frame."), 409
        try:
            with requests.Session() as session:
                session.trust_env = False
                queued = session.post(f"{edge_server_url}/commands", headers=admin, json={
                    "device_id": device, "actuator": actuator, "action": action,
                }, timeout=3)
        except requests.RequestException:
            return jsonify(error="Edge is not responding."), 502
        return jsonify(queued.json()), queued.status_code

    @console.post("/move")
    def move():
        payload = request.get_json(silent=True)
        direction = payload.get("direction") if isinstance(payload, dict) else None
        # The camera is mounted sideways: screen pan uses the device's tilt axis.
        steps = {"left": (0, -0.15), "right": (0, 0.15), "up": (-0.15, 0), "down": (0.15, 0)}
        if not isinstance(direction, str) or direction not in steps:
            return jsonify(error="Invalid movement."), 400
        pan, tilt = steps[direction]
        return queue_command(payload, "pan_tilt", {"pan_delta": pan, "tilt_delta": tilt})

    @console.post("/buzz")
    def buzz():
        return queue_command(
            request.get_json(silent=True), "buzzer", {"on": True, "duration_s": 1},
        )

    @console.post("/door")
    def door():
        payload = request.get_json(silent=True)
        state = payload.get("state") if isinstance(payload, dict) else None
        if state not in ("open", "close"):
            return jsonify(error="Choose open or close."), 400
        return queue_command(payload, "door", {"state": state})

    @console.route("/door-rule", methods=["GET", "POST"])
    def door_rule():
        payload = request.args if request.method == "GET" else request.get_json(silent=True)
        device = payload.get("device") if payload else None
        if not isinstance(device, str) or not get_latest_frame(device):
            return jsonify(error="Select a connected camera."), 400
        with edge.test_client() as client:
            response = client.get("/rules", headers=admin, query_string={"device_id": device})
            if response.status_code != 200:
                return jsonify(error="Could not read Edge rules."), 502
            rules = [
                rule for rule in response.get_json()
                if rule["device_id"] == device and rule["condition_type"] == "unknown_face"
                and rule["actions"] == [{"type": "door_lock"}]
            ]
            if len(rules) != 1:
                return jsonify(error="Expected exactly one unknown-face lock rule."), 409
            rule = rules[0]
            if request.method == "GET":
                return jsonify(enabled=rule["enabled"])
            enabled = payload.get("enabled")
            if not isinstance(enabled, bool):
                return jsonify(error="Choose whether automatic locking is enabled."), 400
            response = client.patch(f"/rules/{rule['id']}", headers=admin, json={"enabled": enabled})
            if response.status_code != 200:
                return jsonify(error="Could not update Edge rule."), 502
            return jsonify(enabled=response.get_json()["enabled"])

    @console.post("/enroll")
    def enroll():
        name = request.form.get("name", "").strip()
        images = request.files.getlist("images")
        minimum = edge.config["FACE_MINIMUM_ENROLLMENT_IMAGES"]
        if not name or not minimum <= len(images) <= 8:
            return jsonify(error=f"Enter a name and provide {minimum}–8 images."), 400
        # Invoke the existing Edge handler without blocking LAN frame ingestion.
        with edge.test_client() as client:
            enrolled = client.post("/faces", headers=admin, data={
                "name": name,
                "images": [(item.stream, f"sample-{index}.jpg") for index, item in enumerate(images)],
            })
        return jsonify(enrolled.get_json() or {"error": "Enrollment failed."}), enrolled.status_code

    return console


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lan-host", required=True)
    parser.add_argument("--edge-port", type=int, default=5001)
    parser.add_argument("--console-port", type=int, default=5050)
    parser.add_argument("--camera-stream-ip", type=IPv4Address, help="ESP32 with authenticated MJPEG firmware")
    args = parser.parse_args()
    lan_url = f"http://{args.lan_host}:{args.edge_port}"
    console = create_console(lan_url, args.console_port, args.camera_stream_ip)
    with make_server(args.lan_host, args.edge_port, edge) as lan:
        with make_server("127.0.0.1", args.console_port, console, threaded=True) as local:
            worker = threading.Thread(target=lan.serve_forever, daemon=True)
            worker.start()
            print(f"Edge: {lan_url} | Console: http://127.0.0.1:{args.console_port}/", flush=True)
            try:
                local.serve_forever()
            finally:
                lan.shutdown()
                worker.join()


if __name__ == "__main__":
    main()
