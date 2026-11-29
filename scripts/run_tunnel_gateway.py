"""Expose only a single camera's Cloud API routes to a loopback tunnel."""

import argparse
import hmac
from pathlib import Path
from threading import Lock
from uuid import UUID

import requests
from dotenv import dotenv_values
from flask import Flask, Response, abort, request


def create_gateway(edge_url, device_id, admin_key, preview_url=None, rotation=0):
    gateway = Flask(__name__)
    gateway.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    allowed = {
        f"/frames/latest/{device_id}": {"GET"},
        f"/occupancy/{device_id}": {"GET"},
        f"/devices/{device_id}/face-recognition": {"GET"},
        f"/commands/{device_id}/status": {"GET"},
        "/commands": {"POST"},
        "/rules": {"GET"},
    }
    preview_path = f"/frames/stream/{device_id}"
    if preview_url:
        allowed[preview_path] = {"GET"}
    viewer = Lock()

    @gateway.after_request
    def prevent_cache(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @gateway.route("/<path:route>", methods=["GET", "POST"])
    def forward(route):
        path = "/" + route
        if request.method not in allowed.get(path, ()):
            abort(404)
        supplied = request.headers.get("X-Admin-Key", "").encode()
        if not hmac.compare_digest(supplied, admin_key.encode()):
            gateway.logger.warning(
                "Edge admin authentication rejected: %s",
                "key mismatch" if supplied else "key absent or empty",
            )
            abort(401)
        if path == preview_path:
            if not viewer.acquire(blocking=False):
                abort(503)
            session = requests.Session()
            session.trust_env = False
            try:
                upstream = session.get(preview_url, stream=True, timeout=(3, 5), allow_redirects=False)
            except requests.RequestException:
                session.close()
                viewer.release()
                abort(502)
            content_type = upstream.headers.get("Content-Type", "")
            if upstream.status_code != 200 or not content_type.startswith("multipart/x-mixed-replace;"):
                upstream.close()
                session.close()
                viewer.release()
                abort(502)

            def release_stream():
                upstream.close()
                session.close()
                viewer.release()

            def chunks():
                try:
                    yield from upstream.iter_content(4096)
                except requests.RequestException:
                    return

            response = Response(chunks(), content_type=content_type)
            response.headers["X-Camera-Rotation"] = str(rotation)
            response.headers["X-Accel-Buffering"] = "no"
            response.call_on_close(release_stream)
            return response
        payload = None
        params = {}
        if path == "/commands":
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict) or payload.get("device_id") != device_id:
                abort(400)
        if path == "/rules":
            params["device_id"] = device_id
        elif path.endswith("/status"):
            params["actuator"] = request.args.get("actuator", "")
        try:
            with requests.Session() as session:
                session.trust_env = False
                upstream = session.request(
                    request.method, edge_url + path, params=params, json=payload,
                    headers={"X-Admin-Key": admin_key}, timeout=5, allow_redirects=False,
                )
        except requests.RequestException:
            abort(502)
        return Response(upstream.content, status=upstream.status_code, mimetype="application/json")

    return gateway


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge-url", required=True)
    parser.add_argument("--device-id", required=True, type=UUID)
    parser.add_argument("--port", type=int, default=5051)
    parser.add_argument("--enable-preview", action="store_true")
    args = parser.parse_args()
    config = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
    key = config.get("EDGE_ADMIN_API_KEY")
    if not key or key.startswith("change-me"):
        parser.error("Set a non-placeholder EDGE_ADMIN_API_KEY before starting.")
    preview_url = "http://127.0.0.1:5050/stream" if args.enable_preview else None
    create_gateway(args.edge_url, str(args.device_id), key, preview_url, int(config.get("CAMERA_ROTATION", "0"))).run(
        host="127.0.0.1", port=args.port, use_reloader=False, debug=False,
    )
