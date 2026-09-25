#!/usr/bin/env python3
"""Loopback TensorRT/Triton-shaped sidecar: our /v1/infer in, engine payload out.

The robot still talks POST /v1/act. This process is --policy-cmd. --backend
hold is the CI stand-in. A loopback HTTP Triton /v2/models/.../infer is the
same contract a site engine process can speak, without leaving the box.
This is not a TensorRT engine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def require_loopback_http(raw: str) -> str:
    parsed = urlparse(raw)
    if parsed.scheme != "http":
        raise SystemExit("TensorRT backend must be hold or loopback http")
    host = parsed.hostname or ""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("TensorRT backend must be loopback, not a routable address")
    if parsed.username or parsed.password:
        raise SystemExit("TensorRT backend must not include credentials")
    return raw


def observation_to_tensorrt(observation: dict) -> dict:
    state = (observation.get("proprioception") or {}).get("joint_positions") or [0.0]
    inputs = [
        {
            "name": "state",
            "shape": [len(state)],
            "datatype": "FP32",
            "data": [float(v) for v in state],
        }
    ]
    for frame in observation.get("cameras") or []:
        name = frame.get("camera_id") or "video"
        inputs.append(
            {
                "name": name,
                "shape": [1],
                "datatype": "BYTES",
                "data": [frame.get("jpeg_base64") or ""],
            }
        )
    return {"inputs": inputs}


def hold_chunk(observation: dict) -> dict:
    joints = observation.get("proprioception", {}).get("joint_positions") or [0.0]
    valid_until = observation.get("deadline_at")
    if not valid_until:
        captured = datetime.fromisoformat(
            observation["captured_at"].replace("Z", "+00:00")
        )
        valid_until = (
            captured + timedelta(milliseconds=50)
        ).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return {
        "robot_id": observation["robot_id"],
        "in_response_to_sequence": observation["sequence"],
        "valid_until": valid_until,
        "steps": [{"joint_positions": joints, "duration_ms": 50}],
    }


def rows_from_output(output: dict) -> list | None:
    data = output.get("data")
    if not data:
        return None
    if isinstance(data[0], list):
        steps = []
        for row in data:
            if not isinstance(row, list):
                return None
            steps.append({"joint_positions": [float(v) for v in row], "duration_ms": 50})
        return steps
    flat = [float(v) for v in data]
    shape = output.get("shape") or []
    if len(shape) >= 2:
        cols = int(shape[-1])
        if cols <= 0 or len(flat) % cols != 0:
            return None
        return [
            {"joint_positions": flat[i : i + cols], "duration_ms": 50}
            for i in range(0, len(flat), cols)
        ]
    return [{"joint_positions": flat, "duration_ms": 50}]


def chunk_from_tensorrt(observation: dict, body: dict) -> dict | None:
    outputs = body.get("outputs") or []
    named = None
    for output in outputs:
        if output.get("name") in ("actions", "action", "output"):
            named = output
            break
    chosen = named or (outputs[0] if outputs else None)
    if not chosen:
        return None
    steps = rows_from_output(chosen)
    if not steps:
        return None
    return {
        "robot_id": observation["robot_id"],
        "in_response_to_sequence": observation["sequence"],
        "valid_until": observation["deadline_at"],
        "steps": steps,
    }


class Handler(BaseHTTPRequestHandler):
    digest = "hold"
    backend = "hold"

    def log_message(self, format: str, *args) -> None:
        return

    def _send_digest(self) -> None:
        if self.digest:
            self.send_header("X-Policy-Digest", self.digest)

    def do_GET(self) -> None:
        if self.path != "/readyz":
            self.send_error(404)
            return
        if self.backend != "hold" and not backend_reachable(self.backend):
            self.send_response(503)
            self.send_header("Content-Type", "text/plain")
            self._send_digest()
            self.end_headers()
            self.wfile.write(b"not ready\n")
            return
        body = b"ok\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self._send_digest()
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/v1/infer":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode())
        chunks = []
        for item in payload.get("observations", []):
            chunk = infer_one(item, self.backend)
            if chunk is not None:
                chunks.append(chunk)
        body = json.dumps({"chunks": chunks}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._send_digest()
        self.end_headers()
        self.wfile.write(body)


def backend_reachable(url: str) -> bool:
    try:
        urllib.request.urlopen(url, timeout=0.2)
        return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def infer_one(observation: dict, backend: str) -> dict | None:
    if backend == "hold":
        return hold_chunk(observation)
    request = urllib.request.Request(
        backend,
        data=json.dumps(observation_to_tensorrt(observation)).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=1.0) as response:
            body = json.loads(response.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    return chunk_from_tensorrt(observation, body)


class UnixHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_UNIX

    def server_bind(self) -> None:
        if os.path.exists(self.server_address):
            os.unlink(self.server_address)
        super().server_bind()

    def get_request(self):
        request, client_address = super().get_request()
        return request, client_address or ("unix", 0)


def unix_socket_path(bind: str) -> str | None:
    if bind.startswith("unix://"):
        return bind[len("unix://") :]
    if bind.startswith("unix:"):
        return bind[len("unix:") :]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="127.0.0.1:9000")
    parser.add_argument("--digest", default="hold")
    parser.add_argument("--artifact", help="hash this file and advertise it as X-Policy-Digest")
    parser.add_argument(
        "--backend",
        default="hold",
        help="hold, or loopback http Triton /v2/models/.../infer",
    )
    args = parser.parse_args()
    backend = args.backend.strip()
    if backend.lower() != "hold":
        backend = require_loopback_http(backend)
    Handler.digest = sha256_file(args.artifact) if args.artifact else args.digest
    Handler.backend = backend
    sock = unix_socket_path(args.bind)
    if sock:
        server = UnixHTTPServer(sock, Handler)
        print(f"tensorrt bridge on unix://{sock} backend={backend} digest={Handler.digest}")
    else:
        host, port = args.bind.rsplit(":", 1)
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise SystemExit("bridge bind must be loopback")
        server = ThreadingHTTPServer((host, int(port)), Handler)
        print(f"tensorrt bridge on http://{args.bind}/v1/infer backend={backend} digest={Handler.digest}")
    server.serve_forever()


if __name__ == "__main__":
    main()
