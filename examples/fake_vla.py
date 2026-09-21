#!/usr/bin/env python3
"""Loopback VLA stand-in: POST /v1/infer -> hold chunks. Not a real policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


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


class Handler(BaseHTTPRequestHandler):
    digest = "hold"

    def log_message(self, format: str, *args) -> None:
        return

    def _send_digest(self) -> None:
        if self.digest:
            self.send_header("X-Policy-Digest", self.digest)

    def do_GET(self) -> None:
        if self.path != "/readyz":
            self.send_error(404)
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
        chunks = [hold_chunk(item) for item in payload.get("observations", [])]
        body = json.dumps({"chunks": chunks}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._send_digest()
        self.end_headers()
        self.wfile.write(body)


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
    args = parser.parse_args()
    Handler.digest = sha256_file(args.artifact) if args.artifact else args.digest
    sock = unix_socket_path(args.bind)
    if sock:
        server = UnixHTTPServer(sock, Handler)
        print(f"fake VLA on unix://{sock} digest={Handler.digest}")
    else:
        host, port = args.bind.rsplit(":", 1)
        server = ThreadingHTTPServer((host, int(port)), Handler)
        print(f"fake VLA on http://{args.bind}/v1/infer digest={Handler.digest}")
    server.serve_forever()


if __name__ == "__main__":
    main()
