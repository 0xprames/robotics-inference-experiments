"""Stdlib HTTP stub: POST /v1/act → chunk or 204 if late."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from robot_inference.policy import hold_chunk, is_late
from robot_inference.protocol import chunk_to_dict, observation_from_dict

log = logging.getLogger("robot-inference")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        log.info("%s - %s", self.address_string(), format % args)

    def do_GET(self) -> None:
        if self.path in {"/livez", "/readyz"}:
            self._write(200, b"ok\n", "text/plain")
            return
        self._write(404, b'{"error":"not found"}\n')

    def do_POST(self) -> None:
        if self.path != "/v1/act":
            self._write(404, b'{"error":"not found"}\n')
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 8 * 1024 * 1024:
            self._write(413, b'{"error":"invalid body"}\n')
            return
        try:
            payload = json.loads(self.rfile.read(length))
            observation = observation_from_dict(payload)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            self._write(400, b'{"error":"invalid observation"}\n')
            return

        received = datetime.now(timezone.utc)
        if is_late(observation, received):
            log.info(
                "dropped late chunk robot_id=%s sequence=%s",
                observation.robot_id,
                observation.sequence,
            )
            self.send_response(204)
            self.send_header("X-Robot-Id", observation.robot_id)
            self.send_header("X-Sequence", str(observation.sequence))
            self.end_headers()
            return

        chunk = hold_chunk(observation)
        body = json.dumps(chunk_to_dict(chunk)).encode()
        log.info(
            "chunk robot_id=%s sequence=%s steps=%s",
            chunk.robot_id,
            chunk.in_response_to_sequence,
            len(chunk.steps),
        )
        self._write(200, body)

    def _write(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(host: str, port: int) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = ThreadingHTTPServer((host, port), Handler)
    log.info("robot-inference stub listening on %s:%s", host, port)
    server.serve_forever()
