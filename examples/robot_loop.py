#!/usr/bin/env python3
"""Robot loop: apply a chunk, or System 1 on 204 / timeout / disconnect.

Never retries a second URL. --pull-cable sends the remaining beats at a closed
port so the fail-closed path is visible. Optional --tls-* is site mTLS.
"""

from __future__ import annotations

import argparse
import json
import socket
import ssl
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone


def observation(
    robot_id: str, sequence: int, deadline_ms: int, last_interval_ms: int = 0
) -> dict:
    now = datetime.now(timezone.utc)
    payload = {
        "robot_id": robot_id,
        "sequence": sequence,
        "captured_at": (now - timedelta(milliseconds=5))
        .isoformat()
        .replace("+00:00", "Z"),
        "deadline_at": (now + timedelta(milliseconds=deadline_ms))
        .isoformat()
        .replace("+00:00", "Z"),
        "cameras": [],
        "proprioception": {
            "joint_positions": [0.1, -0.4, 0.8],
            "joint_velocities": [0.0, 0.0, 0.0],
            "end_effector_pose": [],
        },
    }
    if last_interval_ms:
        payload["last_interval_ms"] = last_interval_ms
    return payload


def site_ssl(ca: str | None, cert: str | None, key: str | None) -> ssl.SSLContext | None:
    if not ca and not cert and not key:
        return None
    if not (ca and cert and key):
        raise SystemExit("--tls-ca, --tls-cert, and --tls-key must be set together")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    ctx.load_verify_locations(cafile=ca)
    ctx.load_cert_chain(certfile=cert, keyfile=key)
    return ctx


def followthrough(
    url: str, payload: dict, timeout: float, context: ssl.SSLContext | None
) -> tuple[str, int]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
            if response.status == 200:
                chunk = json.loads(response.read().decode())
                valid = chunk.get("valid_until")
                if valid:
                    until = datetime.fromisoformat(str(valid).replace("Z", "+00:00"))
                    if until <= datetime.now(timezone.utc):
                        return "SYSTEM1", 0
                joints = chunk["steps"][0]["joint_positions"]
                interval = sum(
                    int(step.get("duration_ms") or 0) for step in chunk.get("steps") or []
                )
                return (
                    f"CHUNK seq={chunk['in_response_to_sequence']} joints={joints}",
                    interval,
                )
            return "SYSTEM1", 0
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ssl.SSLError):
        return "SYSTEM1", 0


def closed_port_url() -> str:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}/v1/act"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/act")
    parser.add_argument("--robot-id", default="arm-01")
    parser.add_argument("--beats", type=int, default=8)
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--deadline-ms", type=int, default=80)
    parser.add_argument("--timeout", type=float, default=0.2)
    parser.add_argument("--tls-ca")
    parser.add_argument("--tls-cert")
    parser.add_argument("--tls-key")
    parser.add_argument(
        "--pull-cable",
        type=int,
        default=0,
        help="after this many beats, point at a closed port (0 disables)",
    )
    args = parser.parse_args()
    context = site_ssl(args.tls_ca, args.tls_cert, args.tls_key)
    url = args.url
    period = 1.0 / args.hz if args.hz > 0 else 0.1
    last_interval_ms = 0
    for sequence in range(1, args.beats + 1):
        if args.pull_cable and sequence == args.pull_cable:
            url = closed_port_url()
            print("cable pulled")
        line, last_interval_ms = followthrough(
            url,
            observation(args.robot_id, sequence, args.deadline_ms, last_interval_ms),
            args.timeout,
            context,
        )
        print(f"{sequence} {line}")
        time.sleep(period)


if __name__ == "__main__":
    main()
