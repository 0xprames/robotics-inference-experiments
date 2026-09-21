#!/usr/bin/env python3
"""Send one observation to the Rust server. --late forces a deadline in the past."""

from __future__ import annotations

import argparse
import json
import ssl
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/act")
    parser.add_argument("--robot-id", default="arm-01")
    parser.add_argument("--late", action="store_true")
    parser.add_argument("--tls-ca")
    parser.add_argument("--tls-cert")
    parser.add_argument("--tls-key")
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    captured = now - timedelta(milliseconds=5)
    deadline = now - timedelta(seconds=1) if args.late else now + timedelta(milliseconds=80)
    payload = {
        "robot_id": args.robot_id,
        "sequence": 1,
        "captured_at": captured.isoformat().replace("+00:00", "Z"),
        "deadline_at": deadline.isoformat().replace("+00:00", "Z"),
        "cameras": [{"camera_id": "wrist", "jpeg_base64": "", "width": 0, "height": 0}],
        "proprioception": {
            "joint_positions": [0.1, -0.4, 0.8],
            "joint_velocities": [0.0, 0.0, 0.0],
            "end_effector_pose": [],
        },
    }
    request = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request, context=site_ssl(args.tls_ca, args.tls_cert, args.tls_key)
        ) as response:
            print(response.status)
            body = response.read().decode()
            if body:
                print(body)
    except urllib.error.HTTPError as error:
        print(error.code)
        print(error.read().decode())


if __name__ == "__main__":
    main()
