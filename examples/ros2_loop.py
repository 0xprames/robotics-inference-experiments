#!/usr/bin/env python3
"""ROS2-shaped robot loop: JointState in, JointTrajectory out, System 1 on 204.

The GPU node still owns deadlines. This client does not speak /v1/act and
does not fetch camera frames from a URL.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone


def beat(robot_id: str, sequence: int, deadline_ms: int) -> dict:
    now = datetime.now(timezone.utc)
    return {
        "robot_id": robot_id,
        "sequence": sequence,
        "deadline_ms": deadline_ms,
        "joint_state": {
            "header": {
                "stamp": {"sec": int(now.timestamp()), "nanosec": now.microsecond * 1000},
                "frame_id": "",
            },
            "name": ["j0", "j1", "j2"],
            "position": [0.1, -0.4, 0.8],
            "velocity": [0.0, 0.0, 0.0],
            "effort": [],
        },
        "images": [],
    }


def followthrough(url: str, payload: dict, timeout: float) -> str:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status == 200:
                trajectory = json.loads(response.read().decode())
                points = trajectory.get("points") or []
                if not points:
                    return "SYSTEM1"
                joints = points[0]["positions"]
                return f"TRAJECTORY joints={joints}"
            return "SYSTEM1"
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return "SYSTEM1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/ros2")
    parser.add_argument("--robot-id", default="arm-01")
    parser.add_argument("--beats", type=int, default=8)
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--deadline-ms", type=int, default=80)
    parser.add_argument("--timeout", type=float, default=0.2)
    args = parser.parse_args()
    period = 1.0 / args.hz if args.hz > 0 else 0.1
    for sequence in range(1, args.beats + 1):
        line = followthrough(
            args.url,
            beat(args.robot_id, sequence, args.deadline_ms),
            args.timeout,
        )
        print(f"{sequence} {line}")
        time.sleep(period)


if __name__ == "__main__":
    main()
