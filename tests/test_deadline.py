from __future__ import annotations

import json
import threading
import unittest
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection

from robot_inference.policy import hold_chunk, is_late
from robot_inference.protocol import Observation, Proprioception, observation_from_dict
from robot_inference.server import Handler, ThreadingHTTPServer


def observation(*, late: bool) -> Observation:
    now = datetime.now(timezone.utc)
    deadline = now - timedelta(seconds=1) if late else now + timedelta(milliseconds=200)
    return Observation(
        robot_id="arm-01",
        sequence=7,
        captured_at=now.isoformat().replace("+00:00", "Z"),
        deadline_at=deadline.isoformat().replace("+00:00", "Z"),
        proprioception=Proprioception(joint_positions=[1.0, 2.0]),
    )


class DeadlineTests(unittest.TestCase):
    def test_late_observation_is_dropped(self) -> None:
        self.assertTrue(is_late(observation(late=True)))

    def test_on_time_observation_is_not_dropped(self) -> None:
        self.assertFalse(is_late(observation(late=False)))

    def test_hold_chunk_copies_joints(self) -> None:
        chunk = hold_chunk(observation(late=False))
        self.assertEqual(chunk.steps[0].joint_positions, [1.0, 2.0])
        self.assertEqual(chunk.in_response_to_sequence, 7)


class HttpStubTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _post(self, payload: dict) -> tuple[int, bytes]:
        connection = HTTPConnection("127.0.0.1", self.port, timeout=2)
        body = json.dumps(payload).encode()
        connection.request("POST", "/v1/act", body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response.status, data

    def test_on_time_returns_chunk(self) -> None:
        payload = {
            "robot_id": "arm-01",
            "sequence": 3,
            "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "deadline_at": (datetime.now(timezone.utc) + timedelta(seconds=1))
            .isoformat()
            .replace("+00:00", "Z"),
            "proprioception": {"joint_positions": [0.2]},
        }
        status, body = self._post(payload)
        self.assertEqual(status, 200)
        chunk = json.loads(body)
        self.assertEqual(chunk["in_response_to_sequence"], 3)
        self.assertEqual(chunk["steps"][0]["joint_positions"], [0.2])
        self.assertNotIn("jpeg", body.decode())

    def test_late_returns_204(self) -> None:
        payload = {
            "robot_id": "arm-01",
            "sequence": 4,
            "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "deadline_at": (datetime.now(timezone.utc) - timedelta(seconds=1))
            .isoformat()
            .replace("+00:00", "Z"),
            "proprioception": {"joint_positions": [0.2]},
        }
        status, body = self._post(payload)
        self.assertEqual(status, 204)
        self.assertEqual(body, b"")

    def test_observation_from_dict_round_trip_fields(self) -> None:
        parsed = observation_from_dict(
            {
                "robot_id": "arm-01",
                "sequence": 1,
                "captured_at": "2026-09-17T00:00:00Z",
                "deadline_at": "2026-09-17T00:00:01Z",
            }
        )
        self.assertEqual(parsed.robot_id, "arm-01")
