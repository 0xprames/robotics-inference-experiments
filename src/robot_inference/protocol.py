"""HTTP JSON types matching proto/cerebral/robot_inference/v1/control.proto."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CameraFrame:
    camera_id: str
    jpeg_base64: str = ""
    width: int = 0
    height: int = 0


@dataclass
class Proprioception:
    joint_positions: list[float] = field(default_factory=list)
    joint_velocities: list[float] = field(default_factory=list)
    end_effector_pose: list[float] = field(default_factory=list)


@dataclass
class Observation:
    robot_id: str
    sequence: int
    captured_at: str
    deadline_at: str
    cameras: list[CameraFrame] = field(default_factory=list)
    proprioception: Proprioception = field(default_factory=Proprioception)


@dataclass
class ActionStep:
    joint_positions: list[float]
    duration_ms: int


@dataclass
class ActionChunk:
    robot_id: str
    in_response_to_sequence: int
    valid_until: str
    steps: list[ActionStep]


def observation_from_dict(payload: dict) -> Observation:
    proprio = payload.get("proprioception") or {}
    cameras = [
        CameraFrame(
            camera_id=str(frame.get("camera_id", "")),
            jpeg_base64=str(frame.get("jpeg_base64", "")),
            width=int(frame.get("width", 0)),
            height=int(frame.get("height", 0)),
        )
        for frame in payload.get("cameras") or []
    ]
    return Observation(
        robot_id=str(payload["robot_id"]),
        sequence=int(payload["sequence"]),
        captured_at=str(payload["captured_at"]),
        deadline_at=str(payload["deadline_at"]),
        cameras=cameras,
        proprioception=Proprioception(
            joint_positions=[float(x) for x in proprio.get("joint_positions") or []],
            joint_velocities=[float(x) for x in proprio.get("joint_velocities") or []],
            end_effector_pose=[float(x) for x in proprio.get("end_effector_pose") or []],
        ),
    )


def chunk_to_dict(chunk: ActionChunk) -> dict:
    return {
        "robot_id": chunk.robot_id,
        "in_response_to_sequence": chunk.in_response_to_sequence,
        "valid_until": chunk.valid_until,
        "steps": [
            {"joint_positions": step.joint_positions, "duration_ms": step.duration_ms}
            for step in chunk.steps
        ],
    }
