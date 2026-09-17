"""Deadline-aware hold policy. Not a VLA."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from robot_inference.protocol import ActionChunk, ActionStep, Observation


def parse_time(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def is_late(observation: Observation, now: datetime | None = None) -> bool:
    now = now or datetime.now(timezone.utc)
    return now >= parse_time(observation.deadline_at)


def hold_chunk(observation: Observation, horizon: timedelta | None = None) -> ActionChunk:
    horizon = horizon or timedelta(milliseconds=50)
    valid_until = parse_time(observation.captured_at) + horizon
    joints = observation.proprioception.joint_positions or [0.0]
    return ActionChunk(
        robot_id=observation.robot_id,
        in_response_to_sequence=observation.sequence,
        valid_until=valid_until.isoformat().replace("+00:00", "Z"),
        steps=[ActionStep(joint_positions=list(joints), duration_ms=int(horizon.total_seconds() * 1000))],
    )
