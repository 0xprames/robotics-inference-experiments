# MVP plan

## Product boundary

The public robot-inference node runs on a GPU box on the same site as the
robots. It owns deadlines, fail-closed delivery, and the stable observation /
chunk API. A VLA runtime (GR00T, π0, TensorRT, or LeRobot-shaped) owns
generation. Onboard System 1 owns servo and local fallback. A later control
plane may enroll nodes over outbound-only management and never receives
camera frames, joints, or actions.

## Milestone 1: one robot, one offboard GPU

- Accept an observation (cameras, proprioception, timestamp, deadline, robot id).
- Return an action chunk with a validity horizon, or drop it if late.
- Speak a documented protocol (proto + HTTP stub), not chat completions.
- Keep liveness up while the policy is loading; readiness fails closed.
- Demonstrate cable-pull: missing chunks do not crash the client contract.
- No configuration field for a hosted vision or policy API.

## Milestone 2: fleet on one GPU

- Time-synced batching across N robots on a controlled LAN.
- p50 / p99 instrumentation without logging observations.
- Second robot on the same GPU only after p99 holds.

## Milestone 3: managed site

- Outbound-only management with lifecycle metadata only.
- Digest-pinned policy artifacts, local rollback if a candidate is not ready.
- Continue onboard System 1 while System 2 is disconnected.

## Non-goals for MVP

- Replacing onboard VLA or safety controllers.
- Home Wi-Fi as the deployment target.
- TEE / confidential GPUs.
- OpenAI-compatible chat.

## Acceptance

A robot client can POST an on-time observation and receive a chunk, POST a
late observation and receive 204, and treat disconnect as System 1. Tests
prove there is no upstream provider field and no observation bodies in logs.
