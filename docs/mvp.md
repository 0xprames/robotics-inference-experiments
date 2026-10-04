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
  A `captured_at` in the future is the same drop (clock skew cannot look
  on-time). `--max-age-ms` (default 100; 0 never) drops a beat whose cameras
  are older than that, so a replayed frame with a fresh deadline cannot
  look on-time. `--max-horizon-ms` (default 250; 0 never) drops a beat whose
  `deadline_at` is farther than that, so a chunk cannot stay valid for an
  hour on a 10 ms loop. A returned chunk is trimmed to the prefix of steps
  that fit before `valid_until` minus radio; an empty prefix is 204. Extra
  steps past `--max-steps` (default 16) are stripped the same way. A chunk past `valid_until` is not delivered. Oversized camera frames
  or joint vectors (`--max-joints`, default 32) are rejected before they
  enter the batch. An empty or over-long `robot_id` (`--max-robot-id-bytes`,
  default 64) is rejected the same way and does not take a warmup slot. NaN/Inf joints, inbound or from the sidecar, are dropped.
- Speak a documented protocol (proto + HTTP + gRPC `Control` stream), not chat completions.
  A robot can keep one `Control` stream open; late beats are silence, not a
  new RPC. `POST /v1/ros2` accepts a ROS2-shaped JointState / CompressedImage
  beat and returns a JointTrajectory, on the same deadline path. Optional
  `last_interval_ms` is the previous execution interval, the same field as
  `/v1/act`. Image URLs are rejected. `examples/ros2_loop.py` is that client
  contract.
- Keep liveness up while the policy is loading; readiness fails closed.
- Demonstrate cable-pull: missing chunks do not crash the client contract.
- No configuration field for a hosted vision or policy API. `--policy http`
  only accepts loopback URLs or `unix:///path.sock`; a down or slow sidecar is 204, never a cloud retry.

## Milestone 2: fleet on one GPU

- Time-synced batching across N robots on a controlled LAN. The batch
  window closes at the earliest need so a tight loop is not held open for
  a robot that can wait. Need is `deadline_at`, or `captured_at` plus
  `last_interval_ms` when that interval is set, whichever is sooner.
  `--radio-budget-ms` (default 0 on LAN)
  is reserved on that need so wait, infer, and delivery cannot spend the last hop.
  When more robots wait than `--max-batch`, the soonest need is inferred
  first.
- p50 / p99 instrumentation without logging observations.
- Second robot on the same GPU only after p99 holds.
- A robot_id that goes silent for `--robot-idle-ms` (default 30 s; 0 never
  forgets) is dropped from the admitted set so a departed arm does not keep
  a GPU slot.
- Sequence numbers on an admitted robot must strictly increase. A replay
  or rewind is 204 / Control silence (System 1), not a second chunk. A jump
  larger than `--max-sequence-jump` (default 8; 0 never) is the same drop,
  so a wrapped or garbage counter cannot lock the slot.
- A full `--queue-depth` fails closed (HTTP 204 / Control silence). The
  robot stays on System 1; it does not retry into a saturated GPU. The
  queue is one slot per robot, so a chatty arm cannot fill the box and
  starve the rest of the cell.
- `--bind` / `--grpc-bind` are loopback or RFC1918 only, so the fleet
  reaches the GPU box without listening on a public address.
- Optional mTLS on the robot-facing ports (`--listen-tls-*`) so camera
  frames are not plaintext on the cell LAN.

The HTTP node now waits `--batch-window-ms` (default 8 ms) to form a batch,
or until the earliest need minus `--radio-budget-ms`, coalesces to one observation per robot,
and runs `Policy::infer_batch`. Extra waiters past `--max-batch` stay queued
and are taken earliest-need-first.
`GET /metrics` is the p50/p99 surface. Default `--warmup-robots 1` admits the
first robot immediately; further robots get 503 until chunk p99 is under
`--admit-p99-ms`. An admitted robot that stops sending observations is
forgotten after `--robot-idle-ms` so the next arm can take the slot.
`--queue-depth` (default 256) is distinct robots waiting behind an in-flight
batch (one observation per robot; a newer sequence replaces the waiting one).
Overflow is 204.
A replayed or rewound `sequence` on the same `robot_id` is also 204.
A jump larger than `--max-sequence-jump` (default 8; 0 never) is the same drop.

## Milestone 3: managed site

- Outbound-only management with lifecycle metadata only.
- Digest-pinned policy artifacts, local rollback if a candidate is not ready.
- Continue onboard System 1 while System 2 is disconnected.

`--policy-digest` or `--policy-artifact` (SHA-256 of a local weights/engine
file) must match the sidecar `x-policy-digest` header or the node is not ready
and drops chunks (onboard System 1). `--policy-candidate-url` is tried first
when that sidecar is ready and digest-matched; otherwise the node stays on
`--policy-url`. Candidate and current URLs are loopback HTTP or
`unix:///path.sock`. `--policy-cmd` may spawn the sidecar (`examples/fake_vla.py`
or `examples/openpi_bridge.py` or `examples/groot_bridge.py` or `examples/tensorrt_bridge.py` or `examples/lerobot_bridge.py`); if the child dies the node stays fail-closed.
The OpenPI, GR00T, TensorRT, and LeRobot bridges map a fleet batch onto a loopback generation payload and
never take a cloud URL. A down loopback generator is not-ready. There is no cloud failover. `--report-url` dials out with
`NodeReport` (node id, version, report id, state, consecutive failures,
admitted robots, last batch size, p99 microseconds, admit denials,
backpressure, rewinds, late drops, superseded) and never cameras, joints,
or actions. HTTPS `--report-url` requires
`--report-tls-ca`, `--report-tls-cert`, and `--report-tls-key`. The node still
does not listen for inbound management.

## Non-goals for MVP

- Replacing onboard VLA or safety controllers.
- Home Wi-Fi as the deployment target.
- TEE / confidential GPUs.
- OpenAI-compatible chat.

## Acceptance

A robot client can POST an on-time observation and receive a chunk, POST a
late observation and receive 204, and treat disconnect as System 1
(`ActClient::followthrough` / `ControlClient::session` /
`examples/robot_loop.py`). Two robots in the
same window share one batch. A second robot is refused while p99 is over
budget. Tests prove there is no upstream provider field and no observation
bodies in metrics or logs.
