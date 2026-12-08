# Robotics inference experiments

Experiments in serving robot policies from a GPU box on the same site as the
robots. Observations stream in, action chunks come back under a deadline, and
a late chunk is dropped rather than delivered, so the robot falls back to its
onboard controller ("System 1").

```
robot  --obs (cameras, joints, deadline)-->  site GPU node  -->  local VLA sidecar
robot  <--action chunk, or nothing---------  site GPU node
            |
            +-- nothing arrived --> onboard System 1
```

The node is a Rust prototype (about 8,000 lines). The model side is faked:
no vendor weights or checkpoints are included, only adapters shaped like
their APIs.

Inspired by [ROSA: A Robotics Foundation Model Serving System for Robot
Factories](https://arxiv.org/abs/2607.01088) (NVIDIA Research and Stanford,
2026), which argues for a fleet sharing server-class GPUs over the factory
network. This is an independent prototype, not an implementation of that
paper.

## What was tried

**Deadlines that fail closed.** Every observation carries a deadline. The
node answers with a chunk, or with HTTP 204 / gRPC stream silence if the
observation is late, too old, from a skewed clock, or asks for too long a
horizon. Chunks are trimmed to the steps that fit before the deadline, and
expired chunks are never delivered.

**One GPU shared by a fleet.** Observations arriving in the same window
(8 ms by default) are inferred as one batch, one slot per robot. The window
closes at the earliest need, and the robot that needs its next action
soonest is inferred first. A new robot is admitted only while p99 latency is
within budget; idle robots lose their slot; a full queue drops rather than
queues.

**Input hardening.** Bounds on cameras, JPEG size, joints, action steps and
robot id length. Replayed, rewound or wildly jumping sequence numbers are
dropped. NaN/Inf joints are rejected in both directions.

**Generation stays on the box.** The policy runs as a sidecar reachable only
over loopback HTTP or a Unix socket; non-local URLs are rejected at startup.
The node can spawn and supervise the sidecar, pin it to the SHA-256 of a
local weights file, and try a candidate sidecar with rollback to the current
one. There is no cloud fallback.

**Adapters.** Bridges that map a fleet batch onto OpenPI-, GR00T-,
Triton/TensorRT- and LeRobot-shaped payloads, plus a ROS2-shaped endpoint
(`JointState` in, `JointTrajectory` out) on the same deadline path.

**Site networking.** Robot-facing ports bind to loopback or private
addresses only. Optional mutual TLS uses a site CA, never public roots.
An optional outbound report carries lifecycle and latency gauges and never
cameras, joints or actions.

## Run

Needs Rust 1.97.1 and Python 3.

```sh
cargo run --release -- --bind 127.0.0.1:8080 --grpc-bind 127.0.0.1:50051
```

In another shell:

```sh
python3 examples/send_observation.py          # on time: returns a chunk
python3 examples/send_observation.py --late   # late: 204
python3 examples/robot_loop.py --beats 8 --pull-cable 4   # link dies mid-run
curl -s http://127.0.0.1:8080/metrics         # p50/p99, no observation data
cargo test
```

To put a fake model behind it over a Unix socket:

```sh
cargo run --release -- --bind 127.0.0.1:8080 --policy http \
  --policy-url unix:///tmp/vla.sock \
  --policy-cmd "python3 examples/fake_vla.py --bind unix:///tmp/vla.sock"
```

Swap `fake_vla.py` for `openpi_bridge.py`, `groot_bridge.py`,
`tensorrt_bridge.py` or `lerobot_bridge.py` (each takes `--backend hold`).
All flags are listed by `cargo run -- --help`.

## Interfaces

| Interface | Purpose |
| --- | --- |
| `POST /v1/act` | One observation in, one action chunk or 204 out |
| gRPC `Control` | Same contract as a persistent bidirectional stream ([proto](proto/cerebral/robot_inference/v1/control.proto)) |
| `POST /v1/ros2` | ROS2-shaped adapter onto the same path |
| `/livez`, `/readyz`, `/metrics` | Liveness, readiness (503 until the sidecar answers), latency percentiles |

## Layout

- `src/` — the node: `batcher.rs` and `admission.rs` (fleet scheduling),
  `server.rs` and `grpc.rs` (robot-facing APIs), `sidecar.rs` and
  `runtime.rs` (policy process), `client.rs` (Rust robot clients).
- `examples/` — fake model, the four bridges, and robot-side loops.
- `docs/` — [MVP plan](docs/mvp.md), [threat model](docs/threat-model.md),
  [competitors](docs/competitors.md).

## Not in scope

Chat-completion APIs, onboard safety controllers, confidential computing
(site host admins are trusted), and any hosted or cloud model.

Apache-2.0.
