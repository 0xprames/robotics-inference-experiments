# Cerebral Robot Inference

**On-site GPU multiplexing for robot fleets — late actions expire.**

Observation streams in, action chunks out, under a deadline. If the chunk
is late or the link dies, the robot keeps its onboard reflex. This is not
a chat LLM, not a faraway cloud brain, and not the servo stack in the chest.

```
robot  --obs (cameras, joints, t, deadline)-->  site GPU
robot  <--action chunk (or silence / drop)----  site GPU
                 |
                 +-- timeout --> onboard System 1
```

## Anti-story

- **Not** `/v1/chat/completions` or llama.cpp.
- **Not** confidential computing. Host admins on the site are trusted.
- **Not** onboard System 1 (100 Hz safety / local VLA on Thor). NVIDIA already ships that.
- **Not** sending factory video to Gemini, Orbit-in-Google, or any hosted brain.

The product is the **offboard planner + fleet multiplexer** on a LAN or
controlled factory RF: time-synced batching, p99 budgets, fail closed to
onboard policy.

## Run

Rust 1.97.1. From the repo root:

```sh
cargo run --release -- --bind 127.0.0.1:8080
```

In another shell:

```sh
python3 examples/send_observation.py
python3 examples/send_observation.py --late
python3 examples/send_observation.py --robot-id arm-02
curl -s http://127.0.0.1:8080/metrics
cargo test
```

`POST /v1/act` accepts one observation JSON document and returns an action
chunk, or **204** if the deadline has already passed. Silence is the fail-closed
signal. Unknown fields (including any `upstream` provider) are rejected. The
hold policy copies current joint positions into a one-step chunk — it is not a
VLA.

Observations that arrive in the same `--batch-window-ms` are inferred as one
batch (one slot per robot). `/metrics` exposes p50/p99 of chunk latency with no
observation bodies. A new `robot_id` past `--warmup-robots` is **503** until
that p99 is at or under `--admit-p99-ms`.

Streaming gRPC is sketched in
`proto/cerebral/robot_inference/v1/control.proto`. HTTP is the first
implementation of that contract.

## Status

Fake: policy weights, GR00T/π0/TensorRT runtime, ROS2, RF schedule, enrollment.
Real: deadline drop, windowed fleet batching, p50/p99, p99 admission gate, no
upstream field, fail-closed 204.

See [`docs/mvp.md`](docs/mvp.md) and [`docs/threat-model.md`](docs/threat-model.md).
