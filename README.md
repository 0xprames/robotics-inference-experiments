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
cargo run --release -- --bind 127.0.0.1:8080 --grpc-bind 127.0.0.1:50051
```

Robots on the cell LAN use the factory NIC. `0.0.0.0` and public addresses
are rejected so a dual-homed GPU box cannot listen on the internet.

```sh
cargo run --release -- --bind 10.0.0.5:8080 --grpc-bind 10.0.0.5:50051
```

Optional site mTLS so camera frames are not plaintext on the cell LAN.
Public WebPKI is not used; robots present a cert signed by the site CA.

```sh
cargo run --release -- --bind 10.0.0.5:8080 --grpc-bind 10.0.0.5:50051 \
  --listen-tls-ca /path/to/site-ca.pem \
  --listen-tls-cert /path/to/node.pem \
  --listen-tls-key /path/to/node-key.pem
python3 examples/robot_loop.py --url https://10.0.0.5:8080/v1/act \
  --tls-ca /path/to/site-ca.pem --tls-cert /path/to/robot.pem --tls-key /path/to/robot-key.pem
```

Point generation at a loopback sidecar (`127.0.0.1` / `localhost` / `::1`)
or a same-box Unix socket (`unix:///path.sock`):

```sh
python3 examples/fake_vla.py --bind 127.0.0.1:9000 --artifact /path/to/policy.engine
cargo run --release -- --bind 127.0.0.1:8080 --policy http \
  --policy-url http://127.0.0.1:9000/v1/infer \
  --policy-artifact /path/to/policy.engine
```

Same contract over a Unix socket so camera frames never go over TCP. The
node can spawn that sidecar itself (`--policy-cmd`); if the child exits,
System 2 is unavailable and there is no cloud retry.

```sh
cargo run --release -- --bind 127.0.0.1:8080 --policy http \
  --policy-url unix:///tmp/vla.sock \
  --policy-cmd "python3 examples/fake_vla.py --bind unix:///tmp/vla.sock"
```

`examples/openpi_bridge.py` is the generation adapter: our `/v1/infer` in,
an OpenPI-shaped `{state, images}` payload out on loopback (`--backend hold`
or `http://127.0.0.1:...`). InstinctFlash / π0 sit behind that pin; the robot
still talks `/v1/act`. Non-loopback backends are rejected at startup. A down
loopback generator is not-ready and returns no chunks (onboard System 1).

`examples/groot_bridge.py` is the same adapter for a site Isaac-GR00T
process: `{state, video}` out, `action` / `action_pred` in. It is not NVIDIA
weights. Non-loopback backends are rejected at startup.

`examples/tensorrt_bridge.py` is the Triton-shaped adapter for a site engine:
`{inputs: state, video}` out, `outputs.actions` in. It is not a TensorRT
engine. Non-loopback backends are rejected at startup.

`examples/lerobot_bridge.py` is the same adapter for a site LeRobot
`select_action` process: `observation.state` / `observation.images.*` out,
`action` in. It is not HuggingFace weights. Non-loopback backends are
rejected at startup.

```sh
cargo run --release -- --bind 127.0.0.1:8080 --policy http \
  --policy-url unix:///tmp/vla.sock \
  --policy-cmd "python3 examples/lerobot_bridge.py --bind unix:///tmp/vla.sock --backend hold"
```

```sh
cargo run --release -- --bind 127.0.0.1:8080 --policy http \
  --policy-url unix:///tmp/vla.sock \
  --policy-cmd "python3 examples/tensorrt_bridge.py --bind unix:///tmp/vla.sock --backend hold"
```

```sh
cargo run --release -- --bind 127.0.0.1:8080 --policy http \
  --policy-url unix:///tmp/vla.sock \
  --policy-cmd "python3 examples/groot_bridge.py --bind unix:///tmp/vla.sock --backend hold"
```

```sh
cargo run --release -- --bind 127.0.0.1:8080 --policy http \
  --policy-url unix:///tmp/vla.sock \
  --policy-cmd "python3 examples/openpi_bridge.py --bind unix:///tmp/vla.sock --backend hold"
```

```sh
python3 examples/fake_vla.py --bind unix:///tmp/vla.sock --artifact /path/to/policy.engine
cargo run --release -- --bind 127.0.0.1:8080 --policy http \
  --policy-url unix:///tmp/vla.sock \
  --policy-artifact /path/to/policy.engine
```

In another shell:

```sh
python3 examples/send_observation.py
python3 examples/send_observation.py --late
python3 examples/robot_loop.py --beats 8
python3 examples/robot_loop.py --beats 8 --pull-cable 4
python3 examples/send_observation.py --robot-id arm-02
curl -s http://127.0.0.1:8080/readyz
curl -s http://127.0.0.1:8080/metrics
cargo test
```

`POST /v1/act` accepts one observation JSON document and returns an action
chunk, or **204** if the deadline has already passed, the sidecar timed out,
the sidecar is down, the returned chunk's `valid_until` has already
expired, or the GPU queue (`--queue-depth`) is full. `Control` on `--grpc-bind` is the same contract as a
bidi stream: a late, expired, or overflowed observation is silence, not a queued chunk. Unknown fields
(including any `upstream` provider) are rejected. `--policy hold` copies current
joint positions into a one-step chunk. `--policy http` forwards a batch to a
loopback or Unix-socket VLA; non-loopback HTTP URLs are rejected at startup.
`--policy-cmd` starts that sidecar as a child (proxies stripped, killed on
exit). `--bind` and `--grpc-bind` must be loopback or RFC1918; `0.0.0.0` is
rejected. Optional `--listen-tls-ca/cert/key` requires robot mTLS (HTTPS
`ActClient`, no public roots). `--policy-digest` pins the sidecar's
`x-policy-digest`; a mismatch is not-ready and 204. `--policy-artifact`
hashes a local engine/weights file and uses that digest. Optional
`--policy-candidate-url` is used when that sidecar is ready; otherwise the
node rolls back to `--policy-url`. Optional `--report-url` (loopback or
RFC1918) POSTs `NodeReport` lifecycle and fleet-mux gauges only (admitted
robots, last batch size, p99, admit denials, backpressure, rewinds, late
drops, superseded) — never cameras or joints. HTTPS reports require
`--report-tls-ca`, `--report-tls-cert`, and `--report-tls-key`; public
WebPKI roots are disabled.

Observations that arrive in the same `--batch-window-ms` are inferred as one
batch (one slot per robot), unless an earlier `deadline_at` minus
`--radio-budget-ms` (default 0 on LAN; factory RF last hop) closes the window
first. A `last_interval_ms` on the beat (previous execution interval; 0 omitted)
is the same close, taken as `captured_at` plus that interval, never past
`deadline_at`. A chunk that would expire on that hop is **204** / silence. Steps that
would play past the leftover are stripped from the chunk; an empty prefix is
the same drop. `--queue-depth` (default 256) is distinct robots waiting behind an
in-flight batch — one observation per robot; a newer sequence replaces the
waiting one. Overflow is **204** / stream silence so the robot stays on
System 1 instead of retrying into a full GPU. When more robots wait than
`--max-batch`, the soonest need (`last_interval_ms`, else `deadline_at`) is inferred first. `/metrics` exposes p50/p99 of chunk latency with no
observation bodies. A new `robot_id` past `--warmup-robots` is **503** until
that p99 is at or under `--admit-p99-ms`. A silent `robot_id` is forgotten
after `--robot-idle-ms` (default 30 s; 0 never forgets) so a departed arm
does not keep a GPU slot. A `captured_at` in the future is **204** / stream silence.
A beat older than `--max-age-ms` (default 100; 0 never) is the same drop.
A `deadline_at` farther than `--max-horizon-ms` (default 250; 0 never) is the same drop.
A `sequence` that does not increase for that
`robot_id`, or that jumps more than `--max-sequence-jump` (default 8; 0 never),
is **204** / stream silence. `/livez` stays up while the sidecar
loads; `/readyz` is **503** until it answers. `--max-cameras` (default 8) and
`--max-jpeg-bytes` (default 512KiB) reject a frame flood with **400**; the
error body does not echo JPEG bytes. `--max-joints` (default 32) is the same
bound on proprioception; extra or NaN/Inf joints are **400** / silence, and
a sidecar chunk with those joints is dropped. `--max-steps` (default 16)
strips extra action steps after the deadline trim. An empty or whitespace
`robot_id`, or one longer than `--max-robot-id-bytes` (default 64), is **400**
/ silence and does not take a GPU slot. The error body does not echo the id.

`examples/robot_loop.py` is the HTTP robot-side contract: a 200 applies the chunk
if `valid_until` is still in the future; **204, a stale chunk, timeout, or a
dead link is System 1**. It does not retry another URL. The next beat carries
`last_interval_ms` from the applied chunk so the mux can schedule by when the
arm next needs an action.
`--pull-cable N` switches to a closed port after beat N.
`examples/ros2_loop.py` is the same fail-closed loop with a ROS2 JointState in
and a JointTrajectory out (`POST /v1/ros2`). The next beat carries
`last_interval_ms` summed from the trajectory's `time_from_start` stamps.
Camera `data` must be JPEG bytes, not a URL.
Rust `ActClient` and `ControlClient` are the same contract on HTTP and gRPC
`Control`; HTTPS / TLS-Control require site mTLS and never public WebPKI.
`carry_interval` writes the applied chunk's step durations onto the next
observation as `last_interval_ms`. System 1 clears it.
`ControlClient::session` keeps the bidi stream open across beats: silence is
System 1 and does not tear the RPC down.

Streaming gRPC is `Control` in
`proto/cerebral/robot_inference/v1/control.proto`. HTTP `POST /v1/act` is the
same observation/chunk contract without a persistent stream. `POST /v1/ros2`
is the ROS2-shaped adapter onto that path, not a second GPU API.

## Status

Fake: vendor checkpoints. Real: deadline drop, clock-skew drop, max-age drop, max-horizon drop, chunk trim,
bounded joints, max-steps cap, sequence-jump cap, execution-interval schedule, bounded robot_id,
windowed fleet batching (deadline-clamped, radio-budgeted inbound and outbound, earliest-need-first), p50/p99, p99 admission gate, idle robot eviction, monotonic sequence, per-robot queue, queue backpressure, loopback HTTP or
Unix-socket sidecar, digest-pinned local artifacts, local candidate rollback,
outbound NodeReport (optional mTLS, fleet mux gauges including admit denials, late drops, superseded), streaming gRPC Control (persistent session), robot loop
fail-closed to System 1, expired-chunk drop, bounded camera frames,
supervised local sidecar, OpenPI-shaped loopback bridge, GR00T-shaped loopback bridge, TensorRT/Triton-shaped loopback bridge, LeRobot-shaped loopback bridge, ROS2-shaped /v1/ros2 adapter, site-LAN bind (no 0.0.0.0), optional robot mTLS
(HTTP and gRPC Control clients),
fail-closed 204 / stream silence, no upstream field.

See [`docs/mvp.md`](docs/mvp.md), [`docs/threat-model.md`](docs/threat-model.md),
and [`docs/competitors.md`](docs/competitors.md).
