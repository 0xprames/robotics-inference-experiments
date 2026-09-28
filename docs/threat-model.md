# Threat model

## Privacy claim

Camera frames, proprioception, and action chunks stay on the robot site.
The node has no upstream vision or policy provider and does not fail over
to one. If the offboard loop misses a deadline or the link drops, the robot
uses its onboard System 1 policy. Operational metadata excludes observations
and actions.

## Trusted components

- The customer-controlled site (factory, warehouse, or lab LAN/RF)
- The configured robot-inference binary
- The configured on-site policy runtime and weights
- The robot's onboard System 1 stack (safety, servo, local VLA)

A future control plane is not in the observation or action path.

## Enforced in the first slice

- `--bind` and `--grpc-bind` accept loopback or RFC1918 / unique-local
  addresses only. `0.0.0.0`, `::`, and public IPs are rejected so a
  dual-homed GPU box cannot expose `/v1/act` on the internet.
- Optional `--listen-tls-ca`, `--listen-tls-cert`, and `--listen-tls-key`
  require mTLS on `/v1/act` and `Control`. Public WebPKI roots are not
  trusted. HTTPS `ActClient` and TLS `ControlClient` without a site
  CA/cert/key fail closed.
- `--policy http` accepts only loopback HTTP URLs or `unix:///path.sock`
  and disables HTTP proxies on the TCP client, so factory frames cannot be
  steered off-box by `HTTP_PROXY`. Unix sockets keep the same-box sidecar
  off TCP entirely.
- A late action chunk is dropped, never queued onto the next beat. A beat
  whose `captured_at` is in the future is dropped the same way, so a skewed
  clock cannot look on-time. A beat older than `--max-age-ms` (default 100;
  0 never) is dropped the same way, so old cameras cannot ride a fresh
  deadline. A `deadline_at` farther than `--max-horizon-ms` (default 250;
  0 never) is dropped the same way, so a chunk cannot stay valid far beyond
  the control loop. A chunk whose `valid_until` has passed is also dropped on the way out; the robot
  client treats that as System 1. A full `--queue-depth` is the same
  fail-closed path (204 / stream silence), not a 503 that invites retry.
  Waiting slots are per robot, so one arm cannot occupy the whole GPU queue.
  The fleet batch window itself closes at the earliest need so waiting
  for more robots cannot make the first one late. Need is `deadline_at`,
  or `captured_at` plus `last_interval_ms` when set, whichever is sooner.
  `--radio-budget-ms`
  (default 0) is subtracted from that need so the last hop still has
  time after infer; the node does not measure the radio. A chunk that would
  expire on that hop is dropped the same as a stale `valid_until`. Steps that
  would play past that leftover are stripped; if none remain, the chunk is
  dropped. When more robots
  wait than `--max-batch`, the soonest need is inferred first so a slack
  arm cannot delay a tight loop. A `sequence` that does
  not increase for an admitted robot is dropped the same way. A jump
  larger than `--max-sequence-jump` (default 8; 0 never) is dropped the
  same way, so a wrap cannot occupy the slot until idle forget.
- Camera counts and JPEG sizes are capped (`--max-cameras`, `--max-jpeg-bytes`)
  so one robot cannot blow the fleet batch. Rejected frames are not logged.
  Joint counts (`--max-joints`) and action-step counts (`--max-steps`) are
  the same bound on proprioception and sidecar chunks. NaN/Inf joints are
  dropped, never commanded. An empty or over-long `robot_id`
  (`--max-robot-id-bytes`) is rejected before admission so it cannot occupy
  a GPU slot; the error does not echo the id.
  `POST /v1/ros2` maps ROS2 JointState / CompressedImage onto the same path
  and rejects an image URL; it is not a fetch from a hosted camera.
- Missing a deadline is unavailability of System 2, not a retry to a hosted model.
- Control-plane messages, if enabled, carry node identity, lifecycle state,
  and fleet-mux gauges (admitted robot count, last batch size, p99
  microseconds, admit denials, backpressure, rewinds, late drops,
  superseded) — never cameras, joints, robot ids, or chunks. Idle robots
  are forgotten so the admitted count tracks the cell, not a historical
  union of every `robot_id`. `--report-url`
  is outbound HTTP or HTTPS to loopback or RFC1918 and uses `NodeReport`.
  HTTPS requires a site CA plus client cert/key (mTLS); public WebPKI roots
  are not trusted.
- `--policy-digest` or SHA-256 of `--policy-artifact` pins the sidecar; a
  mismatch is unavailability of System 2, not a retry to another model. A
  `--policy-candidate-url` is also loopback HTTP or `unix:///path.sock` and
  rolls back to the current sidecar if it is not ready.
- `--policy-cmd` spawns the on-box VLA as a child with HTTP(S) proxy
  variables removed. If that process exits, System 2 is unavailable.
  The child is killed when the node exits. There is no restart into a
  hosted model. An OpenPI / InstinctFlash / GR00T / TensorRT / LeRobot backend, if used, must be
  `hold` or loopback HTTP/WS — never a public host.
- Logs include robot id, sequence, deadline outcome, and latency —
  never image bytes or joint trajectories.

## Not yet guaranteed

- Measuring live RF RTT on a moving chassis. Home Wi-Fi is assumed hostile.
- Isolation of a compromised policy process from site cameras.
- Attestation or TEEs. This is site-local isolation, not confidential computing.
- Beating vendor onboard VLA on-device (GR00T on Thor and equivalents).

## Explicit non-goals

- Replacing onboard servo or safety (~100 Hz)
- Treating private transport of factory video to a public VLM as private inference
- Silent failover to Gemini, NVIDIA cloud, or any hosted brain
- Chat completions as the robot control API
