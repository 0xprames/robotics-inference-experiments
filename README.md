# Cerebral Robot Inference

Site-local **System 2** for robot fleets: observation streams in, action
chunks out, under a deadline. If the chunk is late or the link dies, the
robot keeps its onboard System 1. Cameras never leave the site.

This is not a chat LLM proxy, not a TEE, and not an onboard servo stack.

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

## Run the stub

Python 3.11+. No extra packages. From the repo root:

```sh
PYTHONPATH=src python3 -m robot_inference --bind 127.0.0.1:8080
```

In another shell:

```sh
python3 examples/send_observation.py
python3 examples/send_observation.py --late
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

`POST /v1/act` accepts one observation JSON document and returns an action
chunk, or **204** if the deadline has already passed. Silence is the fail-closed
signal. The stub policy copies current joint positions into a one-step hold
chunk — it is not a VLA.

Streaming gRPC is sketched in
`proto/cerebral/robot_inference/v1/control.proto`. The HTTP stub exists so
the loop can be exercised without codegen.

## Status

Fake: policy weights, GR00T/π0/TensorRT runtime, fleet batching, ROS2, RF
schedule, enrollment. Real: deadline drop, no upstream field, observation
schema, fail-closed 204.

See [`docs/mvp.md`](docs/mvp.md) and [`docs/threat-model.md`](docs/threat-model.md).
