# Competitors

**Ours:** on-site GPU multiplexing for robot fleets — late actions expire.

The node owns deadlines, fleet batching, admission, and fail-closed delivery.
A VLA runtime owns generation. Onboard System 1 owns servo and local fallback.

Last pass: 2026-09-23.

## How to sort a new name

Put each company in one bucket. Overlap is allowed; the load-bearing job is not.

| Bucket | Job | Ours? |
|:--|:--|:--|
| Site fleet mux | N robots, one GPU box, action deadlines, silence if late | Yes |
| Edge compiler | Make *this checkpoint* hit the control loop on Thor / 4090 | No — sidecar |
| Onboard vendor stack | 100 Hz safety / local VLA in the chest | No — they keep that |
| Cloud VLA catalog | Hosted brains, pick a model in the cloud | No — anti-story |
| Chat / LLM serve | `/v1/chat/completions`, llama.cpp | No — anti-story |

If a product does not drop a late chunk and does not batch a fleet, it is not
in our lane even if it says “robot inference.”

## Tracked

### General Instinct — InstinctFlash

- **Bucket:** edge compiler / serving runtime for robotics models.
- **Segment:** robot teams whose bottleneck is one policy, one GPU, too slow
  for the loop (Jetson Thor, RTX 4090/5090). YC P26. Company line is
  “any frontier model, any edge device.”
- **Ships:** checkpoint in → CUDA graphs, caches, fused kernels, optional FP8
  and few-step diffusion → in-process `episode.predict` or OpenPI WebSocket.
  Eight families: LingBot VA/VLA, π0.5, GR00T N1.7, Cosmos3, DreamZero.
  Headline: LingBot-VA on Thor ~15.5s PyTorch → ~459ms (FP8 + 2V/4A).
- **License:** AGPL-3.0.
- **Not:** fleet batching, observation deadlines, 204 / System 1, site-LAN
  bind, digest-pinned failover. Observation dict is model-native, not our
  `deadline_at` contract.
- **Relation:** complementary. `examples/openpi_bridge.py` is the
  digest-pinned `--policy-cmd` adapter; `instinctflash serve` is a loopback
  backend, not a substitute for the fleet mux. Same beachhead as NVIDIA
  onboard VLA on Thor — the stack we explicitly do not replace.
- **Same company:** InstinctWM (world-action runtime), InstinctCompress /
  instinct-pdd (distill). YC “Instinct Edge” is the broader compress-and-fit
  story; InstinctFlash is the robotics serving open source.
- **Links:** https://github.com/General-Instinct/InstinctFlash ·
  https://general-instinct.com/ ·
  https://www.ycombinator.com/companies/general-instinct
- **Reviewed:** 2026-09-23 (public full-source + Thor benches ~2026-09-15;
  Show HN 2026-09-22).

### NVIDIA — GR00T / Thor onboard VLA

- **Bucket:** onboard vendor stack, plus a local runtime for GR00T.
- **Segment:** robot OEMs shipping System 1 in the chest. NVIDIA already
  sells that; we do not try to beat it on-device.
- **Relation:** onboard fallback we fail closed to. A site GR00T process can
  still sit behind `--policy http` as System 2 generation.
  `examples/groot_bridge.py` maps our `/v1/infer` batch onto a loopback
  `{state, video}` payload so a site GR00T process can be `--policy-cmd`.
  That is the adapter, not NVIDIA weights.

### OpenPI / LeRobot serve

- **Bucket:** single-policy serve (WebSocket / Python) for π0-class models.
- **Segment:** researchers and robot teams already on the OpenPI client.
- **Relation:** InstinctFlash speaks OpenPI WebSocket; `examples/openpi_bridge.py`
  maps our `/v1/infer` batch onto that loopback payload so a π0/InstinctFlash
  process can be `--policy-cmd`. A robot talking OpenPI directly is still not
  our `/v1/act` deadline contract.

### TensorRT / Isaac

- **Bucket:** edge compiler (generic, then robotics-flavored).
- **Segment:** anyone compiling a net onto NVIDIA silicon.
- **Relation:** another possible sidecar engine, not a fleet mux.
  `examples/tensorrt_bridge.py` maps our `/v1/infer` batch onto a loopback
  Triton `{inputs, outputs}` payload so a site engine can be `--policy-cmd`.
  That is the adapter, not an engine file.

### Dreamscale — Dropbear

- **Bucket:** cloud VLA catalog.
- **Segment:** pick and host a vision-language-action model remotely.
- **Not:** site GPU pool, action deadlines, fail-closed to onboard S1.
- **Reviewed:** 2026-09 (launch window). Revisit if they add on-prem mux.

## Not in the field

- Gemini, NVIDIA cloud, or any hosted brain as a silent failover.
- Confidential GPUs / TEEs as the product.
- llama.cpp and chat completions as the robot API.

## Add a name

1. One line: what job they get paid for.
2. Bucket from the table.
3. Whether they expire late actions or batch a fleet.
4. Link + date.

If both answers in (3) are no, they are a sidecar, an onboard stack, or a
cloud catalog — track them, do not treat them as a substitute.
