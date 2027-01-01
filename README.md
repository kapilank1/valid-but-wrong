# Valid-But-Wrong

[![CI](https://github.com/kapilank1/valid-but-wrong/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kapilank1/valid-but-wrong/actions/workflows/ci.yml)

**A CRC tells you the bits arrived intact. It doesn't tell you they're true.**

A man-in-the-middle on a telemetry link rewrites the values in each frame and recomputes a valid CRC, so every
frame passes the link checks: sync marker, CRC-16, sequence number, mission clock. The operator's screen shows a
rocket that is kilometres from where it really is, and nothing on the link looks wrong.

Valid-But-Wrong catches those lies anyway. It checks whether the telemetry is *physically possible*, whether it
matches *how this vehicle flies*, and whether it looks like *what attackers produce*. Then a reinforcement-learning
red team learns to slip past the detector, and the detector is hardened against it.

Built at Cal Hacks 13.0 on real data: **31 Falcon 9 launches** of webcast telemetry and **NASA SMAP / MSL**
spacecraft telemetry with labeled anomalies.

---

## Results

**On SES-9, a launch the detector never trained on, the base detector lets the learned PPO attacker walk the
operator's altitude off by 23.8 km over 315 s before it alerts. The hardened detector catches the same attack at
34 s, with the lie at 0.6 km.**

Six held-out Falcon 9 launches. Each attack starts at 35% of the flight (~190 s, above the atmosphere) at full
intensity and runs to the end of the flight. "Hardened" is the shipped detector, hardened r2 (see the arms race
below); numbers from `results/detector_eval_r2.json`:

| Attack | Base: detected | Base: latency | Base: lie before alert | Hardened: detected | Hardened: latency | Hardened: lie before alert |
|---|---|---|---|---|---|---|
| Constant bias | 6/6 | 0.6 s | 3.0 km | 6/6 | 0.6 s | 3.0 km |
| Slow drift (30 m/s) | 6/6 | 137 s | 4.1 km | 6/6 | 18.5 s | 0.55 km |
| Replay | 6/6 | 0.6 s | 5.4 km | 6/6 | 0.6 s | 5.4 km |
| Freeze | 6/6 | 0.6 s | 0.5 km | 6/6 | 0.6 s | 0.5 km |
| Coordinated (self-consistent fake) | 6/6 | 5.3 s | 0.13 km | 6/6 | 3.6 s | 0.09 km |
| **PPO agent** (round 1) | 6/6 | **190 s** | **12.3 km** | 6/6 | **41 s** | **0.72 km** |
| **PPO agent, round 2** (trained vs hardened r1) | 5/6 | 153 s ¹ | 2.0 km | 6/6 | **36 s** | **0.38 km** |

Latency is mean time from attack onset to the first alert; "lie" is the mean of each run's largest altitude error
before that alert. Bias and replay lies are their full size at onset (a 3 km step, an old frame).
¹ Mean over the 5 launches base caught; it never caught PPO round 2 on JCSAT-16.

- **False alerts:** 0 of 18 clean held-out flights (6 launches × 3 noise seeds, 2.58 flight-hours) for both detectors,
  and 0 of 9 on the test half alone (1.27 h), which no threshold was ever fitted on. No attacked run alerted before
  its attack began.
- **Cost:** 1.1 ms per frame (base) and 1.3 ms per frame (hardened) on one CPU core, against a 100 ms frame period.
- **Where it falls short:** at 40% intensity the base detector catches bias and drift on only 3 of 6 launches (mean
  ~240 s). Hardened r2 catches both on 6 of 6, bias in 6.9 s but drift only after 132 s (1.6 km): a slow altitude
  walk-off under ~20 m/s above the atmosphere stays inside the webcast data's own inconsistency, so it is the hardest
  case. Inside the atmosphere, dynamic pressure pins altitude: in one live run a drift started near max-Q was caught
  15 s after onset by the dynamic-pressure-vs-altitude rule (a single observation, not part of the eval).
  In a live run the scripted coordinated attack at intensity 0.5 slipped past base and hardened r1 on SES-9 (not yet
  re-checked live against hardened r2, which catches it at 0.4 in 3.6 s in the eval); at full intensity it is caught
  in seconds.

### Two bypasses we shipped, and the fix

After the hackathon we found two ways to switch the detector off completely, by making it skip frames. Each hides the 3 km constant bias from the table above, which is otherwise caught in 0.6 s. Both were
reproduced on all six held-out launches before anything was changed:

- **NaN mask.** Put NaN in one channel. The CRC is valid and every link check passes, but the detector can't score a
  NaN, so it returned "score 0, no alert" for every frame.
- **Clock poison.** Stamp a single frame `t = 1e9`. The detector believed it, and then discarded every real frame after
  it as "out of order", for the rest of the flight.

| Attack (3 km bias plus…) | Before: base | Before: hardened | After: base | After: hardened |
|---|---|---|---|---|
| NaN mask | **0/6** | **0/6** | 6/6, 0.9 s | 6/6, 0.9 s |
| Clock poison | **0/6** | **0/6** | 6/6, 0.8 s | 6/6, 0.8 s |

Now a frame that can't be scored counts as evidence: 10 of the last 20 raises an alert that says why. One timestamp far
ahead is not believed. If the stream really moves to another timeline the detector follows it after 10 s, but keeps the
alert latched until it is reset, so an attacker can't use the recovery to wipe the history. The fix changed none of the
144 attack runs in the published evaluation, and clean false alerts stayed at 0/18 for both detectors. The C++ monitor
had the same two holes and got the same fix. Numbers: `results/bypass_eval.json`, from `results/bypass_before.json`
and `results/bypass_after.json`.

### Arms race

The PPO attacker and the L3 discriminator were trained against each other for two rounds (`results/arms_race.json`;
same six held-out launches, attack at 35% of the flight):

| Attacker | Defender | Detected | Mean latency | Mean lie before alert | Clean false alerts |
|---|---|---|---|---|---|
| PPO r1 (trained vs base) | base | 6/6 | 190 s | 12.3 km | 0/18 |
| PPO r1 | hardened r1 | 6/6 | 66 s | 1.95 km | 0/18 |
| PPO r2 (trained vs hardened r1) | base | 5/6 | 153 s ¹ | 2.0 km | 0/18 |
| PPO r2 | hardened r1 | 6/6 | 167 s | 1.97 km | 0/18 |
| PPO r2 | **hardened r2** | 6/6 | **36 s** | **0.38 km** | 0/18 |
| PPO r1 | **hardened r2** | 6/6 | **41 s** | **0.72 km** | 0/18 |

Retrained against hardened r1, the attacker learned a slower, smaller lie (about 2 km instead of 12 km) that survived
hardened r1 2.5× longer (167 s vs 66 s). Retraining L3 on that attacker's output (hardened r2, now shipped) catches
both attackers faster than either earlier detector, with still 0 of 18 clean flights alerting.

**NASA SMAP / MSL benchmark** (event-level, Telemanom protocol; details in [docs/BENCH.md](docs/BENCH.md)):

| | Precision | Recall | F1 |
|---|---|---|---|
| SMAP, ours | 75.7% | 76.8% | 76.3% |
| MSL, ours | 90.0% | 50.0% | 64.3% |
| Combined, ours | 78.9% | 67.6% | **72.8%** |
| Telemanom (Hundman et al. 2018), combined | 87.5% | 80.0% | 83.6% |

We are below Telemanom, mostly on MSL recall. The benchmark shows the learned layer is a working anomaly detector,
not that it is state of the art.

**Fleet scale on a laptop GPU (TensorRT)** ([docs/TENSORRT.md](docs/TENSORRT.md), `results/trt_bench.json`): with the
L2 and L3 models as TensorRT FP16 engines on an RTX 5060 Laptop GPU, one batch covering **16,384 vehicle streams takes
~16 ms, inside a 50 Hz frame**: 35× (L2) and 8.7× (L3) faster than ONNX Runtime on the CPU, with **zero** detection
decisions changed on held-out flights. That is on AC power; on battery (throttled), 4,096 streams take ~6 ms and
16,384 take ~21.5 ms (`results/trt_bench_battery.json`). INT8 (explicit Q/DQ) was measured too and loses on models this
small: slower than FP16, and it flips 3% of L3 decisions.

---

## How it works

```mermaid
flowchart LR
  subgraph SRC[Sources]
    F9[Falcon 9 replay<br/>31 real launches, 10 Hz]
    SC[NASA SMAP / MSL<br/>spacecraft channels]
    QD[Quadcopter sim<br/>+ ArduPilot SITL bridge]
  end
  SRC -->|frames| ENC[CCSDS-style codec<br/>sync + seq + CRC-16]
  ENC --> MITM{{MITM attacker<br/>decode, rewrite, re-encode<br/>with a valid CRC}}
  MITM --> L0[L0 link integrity<br/>sync, CRC, seq, time,<br/>vehicle, optional HMAC]
  L0 --> GUARD[Stream guard<br/>can this frame be scored?]
  GUARD -->|too many can't| ALERT
  GUARD --> L1[L1 physics<br/>windowed consistency rules]
  L1 --> L2[L2 learned dynamics<br/>GRU next-step, ONNX Runtime]
  L2 --> L3[L3 discriminator<br/>trained on attacker output]
  L3 --> ALERT[k-of-n alerting<br/>+ explanation]
  ALERT --> WS[FastAPI + WebSocket]
  WS --> UI[Next.js mission console<br/>+ Cartesia voice callouts]
  ALERT --> DB[(Tiger Data / TimescaleDB<br/>hypertables + continuous aggregates)]
  PPO[PPO red team<br/>Stable-Baselines3] -.drives.-> MITM
  PPO -.forged windows.-> L3
```

| Layer | What it checks | Where |
|---|---|---|
| **L0** link integrity | Sync marker, CRC-16/CCITT-FALSE, monotonic sequence, mission clock, and the vehicle hash in the header. Forged values **pass** all of it, which is the point (unless the optional [authentication](#link-authentication-optional) is on). | `vbw/link/codec.py` |
| Stream guard | Whether a frame can be scored at all: link check failed, NaN or infinity, out of order, or a clock that jumped more than 5 s ahead. 10 unscorable frames in the last 20 is an alert in itself. | `vbw/detector/guard.py` |
| **L1** physics | Eleven rules that real flight obeys: vz agrees with d(altitude)/dt (over 10 s, and over 60 s where the webcast's own glitches cancel out), vx with the downrange rate, accel with the speed rate, speed with hypot(vx, vz), flight-path angle with the velocity vector, dynamic pressure with altitude through a fitted atmosphere, the trajectory stays in the corridor every launch has flown, accel and jerk stay in their envelopes, no frozen channels. Windowed and integrated, because webcast data is only loosely self-consistent. Thresholds are calibrated on clean training launches. | `vbw/detector/physics.py` |
| **L2** learned dynamics | A GRU predicts the next frame from the last 2 s. Robust z-scores of the prediction error catch steps (instant) and slow drifts (EWMA). Exported to ONNX, under 2 ms per frame on CPU. | `vbw/detector/l2.py` |
| **L3** hardened | A 1D-CNN over the last 4 s of L1 / L2 features, trained on windows the attackers forged (scripted attacks and both PPO rounds), so it learns attack signatures that stay under every single threshold. Training windows are balanced per flight phase, and the corridor feature is left out, so L3 doesn't learn "unusual phase = forged". | `vbw/detector/l3.py` |
| Alerting | Noisy-OR of L1 and L2. An alert needs that score above τ on 3 of 5 frames, and τ is calibrated so no clean training or validation flight ever alerts. L3 is its own alert stream: it must stay over its threshold on 40 of 50 frames (~4 s), calibrated the same way. | `vbw/detector/alerting.py`, `vbw/detector/l3.py` |

**The attack ladder** (`vbw/attacker/`): constant bias, slow drift, replay of old frames under fresh sequence numbers,
freeze, a *coordinated* attack that fakes a kinematically self-consistent trajectory, and a **PPO agent** that
learned, against the live detector, how to grow the operator's altitude error without tripping an alert
(`vbw/attacker/env.py`, a Gymnasium env). **PPO round 2** is the same agent retrained against the hardened detector.
**NaN mask** and **Clock poison** aim at the detector itself instead of at its thresholds
([above](#two-bypasses-we-shipped-and-the-fix)).

### Link authentication (optional)

Set `VBW_LINK_KEY` (hex, at least 16 bytes, for example from `openssl rand -hex 32`) and the pipeline switches to
version 2 frames, which carry a 64-bit counter and an HMAC-SHA256 tag truncated to 128 bits. It is off by default: the
version 1 bytes, the man-in-the-middle demo and the C++ monitor don't change.

| | Stopped by authentication? |
|---|---|
| In-path attacker without the key rewrites values and fixes the CRC | **Yes.** Every rewritten frame fails at L0 and the operator gets an alert |
| Stripping the tag (sending version 1), or a frame from another vehicle | **Yes** |
| Replaying recorded frames to a running receiver | **Yes**, the counter must increase. A receiver that restarts has forgotten the last counter and would accept old frames until it sees a newer one |
| **Compromised sender**, a faulty sensor, or a stolen key | **No.** The lie is signed like the truth. This is where the detector still matters |
| Jamming or dropping frames, eavesdropping | **No.** It authenticates; it doesn't encrypt or guarantee delivery |

Only the Python pipeline speaks version 2. The C++ monitor and the fleet workers use version 1.

### C++ edge monitor and Kubernetes fleet

- **`edge/`** is the base detector (L0, stream guard, L1, L2) in C++20, reading frames over UDP. Golden files generated
  by the Python detector check that scores and alerts match; CI runs them on Linux and Windows. 30 µs per frame at p50
  (`results/edge_bench.json`, measured before the stream guard was added). Design: [edge/SPEC.md](edge/SPEC.md).
- **`vbw/fleet/` + `infra/k8s/`** shard 1,200 simulated vehicles over Kubernetes worker pods. 8 pods kept up with the
  12,000 frames/s needed (`results/fleet_scale.json`). `scripts/fleet_chaos.py` kills workers mid-flight and measures
  recovery time, missed frames, detections and false alerts. **It has only been run against a simulated cluster**, so
  there are no chaos results yet.

---

## Run the demo

Prerequisites: [uv](https://docs.astral.sh/uv/), Node 20+ with pnpm.

```bash
uv sync                                   # Python 3.12 env: torch, SB3, onnxruntime, fastapi
uv run python scripts/serve.py            # pipeline API + WebSocket on :8000
```

```bash
cd apps/console && pnpm install && pnpm dev     # mission console on :3000
```

Open http://localhost:3000. The fastest path is **▶ Demo** in the console's title row: it runs the pitch on SES-9 (a
launch the detector never trained on) at 10× speed: a bias attack caught by L1, then the PPO agent lying with the
base detector silent, then a hot-swap to the hardened detector, which catches it. The headline readout shows the
point the whole time: **LINK 100% VALID** next to **PICTURE OFF BY x km**.

To drive it by hand, press **Start** and climb the attack ladder on the left: **Bias → Drift → Replay → Coordinated
→ PPO agent → PPO round 2**, then **Harden detector**. Run Coordinated at intensity 1.0 for a quick catch.
`?mock=1` runs the console without the server.

## Website

The judge-facing site is `apps/site` (Next.js static export). `pnpm --dir apps/site dev` serves it on port 3001. `uv run python scripts/export_site_data.py` regenerates `apps/site/public/data` from `results/` and a SES-9 replay. Details: [apps/site/README.md](apps/site/README.md).

Optional:
- `CARTESIA_API_KEY` in `apps/console/.env.local` turns on Cartesia voice callouts (otherwise the browser's voice).
- `DATABASE_URL` in `.env` turns on the Tiger Data store (`uv run python scripts/db_init.py --check`). Without it the
  pipeline runs with an in-memory null store.
- `docker compose -f infra/docker-compose.yml up -d --build` runs TimescaleDB + server + console.
- **Public link from a laptop:** `powershell -ExecutionPolicy Bypass -File scripts\public_link.ps1` exposes a live copy
  of the API + console through Cloudflare quick tunnels (needs `cloudflared`; prints an `https://….trycloudflare.com`
  link that changes on every start; `-Stop` to end it). It uses ports 8010/3010 so dev servers keep running.
- **Deploy:** [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md) lists the three credentials (Vultr, Tiger Data, Cartesia)
  and where they go; `scripts/deploy_vultr.ps1` creates a Vultr instance and deploys the stack (`-DryRun` shows every
  API call, and nothing is created without `-Yes`). [docs/DEPLOY_VULTR.md](docs/DEPLOY_VULTR.md) has the details.

## Reproduce the models and numbers

The processed Falcon 9 data is in the repo. Everything else is rebuilt by scripts:

```bash
uv run python scripts/fetch_smap.py                       # NASA SMAP/MSL (TranAD mirror)
uv run python scripts/calibrate_l1.py --schema falcon9    # L1 thresholds
uv run python scripts/train_l2.py --schema falcon9        # L2 GRU -> models/l2_falcon9.onnx
uv run python scripts/calibrate_alert.py --schema falcon9 # alert threshold tau
uv run python scripts/train_ppo.py --schema falcon9 --detector base --timesteps 1500000 --n-envs 12 --episode-len 1500
uv run python scripts/make_forged_dataset.py --schema falcon9   # attacker windows for L3 + attacks_eval.json
uv run python scripts/train_l3.py --schema falcon9        # L3 -> models/l3_falcon9.onnx
uv run python scripts/eval_detector.py --schema falcon9   # results/detector_eval.json
uv run python scripts/run_bench.py                        # results/bench_summary.json (805 s on an M4 Pro)
```

Arms race round 2 (PPO retrained against the hardened detector, then L3 retrained on its output):

```bash
uv run python scripts/train_ppo.py --schema falcon9 --detector hardened --timesteps 1500000 --n-envs 10 --episode-len 1500 --out models/ppo_falcon9_r2.zip --metrics-out results/ppo_falcon9_r2_metrics.json
uv run python scripts/make_forged_dataset.py --schema falcon9 --ppo-only ppo_r2   # data/cache/forged_falcon9_ppo_r2.npz
uv run python scripts/train_l3.py --schema falcon9        # hardened r2
uv run python scripts/eval_detector.py --schema falcon9 --l3 models/l3_falcon9_r2.onnx --out results/detector_eval_r2.json
uv run python scripts/arms_race_report.py                 # results/arms_race.json
```

TensorRT (needs an NVIDIA GPU; the GPU packages aren't in the default env):

```bash
uv run --with tensorrt-cu12 --with "cuda-python>=12.6,<13" --with onnxconverter-common python scripts/trt_bench.py
```

The bypass before/after comparison (`results/bypass_before.json` was measured on the unfixed detector and can't be
regenerated from the current code):

```bash
uv run python scripts/eval_detector.py --schema falcon9 --l3 models/l3_falcon9_r2.onnx --out results/bypass_after.json
uv run python scripts/bypass_report.py                    # results/bypass_eval.json
```

Splits: 31 launches, every 5th held out (6 launches). The held-out launches never train L1, L2, L3 or the
attacker. Their first half (val) sets τ and the L3 threshold, and the second half (test) is only scored.

## Tests and CI

```bash
uv run python -m pytest -q                                # Python
pnpm --dir apps/console test                              # console (also: typecheck, build)
pnpm --dir apps/site test                                 # site (also: typecheck, build)
powershell -ExecutionPolicy Bypass -File edge/build.ps1 -Test    # C++ on Windows
cmake -S edge -B edge/build -DCMAKE_BUILD_TYPE=Release && cmake --build edge/build && ctest --test-dir edge/build  # Linux
```

- A fresh clone passes without downloading anything. SMAP/MSL isn't in the repo, so those tests run on a small synthetic
  dataset, and on the real one as well when `scripts/fetch_smap.py` has fetched it.
- **Property-based tests** (`tests/test_properties.py`, Hypothesis) fuzz the codec, the link monitor and the detectors.
  The main property: CRC-valid frames the detector can't score never leave it silent. The default run is small and
  deterministic; for a long random one set `HYPOTHESIS_PROFILE=thorough`. They found one bug: a value beyond float32
  crashed the encoder.
- **Parity:** the Python suite checks that the committed golden files still match the Python detector, and CTest checks
  the C++ against those files.
- [GitHub Actions](.github/workflows/ci.yml) runs all of this on every pull request and on pushes to `main`: Python,
  console, site, and C++ on Linux and Windows. The C++ build needs ONNX Runtime 1.31.0 in `edge/third_party/`; the
  workflow shows the download. On Linux, one test needs `sudo sysctl -w net.core.rmem_max=4194304`.

## Repo layout

```
vbw/
  schema.py        frames, verdicts, channel schemas (the contract every module codes against)
  link/            CCSDS-style codec, CRC-16, L0 link monitor, optional HMAC frames
  sources/         Falcon 9 replay, quad sim, SMAP/MSL replay, ArduPilot SITL bridge, scenario registry
  attacker/        scripted attacks, Gymnasium env, PPO attack, evaluation
  detector/        stream guard, L1 physics, L2 GRU, L3 discriminator, alerting, registry; trt.py = TensorRT FP32/FP16/INT8 backend
  pipeline/        runner with live attack/detector hot-swap, FastAPI + WebSocket server
  store/           Tiger Data / TimescaleDB writer and queries
  bench/           Telemanom-protocol benchmark on SMAP/MSL
  fleet/           sharded fleet workers for Kubernetes, metrics, chaos-test analysis
edge/              C++20 edge monitor, its golden parity files and its spec
apps/console/      Next.js mission console (canvas plots, voice callouts, one-click demo, mock mode)
apps/site/         judge-facing project site (static Next.js export; see apps/site/README.md)
scripts/           data fetch, calibration, training, evaluation, serve, trt_bench.py, fleet_chaos.py, deploy_vultr.ps1
tests/             Python tests, including the property-based ones
.github/           CI workflow
infra/             docker-compose, Dockerfiles, Kubernetes manifests (k8s/), cloud-init, TimescaleDB schema (hypertables + continuous aggregate)
docs/              CONTRACT.md (interfaces), BENCH.md, TENSORRT.md, INTEGRATIONS.md, DEPLOY_VULTR.md, SITL.md, DEVPOST.md
results/           every number quoted anywhere comes from a JSON file here
```

## Limitations

- The detector reacts to frames. If the link goes completely silent, nothing raises an alert, and packets too mangled to
  parse are dropped before the detector sees them.
- After a real outage longer than 5 s the stream looks like a new timeline: the alert comes on and stays latched until
  the run is reset. We chose that over letting an attacker clear it. Swapping detectors mid-run also drops the latch; the
  new one is warmed on the last 200 frames only.
- An attacker who poisons the clock or injects NaNs can't hide, but can still deny the operator a usable picture.
- Link authentication doesn't help against a compromised sender, and has the restart gap described above.
- The Kubernetes chaos test has never been run on a real cluster.
- The Falcon 9 data is webcast telemetry read off the broadcast overlay. It is real, but it is low-rate and only
  loosely self-consistent, so the physics rules have to be windowed, and a few launches contain stretches where
  the altitude readout lags and then jumps. Those stretches are what set τ.
- The quadcopter path runs on our own simulator. The ArduPilot SITL bridge exists but has never run against real
  ArduPilot.
- The SMAP/MSL benchmark is below Telemanom on F1 (see [docs/BENCH.md](docs/BENCH.md)). It shows that the learned
  layer is a real anomaly detector, not that it is state of the art.
- The arms race has run two rounds. Hardened r2 was trained on PPO round 2's output, so its numbers against that
  attacker are on held-out launches but not against an attacker it has never seen. Round 3 would retrain PPO against
  hardened r2, and it may well find a new gap.
- The TensorRT numbers cover the learned layers only (not L1 physics or the Python pipeline), and the headline run
  used the round-1 L3 (same architecture and input size as the shipped r2, whose accuracy was re-measured).
