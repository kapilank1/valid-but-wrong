# Module contract

Every module codes against `vbw/schema.py` (types) and the registry functions below. Don't rename these without updating every caller.

## Python registries

```python
# vbw/sources/registry.py
list_scenarios() -> list[dict]          # [{id, label, schema, vehicle_id, rate_hz, duration_s, events, description}]
make_source(scenario_id: str, seed: int | None = None) -> Source

# vbw/attacker/registry.py
list_attacks() -> list[dict]            # [{name, label, description, schemas: [schema names], params: {...defaults}}]
make_attack(name: str, schema: ChannelSchema, **params) -> Attack   # "none" must exist (identity)

# vbw/detector/registry.py
list_detectors() -> list[dict]          # [{name, label, description}]  names: "base", "hardened"
make_detector(name: str, schema: ChannelSchema) -> Detector
```

`list_scenarios()` lists `smap:` / `msl:` channels only if their data is on disk (`scripts/fetch_smap.py`).

Scenario ids: `falcon9:<slug>` (slug from data/processed/falcon9/index.json), `quad:<mission>`, `smap:<chan_id>` / `msl:<chan_id>`, `sitl:udp:<port>`.

Attacks are given true frames in order and return the frame the attacker wants the ground to see. They keep `seq`, `vehicle_id` and `schema_id` unchanged (the codec re-encodes with a valid CRC), and `t` too, with one exception: `time_jump` forges the timestamp of a single frame. `nan_mask` sends NaN in one channel. Anything that plots or stores frames must therefore use `truth.t`, not `reported.t`. Attack params always include `start_t` (mission time the attack begins, default: scenario-dependent) and `intensity` (0..1 scale).

## Link layer

```python
# vbw/link/codec.py
encode(frame) -> bytes                                   # version 1: no authentication (the default)
FrameSigner(key).encode(frame) -> bytes                  # version 2: counter + HMAC-SHA256 tag (truncated to 16 bytes)
decode(packet, vehicle_id, key=None) -> (Frame, L0Result)
LinkMonitor(vehicle_id, key=None).receive(packet) -> (Frame, L0Result)   # + sequence, clock and replay checks
```

- Version 1: `header | values | crc`. Version 2: `header | values | counter u64 | tag 16B | crc`. Same header. The tag
  covers `"vbw-frame-v2" | len(vehicle_id) u32 | vehicle_id | header | values | counter`.
- `L0Result.vehicle_ok` is False if the header's hash belongs to another vehicle. `auth_ok` is None when no key is
  configured, False for a bad tag, a replayed counter, or an unauthenticated version 1 frame.
- `L0Result.usable` (sync, CRC, vehicle and authentication) decides whether a frame may be scored. Sequence and clock
  anomalies count against `ok` but not `usable`.
- With a key, frames that fail the vehicle or authentication check don't touch the sequence, clock or replay state.
- The server reads the key from `VBW_LINK_KEY` (hex, ≥ 16 bytes). Never log it.

## Detector verdicts

`Verdict.scored` is False when a frame couldn't be scored (`vbw/detector/guard.py`); its score is then 0 and the
explanation says why. An unscored frame can still have `alert: true`: 10 unscorable frames in the last 20 raise one.
Following a new timeline latches the alert until `reset()`. Non-finite numbers are sent as `null` in JSON.

## Pipeline server (FastAPI, port 8000)

- `GET  /api/health` → `{ok: true}`
- `GET  /api/catalog` → `{scenarios: [...], attacks: [...], detectors: [...]}`
- `GET  /api/status` → `Status`
- `POST /api/control` body `{action: "start"|"stop"|"reset", scenario?, attack?, attack_params?, detector?, speed?}` → `Status`
- `POST /api/attack` body `{attack, attack_params?}`: hot-swap the attack mid-run
- `POST /api/detector` body `{detector}`: hot-swap the detector mid-run
- `GET  /api/bench` → contents of `results/bench_summary.json` (or `{available: false}`)
- `WS   /ws` → server pushes JSON messages:

```ts
{ type: "hello", catalog: Catalog, status: Status }
{ type: "scenario", scenario: ScenarioInfo }            // sent on start/reset
{ type: "tick", truth: Frame, reported: Frame, verdict: Verdict, attack: { name: string, active: boolean } }
{ type: "status", status: Status }
{ type: "alert", verdict: Verdict, spoken: string }      // rising edge only, a short line for voice callouts
```

`Status = { running: boolean, scenario: string | null, attack: string, attack_params: object, detector: string, speed: number, t: number, frames: number, alerts: number }`

`Frame` and `Verdict` are `vbw.schema` dataclasses' `to_dict()` output. `Verdict.l0.ok` is included.

The console shows `truth` vs `reported` (a "god view" only the demo has) to make the lie visible.
