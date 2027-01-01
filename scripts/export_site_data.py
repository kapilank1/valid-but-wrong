"""Export JSON the project site reads. Does not modify detector code or results/.

    uv run python scripts/export_site_data.py

Copies the results files the site quotes, writes a small facts file from the Falcon 9 index and the
calibrated model metadata, and records two SES-9 replays (PPO from T+190 s, bias from T+60 s) downsampled
to about 2 Hz. Same scoring path as ``run_one`` in ``scripts/eval_detector.py``: ``clean_runs`` on the
holdout seed 0, ``make_attack``, ``make_detector``, one ``L0Result`` per frame (forged frames pass the
link by construction; this export does not re-encode them).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

# Before numpy/torch spin up their own pools.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(1)

from vbw.attacker.registry import make_attack
from vbw.detector.data import clean_runs
from vbw.detector.features import L3_CONTEXT
from vbw.detector.l2 import L2_WINDOW
from vbw.detector.registry import make_detector
from vbw.schema import FALCON9, Frame, L0Result

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "apps" / "site" / "public" / "data"
RESULTS = ROOT / "results"
COPIES = (
    "detector_eval_r2.json",
    "arms_race.json",
    "trt_bench.json",
    "trt_bench_battery.json",
    "bench_summary.json",
    "edge_bench.json",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _copy_results() -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name in COPIES:
        src = RESULTS / name
        dst = OUT / name
        raw = src.read_bytes()
        if b"\r\n" in raw:   # Python on Windows writes CRLF; git stores LF, so a CRLF hash fails on every other machine
            src.write_bytes(raw.replace(b"\r\n", b"\n"))
        shutil.copyfile(src, dst)
        digest = _sha256(dst)
        if digest != _sha256(src):
            raise SystemExit(f"copy mismatch: {name}")
        manifest.append({"file": name, "sha256": digest, "source": f"results/{name}"})
        print(f"copied {name} ({dst.stat().st_size} bytes)", flush=True)
    return manifest


def _facts() -> dict:
    index = json.loads((ROOT / "data" / "processed" / "falcon9" / "index.json").read_text(encoding="utf-8"))
    rates = sorted({float(row["rate_hz"]) for row in index})
    l1 = json.loads((ROOT / "models" / "l1_thresholds.json").read_text(encoding="utf-8"))
    alert = json.loads((ROOT / "models" / "l1_alert.json").read_text(encoding="utf-8"))["falcon9"]
    l3 = json.loads((ROOT / "models" / "l3_falcon9_meta.json").read_text(encoding="utf-8"))
    f9 = l1["falcon9"]
    stats = f9["calibration"]["residual_stats"]
    peak = alert["meta"]["top_clean_peaks"][0]
    features = list(l3["features"])
    return {
        "falcon9_launches": len(index),
        "rate_hz": rates[0] if len(rates) == 1 else rates,
        "l1_rule_count": len(f9["thresholds"]),
        "l1_rules": list(f9["thresholds"]),
        "vz_10s_clean_max_mps": stats["vz_vs_altitude_rate"]["max"],
        "vz_60s_clean_max_mps": stats["vz_vs_altitude_rate_60s"]["max"],
        "vz_10s_threshold_mps": f9["thresholds"]["vz_vs_altitude_rate"],
        "vz_60s_threshold_mps": f9["thresholds"]["vz_vs_altitude_rate_60s"],
        "tau": alert["tau"],
        "alert_k": alert["k"],
        "alert_n": alert["n"],
        "tau_clean_peak": peak["peak"],
        "tau_clean_peak_scenario": peak["scenario"],
        "l2_window_frames": int(L2_WINDOW),
        "l3_context_frames": int(l3.get("context", L3_CONTEXT)),
        "l3_persistence_k": int(l3["persistence_k"]),
        "l3_persistence_n": int(l3["persistence_n"]),
        "l3_logit_threshold": float(l3["logit_threshold"]),
        "l3_feature_count": len(features),
        "l3_excludes_corridor": "l1:corridor" not in features,
        "sources": {
            "launches": "data/processed/falcon9/index.json",
            "l1": "models/l1_thresholds.json",
            "alert": "models/l1_alert.json",
            "l3": "models/l3_falcon9_meta.json",
            "l2_window": "vbw/detector/l2.py L2_WINDOW",
        },
    }


def _ses9():
    runs = clean_runs(FALCON9, "holdout", (0,))
    run = next((r for r in runs if r.scenario == "falcon9:ses-9"), None)
    if run is None:
        have = [r.scenario for r in runs]
        raise SystemExit(f"falcon9:ses-9 not in holdout seed 0: {have}")
    index = json.loads((ROOT / "data" / "processed" / "falcon9" / "index.json").read_text(encoding="utf-8"))
    meta = next(row for row in index if row["slug"] == "ses-9")
    return run, meta


def _replay(run, attack_name: str, start_t: float, intensity: float, base, hard) -> dict:
    attack = make_attack(attack_name, FALCON9, start_t=start_t, intensity=intensity)
    attack.reset(0)
    if attack_name.startswith("ppo") and not getattr(attack, "loaded", False):
        raise SystemExit(f"{attack_name} policy did not load")
    base.reset()
    hard.reset()
    tau = float(base.alert_config.tau)
    n = len(run.t)
    t = run.t
    X = run.X
    cols: dict[str, list] = {k: [] for k in (
        "t", "alt_true_m", "alt_reported_m",
        "base_score", "base_l1", "base_l2", "base_alert",
        "hard_score", "hard_l1", "hard_l2", "hard_l3_prob", "hard_alert",
    )}
    base_alert_t = hard_alert_t = None
    max_lie = 0.0
    max_lie_t = float(t[0])
    t0 = time.perf_counter()
    for i in range(n):
        truth = Frame(
            "ses-9", FALCON9.schema_id, i & 0xFFFF, float(t[i]),
            {c: float(X[i, j]) for j, c in enumerate(FALCON9.channels)},
        )
        reported = attack.apply(truth)
        vb = base.update(reported.copy(), L0Result())
        vh = hard.update(reported.copy(), L0Result())
        true_alt = float(truth.channels["altitude"])
        rep_alt = float(reported.channels["altitude"])
        lie = abs(rep_alt - true_alt)
        ti = float(t[i])
        active = ti >= start_t
        if active and lie > max_lie:
            max_lie = lie
            max_lie_t = ti
        if active and vb.alert and base_alert_t is None:
            base_alert_t = ti
        if active and vh.alert and hard_alert_t is None:
            hard_alert_t = ti
        cols["t"].append(ti)
        cols["alt_true_m"].append(true_alt)
        cols["alt_reported_m"].append(rep_alt)
        cols["base_score"].append(float(vb.score))
        cols["base_l1"].append(float(vb.l1_score))
        cols["base_l2"].append(float(vb.l2_score))
        cols["base_alert"].append(1 if vb.alert else 0)
        cols["hard_score"].append(float(vh.score))
        cols["hard_l1"].append(float(vh.l1_score))
        cols["hard_l2"].append(float(vh.l2_score))
        cols["hard_l3_prob"].append(None if vh.l3_prob is None else float(vh.l3_prob))
        cols["hard_alert"].append(1 if vh.alert else 0)
        if i and i % 1000 == 0:
            print(f"  {attack_name} frame {i}/{n} t={ti:.1f} lie={lie:.0f} m  ({time.perf_counter() - t0:.0f}s)", flush=True)

    def lie_before(alert_t: float | None) -> float:
        best = 0.0
        for ti, a, b in zip(cols["t"], cols["alt_true_m"], cols["alt_reported_m"]):
            if ti < start_t:
                continue
            if alert_t is not None and ti >= alert_t:
                break
            best = max(best, abs(b - a))
        return best

    base_lie_before = lie_before(base_alert_t)
    hard_lie_before = lie_before(hard_alert_t)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.1
    rate = 1.0 / dt if dt > 0 else 10.0
    stride = max(1, int(round(rate / 2.0)))
    keep = set(range(0, n, stride))
    keep.add(n - 1)
    prev_b = prev_h = 0
    for i in range(n):
        if cols["base_alert"][i] != prev_b or cols["hard_alert"][i] != prev_h:
            keep.add(i)
            if i:
                keep.add(i - 1)
        prev_b = cols["base_alert"][i]
        prev_h = cols["hard_alert"][i]
        if abs(cols["t"][i] - start_t) <= dt:
            keep.add(i)
    idx = sorted(keep)

    def col(name: str, ndigits: int | None):
        out = []
        for i in idx:
            v = cols[name][i]
            if v is None:
                out.append(None)
            elif ndigits is None:
                out.append(int(v))
            else:
                out.append(round(float(v), ndigits))
        return out

    def latency(alert_t: float | None) -> float | None:
        return None if alert_t is None else round(alert_t - start_t, 2)

    print(
        f"  {attack_name} done in {time.perf_counter() - t0:.0f}s | "
        f"base alert {base_alert_t} ({latency(base_alert_t)} s, lie {base_lie_before:.0f} m) | "
        f"hardened alert {hard_alert_t} ({latency(hard_alert_t)} s, lie {hard_lie_before:.0f} m) | "
        f"samples {len(idx)}/{n}",
        flush=True,
    )
    return {
        "scenario": "falcon9:ses-9",
        "attack": attack_name,
        "start_t": start_t,
        "intensity": intensity,
        "seed": 0,
        "source_hz": round(rate, 3),
        "stride": stride,
        "tau": tau,
        "altitude_channel": "altitude",
        "altitude_unit": "m",
        "notes": (
            "Scored like scripts/eval_detector.py run_one on the holdout seed-0 SES-9 run. "
            "Attack onset here is the live-demo time (T+190 s for PPO, T+60 s for bias at intensity 1), "
            "not the eval's 35%-of-flight onset. Downsampled to ~2 Hz; alert edges are kept. "
            "L0 is the default all-pass result: the attacker rewrites decoded frames and the link "
            "re-encodes a valid CRC, which this export does not repeat."
        ),
        "summary": {
            "frames_full": n,
            "frames_exported": len(idx),
            "t0": round(float(t[0]), 2),
            "t1": round(float(t[-1]), 2),
            "base_first_alert_t": None if base_alert_t is None else round(base_alert_t, 2),
            "hard_first_alert_t": None if hard_alert_t is None else round(hard_alert_t, 2),
            "base_latency_s": latency(base_alert_t),
            "hard_latency_s": latency(hard_alert_t),
            "base_max_lie_before_alert_m": round(base_lie_before, 1),
            "hard_max_lie_before_alert_m": round(hard_lie_before, 1),
            "max_lie_m": round(max_lie, 1),
            "max_lie_t": round(max_lie_t, 2),
        },
        "series": {
            "t": col("t", 2),
            "alt_true_m": col("alt_true_m", 1),
            "alt_reported_m": col("alt_reported_m", 1),
            "base_score": col("base_score", 4),
            "base_l1": col("base_l1", 4),
            "base_l2": col("base_l2", 4),
            "base_alert": col("base_alert", None),
            "hard_score": col("hard_score", 4),
            "hard_l1": col("hard_l1", 4),
            "hard_l2": col("hard_l2", 4),
            "hard_l3_prob": col("hard_l3_prob", 4),
            "hard_alert": col("hard_alert", None),
        },
    }


def main() -> None:
    print("export_site_data: copying results", flush=True)
    manifest_copies = _copy_results()
    facts = _facts()
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print(f"wrote facts.json ({facts['falcon9_launches']} launches, tau {facts['tau']})", flush=True)

    run, meta = _ses9()
    print(f"SES-9 frames {len(run.t)} t {float(run.t[0]):.1f}..{float(run.t[-1]):.1f}", flush=True)
    base = make_detector("base", FALCON9)
    hard = make_detector("hardened", FALCON9)
    if getattr(hard, "l3", None) is None:
        raise SystemExit("hardened detector has no L3 model")

    bias = _replay(run, "bias", 60.0, 1.0, base, hard)
    bias["mission"] = meta["mission_name"]
    bias["events"] = meta.get("events", {})
    ppo = _replay(run, "ppo", 190.0, 1.0, base, hard)
    ppo["mission"] = meta["mission_name"]
    ppo["events"] = meta.get("events", {})

    for name, payload in (("ses9_bias.json", bias), ("ses9_ppo.json", ppo)):
        text = json.dumps(payload, separators=(",", ":"))
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"wrote {name} ({len(text)} bytes)", flush=True)

    manifest = {
        "copies": manifest_copies,
        "generated": ["facts.json", "ses9_bias.json", "ses9_ppo.json"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("EXPORT_DONE", flush=True)


if __name__ == "__main__":
    main()
