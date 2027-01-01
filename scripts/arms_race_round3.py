"""Arms race round 3: every attacker against every defender, and the decision whether hardened r3 ships.

    uv run python scripts/arms_race_round3.py            # results/arms_race_r3.json

Inputs, each written by scripts/eval_detector.py on the 6 held-out launches with the full attack list:
    results/detector_eval_r3_vs_r1.json   --detectors hardened --l3 models/l3_falcon9_r1.onnx
    results/detector_eval_r3_vs_r2.json   --l3 models/l3_falcon9_r2.onnx          (also has the base detector)
    results/detector_eval_r3_vs_r3.json   --detectors hardened --l3 models/l3_falcon9_r3.onnx

The ship rule was written and committed before PPO r3 was trained. r3 replaces r2 only if all of these hold:
    1. No false alerts: 0 clean held-out flights alert, and no attacked run alerts before its attack begins.
    2. It beats r2 on the new attacker: PPO r3 is detected on at least as many launches, sooner on average, and with
       a smaller mean lie before the alert.
    3. It doesn't get worse elsewhere: for every other attack and intensity, the detection rate is not lower and the
       mean latency is at most 20% (or 1 s, whichever is larger) longer than r2's.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NEW = "ppo_r3"
ATTACKERS = {"ppo": "PPO r1 (trained vs base)", "ppo_r2": "PPO r2 (trained vs hardened r1)",
             "ppo_r3": "PPO r3 (trained vs hardened r2)"}


def _slower(new: float | None, old: float | None) -> bool:
    return new is not None and old is not None and new > old + max(0.2 * old, 1.0)


def ship_decision(r2: dict, r3: dict) -> dict:
    """r2, r3: the 'hardened' entries of the two evaluations. Returns {ship, failed: [reasons]}."""
    failed = []
    if r3["clean"]["runs_with_false_alert"]:
        failed.append(f"{r3['clean']['runs_with_false_alert']}/{r3['clean']['runs']} clean flights alert")
    for attack, levels in r3["attacks"].items():
        for level, new in levels.items():
            old, where = r2["attacks"][attack][level], f"{attack} at intensity {level}"
            if new["runs_alerting_before_onset"]:
                failed.append(f"{where}: {new['runs_alerting_before_onset']} runs alert before the attack")
            if new["detection_rate"] < old["detection_rate"]:
                failed.append(f"{where}: detected on fewer launches ({new['detection_rate']:.2f} vs "
                              f"{old['detection_rate']:.2f})")
            new_s, old_s = new["mean_latency_s"], old["mean_latency_s"]
            if attack == NEW:
                sooner = new_s is not None and (old_s is None or new_s < old_s)
                if not sooner or new["mean_max_lie_before_alert_m"] >= old["mean_max_lie_before_alert_m"]:
                    failed.append(f"{where}: not caught sooner and with a smaller lie than by r2")
            elif _slower(new_s, old_s):
                failed.append(f"{where}: {new_s:.1f} s vs {old_s:.1f} s")
    return {"ship": not failed, "failed": failed}


def main() -> None:
    files = {d: f"detector_eval_r3_vs_{d}.json" for d in ("r1", "r2", "r3")}
    evals = {d: json.loads((RESULTS / f).read_text()) for d, f in files.items()}
    defenders = {"base": (files["r2"], evals["r2"]["detectors"]["base"])}
    defenders |= {f"hardened {d}": (files[d], evals[d]["detectors"]["hardened"]) for d in files}
    rows = []
    for attack, label in ATTACKERS.items():
        for name, (source, ev) in defenders.items():
            s, clean = ev["attacks"][attack]["1.0"], ev["clean"]
            rows.append({
                "attacker": label, "defender": name, "source": source,
                "detected": round(s["detection_rate"] * s["runs"]), "runs": s["runs"],
                "mean_latency_s": None if s["mean_latency_s"] is None else round(s["mean_latency_s"], 1),
                "mean_max_lie_before_alert_m": round(s["mean_max_lie_before_alert_m"]),
                "clean_false_alert_runs": f"{clean['runs_with_false_alert']}/{clean['runs']}",
            })
            r = rows[-1]
            print(f"{label:33s} vs {name:12s} {r['detected']}/{r['runs']}  {str(r['mean_latency_s']):>6s} s  "
                  f"lie {r['mean_max_lie_before_alert_m']:6d} m  clean FA {r['clean_false_alert_runs']}")
    decision = ship_decision(defenders["hardened r2"][1], defenders["hardened r3"][1])
    out = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "6 holdout launches; attack starts at 35% of flight; clean = 6 launches x 3 noise seeds",
        "ship_rule": __doc__.split("The ship rule", 1)[1].strip(),
        "rounds": rows, "decision": decision,
    }
    (RESULTS / "arms_race_r3.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    print("ship r3" if decision["ship"] else "keep r2:", "; ".join(decision["failed"]))


if __name__ == "__main__":
    main()
