"""Before/after summary of the two detector bypasses (NaN mask, clock poison), and proof nothing else moved.

    uv run python scripts/bypass_report.py      # -> results/bypass_eval.json

Inputs, all written by scripts/eval_detector.py with --l3 models/l3_falcon9_r2.onnx:
  results/bypass_before.json       the unfixed detector on bias, nan_mask and time_jump
  results/bypass_after.json        the fixed detector on everything
  results/detector_eval_r2.json    the published evaluation, from before the fix
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
BYPASSES = ("nan_mask", "time_jump")


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())["detectors"]


def brief(summary: dict) -> dict:
    return {"detected": sum(r["detected"] for r in summary["per_run"]), "runs": summary["runs"],
            "mean_latency_s": summary["mean_latency_s"],
            "max_latency_s": max((r["latency_s"] for r in summary["per_run"] if r["detected"]), default=None)}


def regression(published: dict, after: dict) -> dict:
    """Per-run comparison of every attack in the published evaluation with the fixed detector."""
    runs = worse = differing = 0
    for attack, by_k in published["attacks"].items():
        for k, old in by_k.items():
            for a, b in zip(old["per_run"], after["attacks"][attack][k]["per_run"], strict=True):
                assert a["scenario"] == b["scenario"]
                runs += 1
                differing += (a["detected"], a["latency_s"]) != (b["detected"], b["latency_s"])
                worse += (a["detected"] and not b["detected"]) or (
                    a["detected"] and b["detected"] and b["latency_s"] > a["latency_s"] + 1e-9)
    return {"attack_runs_compared": runs, "runs_with_any_difference": differing, "runs_worse": worse,
            "clean_runs_with_false_alert": {"before": published["clean"]["runs_with_false_alert"],
                                            "after": after["clean"]["runs_with_false_alert"],
                                            "runs": after["clean"]["runs"]}}


def main() -> None:
    before, after, published = load("bypass_before.json"), load("bypass_after.json"), load("detector_eval_r2.json")
    out = {
        "protocol": "6 held-out launches, attack from 35% of the flight to the end, 3 km altitude bias (intensity 1.0)",
        "bypasses": {d: {a: {"before": brief(before[d]["attacks"][a]["1.0"]), "after": brief(after[d]["attacks"][a]["1.0"])}
                         for a in ("bias", *BYPASSES)} for d in before},
        "published_evaluation_regression": {d: regression(published[d], after[d]) for d in published},
    }
    (RESULTS / "bypass_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
