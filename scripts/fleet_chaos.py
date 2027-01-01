"""Kill fleet worker pods mid-flight and measure what it costs: recovery time, missed frames, detections, false alerts.

    kubectl apply -k infra/k8s                                   # the fleet must be up first
    uv run python scripts/fleet_chaos.py --dry-run               # checks only, kills nothing
    uv run python scripts/fleet_chaos.py                         # 3 kills, writes results/fleet_chaos.json

It refuses to run unless the context is docker-desktop AND its API server is on this machine, and it names that context
in every kubectl call, so switching contexts halfway can't redirect it. The only thing it changes is deleting worker
pods, which their StatefulSet recreates.

A flight takes about as long as the launch it replays (minutes), so the detection and false-alert comparison needs
windows longer than a flight: the defaults observe 15 minutes before and 15 minutes after the first kill.
Definitions of the numbers: vbw/fleet/chaos.py.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vbw.fleet.chaos import Sample, analyze_kill, window  # noqa: E402
from vbw.fleet.report import parse  # noqa: E402

CONTEXT = "docker-desktop"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "kubernetes.docker.internal"}
WORKERS = "app.kubernetes.io/name=worker"

Kubectl = Callable[..., str]


class Refused(RuntimeError):
    """The cluster isn't one this script may touch, or isn't in a state worth measuring."""


def run_kubectl(*args: str) -> str:
    return subprocess.run(["kubectl", *args], check=True, capture_output=True, text=True, timeout=30).stdout


def confirm_local_cluster(kubectl: Kubectl) -> None:
    current = kubectl("config", "current-context").strip()
    if current != CONTEXT:
        raise Refused(f"kubectl context is {current!r}, not {CONTEXT!r}; refusing to touch it")
    config = json.loads(kubectl("config", "view", "--minify", "--context", CONTEXT, "-o", "json"))
    server = config["clusters"][0]["cluster"]["server"]
    if urlparse(server).hostname not in LOCAL_HOSTS:
        raise Refused(f"context {CONTEXT!r} points at {server}, which is not this machine; refusing to touch it")


class Fleet:
    def __init__(self, kubectl: Kubectl, namespace: str, clock: Callable[[], float] = time.monotonic):
        self._kubectl = kubectl
        self.namespace = namespace
        self.clock = clock

    def kubectl(self, *args: str) -> str:
        return self._kubectl("--context", CONTEXT, *args)

    def spec(self) -> dict:
        sts = json.loads(self.kubectl("-n", self.namespace, "get", "statefulset", "worker", "-o", "json"))
        env = {e["name"]: e.get("value", "") for e in sts["spec"]["template"]["spec"]["containers"][0]["env"]}
        return {"workers": int(sts["spec"]["replicas"]), "fleet": int(env.get("FLEET_SIZE", 200)),
                "speed": float(env.get("FLEET_SPEED", 1.0)),
                "attack_fraction": float(env.get("FLEET_ATTACK_FRACTION", 0.1)),
                "detector": env.get("FLEET_DETECTOR", "base")}

    def sample(self) -> Sample:
        pods = json.loads(self.kubectl("-n", self.namespace, "get", "pods", "-l", WORKERS, "-o", "json"))["items"]
        names = [p["metadata"]["name"] for p in pods if not p["metadata"].get("deletionTimestamp")]

        def scrape(pod: str):
            try:
                return parse(self.kubectl("get", "--raw",
                                          f"/api/v1/namespaces/{self.namespace}/pods/{pod}:9100/proxy/metrics"))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                return None     # killed, or not listening yet

        with ThreadPoolExecutor(max_workers=max(len(names), 1)) as pool:
            scraped = dict(zip(names, pool.map(scrape, names)))
        return Sample(self.clock(), {pod: m for pod, m in scraped.items() if m is not None})

    def kill(self, pods: list[str]) -> None:
        """No grace period: a crash, not a polite shutdown."""
        self.kubectl("-n", self.namespace, "delete", "pod", *pods, "--grace-period=0", "--force", "--wait=false")


def check_steady(sample: Sample, spec: dict) -> None:
    if len(sample.pods) != spec["workers"] or sample.covered != spec["fleet"]:
        raise Refused(f"fleet isn't steady: {len(sample.pods)}/{spec['workers']} workers answering, "
                      f"{sample.covered}/{spec['fleet']} vehicles covered")
    if sample.max_lag_s >= 1.0:
        raise Refused(f"fleet is already {sample.max_lag_s:.1f} s behind real time; results would mix the two effects")
    if spec["workers"] < 2:
        raise Refused("need at least 2 workers: with one, nobody is left to take over")


def observe(fleet: Fleet, seconds: float, every: float, sleep: Callable[[float], None]) -> list[Sample]:
    samples, end = [], fleet.clock() + seconds
    while True:
        started = fleet.clock()
        samples.append(fleet.sample())
        if fleet.clock() >= end:
            return samples
        sleep(max(0.0, every - (fleet.clock() - started)))


def run(fleet: Fleet, kills: int, pods_per_kill: int, baseline_s: float, between_s: float, after_s: float,
        every: float = 1.0, seed: int = 0, sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print) -> dict:
    spec = fleet.spec()
    check_steady(fleet.sample(), spec)
    if not 0 < pods_per_kill < spec["workers"]:
        raise Refused(f"can't kill {pods_per_kill} of {spec['workers']} workers: at least one must survive")
    rng = random.Random(seed)
    log(f"{spec['workers']} workers, {spec['fleet']} vehicles. Baseline for {baseline_s:.0f} s ...")
    baseline = observe(fleet, baseline_s, every, sleep)
    chaos = [baseline[-1]]
    results = []
    for i in range(kills):
        victims = sorted(rng.sample(sorted(chaos[-1].pods), pods_per_kill))
        killed_at = fleet.clock()
        fleet.kill(victims)
        after = observe(fleet, after_s if i == kills - 1 else between_s, every, sleep)
        kill = analyze_kill(chaos[-1], after, killed_at, victims, spec["fleet"], spec["workers"], spec["speed"])
        results.append(kill)
        chaos += after
        log(f"kill {i + 1}: {', '.join(victims)} ({kill.vehicles_lost} vehicles): covered again after "
            f"{kill.recovery_s} s, rebalanced after {kill.rebalanced_s} s, {kill.missed_frames} frames missed")
        if kill.rebalanced_s is None and i < kills - 1:
            log("fleet did not settle before the next kill; stopping here")
            break
    return {
        "context": CONTEXT, **spec, "sample_every_s": every, "seed": seed,
        "baseline": window(baseline, spec["fleet"], spec["speed"]).to_dict(),
        "chaos": window(chaos, spec["fleet"], spec["speed"]).to_dict(),
        "kills": [asdict(k) for k in results],
    }


def main(argv: list[str] | None = None, kubectl: Kubectl = run_kubectl) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--namespace", default="argus")
    ap.add_argument("--kills", type=int, default=3)
    ap.add_argument("--pods-per-kill", type=int, default=1)
    ap.add_argument("--baseline-s", type=float, default=900)
    ap.add_argument("--between-s", type=float, default=120)
    ap.add_argument("--after-s", type=float, default=660, help="observed after the last kill")
    ap.add_argument("--seed", type=int, default=0, help="which pods are killed")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "fleet_chaos.json")
    ap.add_argument("--dry-run", action="store_true", help="check the cluster and the fleet, kill nothing")
    args = ap.parse_args(argv)
    try:
        confirm_local_cluster(kubectl)
        fleet = Fleet(kubectl, args.namespace)
        if args.dry_run:
            check_steady(fleet.sample(), fleet.spec())
            print("local cluster confirmed, fleet steady; nothing was killed")
            return 0
        result = run(fleet, args.kills, args.pods_per_kill, args.baseline_s, args.between_s, args.after_s,
                     seed=args.seed)
    except FileNotFoundError:
        print("not run: kubectl is not installed", file=sys.stderr)
        return 2
    except Refused as exc:
        print(f"not run: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"not run: kubectl failed: {exc.stderr.strip()}", file=sys.stderr)
        return 2
    result["measured_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.out.write_text(json.dumps(result, indent=2) + "\n", newline="\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
