"""The chaos script against a simulated cluster: real workers' metric names and sharding, fake pods and clock."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fleet_chaos  # noqa: E402
from fleet_chaos import Fleet, Refused, confirm_local_cluster, main, run  # noqa: E402

from tests.test_fleet_worker import make_worker  # noqa: E402
from vbw.fleet.chaos import COUNTERS, Sample, analyze_kill, counter_increase, missed_frames, window  # noqa: E402
from vbw.fleet.report import parse  # noqa: E402
from vbw.fleet.sharding import owner  # noqa: E402

FLEET, WORKERS = 100, 4
DETECT_S, RESTART_S = 3, 12      # survivors notice a dead pod after 3 s; its replacement is up after 12 s


class FakeCluster:
    """kubectl for a StatefulSet whose pods share the fleet by the real ownership function."""

    def __init__(self, context="docker-desktop", server="https://127.0.0.1:6443", detected=True):
        self.now, self.context, self.server, self.detected = 0.0, context, server, detected
        self.killed: dict[int, float] = {}
        self.deletes: list[list[str]] = []
        self.calls: list[tuple[str, ...]] = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def up(self, i):
        return i not in self.killed or self.now >= self.killed[i] + RESTART_S

    def members(self):
        """Who the workers believe is alive."""
        return [i for i in range(WORKERS) if self.up(i) or self.now < self.killed[i] + DETECT_S]

    def metrics(self, i):
        born = self.killed[i] + RESTART_S if i in self.killed else 0.0
        owned = sum(owner(f"f9-{v:05d}", self.members()) == i for v in range(FLEET))
        flights = int((self.now - born) // 10)
        return (f"fleet_vehicles {owned}\nfleet_lag_seconds 0\nfleet_frames_total {(self.now - born) * 10 * owned}\n"
                f"fleet_flights_attacked_total {flights}\nfleet_flights_detected_total {flights * self.detected}\n")

    def __call__(self, *args):
        self.calls.append(args)
        if args[:2] == ("config", "current-context"):
            return self.context + "\n"
        if args[:2] == ("config", "view"):
            return json.dumps({"clusters": [{"cluster": {"server": self.server}}]})
        assert args[:2] == ("--context", "docker-desktop"), f"unpinned call: {args}"
        if "statefulset" in args:
            env = [{"name": "FLEET_SIZE", "value": str(FLEET)}, {"name": "FLEET_SPEED", "value": "1.0"}]
            return json.dumps({"spec": {"replicas": WORKERS, "template": {"spec": {"containers": [{"env": env}]}}}})
        if "pods" in args:
            return json.dumps({"items": [{"metadata": {"name": f"worker-{i}"}} for i in range(WORKERS)]})
        if "--raw" in args:
            i = int(args[-1].split("worker-")[1][0])
            if not self.up(i):
                raise subprocess.CalledProcessError(1, "kubectl", stderr="not found")
            return self.metrics(i)
        if "delete" in args:
            names = [a for a in args if a.startswith("worker-")]
            self.deletes.append(names)
            self.killed.update({int(n[-1]): self.now for n in names})
            return ""
        raise AssertionError(args)


def fly(cluster, **kw):
    args = dict(kills=2, pods_per_kill=1, baseline_s=60, between_s=40, after_s=60, sleep=cluster.sleep,
                log=lambda _: None) | kw
    return run(Fleet(cluster, "argus", cluster.clock), **args)


def test_measures_a_known_outage():
    result = fly(FakeCluster())
    assert len(result["kills"]) == 2
    for kill in result["kills"]:
        assert 15 <= kill["vehicles_lost"] <= 35
        assert kill["recovery_s"] == DETECT_S and kill["rebalanced_s"] == RESTART_S
        # uncovered from the kill until the survivors notice; sampled once a second, so within one sample
        assert abs(kill["missed_frames"] - kill["vehicles_lost"] * 10 * DETECT_S) <= kill["vehicles_lost"] * 10
    assert result["baseline"]["missed_frames"] == 0 and result["baseline"]["detection_rate"] == 1.0
    assert result["chaos"]["missed_frames"] == pytest.approx(sum(k["missed_frames"] for k in result["kills"]), abs=1)


def test_an_outage_nobody_recovers_from_is_reported_as_such(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "DETECT_S", 10_000)
    monkeypatch.setattr(sys.modules[__name__], "RESTART_S", 10_000)
    cluster = FakeCluster()
    result = fly(cluster)
    assert result["kills"][0]["recovery_s"] is None and result["kills"][0]["rebalanced_s"] is None
    assert len(cluster.deletes) == 1           # doesn't keep killing a fleet that is already down


@pytest.mark.parametrize("cluster", [
    FakeCluster(context="prod"),
    FakeCluster(server="https://k8s.example.com:6443"),
])
def test_refuses_any_cluster_but_the_local_one(cluster, tmp_path):
    with pytest.raises(Refused):
        confirm_local_cluster(cluster)
    assert main(["--out", str(tmp_path / "r.json")], kubectl=cluster) == 2
    assert not cluster.deletes and not (tmp_path / "r.json").exists()
    assert all(call[0] == "config" for call in cluster.calls)


def test_refuses_an_unsteady_fleet_and_killing_everyone():
    cluster = FakeCluster()
    cluster.killed[0] = 0.0
    with pytest.raises(Refused, match="steady"):
        fly(cluster)
    with pytest.raises(Refused, match="survive"):
        fly(FakeCluster(), pods_per_kill=WORKERS)


def test_dry_run_kills_nothing(tmp_path):
    cluster = FakeCluster()
    assert main(["--dry-run"], kubectl=cluster) == 0
    assert not cluster.deletes


def test_missing_kubectl_is_reported_as_not_run(tmp_path, capsys):
    def missing(*args):
        raise FileNotFoundError("kubectl")

    assert main(["--out", str(tmp_path / "r.json")], kubectl=missing) == 2
    assert "not run" in capsys.readouterr().err and not (tmp_path / "r.json").exists()


def test_every_metric_it_reads_is_one_the_workers_export():
    worker = make_worker()
    worker.maybe_reshard()
    exported = parse(worker.metrics_text())
    assert {*COUNTERS.values(), "fleet_vehicles", "fleet_lag_seconds"} <= set(exported)


def test_counters_survive_a_pod_restart():
    m = "fleet_frames_total"
    samples = [Sample(0, {"a": {m: 100.0}, "b": {m: 50.0}}), Sample(1, {"b": {m: 60.0}}),
               Sample(2, {"a": {m: 7.0}, "b": {m: 70.0}})]
    assert counter_increase(samples, m) == 7 + 20


def test_no_flights_means_no_detection_rate():
    samples = [Sample(0, {"a": {"fleet_vehicles": 5.0}}), Sample(10, {"a": {"fleet_vehicles": 3.0}})]
    assert window(samples, fleet=5, speed=1.0).detection_rate is None
    assert missed_frames(samples, fleet=5, speed=1.0) == 2 * 10 * 10


def test_a_gap_too_short_to_sample_is_not_reported_as_an_outage():
    full = {"a": {"fleet_vehicles": 2.0}, "b": {"fleet_vehicles": 2.0}}
    kill = analyze_kill(Sample(0, full), [Sample(t, full) for t in range(2, 6)], 1.0, ["a"], fleet=4, workers=2, speed=1.0)
    assert kill.missed_frames == 0 and kill.recovery_s == 1.0
