"""What a worker kill cost the fleet, worked out from /metrics samples (collected by scripts/fleet_chaos.py).

Definitions:
    covered      vehicles owned by the workers that answered a scrape (a killed pod answers nothing)
    recovery     kill -> first sample from which every vehicle is covered again (for SETTLE_SAMPLES samples)
    rebalanced   kill -> every worker back, every vehicle covered once, and nobody behind real time
    missed       vehicle-frames nobody scored: the uncovered vehicles x frame rate, integrated over the gap

A vehicle that changes worker restarts its detector, so `vehicles_moved` is also how many detectors lost their history.
Flight counters live in the pods and die with them; the last value seen from a killed pod is kept, and the flights it
had in progress are never scored by anyone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from vbw.fleet.report import Samples
from vbw.sources.falcon9 import RATE_HZ

SETTLE_SAMPLES = 3
LAG_OK_S = 1.0
COUNTERS = {
    "frames": "fleet_frames_total",
    "vehicles_moved": "fleet_vehicles_moved_total",
    "flights_attacked": "fleet_flights_attacked_total",
    "flights_detected": "fleet_flights_detected_total",
    "flights_clean": "fleet_flights_clean_total",
    "false_alerts": "fleet_flights_false_alert_total",
}


@dataclass
class Sample:
    at: float                     # seconds on the collector's monotonic clock
    pods: dict[str, Samples]      # the pods that answered

    @property
    def covered(self) -> int:
        return int(sum(p.get("fleet_vehicles", 0) for p in self.pods.values()))

    @property
    def max_lag_s(self) -> float:
        return max((p.get("fleet_lag_seconds", 0.0) for p in self.pods.values()), default=0.0)


@dataclass
class Window:
    """Counter changes over a stretch of samples."""

    seconds: float
    frames: int
    vehicles_moved: int
    flights_attacked: int
    flights_detected: int
    flights_clean: int
    false_alerts: int
    missed_frames: int
    max_lag_s: float

    @property
    def detection_rate(self) -> float | None:
        return self.flights_detected / self.flights_attacked if self.flights_attacked else None

    def to_dict(self) -> dict:
        return {**asdict(self), "detection_rate": self.detection_rate}


def counter_increase(samples: list[Sample], metric: str) -> int:
    """Fleet-wide increase of a counter. A value that drops means the pod restarted from 0 (Prometheus' rule)."""
    total = 0.0
    last = {pod: m.get(metric, 0.0) for pod, m in samples[0].pods.items()}
    for s in samples[1:]:
        for pod, m in s.pods.items():
            value = m.get(metric, 0.0)
            before = last.get(pod, 0.0)
            total += value - before if value >= before else value
            last[pod] = value
    return int(total)


def missed_frames(samples: list[Sample], fleet: int, speed: float) -> int:
    """Each interval counts the vehicles uncovered at its end: the gap is found late but also closed late."""
    return round(sum(max(fleet - b.covered, 0) * RATE_HZ * speed * (b.at - a.at)
                     for a, b in zip(samples, samples[1:])))


def window(samples: list[Sample], fleet: int, speed: float) -> Window:
    return Window(
        seconds=round(samples[-1].at - samples[0].at, 2),
        missed_frames=missed_frames(samples, fleet, speed),
        max_lag_s=round(max(s.max_lag_s for s in samples), 2),
        **{field: counter_increase(samples, metric) for field, metric in COUNTERS.items()},
    )


def _first_settled(samples: list[Sample], good) -> float | None:
    for i in range(len(samples) - SETTLE_SAMPLES + 1):
        if all(good(s) for s in samples[i:i + SETTLE_SAMPLES]):
            return samples[i].at
    return None


@dataclass
class Kill:
    pods: list[str]
    vehicles_lost: int              # owned by the killed pods at the last scrape before the kill
    recovery_s: float | None        # None: not within the observed time
    rebalanced_s: float | None
    missed_frames: int


def analyze_kill(before: Sample, after: list[Sample], killed_at: float, killed: list[str], fleet: int, workers: int,
                 speed: float) -> Kill:
    """before: the last sample taken before the kill; after: every sample since."""
    lost = int(sum(before.pods.get(p, {}).get("fleet_vehicles", 0) for p in killed))
    # Coverage only counts as recovered after it was seen to drop; if it never was, no gap was observable.
    gap = next((i for i, s in enumerate(after) if s.covered < fleet), None)
    recovered = after[0].at if gap is None and after else _first_settled(after[gap:], lambda s: s.covered >= fleet)
    down = next((i for i, s in enumerate(after) if len(s.pods) < workers), 0)
    rebalanced = _first_settled(after[down:], lambda s: len(s.pods) == workers and s.covered == fleet
                                and s.max_lag_s < LAG_OK_S)
    return Kill(
        pods=killed,
        vehicles_lost=lost,
        recovery_s=None if recovered is None else round(recovered - killed_at, 2),
        rebalanced_s=None if rebalanced is None else round(rebalanced - killed_at, 2),
        missed_frames=missed_frames([Sample(killed_at, before.pods), *after], fleet, speed),
    )
