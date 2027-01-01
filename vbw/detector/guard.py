"""StreamGuard: decides whether a frame can be scored, and alerts when too many can't.

A detector that silently skips frames it can't score can be switched off by whoever controls the frames. One NaN
channel, or one frame stamped far in the future, used to do exactly that. The guard closes both:

* Unscorable frames (failed link check, non-finite value or timestamp, out-of-order or implausibly late timestamp)
  are counted. UNSCORABLE_K of the last UNSCORABLE_N raises an alert that says why. A few lost frames don't.
* A timestamp more than MAX_GAP_S ahead of the last trusted one is not believed, so a single bad clock value costs a
  single frame instead of moving the detector's clock.
* If the stream really has moved to another timeline (long outage, reboot, or an attacker), scoring resumes once it
  has been self-consistent for RESYNC_S. The physics history has to restart there, and a lie that began before the
  restart would look self-consistent afterwards, so a resync latches the alert until the detector is reset.
  RESYNC_S > MAX_GAP_S: a believed-but-wrong timestamp is outlived by the real clock before a resync can trigger.

Callers must leave their score-based alert state untouched on unscorable frames. Feeding it "quiet" frames would let
an attacker dilute the k-of-n window or clear a live alert.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from vbw.detector.alerting import AlertConfig, AlertState
from vbw.schema import L0Result

MAX_GAP_S = 5.0          # clean data never gaps by more than one frame (0.1 s); a short fade is still scored across
RESYNC_S = 10.0
RESYNC_FRAMES = 20
UNSCORABLE_K, UNSCORABLE_N = 10, 20
UNSCORABLE_CLEAR = 20    # consecutive scorable frames that clear the alert


def unscorable_alert_config() -> AlertConfig:
    return AlertConfig(tau=0.5, k=UNSCORABLE_K, n=UNSCORABLE_N, clear_frames=UNSCORABLE_CLEAR, warmup=0)


class StreamGuard:
    def __init__(self, channels: Sequence[str], check_clock: bool = True):
        """check_clock=False for detectors that don't use frame times (only non-finite timestamps are refused)."""
        self.channels = tuple(channels)
        self.check_clock = check_clock
        self._alert = AlertState(unscorable_alert_config())
        self.reset()

    def reset(self) -> None:
        self._alert.reset()
        self.last_t: float | None = None
        self.resynced = False              # True only while handling the frame that completed a resync
        self.resync_t: float | None = None  # mission time of the latest resync; latches the alert
        self._cand_t = self._cand_start = 0.0
        self._cand_n = 0
        self._reason = ""

    @property
    def alerting(self) -> bool:
        return self._alert.active or self.resync_t is not None

    def admit(self, t: float, values: Sequence[float], l0: L0Result) -> str:
        """'' if the frame can be scored, else why not. Updates the clock and the unscorable-stream alert."""
        self.resynced = False
        reason = self._check(t, values, l0)
        if reason:
            self._reason = reason
        self._alert.update(1.0 if reason else 0.0)
        return reason

    def _check(self, t: float, values: Sequence[float], l0: L0Result) -> str:
        if not l0.usable:
            return "link integrity failure: " + (", ".join(l0.reasons) or "unspecified")
        bad = [c for c, v in zip(self.channels, values) if not math.isfinite(v)]
        if bad:
            return "non-finite value in " + ", ".join(bad)
        if not math.isfinite(t):
            return "non-finite timestamp"
        if self.check_clock and self.last_t is not None:
            if t <= self.last_t:
                reason = "out-of-order timestamp"
            elif t - self.last_t > MAX_GAP_S:
                reason = "implausible timestamp jump"
            else:
                reason = ""
            if reason and not self._resync(t):
                return reason
        self.last_t = t
        self._cand_n = 0
        return ""

    def _resync(self, t: float) -> bool:
        """Track the off-clock timeline. True once it has been consistent for long enough to follow."""
        if self._cand_n and 0.0 < t - self._cand_t <= MAX_GAP_S:
            self._cand_n += 1
        else:
            self._cand_n, self._cand_start = 1, t
        self._cand_t = t
        if self._cand_n < RESYNC_FRAMES or t - self._cand_start < RESYNC_S:
            return False
        self.resynced, self.resync_t = True, t
        return True

    def explanation(self) -> str:
        """Why the guard is alerting ('' if it isn't)."""
        if self._alert.active:
            return f"Telemetry cannot be verified: most recent frames could not be scored ({self._reason})"
        if self.resync_t is not None:
            return (f"Telemetry clock moved to a different timeline (followed since t={self.resync_t:.1f} s): the "
                    "picture can't be checked against the earlier track")
        return ""
