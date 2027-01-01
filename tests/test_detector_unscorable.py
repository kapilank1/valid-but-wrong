"""Regression tests for the two total detector bypasses, and for evading or abusing their fix.

Before the fix, a 3 km altitude bias that is normally caught in under a second was never caught when combined with
(1) NaN in one channel (every frame skipped with score 0) or (2) one frame stamped t = 1e9 (every later frame skipped
as out of order). Real launches and the shipped models, through the real codec.
"""

import math

import numpy as np
import pytest

from tests.detector_synth import falcon9_track
from vbw.attacker.registry import make_attack
from vbw.detector.alerting import AlertConfig, soft_ratio
from vbw.detector.base import BaseDetector
from vbw.detector.data import clean_runs
from vbw.detector.physics import FALCON9_RULES, L1Config
from vbw.detector.registry import make_detector
from vbw.link.codec import LinkMonitor, encode
from vbw.schema import FALCON9, QUAD, SPACECRAFT, Frame, L0Result

MAX_LATENCY_S = 2.0
LEAD_S = 20.0          # clean seconds before the attack (the 10 s rules are warm)


def to_frames(t, X, schema=FALCON9, vid="test"):
    return [Frame(vid, schema.schema_id, i & 0xFFFF, float(tt), dict(zip(schema.channels, map(float, x))))
            for i, (tt, x) in enumerate(zip(t, X))]


def through_link(det, frames):
    """encode -> decode + L0 -> detector, as the ground station does."""
    link = LinkMonitor(frames[0].vehicle_id)
    return [det.update(*link.receive(encode(f))) for f in frames]


def holdout(i):
    run = clean_runs(FALCON9, "holdout", (0,))[i]
    k = int(len(run.t) * 0.35)
    lo = k - int(LEAD_S * 10)
    return run.t[lo:k + 60], run.X[lo:k + 60], float(run.t[k])


def synth(seconds=40.0):
    t, X = falcon9_track(noise=1.0)
    n = int(seconds * 10)
    return t[:n].copy(), X[:n].copy()


def l1_only(**kw):
    config = L1Config("falcon9", {r.name: r.default_threshold for r in FALCON9_RULES}, {})
    return BaseDetector(FALCON9, l1_config=config, l2=None, alert=AlertConfig(tau=0.5, **kw))


# --------------------------------------------------------------------------- the two bypasses, as found


@pytest.mark.parametrize("detector", ["base", "hardened"])
@pytest.mark.parametrize("attack", ["nan_mask", "time_jump"])
@pytest.mark.parametrize("launch", range(6))
def test_bypass_is_caught_on_every_heldout_launch(launch, attack, detector):
    t, X, onset = holdout(launch)
    atk = make_attack(attack, FALCON9, start_t=onset, intensity=1.0)
    atk.reset(0)
    frames = to_frames(t, X)
    verdicts = through_link(make_detector(detector, FALCON9), [atk.apply(f) for f in frames])
    alerts = [f.t for f, v in zip(frames, verdicts) if v.alert]
    assert alerts, f"{attack} was never caught"
    assert onset <= alerts[0] <= onset + MAX_LATENCY_S
    first = next(v for v in verdicts if v.alert)
    assert first.explanation


def test_nan_mask_explanation_names_the_channel_and_does_not_blame_the_link():
    t, X = synth()
    X[200:, FALCON9.index("accel")] = math.nan
    last = through_link(l1_only(), to_frames(t, X))[-1]
    assert last.alert and last.l0.ok and not last.scored
    assert "cannot be verified" in last.explanation and "accel" in last.explanation
    assert "Link integrity" not in last.explanation


# --------------------------------------------------------------------------- every kind of unscorable frame


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("schema_name,detector", [("falcon9", "base"), ("falcon9", "hardened"), ("quad", "base"),
                                                  ("quad", "hardened"), ("spacecraft", "base"),
                                                  ("spacecraft", "hardened")])
def test_sustained_non_finite_values_alert(schema_name, detector, bad):
    schema = {"falcon9": FALCON9, "quad": QUAD, "spacecraft": SPACECRAFT}[schema_name]
    frames = [Frame("v", schema.schema_id, i, i * 0.1, {c: 0.0 for c in schema.channels}) for i in range(40)]
    for f in frames:
        f.channels[schema.channels[-1]] = bad
    verdicts = through_link(make_detector(detector, schema), frames)
    assert any(v.alert for v in verdicts[:21]) and verdicts[-1].alert


@pytest.mark.parametrize("schema", [FALCON9, QUAD, SPACECRAFT], ids=lambda s: s.name)
@pytest.mark.parametrize("bad_t", [math.nan, math.inf, -math.inf])
def test_sustained_non_finite_timestamps_alert(schema, bad_t):
    det = make_detector("base", schema)
    frames = [Frame("v", schema.schema_id, i, bad_t, {c: 0.0 for c in schema.channels}) for i in range(40)]
    assert through_link(det, frames)[-1].alert


@pytest.mark.parametrize("bad_t", [1e9, 1e300, math.inf, math.nan, -1e9])
def test_one_bad_timestamp_costs_one_frame(bad_t):
    t, X = synth()
    frames = to_frames(t, X)
    frames[200].t = bad_t
    verdicts = through_link(l1_only(), frames)
    assert [i for i, v in enumerate(verdicts) if not v.scored] == [200]
    assert not any(v.alert for v in verdicts)


@pytest.mark.parametrize("bad_t", [1e9, math.nan, math.inf])
def test_bad_first_timestamp_does_not_blind_the_detector(bad_t):
    t, X = synth()
    frames = to_frames(t, X)
    frames[0].t = bad_t
    verdicts = through_link(l1_only(), frames)
    assert verdicts[-1].scored                                   # scoring resumed on the real clock
    assert verdicts[-1].alert == (bad_t == 1e9)                   # a timeline switch stays flagged until reset


def test_isolated_unscorable_frames_do_not_alert():
    t, X = synth()
    X[::7, FALCON9.index("q")] = math.nan                        # 1 in 7 lost
    assert not any(v.alert for v in through_link(l1_only(), to_frames(t, X)))


def test_sustained_crc_failures_alert():
    det = l1_only()
    t, X = synth()
    bad = [det.update(f, L0Result(crc_ok=False, reasons=["CRC mismatch"])) for f in to_frames(t, X)[:40]]
    assert bad[-1].alert and "CRC mismatch" in bad[-1].explanation


# --------------------------------------------------------------------------- evading or abusing the fix


def test_unscorable_frames_cannot_dilute_the_alert_window():
    """Two NaN frames after every two forged ones stay below 3 suspicious frames in 5 if NaN counts as quiet."""
    t, X, onset = holdout(0)
    k = int(np.searchsorted(t, onset))
    X = X.copy()
    X[k:, FALCON9.index("altitude")] += 3000.0
    for i in range(k, len(t)):
        if (i - k) % 5 >= 3:                                     # 40% unscorable: under the unscorable limit
            X[i, FALCON9.index("q")] = math.nan
    verdicts = through_link(make_detector("base", FALCON9), to_frames(t, X))
    first = next(i for i, v in enumerate(verdicts) if v.alert)
    assert t[first] - onset <= MAX_LATENCY_S


def test_unscorable_frames_cannot_clear_a_live_alert():
    t, X = synth()
    X[200:, FALCON9.index("vx")] += 50.0
    X[260:, FALCON9.index("q")] = math.nan
    verdicts = through_link(l1_only(), to_frames(t, X))
    first = next(i for i, v in enumerate(verdicts) if v.alert)
    assert first < 260 and all(v.alert for v in verdicts[first:])


@pytest.mark.parametrize("bias", [0.0, 3000.0])
def test_moving_to_a_new_timeline_resumes_scoring_but_the_alert_stays(bias):
    """The recovery path clears history, which would make a constant bias self-consistent: it must never be silent."""
    t, X = synth(80.0)
    t[200:] += 1e6
    X[200:, FALCON9.index("altitude")] += bias
    verdicts = through_link(l1_only(), to_frames(t, X))
    first = next(i for i, v in enumerate(verdicts) if v.alert)
    assert 200 <= first <= 220
    assert all(v.alert for v in verdicts[first:])
    assert verdicts[-1].scored
    # With no lie in the values the latch is all there is to report; with one, a physics rule may explain it better.
    assert bias or "clock moved" in verdicts[-1].explanation


def test_resync_cannot_happen_without_an_alert():
    """Interleaving real frames with a fake timeline must not let the detector drift onto the fake one quietly."""
    t, X = synth(80.0)
    frames = to_frames(t, X)
    for i in range(200, len(frames)):
        if i % 20:
            frames[i].t += 1e6
    verdicts = through_link(l1_only(), frames)
    assert all(v.alert for v in verdicts[225:])
    assert all(v.scored == (i % 20 == 0) for i, v in enumerate(verdicts) if i >= 200)


def test_small_forward_jump_recovers_without_a_permanent_alert():
    t, X = synth(80.0)
    frames = to_frames(t, X)
    frames[200].t += 4.0
    verdicts = through_link(l1_only(), frames)
    assert any(v.alert for v in verdicts[200:245])               # blind for 4 s, and says so
    assert verdicts[-1].scored and not verdicts[-1].alert


def test_repeated_small_jumps_alert():
    t, X = synth(80.0)
    frames = to_frames(t, X)
    for i in range(200, len(frames), 6):
        frames[i].t += 0.55                                      # 1 accepted, 5 skipped, repeat
    assert any(v.alert for v in through_link(l1_only(), frames)[200:230])


def test_reset_clears_everything():
    t, X = synth(80.0)
    jumped = t.copy()
    jumped[200:] += 1e6
    det = l1_only()
    assert through_link(det, to_frames(jumped, X))[-1].alert
    det.reset()
    assert not any(v.alert for v in through_link(det, to_frames(t, X)))


# --------------------------------------------------------------------------- finite but absurd values


def test_soft_ratio_of_an_overflow_is_maximal_not_nan():
    assert soft_ratio(math.inf) == soft_ratio(1e200) == soft_ratio(math.nan) == 1.0


@pytest.mark.parametrize("channel", ["altitude", "speed", "vz", "q"])
@pytest.mark.parametrize("detector", ["base", "hardened"])
def test_huge_finite_values_alert_and_never_poison_the_score(detector, channel):
    t, X, _ = holdout(0)
    X = X.copy()
    X[150:, FALCON9.index(channel)] = 3e38                       # largest float32 decade: overflows when squared
    verdicts = through_link(make_detector(detector, FALCON9), to_frames(t, X))
    assert all(math.isfinite(v.score) for v in verdicts)
    assert any(v.alert for v in verdicts[150:165])


def test_one_huge_frame_does_not_leave_l2_blind():
    t, X, onset = holdout(0)
    X = X.copy()
    X[100, FALCON9.index("altitude")] = 3e38
    det = make_detector("base", FALCON9)
    through_link(det, to_frames(t, X))
    assert np.all(np.isfinite(det._ewma)) and np.all(np.isfinite(det.last_z))
