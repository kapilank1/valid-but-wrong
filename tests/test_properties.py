"""Property-based and fuzz tests for the codec, LinkMonitor and the detectors (Hypothesis).

Profiles are set in conftest.py: small and deterministic by default, HYPOTHESIS_PROFILE=thorough for a long random run.

The property that matters most: whatever an attacker puts in CRC-valid frames, the detector never goes quiet while it
can't score the stream.
"""

import math
import struct

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from tests.detector_synth import falcon9_track
from vbw.detector.alerting import AlertConfig, AlertState, combine, soft_ratio
from vbw.detector.base import BaseDetector
from vbw.detector.guard import UNSCORABLE_K, UNSCORABLE_N, StreamGuard
from vbw.detector.physics import FALCON9_RULES, L1Config
from vbw.detector.registry import make_detector
from vbw.link.codec import DecodeError, FrameSigner, LinkMonitor, crc16_ccitt, decode, encode, rewrite
from vbw.schema import FALCON9, QUAD, SCHEMAS, SPACECRAFT, Frame, L0Result

any_float = st.floats(allow_nan=True, allow_infinity=True)
wire_float = st.floats(width=32, allow_nan=True, allow_infinity=True)


@st.composite
def frames(draw, values=wire_float):
    schema = draw(st.sampled_from(list(SCHEMAS.values())))
    return Frame(draw(st.text(max_size=20)), schema.schema_id, draw(st.integers(0, 0xFFFF)), draw(any_float),
                 {c: draw(values) for c in schema.channels})


def same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


# --------------------------------------------------------------------------- codec


@given(frames())
def test_encode_decode_round_trip(frame):
    out, l0 = decode(encode(frame), frame.vehicle_id)
    assert l0.ok
    assert (out.vehicle_id, out.schema_id, out.seq) == (frame.vehicle_id, frame.schema_id, frame.seq)
    assert same(out.t, frame.t)
    assert list(out.channels) == list(frame.channels)
    assert all(same(out.channels[c], frame.channels[c]) for c in frame.channels)


@given(frames(values=any_float))
@example(Frame("v", SPACECRAFT.schema_id, 0, 0.0, {"value": 1e39}))
@example(Frame("v", SPACECRAFT.schema_id, 0, 0.0, {"value": -1.7e308}))
def test_any_double_can_be_encoded(frame):
    """Values beyond float32 become ±inf, as IEEE narrowing (and the C++ encoder) does; they used to raise."""
    out, l0 = decode(encode(frame), frame.vehicle_id)
    assert l0.ok
    with np.errstate(over="ignore"):
        assert all(same(out.channels[c], float(np.float32(v))) for c, v in frame.channels.items())


@given(st.binary(max_size=200))
def test_arbitrary_bytes_only_ever_raise_decode_error(data):
    try:
        decode(data, "v")
    except DecodeError:
        pass


@given(frames(), st.data())
def test_truncated_or_extended_packets_are_rejected(frame, data):
    packet = encode(frame)
    cut = data.draw(st.integers(0, len(packet) - 1))
    with pytest.raises(DecodeError):
        decode(packet[:cut], frame.vehicle_id)
    with pytest.raises(DecodeError):
        decode(packet + data.draw(st.binary(min_size=1, max_size=8)), frame.vehicle_id)


@given(frames(), st.data())
def test_any_error_burst_up_to_16_bits_is_detected(frame, data):
    """What CRC-16 guarantees, and all it guarantees."""
    packet = encode(frame)
    burst, shift = data.draw(st.integers(1, 0xFFFF)), data.draw(st.integers(0, 8 * len(packet) - 16))
    bad = (int.from_bytes(packet, "big") ^ (burst << shift)).to_bytes(len(packet), "big")
    try:
        _, l0 = decode(bad, frame.vehicle_id)
    except DecodeError:
        return
    assert not l0.ok and not l0.usable


@given(frames(), st.data())
def test_a_recomputed_crc_hides_any_change_to_the_values(frame, data):
    """The premise of the project: the CRC says nothing about truth."""
    packet = bytearray(encode(frame))
    assert rewrite(encode(frame), frame) == encode(frame)
    i = data.draw(st.integers(19, len(packet) - 3))
    packet[i] ^= data.draw(st.integers(1, 255))
    packet[-2:] = struct.pack(">H", crc16_ccitt(bytes(packet[:-2])))
    assert decode(bytes(packet), frame.vehicle_id)[1].ok


@given(frames(), st.binary(min_size=16, max_size=64), st.integers(0, 2**63), st.data())
def test_an_authenticated_frame_cannot_be_changed_without_the_key(frame, key, counter, data):
    packet = bytearray(FrameSigner(key, counter).encode(frame))
    assert decode(bytes(packet), frame.vehicle_id, key)[1].ok
    i = data.draw(st.integers(6, len(packet) - 3).filter(lambda i: i != 18))      # 4, 5, 18: changes the layout
    packet[i] ^= data.draw(st.integers(1, 255))
    packet[-2:] = struct.pack(">H", crc16_ccitt(bytes(packet[:-2])))
    _, l0 = decode(bytes(packet), frame.vehicle_id, key)
    assert l0.crc_ok and l0.auth_ok is False and not l0.usable


# --------------------------------------------------------------------------- link monitor


def sc_packet(seq: int, t: float) -> bytes:
    return encode(Frame("v", SPACECRAFT.schema_id, seq, t, {"value": 0.0}))


@given(st.integers(0, 0xFFFF), st.integers(1, 50))
@example(0xFFFF, 5)
def test_sequence_wraparound_is_continuous(start, n):
    link = LinkMonitor("v")
    assert all(link.receive(sc_packet(start + i, i * 0.1))[1].ok for i in range(n))


@given(st.lists(st.tuples(st.integers(0, 0xFFFF), any_float), min_size=1, max_size=40))
def test_link_monitor_matches_its_specification(stream):
    link, last_seq, last_t = LinkMonitor("v"), None, None
    for seq, t in stream:
        _, l0 = link.receive(sc_packet(seq, t))
        assert l0.seq_ok == (last_seq is None or seq == (last_seq + 1) % 65536)
        assert l0.time_ok == (math.isfinite(t) and (last_t is None or t > last_t))
        assert l0.ok == (not l0.reasons)
        last_seq = seq
        last_t = t if math.isfinite(t) else last_t


# --------------------------------------------------------------------------- scores


@given(any_float, any_float)
def test_scores_are_always_usable(a, b):
    s = combine(soft_ratio(a), soft_ratio(b))
    assert 0.0 <= s <= 1.0
    assert s >= max(soft_ratio(a), soft_ratio(b)) - 1e-12


@given(st.lists(st.floats(0, 1), max_size=80))
def test_alert_state_raises_only_on_k_of_n(scores):
    cfg = AlertConfig(tau=0.5, k=3, n=5, clear_frames=5, warmup=0)
    state, active = AlertState(cfg), False
    for i, s in enumerate(scores):
        was, active = active, state.update(s)
        if active and not was:
            assert sum(x > cfg.tau for x in scores[max(0, i - 4):i + 1]) >= 3
        if was and not active:
            assert all(x < 0.8 * cfg.tau for x in scores[i - 4:i + 1])


# --------------------------------------------------------------------------- detectors

TRACK_T, TRACK_X = falcon9_track(noise=1.0)

corruption = st.one_of(
    st.tuples(st.just("value"), st.integers(0, 7), st.sampled_from([math.nan, math.inf, -math.inf, 3e38, -3e38, 0.0])),
    st.tuples(st.just("t"), st.just(0), any_float),
    st.tuples(st.just("dt"), st.just(0), st.floats(-20, 20)),
    st.tuples(st.just("crc"), st.just(0), st.just(0.0)),
)
# A stream is a list of stretches: (length, period, corruption), where every `period`-th frame is corrupted.
stretches = st.lists(st.tuples(st.integers(1, 60), st.integers(1, 4), st.none() | corruption), min_size=1, max_size=6)


def build_stream(plan, lead=30):
    out, i = [], 0
    for length, period, bad in [(lead, 1, None), *plan]:
        for j in range(length):
            k = i % len(TRACK_T)
            frame = Frame("v", FALCON9.schema_id, i & 0xFFFF, i * 0.1, dict(zip(FALCON9.channels, TRACK_X[k].tolist())))
            l0 = L0Result()
            if bad and j % period == 0:
                kind, channel, value = bad
                if kind == "value":
                    frame.channels[FALCON9.channels[channel]] = value
                elif kind == "t":
                    frame.t = value
                elif kind == "dt":
                    frame.t += value
                else:
                    l0 = L0Result(crc_ok=False, reasons=["CRC mismatch"])
            out.append((frame, l0))
            i += 1
    return out


def l1_only():
    config = L1Config("falcon9", {r.name: r.default_threshold for r in FALCON9_RULES}, {})
    return BaseDetector(FALCON9, l1_config=config, l2=None, alert=AlertConfig(tau=0.5))


def check_never_silent(det, stream):
    unscored: list[bool] = []
    for frame, l0 in stream:
        v = det.update(frame, l0)
        unscored.append(not v.scored)
        assert math.isfinite(v.score) and 0.0 <= v.score <= 1.0
        assert v.scored or v.score == 0.0
        assert v.scored or v.explanation
        assert not v.alert or v.explanation
        if sum(unscored[-UNSCORABLE_N:]) >= UNSCORABLE_K:
            assert v.alert, "the detector can't score this stream and says nothing"


@given(stretches)
def test_detector_is_never_silent_while_it_cannot_score(plan):
    check_never_silent(l1_only(), build_stream(plan))


_DETECTORS: dict = {}


@pytest.mark.parametrize("name", ["base", "hardened"])
@settings(max_examples=max(15, settings.default.max_examples // 10))   # these run the ONNX models
@given(plan=stretches)
def test_shipped_detectors_are_never_silent_while_they_cannot_score(name, plan):
    det = _DETECTORS.setdefault(name, make_detector(name, FALCON9))      # loading the models per example is slow
    det.reset()
    check_never_silent(det, build_stream(plan, lead=45))




@given(st.sampled_from([QUAD, SPACECRAFT]), st.lists(st.tuples(st.integers(0, 17), any_float, any_float), max_size=60))
def test_other_schemas_survive_anything(schema, updates):
    det = _DETECTORS.setdefault(schema.name, make_detector("base", schema))
    det.reset()
    stream = []
    for i, (channel, value, t) in enumerate(updates):
        channels = {c: 0.01 * (i % 7) for c in schema.channels}
        channels[schema.channels[channel % len(schema.channels)]] = value
        stream.append((Frame("v", schema.schema_id, i, t if i % 3 == 0 else i * 0.05, channels), L0Result()))
    check_never_silent(det, stream)


@given(stretches, st.sampled_from([math.nan, math.inf, -math.inf]), st.integers(0, 7))
def test_sustained_unscorable_frames_alert_whatever_came_before(plan, bad, channel):
    """The key property: CRC-valid, every L0 check passing, and unscorable."""
    det = l1_only()
    stream = build_stream([*plan, (UNSCORABLE_K, 1, ("value", channel, bad))])
    last = [det.update(f, l0) for f, l0 in stream][-1]
    assert last.l0.ok and not last.scored and last.alert


@given(st.lists(st.floats(-1e7, 1e7), min_size=1, max_size=200))
def test_guard_clock_only_moves_backwards_through_a_latched_resync(times):
    guard, last = StreamGuard(("value",)), None
    for t in times:
        if not guard.admit(t, (0.0,), L0Result()):
            if last is not None and not 0.0 < t - last <= 5.0:
                assert guard.resynced and guard.alerting
            last = t


@given(st.floats(-1e8, 1e8), st.floats(0.01, 5.0), st.integers(1, 30))
def test_any_steady_new_timeline_is_followed_but_stays_flagged(offset, dt, lead):
    assume(abs(offset) > 10.0)
    guard = StreamGuard(("value",))
    for i in range(lead):
        guard.admit(i * 0.1, (0.0,), L0Result())
    start = lead * 0.1 + offset
    assume(not 0.0 < start - (lead - 1) * 0.1 <= 5.0)
    frames_needed = max(20, math.ceil(10.0 / dt) + 1) + 2
    reasons = [guard.admit(start + i * dt, (0.0,), L0Result()) for i in range(min(frames_needed, 1200))]
    caught_up = offset < 0 and start + len(reasons) * dt > (lead - 1) * 0.1
    assert caught_up or (reasons[-1] == "" and guard.alerting)
