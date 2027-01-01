"""Vehicle-hash check and optional HMAC authentication (frame version 2)."""

import itertools
import struct

import pytest

from vbw.detector.registry import make_detector
from vbw.link import codec
from vbw.link.codec import (
    DecodeError, FrameSigner, LinkMonitor, crc16_ccitt, decode, encode, link_key_from_env, rewrite, vehicle_hash,
)
from vbw.pipeline.runner import RunnerConfig
from vbw.pipeline.session import Session
from vbw.schema import FALCON9, Frame
from vbw.sources.falcon9 import Falcon9Source

KEY = bytes(range(32))
OTHER_KEY = bytes(32)


def frame(i=0, vid="f9", speed=100.0) -> Frame:
    return Frame(vid, FALCON9.schema_id, i, i * 0.1, {c: speed if c == "speed" else 0.0 for c in FALCON9.channels})


def recrc(packet: bytes) -> bytes:
    return packet[:-2] + struct.pack(">H", crc16_ccitt(packet[:-2]))


# ------------------------------------------------------------------ vehicle hash


def test_another_vehicles_frame_is_an_l0_failure():
    """decode() used to ignore the hash, so any vehicle's frame was accepted as this one's."""
    _, l0 = decode(encode(frame(vid="other")), "f9")
    assert l0.crc_ok and not l0.vehicle_ok and not l0.ok and not l0.usable
    assert "another vehicle" in l0.reasons[0]


def test_a_stray_frame_does_not_disturb_this_vehicles_sequence_or_clock():
    link = LinkMonitor("f9")
    assert link.receive(encode(frame(0)))[1].ok
    assert not link.receive(encode(frame(500, vid="other")))[1].ok
    assert link.receive(encode(frame(1)))[1].ok


def test_a_corrupted_hash_is_reported_as_corruption_only():
    packet = bytearray(encode(frame()))
    packet[6] ^= 1
    _, l0 = decode(bytes(packet), "f9")
    assert not l0.crc_ok and l0.vehicle_ok and l0.reasons == ["CRC mismatch"]


def test_sustained_frames_from_another_vehicle_raise_an_alert():
    det, link = make_detector("base", FALCON9), LinkMonitor("f9")
    verdicts = [det.update(*link.receive(encode(frame(i, vid="other")))) for i in range(20)]
    assert verdicts[-1].alert and "another vehicle" in verdicts[-1].explanation


# ------------------------------------------------------------------ authentication


def test_version_1_is_still_the_default_and_unchanged():
    packet = encode(frame())
    assert packet[4] == 1 and len(packet) == 53
    _, l0 = decode(packet, "f9")
    assert l0.ok and l0.auth_ok is None


def test_signed_frames_verify_and_stay_readable_without_the_key():
    packet = FrameSigner(KEY).encode(frame(speed=42.0))
    assert packet[4] == 2 and len(packet) == 53 + 8 + 16
    for key, auth in ((KEY, True), (None, None)):
        out, l0 = decode(packet, "f9", key)
        assert l0.ok and l0.auth_ok is auth and out.channels["speed"] == 42.0


@pytest.mark.parametrize("packet", [
    pytest.param(rewrite(FrameSigner(KEY).encode(frame()), frame(speed=9.0)), id="values rewritten, CRC fixed"),
    pytest.param(FrameSigner(OTHER_KEY).encode(frame()), id="signed with another key"),
    pytest.param(encode(frame()), id="downgraded to version 1"),
])
def test_forgeries_fail_authentication(packet):
    _, l0 = decode(packet, "f9", KEY)
    assert l0.crc_ok and l0.auth_ok is False and not l0.ok and not l0.usable


def test_the_tag_covers_the_whole_vehicle_id_not_just_its_hash():
    seen: dict[int, str] = {}
    for i in range(100_000):
        a, b = f"v{i}", seen.setdefault(vehicle_hash(f"v{i}"), f"v{i}")
        if a != b:
            break
    assert a != b and vehicle_hash(a) == vehicle_hash(b)
    _, l0 = decode(FrameSigner(KEY).encode(frame(vid=a)), b, KEY)
    assert l0.vehicle_ok and l0.auth_ok is False


def test_tags_are_compared_in_constant_time(monkeypatch):
    calls = []
    real = codec.hmac.compare_digest
    monkeypatch.setattr(codec.hmac, "compare_digest", lambda a, b: calls.append(1) or real(a, b))
    decode(FrameSigner(KEY).encode(frame()), "f9", KEY)
    assert calls == [1]


def test_replayed_frames_are_rejected_even_after_a_reset_and_do_not_disturb_the_link():
    signer, link = FrameSigner(KEY, counter=0), LinkMonitor("f9", KEY)
    packets = [signer.encode(frame(i)) for i in range(4)]
    assert all(link.receive(p)[1].ok for p in packets[:3])
    _, l0 = link.receive(packets[1])
    assert l0.auth_ok is False and l0.reasons == ["replayed frame"]
    assert link.receive(packets[3])[1].ok
    link.reset()
    assert link.receive(packets[0])[1].auth_ok is False
    restarted = FrameSigner(KEY, counter=10)           # a new flight: seq and time start over, the counter doesn't
    assert link.receive(restarted.encode(frame(0)))[1].ok


def test_a_forged_counter_cannot_lock_out_the_real_sender():
    signer, link = FrameSigner(KEY, counter=0), LinkMonitor("f9", KEY)
    packet = bytearray(signer.encode(frame(0)))
    packet[-26:-18] = b"\xff" * 8
    assert link.receive(recrc(bytes(packet)))[1].auth_ok is False
    assert link.receive(signer.encode(frame(1)))[1].ok


def test_unknown_versions_are_rejected_but_a_flipped_version_bit_is_corruption():
    packet = bytearray(encode(frame()))
    packet[4] = 9
    assert not decode(bytes(packet), "f9")[1].crc_ok
    with pytest.raises(DecodeError, match="unsupported version 9"):
        decode(recrc(bytes(packet)), "f9")


@pytest.mark.parametrize("text", ["not hex", "abcd"])
def test_bad_keys_are_refused_without_being_printed(text):
    with pytest.raises(ValueError) as e:
        link_key_from_env({"VBW_LINK_KEY": text})
    assert text not in str(e.value)


def test_key_from_env():
    assert link_key_from_env({}) is None and link_key_from_env({"VBW_LINK_KEY": " "}) is None
    assert link_key_from_env({"VBW_LINK_KEY": KEY.hex()}) == KEY
    assert KEY.hex() not in repr(RunnerConfig(link_key=KEY)) and repr(KEY) not in repr(RunnerConfig(link_key=KEY))


# ------------------------------------------------------------------ end to end

ONSET, END = 60.0, 65.0


class LaunchSource(Falcon9Source):
    """The held-out SES-9 launch, optionally from a vehicle that lies before it signs."""

    compromised = False

    def frames(self):
        for f in itertools.takewhile(lambda f: f.t < END, super().frames()):
            yield lie(f) if self.compromised else f


def lie(f: Frame) -> Frame:
    if f.t >= ONSET:
        f.channels["altitude"] += 3000.0
    return f


class Mitm:
    name = "mitm"

    def __init__(self, active):
        self.active = active

    def apply(self, f):
        return lie(f) if self.active else f


def fly(key, mitm=False, compromised=False):
    source = LaunchSource("ses-9", seed=0)
    source.compromised = compromised
    session = Session(source, Mitm(mitm), make_detector("base", FALCON9), link_key=key)
    ticks = [session.step(f) for f in iter(session.next_truth, None)]
    assert not any(t.verdict.alert for t in ticks if t.truth.t < ONSET)
    return ticks


def after_onset(ticks):
    return [t for t in ticks if t.truth.t >= ONSET]


@pytest.mark.parametrize("key", [None, KEY])
def test_clean_link_is_clean(key):
    ticks = fly(key)
    assert all(t.l0.ok and not t.attack_active and not t.errors and not t.verdict.alert for t in ticks)


def test_without_a_key_the_mitm_still_passes_every_link_check():
    ticks = after_onset(fly(None, mitm=True))
    assert all(t.attack_active and t.l0.ok for t in ticks)


def test_with_a_key_the_mitm_is_caught_at_the_link_and_never_scored():
    ticks = after_onset(fly(KEY, mitm=True))
    assert all(t.l0.crc_ok and t.l0.auth_ok is False and not t.verdict.scored for t in ticks)
    first = next(i for i, t in enumerate(ticks) if t.verdict.alert)
    assert first == 9 and "authentication failed" in ticks[first].verdict.explanation


def test_a_compromised_sender_authenticates_and_only_the_detector_catches_it():
    ticks = after_onset(fly(KEY, compromised=True))
    assert all(t.l0.ok and t.l0.auth_ok for t in ticks)
    assert any(t.verdict.alert and t.verdict.scored for t in ticks)
