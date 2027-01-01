"""CCSDS-inspired binary telemetry frame with CRC-16/CCITT-FALSE.

Layout (big-endian):
    sync      4B  0x1ACFFC1D (CCSDS attached sync marker)
    version   1B
    schema_id 1B
    vid_hash  2B  CRC-16 of the vehicle_id string (APID stand-in)
    seq       2B  uint16, wraps
    t         8B  float64 mission time
    n         1B  channel count
    values    4B*n float32 in schema channel order
    crc       2B  CRC-16/CCITT-FALSE over everything before it

The CRC proves the bytes weren't corrupted in transit. It says nothing about whether they are true.

Version 2 (optional, off unless a key is configured) puts two fields between the values and the CRC:
    counter   8B  uint64, strictly increasing for the life of the key (replay protection)
    tag       16B HMAC-SHA256 over the vehicle_id and everything before the tag, truncated to 128 bits

The tag proves the frame came from a holder of the key, which stops a man in the middle who doesn't have it. It doesn't
prove the values are true either: a compromised sender signs its lies, and only the detector can catch those.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import struct
import time

import numpy as np

from vbw.schema import SCHEMAS, Frame, L0Result

SYNC = 0x1ACFFC1D
VERSION = 1
AUTH_VERSION = 2
COUNTER_SIZE, TAG_SIZE = 8, 16
MIN_KEY_BYTES = 16
KEY_ENV = "VBW_LINK_KEY"
_HEADER = struct.Struct(">IBBHHdB")


class DecodeError(ValueError):
    pass


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF), as used by CCSDS TM frames."""
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def vehicle_hash(vehicle_id: str) -> int:
    return crc16_ccitt(vehicle_id.encode())


def _pack_values(values: list[float]) -> bytes:
    """Big-endian float32s. Values beyond float32's range become ±inf, as IEEE narrowing (and the C++ encoder) does;
    struct raises OverflowError instead, which let one absurd value crash the sender."""
    try:
        return struct.pack(f">{len(values)}f", *values)
    except OverflowError:
        with np.errstate(over="ignore"):
            return np.array(values, dtype=np.float64).astype(">f4").tobytes()


def _body(frame: Frame, version: int) -> bytes:
    schema = SCHEMAS[frame.schema_id]
    values = [float(frame.channels[c]) for c in schema.channels]
    return _HEADER.pack(
        SYNC, version, frame.schema_id, vehicle_hash(frame.vehicle_id),
        frame.seq & 0xFFFF, frame.t, len(values),
    ) + _pack_values(values)


def _with_crc(body: bytes) -> bytes:
    return body + struct.pack(">H", crc16_ccitt(body))


def encode(frame: Frame) -> bytes:
    """Version 1 frame: no authentication."""
    return _with_crc(_body(frame, VERSION))


def _tag(key: bytes, vehicle_id: str, signed: bytes) -> bytes:
    # The whole vehicle id goes in, not just its 16-bit hash from the header: two ids can share a hash.
    vid = vehicle_id.encode()
    message = b"vbw-frame-v2" + struct.pack(">I", len(vid)) + vid + signed
    return hmac.new(key, message, hashlib.sha256).digest()[:TAG_SIZE]


class FrameSigner:
    """Sender side of version 2. One signer per key and vehicle; the counter must never repeat or go back."""

    def __init__(self, key: bytes, counter: int | None = None):
        """counter defaults to the wall clock in ns, so a restarted sender continues above its previous frames (as long
        as its clock isn't set back)."""
        self._key = key
        self._counter = time.time_ns() if counter is None else counter

    def encode(self, frame: Frame) -> bytes:
        self._counter += 1
        signed = _body(frame, AUTH_VERSION) + struct.pack(">Q", self._counter)
        return _with_crc(signed + _tag(self._key, frame.vehicle_id, signed))


def rewrite(packet: bytes, frame: Frame) -> bytes:
    """What a man in the middle without the key can do: put `frame` in the packet and fix the CRC.

    In version 1 that is a perfect forgery. In version 2 the old tag no longer matches."""
    version = packet[4]
    body = _body(frame, version)
    return _with_crc(body + packet[len(body):-2])


def link_key_from_env(env: dict[str, str] | None = None) -> bytes | None:
    """The link key from VBW_LINK_KEY (hex), or None if it is unset. Errors never include the value."""
    text = (os.environ if env is None else env).get(KEY_ENV, "").strip()
    if not text:
        return None
    try:
        key = bytes.fromhex(text)
    except ValueError:
        raise ValueError(f"{KEY_ENV} must be hex, e.g. from: openssl rand -hex 32") from None
    if len(key) < MIN_KEY_BYTES:
        raise ValueError(f"{KEY_ENV} must be at least {MIN_KEY_BYTES} bytes ({2 * MIN_KEY_BYTES} hex digits)")
    return key


def decode(packet: bytes, vehicle_id: str, key: bytes | None = None) -> tuple[Frame, L0Result]:
    """Decode a packet expected from vehicle_id. Raises DecodeError only if it is structurally unparseable; integrity
    failures (bad sync/CRC, another vehicle's frame, failed authentication) are reported in L0Result instead.

    With a key, every frame must carry a valid tag: an unauthenticated version 1 frame fails, or stripping the tag would
    be the way around it. Without one, a version 2 frame is readable and its auth_ok stays None (not checked).
    """
    if len(packet) < _HEADER.size + 2:
        raise DecodeError(f"packet too short: {len(packet)} bytes")
    sync, version, schema_id, vid_hash, seq, t, n = _HEADER.unpack_from(packet)
    schema = SCHEMAS.get(schema_id)
    if schema is None or n != len(schema.channels):
        raise DecodeError(f"unknown schema {schema_id} with {n} channels")
    signed_len = _HEADER.size + 4 * n + (COUNTER_SIZE if version == AUTH_VERSION else 0)
    expected_len = signed_len + (TAG_SIZE if version == AUTH_VERSION else 0) + 2
    if len(packet) != expected_len:
        raise DecodeError(f"length {len(packet)} != {expected_len}")

    values = struct.unpack_from(f">{n}f", packet, _HEADER.size)
    (crc,) = struct.unpack_from(">H", packet, expected_len - 2)

    l0 = L0Result()
    if sync != SYNC:
        l0.sync_ok = False
        l0.reasons.append(f"bad sync 0x{sync:08X}")
    if crc != crc16_ccitt(packet[:-2]):
        l0.crc_ok = False
        l0.reasons.append("CRC mismatch")
    elif version not in (VERSION, AUTH_VERSION):   # the sender meant it: not a flipped bit, a layout we don't know
        raise DecodeError(f"unsupported version {version}")
    elif vid_hash != vehicle_hash(vehicle_id):     # only meaningful if the header arrived intact
        l0.vehicle_ok = False
        l0.reasons.append(f"frame is from another vehicle (id hash 0x{vid_hash:04X})")

    if key is not None:
        if version != AUTH_VERSION:
            l0.auth_ok = False
            l0.reasons.append("frame is not authenticated")
        else:
            l0.auth_ok = hmac.compare_digest(packet[signed_len:-2], _tag(key, vehicle_id, packet[:signed_len]))
            if not l0.auth_ok:
                l0.reasons.append("authentication failed")

    frame = Frame(vehicle_id, schema_id, seq, t, dict(zip(schema.channels, map(float, values))))
    return frame, l0


class LinkMonitor:
    """Ground-side L0 checks that need state: sequence continuity, monotonic time and, with a key, replay."""

    def __init__(self, vehicle_id: str, key: bytes | None = None):
        self.vehicle_id = vehicle_id
        self._key = key
        self._last_counter = -1      # survives reset(): an earlier flight's frames must not become valid again
        self.reset()

    def reset(self) -> None:
        self._last_seq: int | None = None
        self._last_t: float | None = None

    def _check_replay(self, packet: bytes, l0: L0Result) -> None:
        (counter,) = struct.unpack_from(">Q", packet, len(packet) - 2 - TAG_SIZE - COUNTER_SIZE)
        if counter <= self._last_counter:
            l0.auth_ok = False
            l0.reasons.append("replayed frame")
        else:
            self._last_counter = counter

    def receive(self, packet: bytes) -> tuple[Frame, L0Result]:
        frame, l0 = decode(packet, self.vehicle_id, self._key)
        if l0.auth_ok and l0.usable:
            self._check_replay(packet, l0)
        if not l0.vehicle_ok or l0.auth_ok is False:
            return frame, l0                # not our vehicle's frame: it says nothing about our sequence or clock
        if self._last_seq is not None and frame.seq != (self._last_seq + 1) & 0xFFFF:
            l0.seq_ok = False
            l0.reasons.append(f"seq jump {self._last_seq}->{frame.seq}")
        self._last_seq = frame.seq
        if not math.isfinite(frame.t):
            l0.time_ok = False
            l0.reasons.append(f"time not finite ({frame.t})")
            return frame, l0                # not a time the next frame can be compared with
        if self._last_t is not None and frame.t <= self._last_t:
            l0.time_ok = False
            l0.reasons.append(f"time not monotonic {self._last_t:.3f}->{frame.t:.3f}")
        self._last_t = frame.t
        return frame, l0
