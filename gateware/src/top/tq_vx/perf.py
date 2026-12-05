# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Performance octave (phase 4, step 4): momentary actions while FX keys are
held (PLAN.md "Performance octave"), and the MIDI clock follower for synced
lengths.

Key -> action (draft layout; the per-key assignment / depth editor comes
later). Held keys override the menu value of the parameters listed; release
returns to the menu value. Several keys stack; for the same parameter the
higher key wins. Click-free switching comes from the blocks themselves (drive
mode duck + slews, mix slews, capture crossfades / seam windows, delay
freeze fades, vocoder freeze holds, gate chop edges).

    key  action                     overrides
    C    delay freeze               dly_freeze = 1
    C#   stutter 1/16               cap_active = 1, cap_mode = stutter, cap_length = 1/16
    D    stutter 1/32               cap_active = 1, cap_mode = stutter, cap_length = 1/32
    D#   reverse (one beat)         cap_active = 1, cap_mode = reverse, cap_length = 1/4
    E    distortion boost           drive_drive = x256 (+48 dB)
    F    bitcrush                   drive_mode = crush, drive_bits = 4, drive_decimate = 8
    F#   vocoder band freeze        voc_freeze = 1
    G    vocoder full wet           voc_dry_level = 0
    G#   (free: tape stop, deferred)
    A    (free: reverb freeze, deferred)
    A#   (free: filter sweep, not built)
    B    gate chop 1/16             gate_chop = 1, gate_chop_period = 1/16

Synced lengths: ``PerfClock`` counts samples between MIDI clock ticks (24 per
quarter note); 1/16 = 6 ticks. Without clock for over a second (or before the
first two ticks) the lengths fall back to the menu's ``cap_length`` /
``gate_chop_period`` (1/16) and half / four times that.
"""

from amaranth import *
from amaranth.lib import stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.midi.types import Status

from top.tq_vx.drive import CRUSH

STUTTER, REVERSE = 0, 1
CLOCK_TIMEOUT = 48000          # samples without a clock tick -> free running
PERIOD_BITS = 16               # samples per clock tick (>= 1.3 BPM ... fine)


class PerfClock(wiring.Component):
    """MIDI clock follower. ``tick`` strobes once per audio sample; ``rt`` the
    MIDI realtime messages. ``period`` = samples between the last two clock
    ticks, ``valid`` while clock is running."""

    rt: In(stream.Signature(Status.RT))
    tick: In(1)
    period: Out(unsigned(PERIOD_BITS))
    valid: Out(1)

    def elaborate(self, platform):
        m = Module()
        count = Signal(range(CLOCK_TIMEOUT + 1))
        seen = Signal(range(3))
        m.d.comb += [self.rt.ready.eq(1), self.valid.eq((seen == 2) & (count < CLOCK_TIMEOUT))]
        with m.If(self.rt.valid & (self.rt.payload == Status.RT.CLOCK)):
            with m.If(seen != 0):
                m.d.sync += self.period.eq(count)
            m.d.sync += [count.eq(0), seen.eq(Mux(seen == 2, 2, seen + 1))]
        with m.Elif(self.tick & (count != CLOCK_TIMEOUT)):
            m.d.sync += count.eq(count + 1)
        with m.If(self.tick & (count == CLOCK_TIMEOUT - 1)):
            m.d.sync += seen.eq(0)
        return m


S16_MAX = (1 << 17) - 1         # gate_chop_period width
S4_MAX = (1 << 20) - 1          # cap_length width (the capture clamps to its buffer)


def sync_lengths(m, period, valid, menu16):
    """{"s32", "s16", "s4"} in samples: from the clock (1/16 = 6 ticks), else
    from the menu 1/16 (``gate_chop_period``)."""
    p16 = Signal(unsigned(20), name="sync_p16")
    m.d.comb += p16.eq(Mux(valid, (period << 2) + (period << 1), menu16))
    s16 = Signal(unsigned(17), name="sync_s16")
    s4 = Signal(unsigned(20), name="sync_s4")
    m.d.comb += [s16.eq(Mux(p16 > S16_MAX, S16_MAX, p16)),
                 s4.eq(Mux(p16 > (S4_MAX >> 2), S4_MAX, p16 << 2))]
    return {"s32": s16 >> 1, "s16": s16, "s4": s4}


def sync_lengths_model(period, valid, menu16):
    p16 = 6 * period if valid else menu16
    s16 = min(p16, S16_MAX)
    return {"s32": s16 >> 1, "s16": s16, "s4": S4_MAX if p16 > (S4_MAX >> 2) else p16 << 2}


# key index (note % 12) -> list of (param name, value); value may be a callable
# taking the sync lengths dict
ACTIONS = {
    0: [("dly_freeze", 1)],
    1: [("cap_active", 1), ("cap_mode", STUTTER), ("cap_length", "s16")],
    2: [("cap_active", 1), ("cap_mode", STUTTER), ("cap_length", "s32")],
    3: [("cap_active", 1), ("cap_mode", REVERSE), ("cap_length", "s4")],
    4: [("drive_drive", 65535)],
    5: [("drive_mode", CRUSH), ("drive_bits", 4), ("drive_decimate", 8)],
    6: [("voc_freeze", 1)],
    7: [("voc_dry_level", 0)],
    11: [("gate_chop", 1), ("gate_chop_period", "s16")],
}


def overridden_params():
    return sorted({p for acts in ACTIONS.values() for p, _ in acts})


def apply_overrides(m, keys, base, lengths):
    """``base``: {param: menu value signal}; ``lengths``: {"s32", "s16", "s4"}.
    Returns {param: effective value} (comb). Higher keys win."""
    out = {}
    for p, sig in base.items():
        v = sig
        for k in sorted(ACTIONS):
            for name, val in ACTIONS[k]:
                if name == p:
                    val = lengths[val] if isinstance(val, str) else val
                    v = Mux(keys[k], val, v)
        eff = Signal.like(sig, name=f"eff_{p}")
        m.d.comb += eff.eq(v)
        out[p] = eff
    return out


def perf_model(keys, base, lengths):
    """Reference for ``apply_overrides`` (Python ints)."""
    out = dict(base)
    for k in sorted(ACTIONS):
        if keys >> k & 1:
            for name, val in ACTIONS[k]:
                if name in out:
                    out[name] = lengths[val] if isinstance(val, str) else val
    return out
