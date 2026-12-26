# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-CUT performance octave (PLAN.md "Key layout", phase 1): MIDI clock
follower and the mapping from the acting keys to the capture block's
controls.

    key  kind      action
    C    rate      stutter 1/4      slice = 1 beat
    C#   rate      stutter 1/8      1/2 beat
    D    rate      stutter 1/16     1/4 beat
    D#   rate      stutter 1/32     1/8 beat
    E    modifier  reverse          mode = REVERSE
    F    modifier  half speed       speed = 128 (octave down)
    G    modifier  double speed     speed = 512 (octave up)
    F# G# A A# B   phase 2 / 3 (not built: no action)

Rules (user, 2026-12-26):

- Any of C .. G acting engages the capture; release of the last one returns
  to the live signal (the block crossfades).
- Several rate keys: the last one pressed wins; when it is released while
  others still act, the shortest of those takes over. A modifier without a
  rate key uses a slice of 1 beat.
- F and G together: the last one pressed wins (same fallback).
- A change of slice (rate key pressed, the selected rate changing, reverse on
  / off) while engaged is a retrigger: a fresh slice ending now. Speed is
  live: no retrigger.

``beat`` = samples per quarter note: from the MIDI clock while it runs
(samples over the last 24 ticks; 24 x the last tick during the first
quarter), else the menu's free tempo (``free_beat``).

``CutKeys`` updates once per audio frame (``tick``), so every channel of a
frame sees the same controls; ``CutKeysModel`` is its bit-exact reference.
"""

from amaranth import *
from amaranth.lib import stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.midi.types import Status

from top.tq_cut.capture import REVERSE, STUTTER

CLOCK_TIMEOUT = 48000          # samples without a clock tick -> free running
PERIOD_BITS = 16               # samples per clock tick (>= 1.3 BPM ... fine)
LEN_BITS = 20
LEN_MAX = (1 << LEN_BITS) - 1

KEY_REVERSE, KEY_HALF, KEY_DOUBLE = 4, 5, 7
RATE_MASK = 0x00F               # C .. D#
ACT_MASK = 0x0BF                # C .. F, G
SPEED_1X, SPEED_HALF, SPEED_DOUBLE = 256, 128, 512


class PerfClock(wiring.Component):
    """MIDI clock follower (from ``top/tq_vx/perf.py``, plus the beat
    average). ``tick`` strobes once per audio sample; ``rt`` the MIDI realtime
    messages. ``period`` = samples between the last two clock ticks, ``valid``
    while clock is running. ``stb`` pulses for one cycle when ``period`` holds
    a new measurement (the cycle after the tick).

    ``beat`` = samples over the last 24 ticks (one quarter note), measured
    once per 24 ticks; ``beat_valid`` once the first full quarter is counted
    since the clock (re)started. Summing 24 ticks instead of 24 x the last
    tick cuts the tick jitter of a MIDI clock (about 0.2 ms from a computer)
    from 24 x to 1 x (lab, 2026-12-26: 24 x the last tick put held loops up
    to 1.2 % off the tempo). A sample tick in the same cycle as a clock
    message is not counted (as for ``period``)."""

    rt: In(stream.Signature(Status.RT))
    tick: In(1)
    period: Out(unsigned(PERIOD_BITS))
    valid: Out(1)
    stb: Out(1)
    beat: Out(unsigned(LEN_BITS))
    beat_valid: Out(1)

    def elaborate(self, platform):
        m = Module()
        count = Signal(range(CLOCK_TIMEOUT + 1))
        seen = Signal(range(3))
        bcount = Signal(LEN_BITS)       # samples since the last 24-tick mark
        nt = Signal(range(24))          # clock ticks since that mark
        bvalid = Signal()
        m.d.comb += [self.rt.ready.eq(1), self.valid.eq((seen == 2) & (count < CLOCK_TIMEOUT)),
                     self.beat_valid.eq(bvalid & self.valid)]
        m.d.sync += self.stb.eq(0)
        with m.If(self.rt.valid & (self.rt.payload == Status.RT.CLOCK)):
            with m.If(seen != 0):
                m.d.sync += [self.period.eq(count), self.stb.eq(1)]
                with m.If(nt == 23):
                    m.d.sync += [self.beat.eq(bcount), bvalid.eq(1), bcount.eq(0), nt.eq(0)]
                with m.Else():
                    m.d.sync += nt.eq(nt + 1)
            with m.Else():
                m.d.sync += [bcount.eq(0), nt.eq(0), bvalid.eq(0)]
            m.d.sync += [count.eq(0), seen.eq(Mux(seen == 2, 2, seen + 1))]
        with m.Elif(self.tick & (count != CLOCK_TIMEOUT)):
            m.d.sync += count.eq(count + 1)
            with m.If(bcount != LEN_MAX):
                m.d.sync += bcount.eq(bcount + 1)
        with m.If(self.tick & (count == CLOCK_TIMEOUT - 1)):
            m.d.sync += [seen.eq(0), bvalid.eq(0)]
        return m


def beat_model(period, valid, free_beat, beat=0, beat_valid=0):
    """``CutCore``'s beat: the 24-tick sum once counted, 24 x the last tick
    before that, the free tempo without clock."""
    if valid:
        return beat if beat_valid else min(24 * period, LEN_MAX)
    return min(free_beat, LEN_MAX)


def _highest(bits, n):
    """Index of the highest set bit among the low ``n`` (None if none)."""
    for k in reversed(range(n)):
        if bits >> k & 1:
            return k
    return None


class CutKeysModel:
    """Reference of ``CutKeys``: ``step(keys, beat)`` per frame -> dict of the
    capture controls (active, retrig, mode, length, speed)."""

    def __init__(self):
        self.prev = 0
        self.rate = 0           # selected rate key 0 .. 3
        self.dbl = 0            # selected speed key: 0 F (half), 1 G (double)
        self.was_active = 0
        self.code = (STUTTER, 4)

    def step(self, keys, beat):
        rise = keys & ~self.prev
        self.prev = keys
        rates = keys & RATE_MASK
        if rise & RATE_MASK:
            self.rate = _highest(rise & RATE_MASK, 4)
        elif rates and not rates >> self.rate & 1:
            self.rate = _highest(rates, 4)
        half, dbl = keys >> KEY_HALF & 1, keys >> KEY_DOUBLE & 1
        if rise >> KEY_DOUBLE & 1:
            self.dbl = 1
        elif rise >> KEY_HALF & 1:
            self.dbl = 0
        elif self.dbl and not dbl and half:
            self.dbl = 0
        elif not self.dbl and not half and dbl:
            self.dbl = 1
        active = int(keys & ACT_MASK != 0)
        mode = REVERSE if keys >> KEY_REVERSE & 1 else STUTTER
        code = (mode, self.rate if rates else 4)
        retrig = int(active and self.was_active and (code != self.code or rise & RATE_MASK != 0))
        self.was_active, self.code = active, code
        length = beat >> self.rate if rates else beat
        speed = (SPEED_DOUBLE if self.dbl else SPEED_HALF) if (half or dbl) else SPEED_1X
        return dict(active=active, retrig=retrig, mode=mode, length=length, speed=speed)


class CutKeys(wiring.Component):
    """Acting keys -> capture controls; see module docstring. Outputs are
    registers, updated on ``tick``."""

    tick: In(1)
    keys: In(unsigned(12))
    beat: In(unsigned(LEN_BITS))
    active: Out(1)
    retrig: Out(1)
    mode: Out(1)
    length: Out(unsigned(LEN_BITS))
    speed: Out(unsigned(11), init=SPEED_1X)

    def elaborate(self, platform):
        m = Module()
        prev = Signal(12)
        rate = Signal(2)
        dbl = Signal()
        was_active = Signal()
        code_mode = Signal()
        code_len = Signal(3, init=4)

        keys = self.keys
        rise = Signal(12)
        m.d.comb += rise.eq(keys & ~prev)
        rates = Signal(4)
        m.d.comb += rates.eq(keys[:4])

        def highest(bits):
            out = Signal(2, name="hi_bit")
            for k in range(4):           # later (higher) bits win
                with m.If(bits[k]):
                    m.d.comb += out.eq(k)
            return out

        rate_n = Signal(2)
        m.d.comb += rate_n.eq(rate)
        hi_rise, hi_held = highest(rise[:4]), highest(rates)
        with m.If(rise[:4] != 0):
            m.d.comb += rate_n.eq(hi_rise)
        with m.Elif((rates != 0) & ~rates.bit_select(rate, 1)):
            m.d.comb += rate_n.eq(hi_held)

        half, dbl_k = keys[KEY_HALF], keys[KEY_DOUBLE]
        dbl_n = Signal()
        m.d.comb += dbl_n.eq(dbl)
        with m.If(rise[KEY_DOUBLE]):
            m.d.comb += dbl_n.eq(1)
        with m.Elif(rise[KEY_HALF]):
            m.d.comb += dbl_n.eq(0)
        with m.Elif(dbl & ~dbl_k & half):
            m.d.comb += dbl_n.eq(0)
        with m.Elif(~dbl & ~half & dbl_k):
            m.d.comb += dbl_n.eq(1)

        active = Signal()
        m.d.comb += active.eq((keys & ACT_MASK) != 0)
        mode = Signal()
        m.d.comb += mode.eq(keys[KEY_REVERSE])
        clen = Signal(3)
        m.d.comb += clen.eq(Mux(rates != 0, rate_n, 4))
        retrig = Signal()
        m.d.comb += retrig.eq(active & was_active &
                              ((mode != code_mode) | (clen != code_len) | (rise[:4] != 0)))

        with m.If(self.tick):
            m.d.sync += [
                prev.eq(keys), rate.eq(rate_n), dbl.eq(dbl_n),
                was_active.eq(active), code_mode.eq(mode), code_len.eq(clen),
                self.active.eq(active), self.retrig.eq(retrig), self.mode.eq(mode),
                self.length.eq(Mux(rates != 0, self.beat >> rate_n, self.beat)),
                self.speed.eq(Mux(half | dbl_k, Mux(dbl_n, SPEED_DOUBLE, SPEED_HALF), SPEED_1X)),
            ]
        return m
