# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-CUT performance keys (PLAN.md "Key layout"), two octaves (user,
2026-12-27): MIDI clock follower and the mapping from the acting keys to the
capture block's controls. Key bit = note - 12 * fx_octave (0 .. 23).

    lower octave: rates (slice length; white straight, black triplets)
    C   1 bar   (4 beats)     C#  1/2T  (4/3 beat)
    D   1/2     (2 beats)     D#  1/4T  (2/3 beat)
    E   1/4     (1 beat)
    F   1/8     (1/2 beat)    F#  1/8T  (1/3 beat)
    G   1/16    (1/4 beat)    G#  1/16T (1/6 beat)
    A   1/32    (1/8 beat)    A#  1/32T (1/12 beat)
    B   1/64    (1/16 beat)

    upper octave: modifiers (stack with a rate key) and effects
    C   reverse               mode = REVERSE
    D   half speed            speed = 128 (octave down)
    E   double speed          speed = 512 (octave up)
    F   freeze                mode = FREEZE (85 ms grain; rates, modifiers ignored)
    G   tape stop             mode = TAPE: stops over the slice length
                              (1 beat without a rate key), spins up on release
    A   beat repeat           repeat: random slices of the last bar, 1/16
                              without a rate key; reverse / half / double stack
    B   granular smear        smear: 4 grains per channel from the last beat,
                              1/32 grains without a rate key (the rate key
                              sets the grain); reverse / half / double stack
    black keys: free

Rules (user, 2026-12-26):

- Any rate key or modifier acting engages the capture; release of the last
  one returns to the live signal (the block crossfades).
- Several rate keys: the last one pressed wins; when it is released while
  others still act, the shortest of those takes over. A modifier without a
  rate key uses a slice of 1 beat.
- Half and double together: the last one pressed wins (same fallback).
- Several effects (freeze, tape stop, beat repeat, smear): the last one
  pressed wins; when it is released while others still act, the highest of
  those (smear over repeat over tape stop over freeze) takes over. An effect overrides reverse for
  freeze and tape stop (phase 2, user 2026-12-27).
- A change of slice (rate key pressed, the selected rate changing, reverse on
  / off) while engaged is a retrigger: a fresh slice ending now. Speed is
  live: no retrigger.

``beat`` = samples per quarter note: from the MIDI clock while it runs
(samples over the last 24 ticks; 24 x the last tick during the first
quarter), else the menu's free tempo (``free_beat``). Triplet lengths use
``third = beat * 21846 >> 16`` (beat / 3, +-1 sample). Lengths beyond the
capture buffer (1 bar below about 44 bpm) are clamped by the capture block.

``CutKeys`` updates once per audio frame (``tick``), so every channel of a
frame sees the same controls; ``CutKeysModel`` is its bit-exact reference.
"""

from amaranth import *
from amaranth.lib import stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.midi.types import Status

from top.tq_cut.capture import FREEZE, REVERSE, STUTTER, TAPE

CLOCK_TIMEOUT = 48000          # samples without a clock tick -> free running
PERIOD_BITS = 16               # samples per clock tick (>= 1.3 BPM ... fine)
LEN_BITS = 20
LEN_MAX = (1 << LEN_BITS) - 1

N_KEYS = 24
KEY_REVERSE, KEY_HALF, KEY_DOUBLE = 12, 14, 16      # upper C, D, E
KEY_FREEZE, KEY_TAPE, KEY_REPEAT = 17, 19, 21       # upper F, G, A
KEY_SMEAR = 23                                      # upper B
FX_KEYS = (KEY_FREEZE, KEY_TAPE, KEY_REPEAT, KEY_SMEAR)  # effect 1 .. 4 (0 = none)
RATE_MASK = 0xFFF                                   # lower octave
ACT_MASK = (RATE_MASK | 1 << KEY_REVERSE | 1 << KEY_HALF | 1 << KEY_DOUBLE
            | sum(1 << k for k in FX_KEYS))
FX_NONE, FX_FREEZE, FX_TAPE, FX_REPEAT, FX_SMEAR = 0, 1, 2, 3, 4
# rate keys, longest slice first (rank = index): C D C# E D# F F# G G# A A# B
RANK_KEYS = (0, 2, 1, 4, 3, 5, 6, 7, 8, 9, 10, 11)
# per rank: (triplet, shift): length = (third if triplet else beat) << / >> shift
RANK_LEN = ((0, 2), (0, 1), (1, 2), (0, 0), (1, 1), (0, -1),
            (1, 0), (0, -2), (1, -1), (0, -3), (1, -2), (0, -4))
THIRD_MUL = 21846                                   # beat / 3 = beat * 21846 >> 16
NO_RATE = 15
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


def ranked(keys):
    """Rate keys of ``keys`` as a bit mask in rank order (bit r = RANK_KEYS[r])."""
    return sum((keys >> k & 1) << r for r, k in enumerate(RANK_KEYS))


def rate_length(rank, beat):
    """Slice length of rate rank ``rank`` (0 = 1 bar .. 11 = 1/64)."""
    triplet, sh = RANK_LEN[rank]
    v = (beat * THIRD_MUL >> 16) if triplet else beat
    v = v << sh if sh >= 0 else v >> -sh
    return min(v, LEN_MAX)


class CutKeysModel:
    """Reference of ``CutKeys``: ``step(keys, beat)`` per frame -> dict of the
    capture controls (active, retrig, mode, repeat, smear, length, span, speed)."""

    def __init__(self):
        self.prev = 0
        self.rate = 0           # selected rate, as a rank 0 .. 11
        self.dbl = 0            # selected speed key: 0 half, 1 double
        self.fx = 0             # selected effect index 0 .. 3 (FX_KEYS)
        self.was_active = 0
        self.code = (STUTTER, 0, 0, NO_RATE)

    def step(self, keys, beat):
        rise = keys & ~self.prev
        self.prev = keys
        rates, rise_r = ranked(keys), ranked(rise)
        if rise_r:
            self.rate = _highest(rise_r, 12)
        elif rates and not rates >> self.rate & 1:
            self.rate = _highest(rates, 12)
        half, dbl = keys >> KEY_HALF & 1, keys >> KEY_DOUBLE & 1
        if rise >> KEY_DOUBLE & 1:
            self.dbl = 1
        elif rise >> KEY_HALF & 1:
            self.dbl = 0
        elif self.dbl and not dbl and half:
            self.dbl = 0
        elif not self.dbl and not half and dbl:
            self.dbl = 1
        fxs = sum((keys >> k & 1) << i for i, k in enumerate(FX_KEYS))
        fx_rise = sum((rise >> k & 1) << i for i, k in enumerate(FX_KEYS))
        if fx_rise:
            self.fx = _highest(fx_rise, 4)
        elif fxs and not fxs >> self.fx & 1:
            self.fx = _highest(fxs, 4)
        effect = self.fx + 1 if fxs else FX_NONE
        active = int(keys & ACT_MASK != 0)
        if effect == FX_FREEZE:
            mode = FREEZE
        elif effect == FX_TAPE:
            mode = TAPE
        else:
            mode = REVERSE if keys >> KEY_REVERSE & 1 else STUTTER
        repeat = int(effect == FX_REPEAT)
        smear = int(effect == FX_SMEAR)
        code = (mode, repeat, smear, self.rate if rates else NO_RATE)
        retrig = int(active and self.was_active and (code != self.code or rise_r != 0))
        self.was_active, self.code = active, code
        if rates:
            length = rate_length(self.rate, beat)
        elif repeat:
            length = beat >> 2
        elif smear:
            length = beat >> 3
        else:
            length = min(beat, LEN_MAX)
        speed = (SPEED_DOUBLE if self.dbl else SPEED_HALF) if (half or dbl) else SPEED_1X
        span = min(beat << 2, LEN_MAX)
        return dict(active=active, retrig=retrig, mode=mode, repeat=repeat, smear=smear,
                    length=length, span=span, speed=speed)


class CutKeys(wiring.Component):
    """Acting keys -> capture controls; see module docstring. Outputs are
    registers, updated on ``tick``. ``third`` (beat / 3) is registered from
    ``beat`` every cycle: the beat changes far slower than a frame."""

    tick: In(1)
    keys: In(unsigned(N_KEYS))
    beat: In(unsigned(LEN_BITS))
    active: Out(1)
    retrig: Out(1)
    mode: Out(2)
    repeat: Out(1)
    smear: Out(1)
    length: Out(unsigned(LEN_BITS))
    span: Out(unsigned(LEN_BITS))
    speed: Out(unsigned(11), init=SPEED_1X)

    def elaborate(self, platform):
        m = Module()
        prev = Signal(N_KEYS)
        rate = Signal(4)
        dbl = Signal()
        fx = Signal(2)
        was_active = Signal()
        code_mode = Signal(2)
        code_rep = Signal()
        code_smear = Signal()
        code_len = Signal(4, init=NO_RATE)
        third = Signal(LEN_BITS)
        m.d.sync += third.eq((self.beat * THIRD_MUL) >> 16)

        keys = self.keys
        rise = Signal(N_KEYS)
        m.d.comb += rise.eq(keys & ~prev)
        rates, rise_r = Signal(12), Signal(12)
        m.d.comb += [rates.eq(Cat(keys[k] for k in RANK_KEYS)),
                     rise_r.eq(Cat(rise[k] for k in RANK_KEYS))]

        def highest(bits):
            out = Signal(4, name="hi_bit")
            for k in range(12):          # later (higher) bits win
                with m.If(bits[k]):
                    m.d.comb += out.eq(k)
            return out

        rate_n = Signal(4)
        m.d.comb += rate_n.eq(rate)
        hi_rise, hi_held = highest(rise_r), highest(rates)
        with m.If(rise_r != 0):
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

        fxs, fx_rise = Signal(len(FX_KEYS)), Signal(len(FX_KEYS))
        m.d.comb += [fxs.eq(Cat(keys[k] for k in FX_KEYS)), fx_rise.eq(Cat(rise[k] for k in FX_KEYS))]

        def highest3(bits):
            out = Signal(2, name="hi_fx")
            for k in range(len(FX_KEYS)):
                with m.If(bits[k]):
                    m.d.comb += out.eq(k)
            return out

        fx_n = Signal(2)
        m.d.comb += fx_n.eq(fx)
        with m.If(fx_rise != 0):
            m.d.comb += fx_n.eq(highest3(fx_rise))
        with m.Elif((fxs != 0) & ~fxs.bit_select(fx, 1)):
            m.d.comb += fx_n.eq(highest3(fxs))
        effect = Signal(3)
        m.d.comb += effect.eq(Mux(fxs != 0, fx_n + 1, FX_NONE))

        active = Signal()
        m.d.comb += active.eq((keys & ACT_MASK) != 0)
        mode = Signal(2)
        with m.If(effect == FX_FREEZE):
            m.d.comb += mode.eq(FREEZE)
        with m.Elif(effect == FX_TAPE):
            m.d.comb += mode.eq(TAPE)
        with m.Else():
            m.d.comb += mode.eq(Mux(keys[KEY_REVERSE], REVERSE, STUTTER))
        repeat = Signal()
        m.d.comb += repeat.eq(effect == FX_REPEAT)
        smear = Signal()
        m.d.comb += smear.eq(effect == FX_SMEAR)
        clen = Signal(4)
        m.d.comb += clen.eq(Mux(rates != 0, rate_n, NO_RATE))
        retrig = Signal()
        m.d.comb += retrig.eq(active & was_active &
                              ((mode != code_mode) | (repeat != code_rep) | (smear != code_smear)
                               | (clen != code_len)
                               | (rise_r != 0)))

        # slice length of the selected rate (saturated to LEN_BITS)
        wide = Signal(LEN_BITS + 2)
        with m.Switch(rate_n):
            for r, (triplet, sh) in enumerate(RANK_LEN):
                with m.Case(r):
                    v = third if triplet else self.beat
                    m.d.comb += wide.eq(v << sh if sh >= 0 else v >> -sh)
        rlen = Signal(LEN_BITS)
        m.d.comb += rlen.eq(Mux(wide > LEN_MAX, LEN_MAX, wide))

        span = Signal(LEN_BITS + 2)
        m.d.comb += span.eq(self.beat << 2)

        with m.If(self.tick):
            m.d.sync += [
                prev.eq(keys), rate.eq(rate_n), dbl.eq(dbl_n), fx.eq(fx_n),
                was_active.eq(active), code_mode.eq(mode), code_rep.eq(repeat),
                code_smear.eq(smear), code_len.eq(clen),
                self.active.eq(active), self.retrig.eq(retrig), self.mode.eq(mode),
                self.repeat.eq(repeat), self.smear.eq(smear),
                self.length.eq(Mux(rates != 0, rlen,
                                   Mux(repeat, self.beat >> 2, Mux(smear, self.beat >> 3, self.beat)))),
                self.span.eq(Mux(span > LEN_MAX, LEN_MAX, span)),
                self.speed.eq(Mux(half | dbl_k, Mux(dbl_n, SPEED_DOUBLE, SPEED_HALF), SPEED_1X)),
            ]
        return m
