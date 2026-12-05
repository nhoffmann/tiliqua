# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Drive (PLAN.md "FX set" 2, phase 2): soft clip, hard clip, wavefold,
bitcrush / decimate, with dry/wet mix and output trim. Sample by sample,
0 samples added.

Per sample ``x`` (raw signed 16-bit), in this order:

1. Parameter slew: ``drive``, ``mix`` and ``trim`` follow their registers
   with a one-pole per sample (time constant ``2**SLEW_SHIFT`` = 64 samples,
   ``SLEW_FRAC`` extra fraction bits, steps rounded away from zero so the
   target is reached exactly). A ``mode`` change ducks: the trim slews to 0,
   the mode switches, the trim slews back (~15 ms each way, no click).
2. Pre-gain: ``v = (x * drive) >> 12`` (``drive`` Q4.12: 4096 = 1.0, max ~16);
   ``u = clamp(v)``.
3. Shape (``mode``):
   0 soft: cubic soft clip on ``u``: ``(3u - u**3) / 2`` (``u`` in -1..1;
     small-signal gain 1.5, flat at full scale)
   1 hard: ``u``
   2 fold: ``v`` folded back at +-full scale (triangle, period 4 FS)
   3 crush: ``u`` truncated to ``bits`` bits (1..16), held for ``decimate``
     samples (1..63)
4. Mix: ``z = x + ((wet - x) * mix) >> 15`` (``mix`` 32768 = all wet, 0 = dry).
5. Trim: ``y = clamp((z * trim) >> 14)`` (``trim`` Q2.14: 16384 = 1.0, max ~4).

All multiplies share one multiplier (sequential, ~10 clocks per sample).
``drive_model`` is the bit-exact Python reference, ``Drive`` the Amaranth
block (single ASQ stream), ``Drive4`` the 4-lane render wrapper (out0 = wet
out, out3 = dry in0).
"""

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

W = 16
LO, HI = -(1 << (W - 1)), (1 << (W - 1)) - 1

SOFT, HARD, FOLD, CRUSH = range(4)
MODES = ("soft", "hard", "fold", "crush")

DRIVE_BITS = 12         # drive: 1 << 12 = 1.0
MIX_BITS = 15           # mix: 1 << 15 = all wet
TRIM_BITS = 14          # trim: 1 << 14 = 1.0
SLEW_SHIFT = 6
SLEW_FRAC = 6

DEFAULTS = dict(mode=SOFT, drive=2 << DRIVE_BITS, mix=1 << MIX_BITS, trim=1 << TRIM_BITS,
                bits=8, decimate=1)
PARAMS = tuple(DEFAULTS)


def _clamp(v):
    return min(max(v, LO), HI)


def _slew(acc, target):
    """One slew step on ``acc`` (target << SLEW_FRAC units)."""
    diff = (target << SLEW_FRAC) - acc
    if diff > 0:
        return acc + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT)
    return acc + (diff >> SLEW_SHIFT)


def shape(mode, v, u, bits):
    """Wet sample before decimation (Python ints)."""
    if mode == SOFT:
        u2 = (u * u) >> 15
        u3 = (u2 * u) >> 15
        return _clamp((3 * u - u3) >> 1)
    if mode == HARD:
        return u
    if mode == FOLD:
        w = (v + 32768) & 0x1FFFF
        return _clamp(w - 32768 if w < 65536 else 98304 - w)
    b = min(max(bits, 1), 16)
    return u & ~((1 << (16 - b)) - 1)


class DriveModel:
    """Bit-exact reference with state, one ``step`` per sample."""

    def __init__(self, **params):
        # state starts at the gateware init values (DEFAULTS) and slews / ducks
        # to ``params`` like the block does
        self.p = dict(DEFAULTS, **params)
        self.mode = DEFAULTS["mode"]
        self.drive = DEFAULTS["drive"] << SLEW_FRAC
        self.mix = DEFAULTS["mix"] << SLEW_FRAC
        self.trim = DEFAULTS["trim"] << SLEW_FRAC
        self.held = 0
        self.cnt = 0

    def step(self, x, **params):
        p = self.p
        p.update(params)
        # 1. slew, mode duck
        self.drive = _slew(self.drive, p["drive"])
        self.mix = _slew(self.mix, min(p["mix"], 1 << MIX_BITS))
        switching = p["mode"] != self.mode
        self.trim = _slew(self.trim, 0 if switching else p["trim"])
        if switching and self.trim == 0:
            self.mode = p["mode"]
            self.held = self.cnt = 0
        drive, mix, trim = (self.drive >> SLEW_FRAC, self.mix >> SLEW_FRAC, self.trim >> SLEW_FRAC)
        # 2. pre-gain
        v = (x * drive) >> DRIVE_BITS
        u = _clamp(v)
        # 3. shape
        wet = shape(self.mode, v, u, p["bits"])
        if self.mode == CRUSH:
            if self.cnt == 0:
                self.held = wet
                self.cnt = max(p["decimate"], 1) - 1
            else:
                self.cnt -= 1
            wet = self.held
        # 4. mix, 5. trim
        z = x + (((wet - x) * mix) >> MIX_BITS)
        return _clamp((z * trim) >> TRIM_BITS)


def drive_model(x, **params):
    m = DriveModel(**params)
    return np.array([m.step(int(s)) for s in x], dtype=np.int64)


class Drive(wiring.Component):
    """Drive on one ASQ stream; see module docstring."""

    i: In(stream.Signature(ASQ))
    o: Out(stream.Signature(ASQ))

    mode: In(unsigned(2), init=DEFAULTS["mode"])
    drive: In(unsigned(16), init=DEFAULTS["drive"])
    mix: In(unsigned(16), init=DEFAULTS["mix"])
    trim: In(unsigned(16), init=DEFAULTS["trim"])
    bits: In(unsigned(5), init=DEFAULTS["bits"])
    decimate: In(unsigned(6), init=DEFAULTS["decimate"])

    def elaborate(self, platform):
        m = Module()

        def slewer(name, target, init):
            acc = Signal(unsigned(16 + SLEW_FRAC), init=init << SLEW_FRAC, name=f"{name}_acc")
            diff = Signal(signed(16 + SLEW_FRAC + 2), name=f"{name}_diff")
            nxt = Signal.like(acc, name=f"{name}_next")
            m.d.comb += [
                diff.eq((target << SLEW_FRAC) - acc),
                nxt.eq(acc + Mux(diff > 0, (diff + ((1 << SLEW_SHIFT) - 1)) >> SLEW_SHIFT,
                                 diff >> SLEW_SHIFT)),
            ]
            return acc, nxt

        mode = Signal(2, init=DEFAULTS["mode"])
        switching = Signal()
        m.d.comb += switching.eq(self.mode != mode)
        mix_t = Signal(unsigned(16))
        m.d.comb += mix_t.eq(Mux(self.mix > (1 << MIX_BITS), 1 << MIX_BITS, self.mix))
        drive_acc, drive_nxt = slewer("drive", self.drive, DEFAULTS["drive"])
        mix_acc, mix_nxt = slewer("mix", mix_t, DEFAULTS["mix"])
        trim_acc, trim_nxt = slewer("trim", Mux(switching, 0, self.trim), DEFAULTS["trim"])

        x = Signal(signed(W))
        v = Signal(signed(W + 5))
        u = Signal(signed(W))
        u2 = Signal(unsigned(W + 1))
        wet = Signal(signed(W))
        z = Signal(signed(W + 1))
        held = Signal(signed(W))
        cnt = Signal(unsigned(6))

        # shared multiplier
        mul_a = Signal(signed(18))
        mul_b = Signal(signed(18))
        prod = Signal(signed(36))
        m.d.comb += prod.eq(mul_a * mul_b)

        def clamp(sig, val):
            with m.If(val > HI):
                m.d.comb += sig.eq(HI)
            with m.Elif(val < LO):
                m.d.comb += sig.eq(LO)
            with m.Else():
                m.d.comb += sig.eq(val)

        v_next = Signal(signed(W + 5))
        m.d.comb += v_next.eq(prod >> DRIVE_BITS)
        u_c = Signal(signed(W))
        clamp(u_c, v)

        # shapes (comb on the registered v / u / u2 / prod)
        soft = Signal(signed(W))
        u3 = Signal(signed(W + 2))
        m.d.comb += u3.eq(prod >> 15)
        soft_raw = Signal(signed(W + 4))
        m.d.comb += soft_raw.eq((3 * u - u3) >> 1)
        clamp(soft, soft_raw)

        fold = Signal(signed(W))
        w = Signal(unsigned(17))
        m.d.comb += w.eq((v + 32768)[0:17])
        fold_raw = Signal(signed(W + 3))
        m.d.comb += fold_raw.eq(Mux(w < 65536, w - 32768, 98304 - w))
        clamp(fold, fold_raw)

        crush = Signal(signed(W))
        nbits = Signal(unsigned(5))
        m.d.comb += nbits.eq(Mux(self.bits < 1, 1, Mux(self.bits > 16, 16, self.bits)))
        sh = Signal(unsigned(5))
        mask = Signal(unsigned(16))
        m.d.comb += [sh.eq(16 - nbits), mask.eq((Const(1, unsigned(17)) << sh) - 1)]
        m.d.comb += crush.eq(u & ~mask)

        y = Signal(signed(W))
        y_raw = Signal(signed(W + 4))
        m.d.comb += y_raw.eq(prod >> TRIM_BITS)
        clamp(y, y_raw)

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += x.eq(self.i.payload.as_value())
                    m.next = "SLEW"
            with m.State("SLEW"):
                m.d.sync += [drive_acc.eq(drive_nxt), mix_acc.eq(mix_nxt), trim_acc.eq(trim_nxt)]
                with m.If(switching & (trim_nxt == 0)):
                    m.d.sync += [mode.eq(self.mode), held.eq(0), cnt.eq(0)]
                m.next = "PRE"
            with m.State("PRE"):
                m.d.comb += [mul_a.eq(x), mul_b.eq(drive_acc >> SLEW_FRAC)]
                m.d.sync += v.eq(v_next)
                m.next = "CLAMP"
            with m.State("CLAMP"):
                m.d.sync += u.eq(u_c)
                m.next = "SQ"
            with m.State("SQ"):
                m.d.comb += [mul_a.eq(u), mul_b.eq(u)]
                m.d.sync += u2.eq(prod >> 15)
                m.next = "SHAPE"
            with m.State("SHAPE"):
                m.d.comb += [mul_a.eq(u2), mul_b.eq(u)]      # u3 for soft
                with m.Switch(mode):
                    with m.Case(SOFT):
                        m.d.sync += wet.eq(soft)
                    with m.Case(HARD):
                        m.d.sync += wet.eq(u)
                    with m.Case(FOLD):
                        m.d.sync += wet.eq(fold)
                    with m.Case(CRUSH):
                        with m.If(cnt == 0):
                            m.d.sync += [
                                held.eq(crush),
                                wet.eq(crush),
                                cnt.eq(Mux(self.decimate < 1, 0, self.decimate - 1)),
                            ]
                        with m.Else():
                            m.d.sync += [wet.eq(held), cnt.eq(cnt - 1)]
                m.next = "MIX"
            with m.State("MIX"):
                m.d.comb += [mul_a.eq(wet - x), mul_b.eq(mix_acc >> SLEW_FRAC)]
                m.d.sync += z.eq(x + (prod >> MIX_BITS))
                m.next = "TRIM"
            with m.State("TRIM"):
                m.d.comb += [mul_a.eq(z), mul_b.eq(trim_acc >> SLEW_FRAC)]
                m.d.sync += self.o.payload.as_value().eq(y)
                m.next = "SEND"
            with m.State("SEND"):
                m.d.comb += self.o.valid.eq(1)
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m


class Drive4(wiring.Component):
    """4-lane wrapper for renders: out0 = drive(in0), out3 = dry in0."""

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    mode: In(unsigned(2), init=DEFAULTS["mode"])
    drive: In(unsigned(16), init=DEFAULTS["drive"])
    mix: In(unsigned(16), init=DEFAULTS["mix"])
    trim: In(unsigned(16), init=DEFAULTS["trim"])
    bits: In(unsigned(5), init=DEFAULTS["bits"])
    decimate: In(unsigned(6), init=DEFAULTS["decimate"])

    def elaborate(self, platform):
        m = Module()
        m.submodules.drive = d = Drive()
        for p in PARAMS:
            m.d.comb += getattr(d, p).eq(getattr(self, p))
        dry = Signal(signed(W))
        m.d.comb += [
            d.i.valid.eq(self.i.valid),
            d.i.payload.as_value().eq(self.i.payload.as_value()[0:W]),
            self.i.ready.eq(d.i.ready),
        ]
        with m.If(self.i.valid & self.i.ready):
            m.d.sync += dry.eq(self.i.payload.as_value()[0:W])
        m.d.comb += [
            self.o.valid.eq(d.o.valid),
            d.o.ready.eq(self.o.ready),
            self.o.payload.as_value().eq(Cat(d.o.payload.as_value(), Const(0, 32), dry)),
        ]
        return m
