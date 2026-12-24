# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Drive (PLAN.md "FX set" 2, phase 2, "drastic" revision): soft clip, hard clip,
wavefold, bitcrush / decimate, full-wave rectify; pre-gain up to x256, bias
for asymmetry / sputter, DC blocker, dry/wet mix, output trim. Sample by
sample, 0 samples added.

Per sample ``x`` (raw signed 16-bit), in this order:

1. Parameter slew: ``drive``, ``bias``, ``mix`` and ``trim`` follow their
   registers with a one-pole per sample (time constant ``2**SLEW_SHIFT`` = 64
   samples, ``SLEW_FRAC`` extra fraction bits, steps rounded away from zero
   so the target is reached exactly). A ``mode`` change ducks: the trim slews
   to 0, the mode switches, the trim slews back (~15 ms each way, no click).
2. Pre-gain and bias: ``v = ((x * drive) >> 8) + bias`` (``drive`` Q8.8:
   256 = 1.0, max ~256 = +48 dB; ``bias`` Q15 signed, +-1.0 FS);
   ``u = clamp16(v)``.
3. Shape (``mode``):
   0 soft: cubic soft clip on ``u``: ``(3u - u**3) / 2`` (``u`` in -1..1)
   1 hard: ``u``
   2 fold: ``v`` folded back at +-full scale (triangle, period 4 FS): at high
     drive the signal wraps many times (metallic, ring-mod-like)
   3 crush: ``u`` truncated to ``bits`` bits (1..16), held for ``decimate``
     samples (1..255)
   4 rect: full-wave rectifier ``2 |u| - FS`` (octave-up fuzz)
   (5..7 = hard)
4. DC blocker (one-pole high-pass, ~10 Hz): ``s = y1`` state,
   ``dc = sh - sh1 + ((DC_A * dc1 + 2**14) >> 15)`` (rounded: a floor in the
   feedback would build up a ~-380 offset), ``dc`` kept in 18 bits; removes
   the offset from ``bias`` / ``rect``.
5. Mix: ``z = x + (((clamp16(dc) - x) * mix) >> 15)`` (``mix`` 32768 = wet).
6. Trim: ``y = clamp16((z * trim) >> 14)`` (``trim`` Q2.14: 16384 = 1.0, max
   ~4). Loudness grows with drive and saturates around ``drive`` x10..x20:
   the firmware's auto trim should use ``1 / min(drive, ~10)``.

All multiplies share one multiplier (sequential, ~13 clocks per sample).
``drive_model`` / ``DriveModel`` are the bit-exact Python reference, ``Drive``
the Amaranth block (single ASQ stream), ``Drive4`` the 4-lane render wrapper
(out0 = output, out3 = dry in0).
"""

import math

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

from top.tq_vx.slew import SharedSlew

W = 16
LO, HI = -(1 << (W - 1)), (1 << (W - 1)) - 1
L18, H18 = -(1 << 17), (1 << 17) - 1

SOFT, HARD, FOLD, CRUSH, RECT = range(5)
MODES = ("soft", "hard", "fold", "crush", "rect")

DRIVE_BITS = 8          # drive: 1 << 8 = 1.0
MIX_BITS = 15           # mix: 1 << 15 = all wet
TRIM_BITS = 14          # trim: 1 << 14 = 1.0
SLEW_SHIFT = 6
SLEW_FRAC = 6
DC_A = round((1 - 2 * math.pi * 10 / 48000) * (1 << 15))     # ~10 Hz high-pass

DEFAULTS = dict(mode=SOFT, drive=4 << DRIVE_BITS, bias=0, mix=1 << MIX_BITS,
                trim=1 << TRIM_BITS, bits=8, decimate=1)
PARAMS = tuple(DEFAULTS)


def _clamp(v, lo=LO, hi=HI):
    return min(max(v, lo), hi)


def _slew(acc, target):
    """One slew step on ``acc`` (target << SLEW_FRAC units, signed ok)."""
    diff = (target << SLEW_FRAC) - acc
    if diff > 0:
        return acc + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT)
    return acc + (diff >> SLEW_SHIFT)


def shape(mode, v, u, bits):
    """Wet sample before decimation and DC block (Python ints)."""
    if mode == SOFT:
        u2 = (u * u) >> 15
        u3 = (u2 * u) >> 15
        return _clamp((3 * u - u3) >> 1)
    if mode == FOLD:
        w = (v + 32768) & 0x1FFFF
        return _clamp(w - 32768 if w < 65536 else 98304 - w)
    if mode == CRUSH:
        b = min(max(bits, 1), 16)
        return u & ~((1 << (16 - b)) - 1)
    if mode == RECT:
        return _clamp(2 * abs(u) - 32768)
    return u


class DriveModel:
    """Bit-exact reference with state, one ``step`` per sample. State starts at
    the gateware init values (DEFAULTS) and slews / ducks to the parameters."""

    def __init__(self, **params):
        self.p = dict(DEFAULTS, **params)
        self.mode = DEFAULTS["mode"]
        self.drive = DEFAULTS["drive"] << SLEW_FRAC
        self.bias = DEFAULTS["bias"] << SLEW_FRAC
        self.mix = DEFAULTS["mix"] << SLEW_FRAC
        self.trim = DEFAULTS["trim"] << SLEW_FRAC
        self.held = 0
        self.cnt = 0
        self.sh1 = 0
        self.dc1 = 0

    def step(self, x, **params):
        p = self.p
        p.update(params)
        # 1. slew, mode duck
        self.drive = _slew(self.drive, p["drive"])
        self.bias = _slew(self.bias, p["bias"])
        self.mix = _slew(self.mix, min(p["mix"], 1 << MIX_BITS))
        switching = (p["mode"] & 7) != self.mode
        self.trim = _slew(self.trim, 0 if switching else p["trim"])
        if switching and self.trim == 0:
            self.mode = p["mode"] & 7
            self.held = self.cnt = 0
        drive = self.drive >> SLEW_FRAC
        bias = self.bias >> SLEW_FRAC
        mix = self.mix >> SLEW_FRAC
        trim = self.trim >> SLEW_FRAC
        # 2. pre-gain, bias
        v = ((x * drive) >> DRIVE_BITS) + bias
        u = _clamp(v)
        # 3. shape
        sh = shape(self.mode, v, u, p["bits"])
        if self.mode == CRUSH:
            if self.cnt == 0:
                self.held = sh
                self.cnt = max(p["decimate"], 1) - 1
            else:
                self.cnt -= 1
            sh = self.held
        # 4. DC block
        dc = _clamp(sh - self.sh1 + ((DC_A * self.dc1 + (1 << 14)) >> 15), L18, H18)
        self.sh1, self.dc1 = sh, dc
        wet = _clamp(dc)
        # 5. mix, 6. trim
        z = x + (((wet - x) * mix) >> MIX_BITS)
        return _clamp((z * trim) >> TRIM_BITS)


def drive_model(x, **params):
    m = DriveModel(**params)
    return np.array([m.step(int(s)) for s in x], dtype=np.int64)


class Drive(wiring.Component):
    """Drive on one ASQ stream; see module docstring."""

    i: In(stream.Signature(ASQ))
    o: Out(stream.Signature(ASQ))

    mode: In(unsigned(3), init=DEFAULTS["mode"])
    drive: In(unsigned(16), init=DEFAULTS["drive"])
    bias: In(signed(16), init=DEFAULTS["bias"])
    mix: In(unsigned(16), init=DEFAULTS["mix"])
    trim: In(unsigned(16), init=DEFAULTS["trim"])
    bits: In(unsigned(5), init=DEFAULTS["bits"])
    decimate: In(unsigned(8), init=DEFAULTS["decimate"])

    def elaborate(self, platform):
        m = Module()

        mode = Signal(3, init=DEFAULTS["mode"])
        switching = Signal()
        m.d.comb += switching.eq(self.mode != mode)
        mix_t = Signal(unsigned(16))
        m.d.comb += mix_t.eq(Mux(self.mix > (1 << MIX_BITS), 1 << MIX_BITS, self.mix))
        slew = SharedSlew(m, SLEW_FRAC, SLEW_SHIFT)
        drive_acc = slew.add("drive", self.drive, DEFAULTS["drive"], unsigned(16 + SLEW_FRAC))
        bias_acc = slew.add("bias", self.bias, DEFAULTS["bias"], signed(17 + SLEW_FRAC))
        mix_acc = slew.add("mix", mix_t, DEFAULTS["mix"], unsigned(16 + SLEW_FRAC))
        trim_acc = slew.add("trim", Mux(switching, 0, self.trim), DEFAULTS["trim"],
                            unsigned(16 + SLEW_FRAC))

        x = Signal(signed(W))
        v = Signal(signed(26))
        u = Signal(signed(W))
        u2 = Signal(unsigned(W + 1))
        sh = Signal(signed(W))
        sh1 = Signal(signed(W))
        dc1 = Signal(signed(18))
        wet = Signal(signed(W))
        z = Signal(signed(W + 1))
        held = Signal(signed(W))
        cnt = Signal(unsigned(8))
        clr_hold = Signal()                 # mode switched: clear held / cnt in PRE (timing)

        # shared multiplier
        mul_a = Signal(signed(18))
        mul_b = Signal(signed(18))
        prod = Signal(signed(36))
        # registered product: each multiply state sets the operands, its
        # ``_C`` state consumes the product one clock later (timing)
        m.d.sync += prod.eq(mul_a * mul_b)

        def clamp(sig, val, lo=LO, hi=HI):
            with m.If(val > hi):
                m.d.comb += sig.eq(hi)
            with m.Elif(val < lo):
                m.d.comb += sig.eq(lo)
            with m.Else():
                m.d.comb += sig.eq(val)

        bias_c = Signal(signed(17))
        m.d.comb += bias_c.eq(bias_acc >> SLEW_FRAC)
        v_next = Signal(signed(26))
        m.d.comb += v_next.eq((prod >> DRIVE_BITS) + bias_c)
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
        sh_amt = Signal(unsigned(5))
        mask = Signal(unsigned(16))
        m.d.comb += [sh_amt.eq(16 - nbits), mask.eq((Const(1, unsigned(17)) << sh_amt) - 1)]
        m.d.comb += crush.eq(u & ~mask)

        rect = Signal(signed(W))
        rect_raw = Signal(signed(W + 3))
        m.d.comb += rect_raw.eq(2 * Mux(u < 0, -u, u) - 32768)
        clamp(rect, rect_raw)

        dc_raw = Signal(signed(24))
        m.d.comb += dc_raw.eq(sh - sh1 + ((prod + (1 << 14)) >> 15))
        dc_c = Signal(signed(18))
        clamp(dc_c, dc_raw, L18, H18)
        wet_c = Signal(signed(W))
        clamp(wet_c, dc_c)

        y = Signal(signed(W))
        y_raw = Signal(signed(W + 6))
        m.d.comb += y_raw.eq(prod >> TRIM_BITS)
        clamp(y, y_raw)

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += x.eq(self.i.payload.as_value())
                    m.next = "SLEW0"

            def trim_done(trim_nxt):
                with m.If(switching & (trim_nxt == 0)):
                    m.d.sync += [mode.eq(self.mode), clr_hold.eq(1)]
            slew.emit("SLEW", "PRE", {3: trim_done})
            with m.State("PRE"):
                m.d.comb += [mul_a.eq(x), mul_b.eq(drive_acc >> SLEW_FRAC)]
                with m.If(clr_hold):
                    m.d.sync += [held.eq(0), cnt.eq(0), clr_hold.eq(0)]
                m.next = "PRE_C"
            with m.State("PRE_C"):
                m.d.sync += v.eq(v_next)
                m.next = "CLAMP"
            with m.State("CLAMP"):
                m.d.sync += u.eq(u_c)
                m.next = "SQ"
            with m.State("SQ"):
                m.d.comb += [mul_a.eq(u), mul_b.eq(u)]
                m.next = "SQ_C"
            with m.State("SQ_C"):
                m.d.sync += u2.eq(prod >> 15)
                m.next = "SHAPE"
            with m.State("SHAPE"):
                m.d.comb += [mul_a.eq(u2), mul_b.eq(u)]      # u3 for soft
                m.next = "SHAPE_C"
            with m.State("SHAPE_C"):
                with m.Switch(mode):
                    with m.Case(SOFT):
                        m.d.sync += sh.eq(soft)
                    with m.Case(FOLD):
                        m.d.sync += sh.eq(fold)
                    with m.Case(CRUSH):
                        with m.If(cnt == 0):
                            m.d.sync += [
                                held.eq(crush),
                                sh.eq(crush),
                                cnt.eq(Mux(self.decimate < 1, 0, self.decimate - 1)),
                            ]
                        with m.Else():
                            m.d.sync += [sh.eq(held), cnt.eq(cnt - 1)]
                    with m.Case(RECT):
                        m.d.sync += sh.eq(rect)
                    with m.Default():
                        m.d.sync += sh.eq(u)
                m.next = "DC"
            with m.State("DC"):
                m.d.comb += [mul_a.eq(DC_A), mul_b.eq(dc1)]
                m.next = "DC_C"
            with m.State("DC_C"):
                m.d.sync += [dc1.eq(dc_c), sh1.eq(sh), wet.eq(wet_c)]
                m.next = "MIX"
            with m.State("MIX"):
                m.d.comb += [mul_a.eq(wet - x), mul_b.eq(mix_acc >> SLEW_FRAC)]
                m.next = "MIX_C"
            with m.State("MIX_C"):
                m.d.sync += z.eq(x + (prod >> MIX_BITS))
                m.next = "TRIM"
            with m.State("TRIM"):
                m.d.comb += [mul_a.eq(z), mul_b.eq(trim_acc >> SLEW_FRAC)]
                m.next = "TRIM_C"
            with m.State("TRIM_C"):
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

    mode: In(unsigned(3), init=DEFAULTS["mode"])
    drive: In(unsigned(16), init=DEFAULTS["drive"])
    bias: In(signed(16), init=DEFAULTS["bias"])
    mix: In(unsigned(16), init=DEFAULTS["mix"])
    trim: In(unsigned(16), init=DEFAULTS["trim"])
    bits: In(unsigned(5), init=DEFAULTS["bits"])
    decimate: In(unsigned(8), init=DEFAULTS["decimate"])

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
