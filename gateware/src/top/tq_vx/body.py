# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Body (2026-12-14, "fuller sound"): bass channel + output saturation, between
the delay and the limiter. Sample by sample, 0 samples added.

The vocoder's lowest band starts at 150 Hz, so no low end gets through it. The
bass channel adds the carrier below ~150 Hz, shaped by the voice envelope;
the saturation thickens the sum before the limiter.

Per frame (lanes, raw signed 16-bit): in0 = x (chain signal), in1 = c
(carrier), in2 = v (voice, compressor output, for the envelope).

1. Parameter slew (as ``mix.py``): ``level``, ``follow``, ``drive``.
2. Voice envelope (shifts only): ``e`` (``ENV_FRAC`` fraction bits) rises
   toward ``|v|`` with time constant ``2**ENV_ATT`` samples (5.3 ms) and decays
   with ``2**ENV_REL`` (43 ms); ``amp = min((e >> ENV_FRAC) << ENV_SHIFT, ONE)``
   (a compressed voice, ~-18 dBFS, reaches full scale).
3. Low-pass: two one-poles, coefficient ``2**-LP_SHIFT`` each (~250 Hz each,
   -3 dB ~155 Hz, 12 dB / octave), DC gain 1.
4. ``ampf = ONE - ((follow * (ONE - amp)) >> 15)``: follow = ONE (100 %) bass
   only while the voice sounds, 0 bass whenever the carrier sounds.
5. ``gain = (ampf * level) >> 15``; ``bass = (lp * gain) >> 15``;
   ``s = clamp16(x + bass)``.
6. Saturation: ``g = 2048 + ((15 * drive) >> 4)`` (Q11: x1 .. x16 = +24 dB),
   ``u = clamp16((s * g) >> 11)``, ``sat = u - u**3 / 3`` (``u`` in -1..1, max
   2/3 FS, smooth at the clip point), ``y = clamp16(s + (((sat - s) * drive) >> 15))``:
   drive 0 is exactly clean, 100 % fully saturated with +24 dB in.

Parameters (Q15, 32768 = 1.0): ``level`` 0 .. ~4.0 (default 0 = off),
``follow`` 0 .. 1.0 (default 1.0), ``drive`` 0 .. 1.0 (default 0). With the
defaults y = x exactly.

One shared multiplier (8 products, 3 clocks each, ~35 clocks per sample).
``BodyModel`` / ``body_model`` are the bit-exact reference, ``Body`` the block
(4 lanes: out0 = y, out1 = bass, out2 = ampf, out3 = x).
"""

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

from top.tq_vx.slew import SharedSlew

W = 16
LO, HI = -(1 << 15), (1 << 15) - 1
ONE = 1 << 15
SLEW_SHIFT = 6
SLEW_FRAC = 6
ENV_FRAC = 8
ENV_ATT = 8
ENV_REL = 11
ENV_SHIFT = 3
LP_SHIFT = 5
LP_FRAC = 8
THIRD = 10923                   # 1/3 in Q15
LEVEL_MAX = (1 << 17) - 1

DEFAULTS = dict(level=0, follow=ONE, drive=0)
PARAMS = tuple(DEFAULTS)


def _clamp(v, lo=LO, hi=HI):
    return min(max(v, lo), hi)


def _slew(acc, target):
    diff = (target << SLEW_FRAC) - acc
    if diff > 0:
        return acc + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT)
    return acc + (diff >> SLEW_SHIFT)


class BodyModel:
    """Bit-exact reference, one ``step(x, c, v)`` per sample -> (y, bass, ampf)."""

    def __init__(self, **params):
        self.p = dict(DEFAULTS, **params)
        self.acc = {k: DEFAULTS[k] << SLEW_FRAC for k in PARAMS}
        self.e = 0
        self.lp1 = 0
        self.lp2 = 0

    def step(self, x, c, v, **params):
        p = self.p
        p.update(params)
        lim = dict(level=LEVEL_MAX, follow=ONE, drive=ONE)
        for k in PARAMS:
            self.acc[k] = _slew(self.acc[k], min(p[k], lim[k]))
        level, follow, drive = (self.acc[k] >> SLEW_FRAC for k in PARAMS)
        # envelope
        t = abs(v) << ENV_FRAC
        if t > self.e:
            self.e += (t - self.e) >> ENV_ATT
        else:
            self.e -= self.e >> ENV_REL
        amp = min((self.e >> ENV_FRAC) << ENV_SHIFT, ONE)
        # low-pass
        self.lp1 += ((c << LP_FRAC) - self.lp1) >> LP_SHIFT
        self.lp2 += (self.lp1 - self.lp2) >> LP_SHIFT
        lp = self.lp2 >> LP_FRAC
        # bass
        ampf = ONE - ((follow * (ONE - amp)) >> 15)
        gain = (ampf * level) >> 15
        bass = (lp * gain) >> 15
        s = _clamp(x + bass)
        # saturation
        g = 2048 + ((15 * drive) >> 4)
        u = _clamp((s * g) >> 11)
        u2 = (u * u) >> 15
        u3 = (u2 * u) >> 15
        sat = u - ((u3 * THIRD) >> 15)
        y = _clamp(s + (((sat - s) * drive) >> 15))
        return y, bass, ampf


def body_model(x, c, v, sched=None, **params):
    m = BodyModel(**params)
    out = [m.step(int(a), int(b), int(d), **(sched or {}).get(k, {}))
           for k, (a, b, d) in enumerate(zip(x, c, v))]
    return np.array(out, dtype=np.int64).reshape(-1, 3)


class Body(wiring.Component):
    """Bass channel + saturation on a 4-lane stream; see module docstring."""

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    level: In(unsigned(17), init=DEFAULTS["level"])
    follow: In(unsigned(16), init=DEFAULTS["follow"])
    drive: In(unsigned(16), init=DEFAULTS["drive"])

    def elaborate(self, platform):
        m = Module()

        def clip(sig, top):
            return Mux(sig > top, top, sig)

        slew = SharedSlew(m, SLEW_FRAC, SLEW_SHIFT)
        lvl_a = slew.add("level", clip(self.level, LEVEL_MAX), DEFAULTS["level"],
                         unsigned(17 + SLEW_FRAC))
        fol_a = slew.add("follow", clip(self.follow, ONE), DEFAULTS["follow"],
                         unsigned(16 + SLEW_FRAC))
        drv_a = slew.add("drive", clip(self.drive, ONE), DEFAULTS["drive"],
                         unsigned(16 + SLEW_FRAC))

        x = Signal(signed(W))
        c = Signal(signed(W))
        av = Signal(unsigned(W))                    # |v|
        e = Signal(unsigned(W + ENV_FRAC))
        lp1 = Signal(signed(W + LP_FRAC + 1))
        lp2 = Signal(signed(W + LP_FRAC + 1))
        amp = Signal(unsigned(W + 1))
        ampf = Signal(unsigned(W + 1))
        gain = Signal(unsigned(18))
        bass = Signal(signed(W + 2))
        s = Signal(signed(W))
        u = Signal(signed(W))
        u2 = Signal(unsigned(W + 1))
        u3 = Signal(signed(W + 1))
        sat = Signal(signed(W + 1))

        ma = Signal(signed(18))
        mb = Signal(signed(18))
        pr = Signal(signed(36))
        ps = Signal(signed(21))                     # pr >> 15
        m.d.comb += ps.eq(pr >> 15)

        level = Signal(unsigned(17))
        follow = Signal(unsigned(16))
        drive = Signal(unsigned(16))
        m.d.comb += [level.eq(lvl_a >> SLEW_FRAC), follow.eq(fol_a >> SLEW_FRAC),
                     drive.eq(drv_a >> SLEW_FRAC)]

        out = Signal(data.ArrayLayout(ASQ, 4))
        frame = Signal(data.ArrayLayout(ASQ, 4))

        def sat16(v):
            return Mux(v > HI, HI, Mux(v < LO, LO, v))

        # product steps: (operand a, operand b, action on the product)
        sx = Signal(signed(W + 3))                   # x + bass
        su = Signal(signed(24))                      # (s * g) >> 11
        g = Signal(unsigned(16))
        m.d.comb += [sx.eq(x + bass), su.eq(pr >> 11), g.eq(2048 + ((drive * 15) >> 4))]
        yv = Signal(signed(W + 2))
        m.d.comb += yv.eq(s + ps)

        steps = [
            (follow, ONE - amp, lambda: ampf.eq(ONE - ps)),
            (ampf, level, lambda: gain.eq(ps)),
            (lp2 >> LP_FRAC, gain, lambda: bass.eq(ps)),
            (s, g, lambda: u.eq(sat16(su))),
            (u, u, lambda: u2.eq(ps)),
            (u2, u, lambda: u3.eq(ps)),
            (u3, THIRD, lambda: sat.eq(u - ps)),
            (sat - s, drive, lambda: out.as_value().eq(Cat(
                sat16(yv)[:W], sat16(bass)[:W], Mux(ampf >= ONE, HI, ampf)[:W], x[:W]))),
        ]

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    pl = self.i.payload
                    vv = pl[2].as_value().as_signed()
                    m.d.sync += [
                        x.eq(pl[0].as_value().as_signed()),
                        c.eq(pl[1].as_value().as_signed()),
                        av.eq(Mux(vv < 0, -vv, vv)),
                    ]
                    m.next = "SLEW0"
            slew.emit("SLEW", "FILT")
            with m.State("FILT"):
                t = av << ENV_FRAC
                with m.If(t > e):
                    m.d.sync += e.eq(e + ((t - e) >> ENV_ATT))
                with m.Else():
                    m.d.sync += e.eq(e - (e >> ENV_REL))
                l1n = Signal(signed(W + LP_FRAC + 1))
                m.d.comb += l1n.eq(lp1 + (((c << LP_FRAC) - lp1) >> LP_SHIFT))
                m.d.sync += [lp1.eq(l1n), lp2.eq(lp2 + ((l1n - lp2) >> LP_SHIFT))]
                m.next = "AMP"
            with m.State("AMP"):
                ev = Signal(unsigned(W + ENV_SHIFT))
                m.d.comb += ev.eq((e >> ENV_FRAC) << ENV_SHIFT)
                m.d.sync += amp.eq(Mux(ev > ONE, ONE, ev))
                m.next = "OP0"
            for k, (a, b, act) in enumerate(steps):
                with m.State(f"OP{k}"):
                    m.d.sync += [ma.eq(a), mb.eq(b)]
                    m.next = f"MUL{k}"
                with m.State(f"MUL{k}"):
                    m.d.sync += pr.eq(ma * mb)
                    m.next = f"ACT{k}"
                with m.State(f"ACT{k}"):
                    m.d.sync += act()
                    if k == 2:          # bass known: s = clamp(x + bass)
                        m.next = "SUM"
                    else:
                        m.next = f"OP{k + 1}" if k + 1 < len(steps) else "SEND"
            with m.State("SUM"):
                m.d.sync += s.eq(sat16(sx))
                m.next = "OP3"
            with m.State("SEND"):
                m.d.comb += [self.o.valid.eq(1), self.o.payload.eq(out)]
                with m.If(self.o.ready):
                    m.next = "IDLE"
        return m
