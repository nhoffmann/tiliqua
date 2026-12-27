# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Lo-fi voice (v0.2, user 2026-12-27: performance key A#, menu MIX ``lofi``):
telephone / radio band, hard clip, 8-bit crush, crossfaded in and out.

After the vocoder (dry + vocoder mix), before the slapback, so the echoes
repeat the lo-fi voice. Filters are one-pole sections with shift
coefficients (no multipliers); one multiplier for the crossfade.

Per sample ``x`` (raw signed 16-bit), in this order (states keep ``FRAC``
extra fraction bits):

1. High-pass, two poles: ``h1 += (X - h1) >> HP_SHIFT``, ``a = X - h1``;
   ``h2 += (a - h2) >> HP_SHIFT``, ``b = a - h2`` (``X = x << FRAC``;
   ``HP_SHIFT`` = 5: ~240 Hz).
2. Low-pass, two poles: ``l1 += (b - l1) >> LP_SHIFT``,
   ``l2 += (l1 - l2) >> LP_SHIFT`` (``LP_SHIFT`` = 2: ~2.2 kHz).
3. ``wet = crush(clamp((l2 >> FRAC) << DRIVE))``: x4 drive into a hard clip,
   then the low ``CRUSH_BITS`` bits cleared (8-bit).
4. Crossfade gain ``g`` slews (64 samples, as ``slap.py``) toward 1.0 while
   ``on``, else toward 0: ``y = x + (((wet - x) * g) >> 15)``.

The filters always run, so switching on starts from a settled state.

``LofiModel`` is the bit-exact reference, ``Lofi`` the block (4 lanes:
in0 -> out0 = output, out1 = wet; out2 / out3 = 0).
"""

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

LO, HI = -(1 << 15), (1 << 15) - 1
ONE = 1 << 15
FRAC = 8
HP_SHIFT = 5
LP_SHIFT = 2
DRIVE = 2
CRUSH_BITS = 8
SLEW_SHIFT = 6
SLEW_FRAC = 6
SW = 16 + FRAC + 3               # filter state width (signed)

DEFAULTS = dict(on=0)


def _clamp(v):
    return min(max(v, LO), HI)


def _slew(acc, target):
    diff = (target << SLEW_FRAC) - acc
    if diff > 0:
        return acc + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT)
    return acc + (diff >> SLEW_SHIFT)


def _crush(v):
    return v & ~((1 << CRUSH_BITS) - 1)


class LofiModel:
    """Bit-exact reference: ``step(x)`` per sample -> (y, wet)."""

    def __init__(self, **params):
        self.p = dict(DEFAULTS, **params)
        self.h1 = self.h2 = self.l1 = self.l2 = 0
        self.g = 0

    def step(self, x, **params):
        p = self.p
        p.update(params)
        X = x << FRAC
        self.h1 += (X - self.h1) >> HP_SHIFT
        a = X - self.h1
        self.h2 += (a - self.h2) >> HP_SHIFT
        b = a - self.h2
        self.l1 += (b - self.l1) >> LP_SHIFT
        self.l2 += (self.l1 - self.l2) >> LP_SHIFT
        wet = _crush(_clamp((self.l2 >> FRAC) << DRIVE))
        self.g = _slew(self.g, ONE if p["on"] else 0)
        g = self.g >> SLEW_FRAC
        y = _clamp(x + (((wet - x) * g) >> 15))
        return y, wet


def lofi_model(x, **params):
    m = LofiModel(**params)
    out = np.zeros((len(x), 2), dtype=np.int64)
    for k, s in enumerate(x):
        out[k] = m.step(int(s))
    return out


class Lofi(wiring.Component):
    """Lo-fi voice; see module docstring."""

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    on: In(1, init=DEFAULTS["on"])

    def elaborate(self, platform):
        m = Module()
        x = Signal(signed(16))
        h1, h2, l1, l2 = (Signal(signed(SW), name=n) for n in ("h1", "h2", "l1", "l2"))
        a = Signal(signed(SW))
        b = Signal(signed(SW))
        wet = Signal(signed(16))
        g = Signal(16 + SLEW_FRAC + 1)
        prod = Signal(signed(36))
        y = Signal(signed(16))

        # comb chain of the filter updates (each from the registered states)
        X = Signal(signed(SW))
        h1n, h2n, l1n, l2n = (Signal(signed(SW), name=n + "n") for n in ("h1", "h2", "l1", "l2"))
        an, bn = Signal(signed(SW)), Signal(signed(SW))
        m.d.comb += [
            X.eq(x << FRAC),
            h1n.eq(h1 + ((X - h1) >> HP_SHIFT)),
            an.eq(X - h1n),
            h2n.eq(h2 + ((an - h2) >> HP_SHIFT)),
            bn.eq(an - h2n),
        ]
        m.d.comb += [
            l1n.eq(l1 + ((b - l1) >> LP_SHIFT)),
            l2n.eq(l2 + ((l1n - l2) >> LP_SHIFT)),
        ]
        drv = Signal(signed(SW))
        m.d.comb += drv.eq((l2n >> FRAC) << DRIVE)
        clipped = Signal(signed(16))
        m.d.comb += clipped.eq(Mux(drv > HI, HI, Mux(drv < LO, LO, drv)))

        target = Signal(16)
        m.d.comb += target.eq(Mux(self.on, ONE, 0))
        diff = Signal(signed(16 + SLEW_FRAC + 2))
        m.d.comb += diff.eq((target << SLEW_FRAC) - g)
        g_next = Signal.like(g)
        with m.If(diff > 0):
            m.d.comb += g_next.eq(g + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT))
        with m.Else():
            m.d.comb += g_next.eq(g + (diff >> SLEW_SHIFT))
        gi = Signal(16)
        m.d.comb += gi.eq(g >> SLEW_FRAC)
        d = Signal(signed(17))
        m.d.comb += d.eq(wet - x)
        sum_ = Signal(signed(18))
        m.d.comb += sum_.eq(x + (prod >> 15))

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += x.eq(self.i.payload[0].as_value().as_signed())
                    m.next = "HP"
            with m.State("HP"):
                m.d.sync += [h1.eq(h1n), h2.eq(h2n), a.eq(an), b.eq(bn), g.eq(g_next)]
                m.next = "LP"
            with m.State("LP"):
                m.d.sync += [l1.eq(l1n), l2.eq(l2n),
                             wet.eq(clipped & ~((1 << CRUSH_BITS) - 1))]
                m.next = "MUL"
            with m.State("MUL"):
                m.d.sync += prod.eq(d * gi)
                m.next = "Y"
            with m.State("Y"):
                m.d.sync += y.eq(Mux(sum_ > HI, HI, Mux(sum_ < LO, LO, sum_)))
                m.next = "SEND"
            with m.State("SEND"):
                m.d.comb += [
                    self.o.valid.eq(1),
                    self.o.payload[0].as_value().eq(y),
                    self.o.payload[1].as_value().eq(wet),
                ]
                with m.If(self.o.ready):
                    m.next = "IDLE"
        return m
