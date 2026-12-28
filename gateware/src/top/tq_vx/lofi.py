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
4. Crossfade: a linear ramp ``g`` counts up to ``RAMP`` (64 samples, 1.3 ms)
   while ``on``, down to 0 otherwise: ``y = x + (((wet - x) * g) >> RAMP_BITS)``.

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
FRAC = 8
HP_SHIFT = 5
LP_SHIFT = 2
DRIVE = 2
CRUSH_BITS = 8
RAMP_BITS = 6
RAMP = 1 << RAMP_BITS
SW = 16 + FRAC + 3               # filter state width (signed)

DEFAULTS = dict(on=0)


def _clamp(v):
    return min(max(v, LO), HI)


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
        if p["on"]:
            self.g = min(self.g + 1, RAMP)
        else:
            self.g = max(self.g - 1, 0)
        y = _clamp(x + (((wet - x) * self.g) >> RAMP_BITS))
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
        wet = Signal(signed(16))
        g = Signal(range(RAMP + 1))
        prod = Signal(signed(17 + RAMP_BITS + 2))
        y = Signal(signed(16))

        # One one-pole unit, run four times per sample (h1, h2, l1, l2): the
        # states are updated in turn, ``cur`` carries the section's input
        # (X, a, b, l1'). High-pass sections pass on ``cur - s'``, low-pass
        # sections ``s'``. Same arithmetic as the model, one adder chain
        # instead of four (2026-12-27 LUT pass).
        # states rotate: st[0] is the section being updated, the new value goes
        # to st[3], so after four steps every state is back in its place
        st = [Signal(signed(SW), name=n) for n in ("h1", "h2", "l1", "l2")]
        k = Signal(range(4))
        cur = Signal(signed(SW))
        s = st[0]
        hp = Signal()
        m.d.comb += hp.eq(~k[1])
        dlt = Signal(signed(SW))
        m.d.comb += dlt.eq(cur - s)
        snew = Signal(signed(SW))
        m.d.comb += snew.eq(s + Mux(hp, dlt >> HP_SHIFT, dlt >> LP_SHIFT))

        drv = Signal(signed(SW))
        m.d.comb += drv.eq((snew >> FRAC) << DRIVE)
        clipped = Signal(signed(16))
        m.d.comb += clipped.eq(Mux(drv > HI, HI, Mux(drv < LO, LO, drv)))

        g_next = Signal.like(g)
        m.d.comb += g_next.eq(Mux(self.on, Mux(g == RAMP, g, g + 1), Mux(g == 0, g, g - 1)))
        d = Signal(signed(17))
        m.d.comb += d.eq(wet - x)
        sum_ = Signal(signed(18))
        m.d.comb += sum_.eq(x + (prod >> RAMP_BITS))

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    xi = self.i.payload[0].as_value().as_signed()
                    m.d.sync += [x.eq(xi), cur.eq(xi << FRAC), k.eq(0), g.eq(g_next)]
                    m.next = "FILT"
            with m.State("FILT"):
                m.d.sync += [st[0].eq(st[1]), st[1].eq(st[2]), st[2].eq(st[3]), st[3].eq(snew),
                             cur.eq(Mux(hp, cur - snew, snew)), k.eq(k + 1)]
                with m.If(k == 3):
                    m.d.sync += wet.eq(clipped & ~((1 << CRUSH_BITS) - 1))
                    m.next = "MUL"
            with m.State("MUL"):
                m.d.sync += prod.eq(d * g)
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
