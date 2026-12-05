# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Mixer / gain stage (phase 4): ``n`` inputs, each with a slewed level.

Per frame (lanes 0 .. n-1 of a 4-lane frame, raw signed 16-bit):

1. Slew every level one-pole toward its target (``2**SLEW_SHIFT`` = 64 samples,
   steps rounded away from zero, as in ``drive.py`` / ``delay.py``): ``lvl_i``.
2. ``y = clamp((sum x_i * lvl_i) >> 15)``.

Levels are Q15 (32768 = 1.0), 17 bits: up to ~2.0 (+6 dB).

Used twice in the chain: dry + vocoder (``Mix(2)``) and the master level
(``Mix(1)``). ``MixModel`` is the bit-exact reference; ``Mix`` the block
(out0 = mix, out1..3 = input lanes 1..3 passed through), one shared multiplier,
~4 n + 4 clocks per sample, 0 samples added.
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
LEVEL_MAX = (1 << 17) - 1


def _slew(acc, target):
    diff = (target << SLEW_FRAC) - acc
    if diff > 0:
        return acc + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT)
    return acc + (diff >> SLEW_SHIFT)


class MixModel:
    """Bit-exact reference: ``step(xs, **params)`` -> y; params ``level0`` .."""

    def __init__(self, n, defaults=None, **params):
        self.n = n
        d = defaults or [ONE] * n
        self.p = {f"level{i}": d[i] for i in range(n)}
        self.p.update(params)
        self.acc = [d[i] << SLEW_FRAC for i in range(n)]

    def step(self, xs, **params):
        self.p.update(params)
        s = 0
        for i in range(self.n):
            self.acc[i] = _slew(self.acc[i], min(self.p[f"level{i}"], LEVEL_MAX))
            s += int(xs[i]) * (self.acc[i] >> SLEW_FRAC)
        return min(max(s >> 15, LO), HI)


def mix_model(xs, n, sched=None, defaults=None, **params):
    """``xs``: array (samples, >= n)."""
    m = MixModel(n, defaults, **params)
    return np.array([m.step(row, **(sched or {}).get(k, {})) for k, row in enumerate(xs)],
                    dtype=np.int64)


class Mix(wiring.Component):

    def __init__(self, n=2, defaults=None):
        assert 1 <= n <= 4
        self.n = n
        self.defaults = defaults or [ONE] * n
        super().__init__({
            "i": In(stream.Signature(data.ArrayLayout(ASQ, 4))),
            "o": Out(stream.Signature(data.ArrayLayout(ASQ, 4))),
            **{f"level{k}": In(unsigned(17), init=self.defaults[k]) for k in range(n)},
        })

    def elaborate(self, platform):
        m = Module()
        n = self.n

        slew = SharedSlew(m, SLEW_FRAC, SLEW_SHIFT)
        accs = [slew.add(f"lvl{k}", getattr(self, f"level{k}"), self.defaults[k],
                         unsigned(17 + SLEW_FRAC)) for k in range(n)]

        frame = Signal(data.ArrayLayout(ASQ, 4))
        ma = Signal(signed(18))
        mb = Signal(signed(18))
        pr = Signal(signed(36))
        acc = Signal(signed(38))
        y_raw = Signal(signed(23))
        m.d.comb += y_raw.eq(acc >> 15)
        out = Signal(data.ArrayLayout(ASQ, 4))

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += [frame.eq(self.i.payload), acc.eq(0)]
                    m.next = "SLEW0"
            slew.emit("SLEW", "OP0")
            for k in range(n):
                with m.State(f"OP{k}"):
                    m.d.sync += [ma.eq(frame[k].as_value().as_signed()),
                                 mb.eq(accs[k] >> SLEW_FRAC)]
                    m.next = f"MUL{k}"
                with m.State(f"MUL{k}"):
                    m.d.sync += pr.eq(ma * mb)
                    m.next = f"ACC{k}"
                with m.State(f"ACC{k}"):
                    m.d.sync += acc.eq(acc + pr)
                    m.next = f"OP{k + 1}" if k + 1 < n else "OUT"
            with m.State("OUT"):
                y = Mux(y_raw > HI, HI, Mux(y_raw < LO, LO, y_raw))
                m.d.sync += out.as_value().eq(Cat(y[:W], frame.as_value()[W:]))
                m.next = "SEND"
            with m.State("SEND"):
                m.d.comb += [self.o.valid.eq(1), self.o.payload.eq(out)]
                with m.If(self.o.ready):
                    m.next = "IDLE"
        return m


class Mix2(Mix):
    def __init__(self):
        super().__init__(2)


class Mix1(Mix):
    def __init__(self):
        super().__init__(1)
