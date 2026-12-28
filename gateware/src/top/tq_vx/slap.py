# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Slapback (v0.2, user 2026-12-27): a short single echo, always on, before the
long PSRAM delay (``delay.py``), so the throw delay repeats the slap too.

Block RAM only (no PSRAM): ``MAX_SLAP`` = 8192 samples (170 ms) of 16-bit
audio, 8 DP16KD. No feedback, one multiplier.

Per sample ``x`` (raw signed 16-bit), in this order:

1. Gain slew (one-pole, ``2**SLEW_SHIFT`` = 64 samples, steps rounded away
   from zero, as in ``delay.py``): ``g`` toward ``min(level, 1.0)`` while the
   tap sits at the menu time, else toward 0.
2. ``wet = buf[wr - t]`` (``t`` samples back; 1 = the previous sample).
3. Write ``buf[wr] = x``, ``wr += 1``.
4. Output ``y = clamp(x + ((wet * g) >> 15))`` (dry always at unity).
5. Time change: once ``g`` has faded to exactly 0 the tap moves to
   ``clamp(time, 1, MAX_SLAP - 1)``, then fades back in. A time change is a
   short dip (~6 ms), never a click. With ``level`` = 0 the tap follows at once.

Units: ``time`` samples, ``level`` Q15 (32768 = 1.0, above is capped).

``SlapModel`` is the bit-exact reference, ``Slapback`` the block (4 lanes:
in0 -> out0 = output, out1 = wet; out2 / out3 = 0).
"""

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

LO, HI = -(1 << 15), (1 << 15) - 1
ONE = 1 << 15
SLAP_BITS = 13
MAX_SLAP = 1 << SLAP_BITS     # 170 ms at 48 kHz
SLEW_SHIFT = 6
SLEW_FRAC = 6

DEFAULTS = dict(time=4800, level=0)     # 100 ms, off


def _clamp(v):
    return min(max(v, LO), HI)


def _slew(acc, target):
    diff = (target << SLEW_FRAC) - acc
    if diff > 0:
        return acc + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT)
    return acc + (diff >> SLEW_SHIFT)


def clamp_time(t):
    return min(max(t, 1), MAX_SLAP - 1)


class SlapModel:
    """Bit-exact reference: ``step(x)`` per sample -> (y, wet)."""

    def __init__(self, **params):
        self.buf = [0] * MAX_SLAP
        self.wr = 0
        self.p = dict(DEFAULTS, **params)
        self.t = clamp_time(DEFAULTS["time"])
        self.g = 0

    def step(self, x, **params):
        p = self.p
        p.update(params)
        ct = clamp_time(p["time"])
        self.g = _slew(self.g, min(p["level"], ONE) if self.t == ct else 0)
        g = self.g >> SLEW_FRAC
        wet = self.buf[(self.wr - self.t) % MAX_SLAP]
        self.buf[self.wr] = x
        self.wr = (self.wr + 1) % MAX_SLAP
        y = _clamp(x + ((wet * g) >> 15))
        if self.g == 0 and self.t != ct:
            self.t = ct
        return y, wet


def slap_model(x, **params):
    m = SlapModel(**params)
    out = np.zeros((len(x), 2), dtype=np.int64)
    for k, s in enumerate(x):
        out[k] = m.step(int(s))
    return out


class Slapback(wiring.Component):
    """Slapback echo; see module docstring."""

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    time: In(unsigned(SLAP_BITS), init=DEFAULTS["time"])
    level: In(unsigned(16), init=DEFAULTS["level"])

    def elaborate(self, platform):
        m = Module()
        m.submodules.mem = mem = Memory(shape=signed(16), depth=MAX_SLAP, init=[])
        rd = mem.read_port(transparent_for=())
        wp = mem.write_port()

        wr = Signal(SLAP_BITS)
        t = Signal(SLAP_BITS, init=DEFAULTS["time"])
        g = Signal(16 + SLEW_FRAC + 1)          # slewed gain, Q15 << SLEW_FRAC
        x = Signal(signed(16))
        wet = Signal(signed(16))
        prod = Signal(signed(34))
        y = Signal(signed(16))

        ct = Signal(SLAP_BITS)
        m.d.comb += ct.eq(Mux(self.time == 0, 1, self.time))     # 13 bits: <= MAX_SLAP - 1
        lvl = Signal(16)
        m.d.comb += lvl.eq(Mux(self.level > ONE, ONE, self.level))
        target = Signal(16)
        m.d.comb += target.eq(Mux(t == ct, lvl, 0))
        diff = Signal(signed(16 + SLEW_FRAC + 2))
        m.d.comb += diff.eq((target << SLEW_FRAC) - g)
        g_next = Signal.like(g)
        with m.If(diff > 0):
            m.d.comb += g_next.eq(g + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT))
        with m.Else():
            m.d.comb += g_next.eq(g + (diff >> SLEW_SHIFT))
        gi = Signal(16)
        m.d.comb += gi.eq(g >> SLEW_FRAC)

        sum_ = Signal(signed(18))
        m.d.comb += sum_.eq(x + (prod >> 15))

        m.d.comb += [rd.addr.eq(wr - t), wp.addr.eq(wr), wp.data.eq(x)]

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += [x.eq(self.i.payload[0].as_value().as_signed()), g.eq(g_next)]
                    m.next = "READ"
            with m.State("READ"):
                # rd.addr presented (wr - t): data next cycle
                m.next = "MUL"
            with m.State("MUL"):
                m.d.sync += [wet.eq(rd.data), prod.eq(rd.data * gi)]
                m.d.comb += wp.en.eq(1)
                m.next = "Y"
            with m.State("Y"):
                m.d.sync += [
                    y.eq(Mux(sum_ > HI, HI, Mux(sum_ < LO, LO, sum_))),
                    wr.eq(wr + 1),
                ]
                with m.If((g == 0) & (t != ct)):
                    m.d.sync += t.eq(ct)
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
