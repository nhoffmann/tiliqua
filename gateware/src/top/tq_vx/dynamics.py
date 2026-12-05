# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Dynamics (PLAN.md "Compressor and output limiter"): voice compressor and
output limiter on one core. Feed-forward, log domain, no lookahead: 0 samples
added.

Per sample ``x`` (raw signed 16-bit), in this order (all levels in log2 units
Q8: 256 = one octave = 6.02 dB, 0 = full scale):

1. Level: ``lg = log2(|x| / 32768)`` - leading-one position plus a 256-entry
   table for the mantissa; ``|x| = 0`` -> ``LG_MIN`` (-16 octaves).
2. Static curve: ``over = lg - threshold``; gain reduction
   ``gc = (over * slope) >> 8`` above the threshold, else 0. ``slope`` = 1 - 1/ratio
   (Q8: 0 = 1:1, 128 = 2:1, 192 = 4:1, 256 = inf:1 limiting).
3. Smoothing (log domain): ``gs`` (Q16 = Q8 << 8) moves toward ``gc``:
   ``gs += ((gc << 8) - gs) * k >> 16`` with ``k = attack`` when the reduction
   grows, else ``release`` (Q16; 65536 = instant).
4. Gain: ``g = makeup - (gs >> 8)`` (Q8 log2), linear ``lin = EXP[g & 255] << (g >> 8)``
   (table of 2**(f/256) in Q16; shifts right for negative octaves).
5. Output ``y = clamp((x * lin + 2**15) >> 16)``.

Compressor defaults: threshold -24 dBFS, 4:1, attack ~1 ms, release ~100 ms,
makeup +6 dB; ranges reach heavy squash (inf:1, instant attack, +24 dB
makeup). Limiter: inf:1 with instant attack on the current sample, so a
peak is pulled to the ceiling within the same sample - overshoot at most the
log table resolution (<= 0.05 dB: the mantissa index truncates), so no soft
clipper is needed; ``threshold`` = ceiling
(-0.5 dBFS default), release 50 ms.

``DynamicsModel`` is the bit-exact reference; ``Dynamics`` the block (single
ASQ stream; telemetry ``gr`` = gain reduction Q8 for meters / CV);
``Compressor`` / ``Limiter`` preset the defaults; ``Dynamics4`` / ``Compressor4``
/ ``Limiter4`` are 4-lane render wrappers (out0 = output, out1 = gain
reduction x 64, out3 = dry in0).
"""

import math

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

W = 16
LO, HI = -(1 << 15), (1 << 15) - 1
OCT = 256                               # Q8 log2 units per octave
LG_MIN = -16 * OCT
LOG_LUT = [round(math.log2(1 + i / 256) * 256) for i in range(256)]
EXP_LUT = [round(2 ** (i / 256) * 65536) for i in range(256)]
MAX_OCT = 4                             # gain up to 2**4 (+24 dB)
INSTANT = 1 << 16


def db_to_lg(db):
    return round(db / (20 * math.log10(2)) * OCT)


def coef_for_ms(ms, fs=48000):
    return min(INSTANT, round((1 - math.exp(-1 / (ms * 1e-3 * fs))) * 65536)) if ms > 0 else INSTANT


COMP_DEFAULTS = dict(threshold=db_to_lg(-24), slope=192, attack=coef_for_ms(1.0),
                     release=coef_for_ms(100.0), makeup=db_to_lg(6))
LIMIT_DEFAULTS = dict(threshold=db_to_lg(-0.5), slope=256, attack=INSTANT,
                      release=coef_for_ms(50.0), makeup=0)


def log2_q8(ax):
    """log2(ax / 32768) in Q8 (ax = 0 .. 32767)."""
    if ax == 0:
        return LG_MIN
    p = ax.bit_length() - 1
    idx = ((ax << (14 - p)) >> 6) & 0xFF
    return (p - 15) * OCT + LOG_LUT[idx]


def exp2_q16(g):
    """2**(g / 256) in Q16 (g Q8, may be negative)."""
    i, f = g >> 8, g & 0xFF
    lin = EXP_LUT[f]
    if i >= 0:
        return lin << min(i, MAX_OCT)
    return lin >> -i if -i < 18 else 0


class DynamicsModel:
    """Bit-exact reference: ``step(x, **params)`` -> ``(y, gr)``."""

    def __init__(self, defaults=COMP_DEFAULTS, **params):
        self.p = dict(defaults, **params)
        self.gs = 0

    def step(self, x, **params):
        p = self.p
        p.update(params)
        lg = log2_q8(min(abs(x), HI))
        over = lg - p["threshold"]
        gc = (over * min(p["slope"], 256)) >> 8 if over > 0 else 0
        diff = (gc << 8) - self.gs
        k = p["attack"] if diff > 0 else p["release"]
        self.gs += (diff * min(k, INSTANT)) >> 16
        g = min(p["makeup"], MAX_OCT * OCT) - (self.gs >> 8)
        lin = exp2_q16(g)
        y = min(max((x * lin + (1 << 15)) >> 16, LO), HI)
        return y, self.gs >> 8


def dynamics_model(x, sched=None, defaults=COMP_DEFAULTS, **params):
    m = DynamicsModel(defaults, **params)
    out = np.array([m.step(int(v), **(sched or {}).get(k, {})) for k, v in enumerate(x)],
                   dtype=np.int64).reshape(-1, 2)
    return out[:, 0], out[:, 1]


class Dynamics(wiring.Component):
    """Compressor / limiter core on one ASQ stream; see module docstring."""

    def __init__(self, defaults=COMP_DEFAULTS):
        self.defaults = dict(defaults)
        super().__init__({
            "i": In(stream.Signature(ASQ)),
            "o": Out(stream.Signature(ASQ)),
            "gr": Out(unsigned(13)),          # gain reduction, Q8 octaves (telemetry)
            "threshold": In(signed(13), init=self.defaults["threshold"]),
            "slope": In(unsigned(9), init=self.defaults["slope"]),
            "attack": In(unsigned(17), init=self.defaults["attack"]),
            "release": In(unsigned(17), init=self.defaults["release"]),
            "makeup": In(signed(13), init=self.defaults["makeup"]),
        })

    def elaborate(self, platform):
        m = Module()

        m.submodules.log_rom = log_rom = Memory(shape=unsigned(8), depth=256, init=LOG_LUT)
        m.submodules.exp_rom = exp_rom = Memory(shape=unsigned(17), depth=256, init=EXP_LUT)
        lrd = log_rom.read_port()
        erd = exp_rom.read_port()
        m.d.comb += [lrd.en.eq(1), erd.en.eq(1)]

        x = Signal(signed(W))
        ax = Signal(unsigned(15))
        m.d.comb += ax.eq(Mux(x == LO, HI, Mux(x < 0, -x, x)))
        # leading one
        p = Signal(range(15))
        for b in range(15):
            with m.If(ax[b]):
                m.d.comb += p.eq(b)
        sh = Signal(unsigned(4))
        norm = Signal(unsigned(15))
        m.d.comb += [sh.eq(14 - p), norm.eq(ax << sh)]
        m.d.comb += lrd.addr.eq(norm[6:14])

        lg = Signal(signed(14))
        gc = Signal(unsigned(14))
        gs = Signal(signed(24))
        g = Signal(signed(15))
        lin = Signal(unsigned(22))
        zero = Signal()
        p_r = Signal(range(15))

        slope = Signal(unsigned(9))
        m.d.comb += slope.eq(Mux(self.slope > 256, 256, self.slope))
        over = Signal(signed(15))
        m.d.comb += over.eq(lg - self.threshold)
        gc_c = Signal(unsigned(14))
        m.d.comb += gc_c.eq(Mux(over > 0, (over * slope) >> 8, 0))
        diff = Signal(signed(25))
        m.d.comb += diff.eq((gc << 8) - gs)
        k = Signal(unsigned(17))
        kraw = Signal(unsigned(17))
        m.d.comb += kraw.eq(Mux(diff > 0, self.attack, self.release))
        m.d.comb += k.eq(Mux(kraw > INSTANT, INSTANT, kraw))
        makeup = Signal(signed(13))
        m.d.comb += makeup.eq(Mux(self.makeup > MAX_OCT * OCT, MAX_OCT * OCT, self.makeup))
        g_c = Signal(signed(15))
        m.d.comb += g_c.eq(makeup - (gs >> 8))
        m.d.comb += [erd.addr.eq(g[:8]), self.gr.eq(gs >> 8)]
        oct_i = Signal(signed(8))
        m.d.comb += oct_i.eq(g >> 8)
        lin_c = Signal(unsigned(22))
        with m.If(oct_i >= 0):
            m.d.comb += lin_c.eq(erd.data << Mux(oct_i > MAX_OCT, MAX_OCT, oct_i)[:3])
        with m.Elif(oct_i > -18):
            m.d.comb += lin_c.eq(erd.data >> (-oct_i)[:5])
        with m.Else():
            m.d.comb += lin_c.eq(0)
        prod = Signal(signed(W + 24))
        m.d.comb += prod.eq(x * lin)
        y_raw = Signal(signed(W + 8))
        m.d.comb += y_raw.eq((prod + (1 << 15)) >> 16)

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += x.eq(self.i.payload.as_value())
                    m.next = "LOGRD"
            with m.State("LOGRD"):              # table read (sync port)
                m.d.sync += [zero.eq(ax == 0), p_r.eq(p)]
                m.next = "LOG"
            with m.State("LOG"):
                m.d.sync += lg.eq(Mux(zero, LG_MIN, (p_r - 15) * OCT + lrd.data))
                m.next = "GC"
            with m.State("GC"):
                m.d.sync += gc.eq(gc_c)
                m.next = "SMOOTH"
            with m.State("SMOOTH"):
                m.d.sync += gs.eq(gs + ((diff * k) >> 16))
                m.next = "GAIN"
            with m.State("GAIN"):
                m.d.sync += g.eq(g_c)
                m.next = "EXPRD"
            with m.State("EXPRD"):              # table read (sync port)
                m.next = "EXP"
            with m.State("EXP"):
                m.d.sync += lin.eq(lin_c)
                m.next = "OUT"
            with m.State("OUT"):
                m.d.sync += self.o.payload.as_value().eq(
                    Mux(y_raw > HI, HI, Mux(y_raw < LO, LO, y_raw)))
                m.next = "SEND"
            with m.State("SEND"):
                m.d.comb += self.o.valid.eq(1)
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m


class Compressor(Dynamics):
    def __init__(self):
        super().__init__(COMP_DEFAULTS)


class Limiter(Dynamics):
    def __init__(self):
        super().__init__(LIMIT_DEFAULTS)


class Dynamics4(wiring.Component):
    """4-lane render wrapper: out0 = output, out1 = gain reduction x 64,
    out3 = dry in0. Parameters as on ``Dynamics``."""

    def __init__(self, defaults=COMP_DEFAULTS):
        self.defaults = dict(defaults)
        super().__init__({
            "i": In(stream.Signature(data.ArrayLayout(ASQ, 4))),
            "o": Out(stream.Signature(data.ArrayLayout(ASQ, 4))),
            "threshold": In(signed(13), init=self.defaults["threshold"]),
            "slope": In(unsigned(9), init=self.defaults["slope"]),
            "attack": In(unsigned(17), init=self.defaults["attack"]),
            "release": In(unsigned(17), init=self.defaults["release"]),
            "makeup": In(signed(13), init=self.defaults["makeup"]),
        })

    def elaborate(self, platform):
        m = Module()
        m.submodules.dyn = d = Dynamics(self.defaults)
        for k in ("threshold", "slope", "attack", "release", "makeup"):
            m.d.comb += getattr(d, k).eq(getattr(self, k))
        dry = Signal(signed(W))
        m.d.comb += [
            d.i.valid.eq(self.i.valid),
            d.i.payload.as_value().eq(self.i.payload.as_value()[0:W]),
            self.i.ready.eq(d.i.ready),
        ]
        with m.If(self.i.valid & self.i.ready):
            m.d.sync += dry.eq(self.i.payload.as_value()[0:W])
        grs = Signal(unsigned(16))
        m.d.comb += grs.eq(Mux(d.gr > 511, 32767, d.gr << 6))
        m.d.comb += [
            self.o.valid.eq(d.o.valid),
            d.o.ready.eq(self.o.ready),
            self.o.payload.as_value().eq(Cat(d.o.payload.as_value(), grs, Const(0, 16), dry)),
        ]
        return m


class Compressor4(Dynamics4):
    def __init__(self):
        super().__init__(COMP_DEFAULTS)


class Limiter4(Dynamics4):
    def __init__(self):
        super().__init__(LIMIT_DEFAULTS)
