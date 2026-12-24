# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Dynamics (PLAN.md "Compressor and output limiter"): voice compressor and
output limiter on one core. Feed-forward, log domain, no lookahead: 0 samples
added.

Per sample ``x`` (raw signed 16-bit), in this order (all levels in log2 units
Q8: 256 = one octave = 6.02 dB, 0 = full scale):

1. Level: ``lg = log2(|x| / 32768)`` - leading-one position plus a 256-entry
   table for the mantissa; ``|x| = 0`` -> ``LG_MIN`` (-16 octaves).
2. Static curve: ``over = lg - threshold`` (``+ (mk >> 6)``, this sample's
   slewed makeup, on ``pre`` channels: the limiter, so its ceiling holds at the
   output however hard the makeup pushes; before 2026-12-15 a positive makeup
   was applied after the detection and clipped instead); gain reduction
   ``gc = (over * slope) >> 8`` above the threshold, else 0. ``slope`` = 1 - 1/ratio
   (Q8: 0 = 1:1, 128 = 2:1, 192 = 4:1, 256 = inf:1 limiting).
3. Smoothing (log domain): ``gs`` (Q16 = Q8 << 8) moves toward ``gc``:
   ``gs += ((gc << 8) - gs) * k >> 16`` with ``k = attack`` when the reduction
   grows, else ``release`` (Q16; 65536 = instant).
4. Gain: ``makeup`` is slewed per sample in the log domain (``mk`` = Q8 << 6,
   one-pole 64 samples, steps rounded away from zero, as the other slews), so
   it can also serve as a click-free output level (the limiter's makeup is the
   master level, down to -16 octaves = silent). ``g = (mk >> 6) - (gs >> 8)``
   (Q8 log2), linear ``lin = EXP[g & 255] << (g >> 8)``
   (table of 2**(f/256) in Q16; shifts right for negative octaves).
5. Output ``y = clamp((x * lin + 2**15) >> 16)``.

Compressor defaults: threshold -24 dBFS, 4:1, attack ~1 ms, release ~100 ms,
makeup +6 dB; ranges reach heavy squash (inf:1, instant attack, +24 dB
makeup). Limiter: inf:1 with instant attack on the current sample, so a
peak is pulled to the ceiling within the same sample - overshoot at most the
log table resolution (<= 0.05 dB: the mantissa index truncates), so no soft
clipper is needed; ``threshold`` = ceiling at the output, makeup included
(-0.5 dBFS default), release 50 ms; the makeup (master level + push, up to
+24 dB) drives the signal into it.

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
MK_FRAC = 6                             # makeup slew: fraction bits / shift (64 samples)
MK_SHIFT = 6


def db_to_lg(db):
    return round(db / (20 * math.log10(2)) * OCT)


def coef_for_ms(ms, fs=48000):
    return min(INSTANT, round((1 - math.exp(-1 / (ms * 1e-3 * fs))) * 65536)) if ms > 0 else INSTANT


COMP_DEFAULTS = dict(threshold=db_to_lg(-24), slope=192, attack=coef_for_ms(1.0),
                     release=coef_for_ms(100.0), makeup=db_to_lg(6))
# ``pre`` (static, not a parameter): the makeup counts in the detection, so the
# threshold holds at the output however hard the makeup pushes (limiter)
LIMIT_DEFAULTS = dict(threshold=db_to_lg(-0.5), slope=256, attack=INSTANT,
                      release=coef_for_ms(50.0), makeup=0, pre=True)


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
        self.mk = defaults["makeup"] << MK_FRAC

    def step(self, x, **params):
        p = self.p
        p.update(params)
        diff = (min(p["makeup"], MAX_OCT * OCT) << MK_FRAC) - self.mk
        self.mk += (diff + (1 << MK_SHIFT) - 1) >> MK_SHIFT if diff > 0 else diff >> MK_SHIFT
        lg = log2_q8(min(abs(x), HI))
        over = lg - p["threshold"] + ((self.mk >> MK_FRAC) if p.get("pre") else 0)
        gc = (over * min(p["slope"], 256)) >> 8 if over > 0 else 0
        diff = (gc << 8) - self.gs
        k = p["attack"] if diff > 0 else p["release"]
        self.gs += (diff * min(k, INSTANT)) >> 16
        g = (self.mk >> MK_FRAC) - (self.gs >> 8)
        lin = exp2_q16(g)
        y = min(max((x * lin + (1 << 15)) >> 16, LO), HI)
        return y, self.gs >> 8


def dynamics_model(x, sched=None, defaults=COMP_DEFAULTS, **params):
    m = DynamicsModel(defaults, **params)
    out = np.array([m.step(int(v), **(sched or {}).get(k, {})) for k, v in enumerate(x)],
                   dtype=np.int64).reshape(-1, 2)
    return out[:, 0], out[:, 1]


PARAMS = ("threshold", "slope", "attack", "release", "makeup")


def _param_ports(defaults, sfx=""):
    return {
        f"threshold{sfx}": In(signed(13), init=defaults["threshold"]),
        f"slope{sfx}": In(unsigned(9), init=defaults["slope"]),
        f"attack{sfx}": In(unsigned(17), init=defaults["attack"]),
        f"release{sfx}": In(unsigned(17), init=defaults["release"]),
        f"makeup{sfx}": In(signed(13), init=defaults["makeup"]),
    }


class DynamicsBank(wiring.Component):
    """Several dynamics channels (e.g. compressor + limiter) on one
    time-multiplexed core: one FSM, one 18x18 multiplier, shared log / exp
    tables; per channel only the smoothing state ``gs`` and the parameters.
    Channel ``c`` has ports ``i_c``, ``o_c``, ``gr_c``, ``threshold_c`` ...;
    each channel is bit-exact to its own ``DynamicsModel``. A sample takes
    ~17 clocks, channels are served in arrival order (lowest index first).

    All multiplies go through one registered 18x18 multiplier (operands latched,
    product registered): ``over * slope``; ``diff * k`` as two partial products
    (``diff = hi * 4096 + lo``, exact); ``x * EXP[f]`` with the octave shift
    applied after the multiply (exact: the right shift of the table value
    happens before, as in the model).
    """

    def __init__(self, defaults_list):
        self.defaults_list = [dict(d) for d in defaults_list]
        ports = {}
        for c, d in enumerate(self.defaults_list):
            ports[f"i_{c}"] = In(stream.Signature(ASQ))
            ports[f"o_{c}"] = Out(stream.Signature(ASQ))
            ports[f"gr_{c}"] = Out(unsigned(13))
            ports.update(_param_ports(d, f"_{c}"))
        super().__init__(ports)

    def port(self, name, c):
        return getattr(self, f"{name}_{c}")

    def elaborate(self, platform):
        m = Module()
        n = len(self.defaults_list)

        m.submodules.log_rom = log_rom = Memory(shape=unsigned(8), depth=256, init=LOG_LUT)
        m.submodules.exp_rom = exp_rom = Memory(shape=unsigned(17), depth=256, init=EXP_LUT)
        lrd = log_rom.read_port()
        erd = exp_rom.read_port()
        m.d.comb += [lrd.en.eq(1), erd.en.eq(1)]

        ch = Signal(range(max(n, 2)))
        gs_all = Array(Signal(signed(24), name=f"gs{c}") for c in range(n))
        gs = gs_all[ch]
        mk_all = Array(Signal(signed(13 + MK_FRAC), init=d["makeup"] << MK_FRAC, name=f"mk{c}")
                       for c, d in enumerate(self.defaults_list))
        mk = mk_all[ch]
        for c in range(n):
            m.d.comb += self.port("gr", c).eq(gs_all[c] >> 8)

        def sel(name):
            return Array(self.port(name, c) for c in range(n))[ch]

        # shared multiplier
        ma = Signal(signed(18))
        mb = Signal(signed(18))
        pr = Signal(signed(36))

        x = Signal(signed(W))
        ax = Signal(unsigned(15))
        m.d.comb += ax.eq(Mux(x == LO, HI, Mux(x < 0, -x, x)))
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
        g = Signal(signed(15))
        zero = Signal()
        p_r = Signal(range(15))
        d_r = Signal(signed(25))
        k_r = Signal(unsigned(17))
        acc = Signal(signed(36))
        shl = Signal(range(MAX_OCT + 1))

        slope = Signal(unsigned(9))
        slope_in = sel("slope")
        m.d.comb += slope.eq(Mux(slope_in > 256, 256, slope_in))
        over = Signal(signed(15))
        pre = Array(Const(int(bool(d.get("pre"))), 1) for d in self.defaults_list)[ch]
        diff = Signal(signed(25))
        m.d.comb += diff.eq((gc << 8) - gs)
        kraw = Signal(unsigned(17))
        m.d.comb += kraw.eq(Mux(diff > 0, sel("attack"), sel("release")))
        makeup = Signal(signed(13))
        mk_in = sel("makeup")
        m.d.comb += makeup.eq(Mux(mk_in > MAX_OCT * OCT, MAX_OCT * OCT, mk_in))
        mk_diff = Signal(signed(13 + MK_FRAC + 2))
        m.d.comb += mk_diff.eq((makeup << MK_FRAC) - mk)
        mk_n = Signal(signed(13 + MK_FRAC))
        # rounded away from zero: floor, + 1 (carry-in) when rising and any
        # shifted-out bit is set
        m.d.comb += mk_n.eq(mk + (mk_diff >> MK_SHIFT)
                            + ((mk_diff > 0) & (mk_diff[:MK_SHIFT] != 0)))
        # makeup in the detection (``pre`` channels): the makeup slewed this
        # sample (mk_n; mk itself updates in GAIN). ``thr_r`` = threshold minus
        # that makeup, registered in LOGRD (timing: channel select -> makeup
        # slew -> sum was a critical path)
        thr_r = Signal(signed(15))
        m.d.comb += over.eq(lg - thr_r)
        m.d.comb += erd.addr.eq(g[:8])
        oct_i = Signal(signed(8))
        m.d.comb += oct_i.eq(g >> 8)
        y_raw = Signal(signed(W + 8))
        m.d.comb += y_raw.eq(((pr << shl) + (1 << 15)) >> 16)

        with m.FSM():
            with m.State("IDLE"):
                for c in reversed(range(n)):
                    with m.If(self.port("i", c).valid):
                        m.d.sync += ch.eq(c)
                with m.If(Cat(self.port("i", c).valid for c in range(n)).any()):
                    m.next = "TAKE"
            with m.State("TAKE"):
                for c in range(n):
                    with m.If(ch == c):
                        m.d.comb += self.port("i", c).ready.eq(1)
                        m.d.sync += x.eq(self.port("i", c).payload.as_value())
                m.next = "LOGRD"
            with m.State("LOGRD"):              # table read (sync port)
                m.d.sync += [zero.eq(ax == 0), p_r.eq(p),
                             thr_r.eq(sel("threshold") - Mux(pre, mk_n >> MK_FRAC, 0))]
                m.next = "LOG"
            with m.State("LOG"):
                m.d.sync += lg.eq(Mux(zero, LG_MIN, (p_r - 15) * OCT + lrd.data))
                m.next = "GC_OP"
            with m.State("GC_OP"):
                m.d.sync += [ma.eq(over), mb.eq(slope)]
                m.next = "GC_MUL"
            with m.State("GC_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "GC"
            with m.State("GC"):
                m.d.sync += gc.eq(Mux(over > 0, pr >> 8, 0))
                m.next = "SM_OP"
            with m.State("SM_OP"):
                k = Mux(kraw > INSTANT, INSTANT, kraw)
                m.d.sync += [d_r.eq(diff), k_r.eq(k), ma.eq(diff[:12]), mb.eq(k)]
                m.next = "SM_MUL_LO"
            with m.State("SM_MUL_LO"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "SM_HI"
            with m.State("SM_HI"):
                m.d.sync += [acc.eq(pr), ma.eq(d_r >> 12), mb.eq(k_r)]
                m.next = "SM_MUL_HI"
            with m.State("SM_MUL_HI"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "SMOOTH"
            with m.State("SMOOTH"):
                m.d.sync += gs.eq(gs + (((pr << 12) + acc) >> 16))
                m.next = "GAIN"
            with m.State("GAIN"):
                m.d.sync += [g.eq((mk_n >> MK_FRAC) - (gs >> 8)), mk.eq(mk_n)]
                m.next = "EXPRD"
            with m.State("EXPRD"):              # table read (sync port)
                m.next = "EXP"
            with m.State("EXP"):
                m.d.sync += ma.eq(x)
                with m.If(oct_i >= 0):
                    m.d.sync += [mb.eq(erd.data), shl.eq(Mux(oct_i > MAX_OCT, MAX_OCT, oct_i))]
                with m.Elif(oct_i > -18):
                    m.d.sync += [mb.eq(erd.data >> (-oct_i)[:5]), shl.eq(0)]
                with m.Else():
                    m.d.sync += [mb.eq(0), shl.eq(0)]
                m.next = "OUT_MUL"
            with m.State("OUT_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "OUT"
            with m.State("OUT"):
                y = Mux(y_raw > HI, HI, Mux(y_raw < LO, LO, y_raw))
                for c in range(n):
                    m.d.sync += self.port("o", c).payload.as_value().eq(y)
                m.next = "SEND"
            with m.State("SEND"):
                for c in range(n):
                    with m.If(ch == c):
                        m.d.comb += self.port("o", c).valid.eq(1)
                        with m.If(self.port("o", c).ready):
                            m.next = "IDLE"

        return m


class Dynamics(wiring.Component):
    """Single dynamics channel (``DynamicsBank`` with one channel); see module
    docstring. Ports ``i`` / ``o`` / ``gr`` and the parameters."""

    def __init__(self, defaults=COMP_DEFAULTS):
        self.defaults = dict(defaults)
        super().__init__({
            "i": In(stream.Signature(ASQ)),
            "o": Out(stream.Signature(ASQ)),
            "gr": Out(unsigned(13)),          # gain reduction, Q8 octaves (telemetry)
            **_param_ports(self.defaults),
        })

    def elaborate(self, platform):
        m = Module()
        m.submodules.bank = bank = DynamicsBank([self.defaults])
        wiring.connect(m, wiring.flipped(self.i), bank.i_0)
        wiring.connect(m, bank.o_0, wiring.flipped(self.o))
        m.d.comb += self.gr.eq(bank.gr_0)
        for k in PARAMS:
            m.d.comb += bank.port(k, 0).eq(getattr(self, k))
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
