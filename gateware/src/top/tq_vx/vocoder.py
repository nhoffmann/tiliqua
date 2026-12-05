# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Filterbank channel vocoder (PLAN.md "FX set" 3, phase 2), variant d of the
float prototype (``vocoder_proto.py``): ``N_BANDS`` = 16 bands log-spaced
120 Hz .. 7.5 kHz, 4th-order band-passes (two identical 2nd-order stages, the
same filter on voice and carrier), envelope follower per band, sibilance
pass-through. Sample by sample: 0 samples added.

Filter stage (Chamberlin state-variable filter, input pre-scaled by ``q`` so
the band-pass peaks at unity), per sample::

    lp += (f * bp) >> 16
    hp  = ((q * (x - bp)) >> 16) - lp
    bp += (f * hp) >> 16            # stage output

``f`` ~ ``2 sin(pi fc / FS)`` (tuned so each band peaks at its centre, see
``tune_f``), ``q = 1 / Q`` (Q16). States, stage inputs and the
envelopes are Q24 in ``STATE_W`` = 28 bits (range +-8), saturated on write;
the input sample (Q15) enters shifted left by 9.

Per band ``b`` (voice ``m``, carrier ``c``):

1. ``m1 = stage(x_m)``, ``m2 = stage(m1)``; ``c1 = stage(x_c)``, ``c2 = stage(c1)``
2. envelope (unless ``freeze``): ``env += ((|m2| - env) * env_coef) >> 16``
   (one-pole, ``env_coef`` Q16: 136 = 10 ms)
3. ``acc += (c2 >> 10) * (env >> 10)``   (Q28)

Sibilance: the voice through a 4th-order Butterworth high-pass at ``SIB_HZ``:
two TPT (trapezoidal) SVF stages, ``tpt_hp`` (the Chamberlin high-pass output
rises towards Nyquist, +13 dB per stage at 6 kHz, so it is not used here)::

    v  = x - ((c1 * s1) >> 15) - s2      # c1 = k + g (Q15)
    hp = (a0 * v) >> 16                  # a0 = 1 / (1 + k g + g^2)
    t  = (g * hp) >> 16;  s1 += 2 t      # g = tan(pi fc / FS)
    u  = (g * (t + s1_old)) >> 16;  s2 += 2 u

Output: ``voc = clamp18(acc >> VOC_SHIFT)``, ``sib = clamp18(hp2 >> SIB_SHIFT)``,
``y = clamp16((voc * level + sib * sib_level) >> 14)`` (``level``,
``sib_level`` Q14).

Lanes: in0 = voice (modulator), in1 = carrier; out0 = vocoder, out1 = sibilance
path alone, out2 = band-sum alone (both after their gains), out3 = 0.

``VocoderModel`` is the bit-exact reference (numpy, vectorized over bands),
``Vocoder`` the Amaranth block.
"""

import math

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

FS = 48000
N_BANDS = 16
F_LO, F_HI = 120.0, 7500.0
SIB_HZ = 6000.0

COEF_FRAC = 16
STATE_FRAC = 24
STATE_W = 28
SMAX, SMIN = (1 << (STATE_W - 1)) - 1, -(1 << (STATE_W - 1))
IN_SHIFT = STATE_FRAC - 15
VCA_SHIFT = 10
VOC_SHIFT = 9            # band sum Q28 -> output scale (calibrated on the corpus)
SIB_SHIFT = 7            # sibilance Q24 -> Q15 x 4 (calibrated: 6 dB under the band sum at sib_level ~2.2)
LO, HI = -(1 << 15), (1 << 15) - 1
L18, H18 = -(1 << 17), (1 << 17) - 1

DEFAULTS = dict(level=22000, sib_level=36000, env_coef=136, freeze=0)   # level ~ voice RMS, sibilance 6 dB under the band sum (corpus-calibrated)


def env_coef_for_ms(ms):
    return round((1 - math.exp(-1 / (ms * 1e-3 * FS))) * (1 << COEF_FRAC))


def stage_response(f, q, freqs):
    """Complex response of one SVF stage (float f, q) at ``freqs`` (Hz):
    B (1 - z^-1)^2 + f q z^-1 (1 - z^-1) B + f^2 z^-1 B = f q (1 - z^-1) X."""
    z1 = np.exp(-2j * np.pi * np.asarray(freqs) / FS)
    a = 1 - z1
    return f * q * a / (a * a + f * q * z1 * a + f * f * z1)


def tune_f(fc, q):
    """f (float) whose stage response peaks at ``fc``: 2 sin(pi fc / FS) is
    exact at low frequencies, the Chamberlin SVF runs sharp towards FS / 6."""
    grid = np.geomspace(fc / 2, min(fc * 2, 0.49 * FS), 4000)
    lo, hi = 0.0, 2 * math.sin(math.pi * fc / FS) * 1.0001
    for _ in range(50):
        mid = (lo + hi) / 2
        pk = grid[np.argmax(np.abs(stage_response(mid, q, grid)))]
        lo, hi = (mid, hi) if pk < fc else (lo, mid)
    return (lo + hi) / 2


def band_coefs(n=N_BANDS, f_lo=F_LO, f_hi=F_HI):
    """(f, q) Q16 per band and the centres. Two identical stages: per-stage Q
    chosen so the cascade's -3 dB bandwidth equals the band spacing; f tuned
    so each band peaks at its centre."""
    centres = np.geomspace(f_lo, f_hi, n)
    r = (f_hi / f_lo) ** (1 / (n - 1))
    q_target = 1 / (math.sqrt(r) - 1 / math.sqrt(r))
    q_stage = 1 / (q_target * math.sqrt(math.sqrt(2) - 1))
    f = [round(tune_f(c, q_stage) * (1 << COEF_FRAC)) for c in centres]
    q = [round(q_stage * (1 << COEF_FRAC))] * n
    return f, q, centres


def tpt_coefs(fc, q_factor):
    """TPT (trapezoidal) SVF stage coefficients: (c1, a0, g) with c1 = k + g in
    Q15 (may exceed 2), a0 = 1 / (1 + k g + g^2) and g = tan(pi fc / FS) in Q16."""
    g = math.tan(math.pi * fc / FS)
    k = 1 / q_factor
    return (round((k + g) * (1 << 15)), round(1 / (1 + k * g + g * g) * (1 << COEF_FRAC)),
            round(g * (1 << COEF_FRAC)))


# sibilance: 4th-order Butterworth high-pass = two TPT stages (Q 0.541, 1.307)
SIB_STAGES = [tpt_coefs(SIB_HZ, 1 / (2 * math.cos(math.pi * (2 * k + 1) / 8))) for k in range(2)]


def tpt_hp(x, s1, s2, c1, a0, g):
    """One TPT SVF stage, high-pass output (Python ints). Returns (hp, s1, s2)."""
    v = x - ((c1 * s1) >> 15) - s2
    hp = _sat(((a0 * v) >> COEF_FRAC))
    t = (g * hp) >> COEF_FRAC
    s1n = _sat(s1 + 2 * t)               # bp = t + s1, s1 = t + bp
    bp = t + s1
    u = (g * bp) >> COEF_FRAC
    s2n = _sat(s2 + 2 * u)               # lp = u + s2, s2 = u + lp
    return int(hp), int(s1n), int(s2n)


def _sat(v, lo=SMIN, hi=SMAX):
    return np.minimum(np.maximum(v, lo), hi)


def stage(x, lp, bp, f, q):
    """One SVF stage (numpy int64, elementwise). Returns (lp, hp, bp) new."""
    lp = _sat(lp + ((f * bp) >> COEF_FRAC))
    hp = _sat(((q * (x - bp)) >> COEF_FRAC) - lp)
    bp = _sat(bp + ((f * hp) >> COEF_FRAC))
    return lp, hp, bp


class VocoderModel:
    """Bit-exact reference; ``step(x_mod, x_car)`` per sample -> (y, sib, voc)."""

    def __init__(self, n=N_BANDS):
        f, q, _ = band_coefs(n)
        self.f = np.array(f, dtype=np.int64)
        self.q = np.array(q, dtype=np.int64)
        z = lambda: np.zeros(n, dtype=np.int64)
        self.m = [z(), z(), z(), z()]        # lp1, bp1, lp2, bp2
        self.c = [z(), z(), z(), z()]
        self.env = z()
        self.sib = [0, 0, 0, 0]          # s1, s2 of the two TPT stages
        self.p = dict(DEFAULTS)

    def _path(self, st, x):
        lp1, _, bp1 = stage(x, st[0], st[1], self.f, self.q)
        lp2, _, bp2 = stage(bp1, st[2], st[3], self.f, self.q)
        st[:] = [lp1, bp1, lp2, bp2]
        return bp2

    def step(self, x_mod, x_car, **params):
        p = self.p
        p.update(params)
        xm = np.int64(x_mod) << IN_SHIFT
        xc = np.int64(x_car) << IN_SHIFT
        m2 = self._path(self.m, xm)
        c2 = self._path(self.c, xc)
        if not p["freeze"]:
            rect = _sat(np.abs(m2))
            self.env = _sat(self.env + (((rect - self.env) * p["env_coef"]) >> COEF_FRAC))
        acc = int(np.sum((c2 >> VCA_SHIFT) * (self.env >> VCA_SHIFT)))
        # sibilance high-pass (scalar, TPT stages)
        s = self.sib
        hp1, s[0], s[1] = tpt_hp(int(xm), s[0], s[1], *SIB_STAGES[0])
        hp2, s[2], s[3] = tpt_hp(hp1, s[2], s[3], *SIB_STAGES[1])
        voc = min(max(acc >> VOC_SHIFT, L18), H18)
        sib = min(max(int(hp2) >> SIB_SHIFT, L18), H18)
        a = voc * p["level"]
        b = sib * p["sib_level"]
        clamp = lambda v: min(max(v >> 14, LO), HI)
        return clamp(a + b), clamp(b), clamp(a)


def vocoder_model(x_mod, x_car, **params):
    m = VocoderModel()
    m.p.update(params)
    out = np.zeros((len(x_mod), 3), dtype=np.int64)
    for k in range(len(x_mod)):
        out[k] = m.step(int(x_mod[k]), int(x_car[k]))
    return out


class Vocoder(wiring.Component):
    """Filterbank vocoder block (4 lanes: in0 voice, in1 carrier; out0 output,
    out1 sibilance alone, out2 band sum alone). See module docstring.

    One shared multiplier (registered operands and product, 3 clocks per
    multiply), band states in a 16-word RAM (one word per band: 8 filter
    states + envelope). ~16 * 14 + 8 multiplies -> ~750 clocks per sample.
    """

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    level: In(unsigned(16), init=DEFAULTS["level"])
    sib_level: In(unsigned(16), init=DEFAULTS["sib_level"])
    env_coef: In(unsigned(16), init=DEFAULTS["env_coef"])
    freeze: In(1, init=DEFAULTS["freeze"])

    def __init__(self, n=N_BANDS):
        self.n = n
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        n = self.n
        f_tab, q_tab, _ = band_coefs(n)

        def sat(sig_w, expr, lo=SMIN, hi=SMAX):
            """Saturating assignment target helper: returns a comb Signal."""
            s = Signal(signed(STATE_W))
            with m.If(expr > hi):
                m.d.comb += s.eq(hi)
            with m.Elif(expr < lo):
                m.d.comb += s.eq(lo)
            with m.Else():
                m.d.comb += s.eq(expr)
            return s

        def reg(name):
            return Signal(signed(STATE_W), name=name)

        # band state registers (loaded from / stored to RAM per band)
        names = ["m_lp1", "m_bp1", "m_lp2", "m_bp2", "c_lp1", "c_bp1", "c_lp2", "c_bp2", "env"]
        r = {k: reg(k) for k in names}
        sib = {k: reg("s_" + k) for k in ["s1a", "s2a", "s1b", "s2b"]}
        tmp_v = Signal(signed(32))
        bpt = Signal(signed(30))
        hp = reg("hp")
        xm, xc = reg("xm"), reg("xc")
        acc = Signal(signed(40))
        ya = Signal(signed(36))
        yb = Signal(signed(36))
        band = Signal(range(n))

        m.submodules.mem = mem = Memory(shape=unsigned(STATE_W * len(names)), depth=n, init=[])
        rport = mem.read_port()
        wport = mem.write_port()
        m.d.comb += [
            rport.en.eq(1),
            rport.addr.eq(band),
            wport.addr.eq(band),
            wport.data.eq(Cat(*[r[k] for k in names])),
        ]

        fb = Signal(signed(18))
        qb = Signal(signed(18))
        m.d.comb += [fb.eq(Array(Const(v, 18) for v in f_tab)[band]),
                     qb.eq(Array(Const(v, 18) for v in q_tab)[band])]

        # shared multiplier
        a_r = Signal(signed(18))
        b_r = Signal(signed(32))
        p_r = Signal(signed(50))
        m.d.sync += p_r.eq(a_r * b_r)
        ps = Signal(signed(34))          # product >> COEF_FRAC
        ps15 = Signal(signed(35))        # product >> 15 (Q15 coefficients)
        m.d.comb += [ps.eq(p_r >> COEF_FRAC), ps15.eq(p_r >> 15)]

        # programs: (operand a, operand b, consume(m) -> None)
        def stage_ops(x_in, lp, bp, f, q):
            return [
                (f, bp, lambda: m.d.sync.__iadd__(lp.eq(sat(None, lp + ps)))),
                (q, x_in - bp, lambda: m.d.sync.__iadd__(hp.eq(sat(None, ps - lp)))),
                (f, hp, lambda: m.d.sync.__iadd__(bp.eq(sat(None, bp + ps)))),
            ]

        rect = Signal(signed(STATE_W + 1))
        m.d.comb += rect.eq(Mux(r["m_bp2"] < 0, -r["m_bp2"], r["m_bp2"]))
        rect_s = sat(None, rect)

        def env_consume():
            with m.If(~self.freeze):
                m.d.sync += r["env"].eq(sat(None, r["env"] + ps))

        band_prog = (
            stage_ops(xm, r["m_lp1"], r["m_bp1"], fb, qb)
            + stage_ops(r["m_bp1"], r["m_lp2"], r["m_bp2"], fb, qb)
            + stage_ops(xc, r["c_lp1"], r["c_bp1"], fb, qb)
            + stage_ops(r["c_bp1"], r["c_lp2"], r["c_bp2"], fb, qb)
            + [(self.env_coef, rect_s - r["env"], env_consume),
               (r["env"] >> VCA_SHIFT, r["c_bp2"] >> VCA_SHIFT,
                lambda: m.d.sync.__iadd__(acc.eq(acc + p_r)))]
        )
        def tpt_ops(x_in, s1, s2, c1, a0, g):
            def c_v():
                m.d.sync += tmp_v.eq(x_in - ps15 - s2)

            def c_t():
                m.d.sync += [s1.eq(sat(None, s1 + 2 * ps)), bpt.eq(ps + s1)]

            return [
                (c1, s1, c_v),
                (a0, tmp_v, lambda: m.d.sync.__iadd__(hp.eq(sat(None, ps)))),
                (g, hp, c_t),
                (g, bpt, lambda: m.d.sync.__iadd__(s2.eq(sat(None, s2 + 2 * ps)))),
            ]

        sib_prog = (
            tpt_ops(xm, sib["s1a"], sib["s2a"], *SIB_STAGES[0])
            + tpt_ops(hp, sib["s1b"], sib["s2b"], *SIB_STAGES[1])
        )

        voc = Signal(signed(18))
        sib_o = Signal(signed(18))
        voc_raw = Signal(signed(40))
        sib_raw = Signal(signed(STATE_W))
        m.d.comb += [voc_raw.eq(acc >> VOC_SHIFT), sib_raw.eq(hp >> SIB_SHIFT)]
        m.d.comb += [
            voc.eq(Mux(voc_raw > H18, H18, Mux(voc_raw < L18, L18, voc_raw))),
            sib_o.eq(Mux(sib_raw > H18, H18, Mux(sib_raw < L18, L18, sib_raw))),
        ]
        out_prog = [
            (self.level, voc, lambda: m.d.sync.__iadd__(ya.eq(p_r))),
            (self.sib_level, sib_o, lambda: m.d.sync.__iadd__(yb.eq(p_r))),
        ]

        def clamp16(expr):
            s = Signal(signed(16))
            with m.If(expr > HI):
                m.d.comb += s.eq(HI)
            with m.Elif(expr < LO):
                m.d.comb += s.eq(LO)
            with m.Else():
                m.d.comb += s.eq(expr)
            return s

        y0 = clamp16((ya + yb) >> 14)
        y1 = clamp16(yb >> 14)
        y2 = clamp16(ya >> 14)

        def emit(prog, prefix, after):
            """3 states per multiply: latch operands, multiply, consume."""
            for k, (a, b, consume) in enumerate(prog):
                nxt = f"{prefix}{k + 1}_L" if k + 1 < len(prog) else after
                with m.State(f"{prefix}{k}_L"):
                    m.d.sync += [a_r.eq(a), b_r.eq(b)]
                    m.next = f"{prefix}{k}_M"
                with m.State(f"{prefix}{k}_M"):
                    m.next = f"{prefix}{k}_C"
                with m.State(f"{prefix}{k}_C"):
                    consume()
                    m.next = nxt

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += [
                        xm.eq(self.i.payload[0].as_value().as_signed() << IN_SHIFT),
                        xc.eq(self.i.payload[1].as_value().as_signed() << IN_SHIFT),
                        acc.eq(0),
                        band.eq(0),
                    ]
                    m.next = "RD"
            with m.State("RD"):                 # RAM read of band state (sync port)
                m.next = "LD"
            with m.State("LD"):
                m.d.sync += [r[k].eq(rport.data[STATE_W * j: STATE_W * (j + 1)].as_signed())
                             for j, k in enumerate(names)]
                m.next = "B0_L"
            emit(band_prog, "B", "ST")
            with m.State("ST"):
                m.d.comb += wport.en.eq(1)
                with m.If(band == n - 1):
                    m.next = "S0_L"
                with m.Else():
                    m.d.sync += band.eq(band + 1)
                    m.next = "RD"
            emit(sib_prog, "S", "O0_L")
            emit(out_prog, "O", "SEND")
            with m.State("SEND"):
                m.d.comb += [
                    self.o.valid.eq(1),
                    self.o.payload.as_value().eq(Cat(y0, y1, y2, Const(0, 16))),
                ]
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m
