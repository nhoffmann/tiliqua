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

Per sample, two passes over the bands (voice first, so band shift can use
any voice band's new envelope):

1. Voice pass, band ``b``: ``m1 = stage(x_m)``, ``m2 = stage(m1)``; envelope
   (unless frozen: ``freeze`` or bit ``b`` of ``freeze_mask``):
   ``env += ((|m2| - env) * k) >> 16`` with ``k = env_atk`` when rising, else
   ``env_rel`` (Q16: 65535 = instant, 136 = 10 ms, 1 = ~1.4 s).
2. Carrier pass, band ``b``: ``c1 = stage(x_c)``, ``c2 = stage(c1)``; source
   band ``s = b - shift`` (``shift`` -15..15: formant shift; out of range ->
   silent, or wrapped mod 16 with ``rotate``); muted bands (``mute_mask``)
   target 0. The band's VCA gain follows the target through a fast one-pole
   (``g += ((target - g) * GAIN_SLEW) >> 16``, 0.5 ms), so shift / rotate /
   mask changes glide instead of clicking: ``acc += (c2 >> 10) * (g >> 10)``
   (Q28).

Sibilance: the voice through a 4th-order Butterworth high-pass at ``SIB_HZ``:
two TPT (trapezoidal) SVF stages, ``tpt_hp`` (the Chamberlin high-pass output
rises towards Nyquist, +13 dB per stage at 6 kHz, so it is not used here)::

    v  = x - ((c1 * s1) >> 15) - s2      # c1 = k + g (Q15)
    hp = (a0 * v) >> 16                  # a0 = 1 / (1 + k g + g^2)
    t  = (g * hp) >> 16;  s1 += 2 t      # g = tan(pi fc / FS)
    u  = (g * (t + s1_old)) >> 16;  s2 += 2 u

Output: ``voc = clamp18(acc >> VOC_SHIFT)``, ``sib = clamp18(hp2 >> SIB_SHIFT)``,
``y = clamp16((voc * level + sib * sib_level + x * dry_level) >> 14)``
(``level``, ``sib_level``, ``dry_level`` Q14; ``x`` = the voice input, raw):
the vocoder is also the dry / vocoder mixer of the chain. The three levels
are slewed per sample (one-pole 64 samples, steps rounded away from zero, as
``mix.py`` / ``drive.py``), so level moves never zipper.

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

from top.tq_vx.slew import SharedSlew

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
GAIN_SLEW = 2685         # Q16 one-pole on each carrier band's VCA gain: tau 24 samples (0.5 ms)
VOC_SHIFT = 9            # band sum Q28 -> output scale (calibrated on the corpus)
SIB_SHIFT = 7            # sibilance Q24 -> Q15 x 4 (calibrated: 6 dB under the band sum at sib_level ~2.2)
LO, HI = -(1 << 15), (1 << 15) - 1
L18, H18 = -(1 << 17), (1 << 17) - 1

# ---- VSM 201 voicing (docs/VSM201.md, user decision 2026-12-10: variant f + emphasis) ----
# bark-spaced centres 150 Hz .. 7 kHz, 3rd-order Butterworth band-passes (width
# 0.75 x the local spacing: neighbours cross at ~-8 dB as in the VSM), each as
# three Chamberlin stages with their own (f, q) mapped exactly from the
# Butterworth poles; the cascade gain correction and the channel emphasis (fitted
# on the Sennheiser demo's noise-carrier recording, vsm_proto.fit_emphasis) sit in
# one constant per band on the carrier side. V/UV: the envelope of band
# VSM_HI_BAND (~5.4 kHz) against 3/8 of the sum of bands 0..VSM_LO_N-1 (<= 800 Hz);
# unvoiced -> the carrier crossfades (2 ms) to hiss (LFSR, uniform) at the
# carrier's envelope level. The sibilance path is off in this voicing.
VSM_BW = 0.75
VSM_EMPH_DB = [-3.3, -2.8, -2.6, -2.1, -0.9, -0.1, 0.6, 2.0, 2.7, 2.9, 3.4, 3.6, 2.6, 0.6, -2.1, -4.5]
VSM_HI_BAND = 14
VSM_LO_N = 5
VOC_SHIFT_VSM = 5        # band sum Q28 -> output scale for the VSM voicing
VSM_KC_MAX = 1.55        # largest carrier-side constant (calibrated on the spoken corpus: same RMS as classic)
K_CAR_ENV = 257          # Q16 one-pole, 30 Hz: carrier envelope for the hiss level
K_UV = 681               # Q16 one-pole, ~2 ms: V/UV crossfade
U_ONE = 1 << 16
LFSR_TAPS = 0x80200003   # 32-bit Galois LFSR (maximal)


def _bark(f):
    return 26.81 * f / (1960.0 + f) - 0.53


def _bark_inv(z):
    return 1960.0 * (z + 0.53) / (26.28 - z)


def vsm_coefs(n=N_BANDS):
    """VSM voicing tables: per band ``[(f, q) x 3]`` (Q16), the carrier-side
    constant ``kc`` (Q16, max ``VSM_KC_MAX``) and the centres."""
    from scipy import signal
    c = _bark_inv(np.linspace(_bark(150.0), _bark(7000.0), n))
    g = np.diff(np.log2(c))
    sp = np.concatenate([[g[0]], (g[:-1] + g[1:]) / 2, [g[-1]]])
    secs, gains = [], []
    for ci, w in zip(c, VSM_BW * sp):
        lo, hi = ci * 2 ** (-w / 2), min(ci * 2 ** (w / 2), 0.45 * FS)
        sos = signal.butter(3, [lo, hi], btype="bandpass", fs=FS, output="sos")
        st = []
        for row in sos:
            pole = np.roots(row[3:])[0]
            r, th = abs(pole), abs(np.angle(pole))
            f = math.sqrt(1 + r * r - 2 * r * math.cos(th))
            st.append((round(f * (1 << COEF_FRAC)), round((1 - r * r) / f * (1 << COEF_FRAC))))
        h = 1.0
        for fq, qq in st:
            h *= stage_response(fq / (1 << COEF_FRAC), qq / (1 << COEF_FRAC), [ci])[0]
        secs.append(st)
        gains.append(abs(h))
    kc = 10 ** (np.array(VSM_EMPH_DB) / 20) / np.array(gains) ** 2
    kc = [round(v * VSM_KC_MAX * (1 << COEF_FRAC)) for v in kc / kc.max()]
    return secs, kc, c


def lfsr_step(s):
    return (s >> 1) ^ (LFSR_TAPS if s & 1 else 0)


DEFAULTS = dict(level=22000, sib_level=36000,      # level ~ voice RMS, sibilance 6 dB under the band sum (corpus-calibrated)
                env_atk=136, env_rel=136,           # Q16 one-pole coefficients: 136 = 10 ms, 65535 = instant, 1 = ~1.4 s
                shift=0, rotate=0,                  # band shift: carrier band b <- voice band b - shift
                freeze=0, freeze_mask=0, mute_mask=0,
                dry_level=0,                        # Q14: dry voice mixed into out0
                voicing=0)                          # 0 classic, 1 VSM 201
LEVELS = ("level", "sib_level", "dry_level")         # slewed
SLEW_SHIFT = 6
SLEW_FRAC = 6


def _slew(acc, target):
    diff = (target << SLEW_FRAC) - acc
    if diff > 0:
        return acc + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT)
    return acc + (diff >> SLEW_SHIFT)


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
        secs, kc, _ = vsm_coefs(n)
        self.vf = [np.array([b[s][0] for b in secs], dtype=np.int64) for s in range(3)]
        self.vq = [np.array([b[s][1] for b in secs], dtype=np.int64) for s in range(3)]
        self.kc = np.array(kc, dtype=np.int64)
        z = lambda: np.zeros(n, dtype=np.int64)
        self.m = [z() for _ in range(6)]   # lp1, bp1, lp2, bp2, lp3, bp3
        self.c = [z() for _ in range(6)]
        self.env = z()
        self.g = z()                      # carrier band VCA gains
        self.sib = [0, 0, 0, 0]          # s1, s2 of the two TPT stages
        self.ce = 0                      # VSM: carrier envelope (Q24)
        self.u = 0                       # VSM: unvoiced crossfade (Q16)
        self.lfsr = 1
        self.p = dict(DEFAULTS)
        self.lv = {k: DEFAULTS[k] << SLEW_FRAC for k in LEVELS}

    def _path(self, st, x, vsm):
        if vsm:
            fs, qs = self.vf, self.vq
        else:
            fs, qs = [self.f, self.f], [self.q, self.q]
        y = x
        for k in range(len(fs)):
            lp, _, bp = stage(y, st[2 * k], st[2 * k + 1], fs[k], qs[k])
            st[2 * k], st[2 * k + 1] = lp, bp
            y = bp
        return y

    def step(self, x_mod, x_car, **params):
        p = self.p
        p.update(params)
        vsm = bool(p["voicing"])
        for k in LEVELS:
            self.lv[k] = _slew(self.lv[k], p[k])
        lv = {k: self.lv[k] >> SLEW_FRAC for k in LEVELS}
        self.lfsr = lfsr_step(self.lfsr)
        n = len(self.f)
        xm = np.int64(x_mod) << IN_SHIFT
        xc = np.int64(x_car) << IN_SHIFT
        # voice pass
        m2 = self._path(self.m, xm, vsm)
        rect = _sat(np.abs(m2))
        k = np.where(rect > self.env, p["env_atk"], p["env_rel"]).astype(np.int64)
        upd = _sat(self.env + (((rect - self.env) * k) >> COEF_FRAC))
        bits = np.arange(n)
        frozen = np.full(n, bool(p["freeze"])) | (((p["freeze_mask"] >> bits) & 1) == 1)
        self.env = np.where(frozen, self.env, upd)
        if vsm:
            # V/UV and the carrier / hiss crossfade (scalar, after the voice pass)
            elo = int(np.sum(self.env[:VSM_LO_N]))
            uv = int(self.env[VSM_HI_BAND]) > (elo >> 2) + (elo >> 3)
            self.ce = int(_sat(self.ce + (((abs(int(xc)) - self.ce) * K_CAR_ENV) >> COEF_FRAC)))
            self.u = int(_sat(self.u + ((((U_ONE if uv else 0) - self.u) * K_UV) >> COEF_FRAC)))
            nz = (self.lfsr >> 16) & 0xFFFF
            nz = nz - (1 << 16) if nz >> 15 else nz
            hiss = int(_sat(2 * ((nz * (self.ce << 1)) >> COEF_FRAC)))   # ~ nz * ce / 2^14
            xc = np.int64(_sat(int(xc) + ((self.u * (hiss - int(xc))) >> COEF_FRAC)))
        # carrier pass
        c2 = self._path(self.c, xc, vsm)
        if vsm:
            c2 = _sat((self.kc * c2) >> COEF_FRAC)
        src = bits - p["shift"]
        if p["rotate"]:
            src = src % n
        valid = (src >= 0) & (src < n) & (((p["mute_mask"] >> bits) & 1) == 0)
        e_src = np.where(valid, self.env[np.clip(src, 0, n - 1)], 0)
        self.g = _sat(self.g + (((e_src - self.g) * GAIN_SLEW) >> COEF_FRAC))
        acc = int(np.sum((c2 >> VCA_SHIFT) * (self.g >> VCA_SHIFT)))
        if vsm:
            sib = 0                       # sibilance path off (states hold)
            voc = min(max(acc >> VOC_SHIFT_VSM, L18), H18)
        else:
            # sibilance high-pass (scalar, TPT stages)
            s = self.sib
            hp1, s[0], s[1] = tpt_hp(int(xm), s[0], s[1], *SIB_STAGES[0])
            hp2, s[2], s[3] = tpt_hp(hp1, s[2], s[3], *SIB_STAGES[1])
            sib = min(max(int(hp2) >> SIB_SHIFT, L18), H18)
            voc = min(max(acc >> VOC_SHIFT, L18), H18)
        a = voc * lv["level"]
        b = sib * lv["sib_level"]
        d = int(x_mod) * lv["dry_level"]
        clamp = lambda v: min(max(v >> 14, LO), HI)
        return clamp(a + b + d), clamp(b), clamp(a)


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
    multiply). Per sample a voice pass (filter states + envelopes) and a carrier
    pass (filter states + VCA with the shifted envelope) over the 16 bands;
    states in small RAMs. ~16 * 15 + 10 multiplies -> ~850 clocks per sample.
    """

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    level: In(unsigned(16), init=DEFAULTS["level"])
    sib_level: In(unsigned(16), init=DEFAULTS["sib_level"])
    env_atk: In(unsigned(16), init=DEFAULTS["env_atk"])
    env_rel: In(unsigned(16), init=DEFAULTS["env_rel"])
    shift: In(signed(5), init=DEFAULTS["shift"])
    rotate: In(1, init=DEFAULTS["rotate"])
    freeze: In(1, init=DEFAULTS["freeze"])
    freeze_mask: In(unsigned(16), init=DEFAULTS["freeze_mask"])
    mute_mask: In(unsigned(16), init=DEFAULTS["mute_mask"])
    dry_level: In(unsigned(16), init=DEFAULTS["dry_level"])
    voicing: In(1, init=DEFAULTS["voicing"])

    def __init__(self, n=N_BANDS):
        assert n == 16, "band index / masks are 4 / 16 bits"
        self.n = n
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        n = self.n
        f_tab, q_tab, _ = band_coefs(n)
        v_secs, kc_tab, _ = vsm_coefs(n)
        vsm = self.voicing

        def sat(_unused, expr, lo=SMIN, hi=SMAX):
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

        ST = ["lp1", "bp1", "lp2", "bp2", "lp3", "bp3"]
        st = {k: reg(k) for k in ST}                              # current band, current pass
        env = reg("env")                                          # voice pass: this band's envelope
        esrc = reg("esrc")                                        # carrier pass: shifted envelope
        gain = reg("gain")                                        # carrier pass: smoothed VCA gain
        sib = {k: reg("s_" + k) for k in ["s1a", "s2a", "s1b", "s2b"]}
        tmp_v = Signal(signed(32))
        bpt = Signal(signed(30))
        hp = reg("hp")
        xm, xc = reg("xm"), reg("xc")
        acc = Signal(signed(40))
        ya = Signal(signed(36))
        yb = Signal(signed(36))
        yd = Signal(signed(36))
        x_dry = Signal(signed(16))
        # VSM voicing: V/UV, carrier envelope, crossfade, LFSR hiss
        elo = Signal(signed(STATE_W + 3))
        ehi = reg("ehi")
        ce, u, hiss, xe = reg("ce"), reg("u"), reg("hiss"), reg("xe")
        lfsr = Signal(32, init=1)
        nz = Signal(signed(16))
        m.d.comb += nz.eq(lfsr[16:].as_signed())
        slew = SharedSlew(m, SLEW_FRAC, SLEW_SHIFT)
        lv = {k: slew.add(k, getattr(self, k), DEFAULTS[k], unsigned(16 + SLEW_FRAC)) for k in LEVELS}
        band = Signal(range(n))
        car = Signal()                                            # 0: voice pass, 1: carrier pass

        def mem(name, words):
            mm = Memory(shape=unsigned(STATE_W * words), depth=n, init=[])
            m.submodules[name] = mm
            rp, wp = mm.read_port(), mm.write_port()
            m.d.comb += rp.en.eq(1)
            return rp, wp

        mrd, mwr = mem("mod_mem", 6)
        crd, cwr = mem("car_mem", 7)
        erd, ewr = mem("env_mem", 1)
        filt = Cat(*[st[k] for k in ST])

        # source band for the carrier pass
        src = Signal(signed(7))
        m.d.comb += src.eq(band - self.shift)
        src_ok = Signal()
        src_ix = Signal(range(n))
        mute = Signal()
        m.d.comb += [
            mute.eq(self.mute_mask.bit_select(band, 1)),
            src_ix.eq(src[:4]),                                   # mod 16 (rotate)
            src_ok.eq((self.rotate | ((src >= 0) & (src < n))) & ~mute),
        ]
        m.d.comb += [
            mrd.addr.eq(band), crd.addr.eq(band),
            erd.addr.eq(Mux(car, src_ix, band)),
            mwr.addr.eq(band), cwr.addr.eq(band), ewr.addr.eq(band),
            mwr.data.eq(filt), cwr.data.eq(Cat(filt, gain)), ewr.data.eq(env),
        ]

        # per-stage coefficients: classic = the same (f, q) for stages 0 and 1;
        # VSM = three sections with their own (f, q), and the carrier constant
        rom = lambda vals: Array(Const(v, 18) for v in vals)[band]
        fb = [Signal(signed(18), name=f"fb{k}") for k in range(3)]
        qb = [Signal(signed(18), name=f"qb{k}") for k in range(3)]
        kcb = Signal(signed(18))
        for k in range(2):
            m.d.comb += [fb[k].eq(Mux(vsm, rom([b[k][0] for b in v_secs]), rom(f_tab))),
                         qb[k].eq(Mux(vsm, rom([b[k][1] for b in v_secs]), rom(q_tab)))]
        m.d.comb += [fb[2].eq(rom([b[2][0] for b in v_secs])),
                     qb[2].eq(rom([b[2][1] for b in v_secs])),
                     kcb.eq(rom(kc_tab))]

        # shared multiplier
        a_r = Signal(signed(18))
        b_r = Signal(signed(32))
        p_r = Signal(signed(50))
        m.d.sync += p_r.eq(a_r * b_r)
        ps = Signal(signed(34))
        ps15 = Signal(signed(35))
        m.d.comb += [ps.eq(p_r >> COEF_FRAC), ps15.eq(p_r >> 15)]

        # one shared saturating adder: every state-variable update is
        # ``target = sat(so + k * ps)``, k = 1 or 2 (0 for ``other`` alone is not
        # used). ``so`` / k are registered in the multiply state (the other operand
        # is already final then), so no operand mux sits in front of the adder
        so = Signal(signed(STATE_W + 1))
        k2 = Signal()
        s_out = sat(None, so + Mux(k2, ps << 1, ps))

        def sadd(target, other, k):
            def prep():
                m.d.sync += [so.eq(other), k2.eq(k == 2)]

            def consume():
                m.d.sync += target.eq(s_out)
            consume.prep = prep
            return consume

        def stage_ops(x_in, lp, bp, f, q):
            return [
                (f, bp, sadd(lp, lp, 1)),
                (q, x_in - bp, sadd(hp, -lp, 1)),
                (f, hp, sadd(bp, bp, 1)),
            ]

        path_a = lambda x_in: (stage_ops(x_in, st["lp1"], st["bp1"], fb[0], qb[0])
                               + stage_ops(st["bp1"], st["lp2"], st["bp2"], fb[1], qb[1]))
        path_b = stage_ops(st["bp2"], st["lp3"], st["bp3"], fb[2], qb[2])
        bpo = Signal(signed(STATE_W))                             # the band's filter output
        m.d.comb += bpo.eq(Mux(vsm, st["bp3"], st["bp2"]))

        rect = Signal(signed(STATE_W + 1))
        m.d.comb += rect.eq(Mux(bpo < 0, -bpo, bpo))
        rect_s = sat(None, rect)
        k_env = Signal(unsigned(16))
        m.d.comb += k_env.eq(Mux(rect_s > env, self.env_atk, self.env_rel))
        frozen = Signal()
        m.d.comb += frozen.eq(self.freeze | self.freeze_mask.bit_select(band, 1))

        env_add = sadd(env, env, 1)

        def env_consume():
            with m.If(~frozen):
                env_add()
        env_consume.prep = env_add.prep

        # the band filters are the same for both passes: one program on the
        # pass's input, then the voice (envelope) or carrier (gain, VCA) tail
        xin = Signal(signed(STATE_W))
        m.d.comb += xin.eq(Mux(car, Mux(vsm, xe, xc), xm))
        path_prog = path_a(xin)
        voice_prog = [(k_env, rect_s - env, env_consume)]
        acc_add = lambda: m.d.sync.__iadd__(acc.eq(acc + p_r))
        car_prog = [
            (GAIN_SLEW, esrc - gain, sadd(gain, gain, 1)),
            (gain >> VCA_SHIFT, st["bp2"] >> VCA_SHIFT, acc_add),
        ]
        car_vsm_prog = [                                          # hp: scratch for kc * bp3
            (GAIN_SLEW, esrc - gain, sadd(gain, gain, 1)),
            (kcb, st["bp3"], sadd(hp, 0, 1)),
            (gain >> VCA_SHIFT, hp >> VCA_SHIFT, acc_add),
        ]
        # V/UV + carrier / hiss crossfade, once per sample after the voice pass
        axc = Signal(signed(STATE_W))
        m.d.comb += axc.eq(Mux(xc < 0, -xc, xc))
        uv = Signal()
        m.d.comb += uv.eq(ehi > (elo >> 2) + (elo >> 3))
        uv_prog = [
            (K_CAR_ENV, axc - ce, sadd(ce, ce, 1)),
            (K_UV, Mux(uv, U_ONE, 0) - u, sadd(u, u, 1)),
            (nz, ce << 1, sadd(hiss, 0, 2)),
            (u, hiss - xc, sadd(xe, xc, 1)),
        ]

        def tpt_ops(x_in, s1, s2, c1, a0, g):
            def c_v():
                m.d.sync += tmp_v.eq(x_in - ps15 - s2)

            s1_add = sadd(s1, s1, 2)

            def c_t():
                s1_add()
                m.d.sync += bpt.eq(ps + s1)
            c_t.prep = s1_add.prep

            return [
                (c1, s1, c_v),
                (a0, tmp_v, sadd(hp, 0, 1)),
                (g, hp, c_t),
                (g, bpt, sadd(s2, s2, 2)),
            ]

        sib_prog = (tpt_ops(xm, sib["s1a"], sib["s2a"], *SIB_STAGES[0])
                    + tpt_ops(hp, sib["s1b"], sib["s2b"], *SIB_STAGES[1]))

        voc = Signal(signed(18))
        sib_o = Signal(signed(18))
        voc_raw = Signal(signed(40))
        sib_raw = Signal(signed(STATE_W))
        m.d.comb += [voc_raw.eq(Mux(vsm, acc >> VOC_SHIFT_VSM, acc >> VOC_SHIFT)),
                     sib_raw.eq(Mux(vsm, 0, hp >> SIB_SHIFT))]
        m.d.comb += [
            voc.eq(Mux(voc_raw > H18, H18, Mux(voc_raw < L18, L18, voc_raw))),
            sib_o.eq(Mux(sib_raw > H18, H18, Mux(sib_raw < L18, L18, sib_raw))),
        ]
        out_prog = [
            (lv["level"] >> SLEW_FRAC, voc, lambda: m.d.sync.__iadd__(ya.eq(p_r))),
            (lv["sib_level"] >> SLEW_FRAC, sib_o, lambda: m.d.sync.__iadd__(yb.eq(p_r))),
            (lv["dry_level"] >> SLEW_FRAC, x_dry, lambda: m.d.sync.__iadd__(yd.eq(p_r))),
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

        y0 = clamp16((ya + yb + yd) >> 14)
        y1 = clamp16(yb >> 14)
        y2 = clamp16(ya >> 14)

        def emit(prog, prefix, after):
            """3 states per multiply: latch operands, multiply, consume."""
            for k, (a, b, consume) in enumerate(prog):
                last = k + 1 == len(prog)
                nxt = f"{prefix}{k + 1}_L" if not last else after
                with m.State(f"{prefix}{k}_L"):
                    m.d.sync += [a_r.eq(a), b_r.eq(b)]
                    m.next = f"{prefix}{k}_M"
                with m.State(f"{prefix}{k}_M"):
                    if hasattr(consume, "prep"):
                        consume.prep()
                    m.next = f"{prefix}{k}_C"
                with m.State(f"{prefix}{k}_C"):
                    consume()
                    if callable(nxt):
                        nxt()
                    else:
                        m.next = nxt

        def unpack(word):
            return [st[k].eq(word[STATE_W * j: STATE_W * (j + 1)].as_signed())
                    for j, k in enumerate(ST)]

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += [
                        xm.eq(self.i.payload[0].as_value().as_signed() << IN_SHIFT),
                        xc.eq(self.i.payload[1].as_value().as_signed() << IN_SHIFT),
                        x_dry.eq(self.i.payload[0].as_value().as_signed()),
                        acc.eq(0), band.eq(0), car.eq(0), elo.eq(0),
                        lfsr.eq((lfsr >> 1) ^ Mux(lfsr[0], LFSR_TAPS, 0)),
                    ]
                    m.next = "LV0"
            slew.emit("LV", "RD")
            with m.State("RD"):                 # sync RAM read of the band's state
                m.next = "LD"
            with m.State("LD"):
                with m.If(car):
                    m.d.sync += unpack(crd.data)
                    m.d.sync += gain.eq(crd.data[STATE_W * 6:].as_signed())
                    m.d.sync += esrc.eq(Mux(src_ok, erd.data.as_signed(), 0))
                with m.Else():
                    m.d.sync += unpack(mrd.data)
                    m.d.sync += env.eq(erd.data.as_signed())
                m.next = "P0_L"

            def after_path():
                with m.If(car):
                    with m.If(vsm):
                        m.next = "D0_L"
                    with m.Else():
                        m.next = "C0_L"
                with m.Else():
                    m.next = "V0_L"

            def after_path_a():
                with m.If(vsm):
                    m.next = "B0_L"
                with m.Else():
                    after_path()
            emit(path_prog, "P", after_path_a)
            emit(path_b, "B", after_path)
            emit(voice_prog, "V", "VST")
            with m.State("VST"):
                m.d.comb += [mwr.en.eq(1), ewr.en.eq(1)]
                m.d.sync += band.eq(band + 1)
                with m.If(band < VSM_LO_N):
                    m.d.sync += elo.eq(elo + env)
                with m.If(band == VSM_HI_BAND):
                    m.d.sync += ehi.eq(env)
                with m.If(band == n - 1):
                    m.d.sync += car.eq(1)
                    with m.If(vsm):
                        m.next = "U0_L"
                    with m.Else():
                        m.next = "RD"
                with m.Else():
                    m.next = "RD"
            emit(uv_prog, "U", "RD")
            emit(car_prog, "C", "CST")
            emit(car_vsm_prog, "D", "CST")
            with m.State("CST"):
                m.d.comb += cwr.en.eq(1)
                with m.If(band == n - 1):
                    with m.If(vsm):
                        m.next = "O0_L"
                    with m.Else():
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
