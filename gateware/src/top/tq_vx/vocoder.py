# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Filterbank channel vocoder (PLAN.md "FX set" 3) with the Sennheiser VSM 201
voicing (docs/VSM201.md; user decisions 2026-12-10: variant f + channel
emphasis, the earlier "classic" voicing dropped): 16 bark-spaced bands 150 Hz ..
7 kHz, 3rd-order Butterworth band-passes, the same filter on voice and carrier,
envelope follower per band, voiced / unvoiced switch to hiss. Sample by sample:
0 samples added (373 of 1250 clocks per sample since the microcoded datapath,
2026-12-11; ``Vocoder`` below).

Filter stage (Chamberlin state-variable filter, input pre-scaled by ``q``), per
sample::

    lp += (f * bp) >> 16
    hp  = ((q * (x - bp)) >> 16) - lp
    bp += (f * hp) >> 16            # stage output

Each band is three stages with their own ``(f, q)`` (Q16), mapped exactly from
the Butterworth band-pass poles (``1 - f q = r^2``, ``f^2 = 1 + r^2 - 2 r cos(theta)``;
width 0.75 x the local band spacing, so neighbours cross at ~-8 dB as in the
VSM). States, stage inputs and the envelopes are Q24 in ``STATE_W`` = 28 bits
(range +-8), saturated on write; the input sample (Q15) enters shifted left by 9.

Per sample:

1. Voice pass, band ``b``: three stages on ``x_m``; envelope (unless frozen:
   ``freeze`` or bit ``b`` of ``freeze_mask``):
   ``env += ((|bp3| - env) * k) >> 16`` with ``k = env_atk`` when rising, else
   ``env_rel`` (Q16: 65535 = instant, 136 = 10 ms, 1 = ~1.4 s).
2. Voiced / unvoiced: unvoiced when ``env[VSM_HI_BAND]`` (~5.4 kHz) exceeds
   3/8 of the sum of bands 0..``VSM_LO_N``-1 (<= 800 Hz). The excitation
   crossfades (one-pole ~2 ms, ``u`` Q16) from the carrier to hiss: a 32-bit
   LFSR (uniform) scaled by the carrier's envelope (one-pole 30 Hz):
   ``hiss = sat(2 * ((nz * (ce << 1)) >> 16))``, ``x_e = sat(x_c + ((u * (hiss - x_c)) >> 16))``.
3. Carrier pass, band ``b``: three stages on ``x_e``, then the band constant
   ``kc`` (cascade gain correction x channel emphasis, Q16):
   ``c = sat((kc * bp3) >> 16)``; source band ``s = b - shift`` (``shift``
   -15..15: formant shift; out of range -> silent, or wrapped mod 16 with
   ``rotate``); muted bands (``mute_mask``) target 0. The band's VCA gain
   follows the target through a fast one-pole (``g += ((target - g) * GAIN_SLEW) >> 16``,
   0.5 ms), so shift / rotate / mask changes glide instead of clicking:
   ``acc += (c >> 10) * (g >> 10)`` (Q28).

Output: ``voc = clamp18(acc >> VOC_SHIFT)``,
``y = clamp16((voc * level + x * dry_level) >> 14)`` (``level``, ``dry_level``
Q14; ``x`` = the voice input, raw): the vocoder is also the dry / vocoder mixer
of the chain. Both levels are slewed per sample (one-pole 64 samples, steps
rounded away from zero, as ``mix.py`` / ``drive.py``), so level moves never
zipper.

Lanes: in0 = voice (modulator), in1 = carrier; out0 = vocoder + dry,
out1 = 0 (was the sibilance path), out2 = band sum alone (after its gain),
out3 = 0.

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

COEF_FRAC = 16
STATE_FRAC = 24
STATE_W = 28
SMAX, SMIN = (1 << (STATE_W - 1)) - 1, -(1 << (STATE_W - 1))
IN_SHIFT = STATE_FRAC - 15
VCA_SHIFT = 10
GAIN_SLEW = 2685         # Q16 one-pole on each carrier band's VCA gain: tau 24 samples (0.5 ms)
VOC_SHIFT = 5            # band sum Q28 -> output scale
LO, HI = -(1 << 15), (1 << 15) - 1
L18, H18 = -(1 << 17), (1 << 17) - 1

VSM_BW = 0.75            # band-pass width / local band spacing
# channel emphasis (dB), fitted on the Sennheiser demo's noise-carrier recording (vsm_proto.fit_emphasis)
VSM_EMPH_DB = [-3.3, -2.8, -2.6, -2.1, -0.9, -0.1, 0.6, 2.0, 2.7, 2.9, 3.4, 3.6, 2.6, 0.6, -2.1, -4.5]
VSM_KC_MAX = 1.55        # largest band constant (calibrated on the spoken corpus: same RMS as the old voicing)
VSM_HI_BAND = 14
VSM_LO_N = 5
K_CAR_ENV = 257          # Q16 one-pole, 30 Hz: carrier envelope for the hiss level
K_UV = 681               # Q16 one-pole, ~2 ms: V/UV crossfade
U_ONE = 1 << 16
LFSR_TAPS = 0x80200003   # 32-bit Galois LFSR (maximal)


def _bark(f):
    return 26.81 * f / (1960.0 + f) - 0.53


def _bark_inv(z):
    return 1960.0 * (z + 0.53) / (26.28 - z)


def vsm_coefs(n=N_BANDS):
    """Band tables: per band ``[(f, q) x 3]`` (Q16), the carrier-side constant
    ``kc`` (Q16, max ``VSM_KC_MAX``) and the centres."""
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


def env_coef_for_ms(ms):
    return round((1 - math.exp(-1 / (ms * 1e-3 * FS))) * (1 << COEF_FRAC))


DEFAULTS = dict(level=22000,                         # level ~ voice RMS
                env_atk=env_coef_for_ms(5), env_rel=env_coef_for_ms(5),   # ~30 Hz envelope low-pass (VSM)
                shift=0, rotate=0,                  # band shift: carrier band b <- voice band b - shift
                freeze=0, freeze_mask=0, mute_mask=0,
                dry_level=0)                        # Q14: dry voice mixed into out0
LEVELS = ("level", "dry_level")                      # slewed
SLEW_SHIFT = 6
SLEW_FRAC = 6


def _slew(acc, target):
    diff = (target << SLEW_FRAC) - acc
    if diff > 0:
        return acc + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT)
    return acc + (diff >> SLEW_SHIFT)


def stage_response(f, q, freqs):
    """Complex response of one SVF stage (float f, q) at ``freqs`` (Hz):
    B (1 - z^-1)^2 + f q z^-1 (1 - z^-1) B + f^2 z^-1 B = f q (1 - z^-1) X."""
    z1 = np.exp(-2j * np.pi * np.asarray(freqs) / FS)
    a = 1 - z1
    return f * q * a / (a * a + f * q * z1 * a + f * f * z1)


def _sat(v, lo=SMIN, hi=SMAX):
    return np.minimum(np.maximum(v, lo), hi)


def stage(x, lp, bp, f, q):
    """One SVF stage (numpy int64, elementwise). Returns (lp, hp, bp) new."""
    lp = _sat(lp + ((f * bp) >> COEF_FRAC))
    hp = _sat(((q * (x - bp)) >> COEF_FRAC) - lp)
    bp = _sat(bp + ((f * hp) >> COEF_FRAC))
    return lp, hp, bp


class VocoderModel:
    """Bit-exact reference; ``step(x_mod, x_car)`` per sample -> (y, 0, voc)."""

    def __init__(self, n=N_BANDS):
        secs, kc, _ = vsm_coefs(n)
        self.f = [np.array([b[s][0] for b in secs], dtype=np.int64) for s in range(3)]
        self.q = [np.array([b[s][1] for b in secs], dtype=np.int64) for s in range(3)]
        self.kc = np.array(kc, dtype=np.int64)
        z = lambda: np.zeros(n, dtype=np.int64)
        self.m = [z() for _ in range(6)]   # lp1, bp1, lp2, bp2, lp3, bp3
        self.c = [z() for _ in range(6)]
        self.env = z()
        self.g = z()                      # carrier band VCA gains
        self.ce = 0                      # carrier envelope (Q24)
        self.u = 0                       # unvoiced crossfade (Q16)
        self.lfsr = 1
        self.p = dict(DEFAULTS)
        self.lv = {k: DEFAULTS[k] << SLEW_FRAC for k in LEVELS}

    def _path(self, st, x):
        y = x
        for k in range(3):
            lp, _, bp = stage(y, st[2 * k], st[2 * k + 1], self.f[k], self.q[k])
            st[2 * k], st[2 * k + 1] = lp, bp
            y = bp
        return y

    def step(self, x_mod, x_car, **params):
        p = self.p
        p.update(params)
        for k in LEVELS:
            self.lv[k] = _slew(self.lv[k], p[k])
        lv = {k: self.lv[k] >> SLEW_FRAC for k in LEVELS}
        self.lfsr = lfsr_step(self.lfsr)
        n = len(self.kc)
        xm = np.int64(x_mod) << IN_SHIFT
        xc = int(np.int64(x_car) << IN_SHIFT)
        # voice pass
        m3 = self._path(self.m, xm)
        rect = _sat(np.abs(m3))
        k = np.where(rect > self.env, p["env_atk"], p["env_rel"]).astype(np.int64)
        upd = _sat(self.env + (((rect - self.env) * k) >> COEF_FRAC))
        bits = np.arange(n)
        frozen = np.full(n, bool(p["freeze"])) | (((p["freeze_mask"] >> bits) & 1) == 1)
        self.env = np.where(frozen, self.env, upd)
        # voiced / unvoiced, carrier / hiss crossfade
        elo = int(np.sum(self.env[:VSM_LO_N]))
        uv = int(self.env[VSM_HI_BAND]) > (elo >> 2) + (elo >> 3)
        self.ce = int(_sat(self.ce + (((abs(xc) - self.ce) * K_CAR_ENV) >> COEF_FRAC)))
        self.u = int(_sat(self.u + ((((U_ONE if uv else 0) - self.u) * K_UV) >> COEF_FRAC)))
        nz = (self.lfsr >> 16) & 0xFFFF
        nz = nz - (1 << 16) if nz >> 15 else nz
        hiss = int(_sat(2 * ((nz * (self.ce << 1)) >> COEF_FRAC)))   # ~ nz * ce / 2^14
        xe = np.int64(_sat(xc + ((self.u * (hiss - xc)) >> COEF_FRAC)))
        # carrier pass
        c3 = _sat((self.kc * self._path(self.c, xe)) >> COEF_FRAC)
        src = bits - p["shift"]
        if p["rotate"]:
            src = src % n
        valid = (src >= 0) & (src < n) & (((p["mute_mask"] >> bits) & 1) == 0)
        e_src = np.where(valid, self.env[np.clip(src, 0, n - 1)], 0)
        self.g = _sat(self.g + (((e_src - self.g) * GAIN_SLEW) >> COEF_FRAC))
        acc = int(np.sum((c3 >> VCA_SHIFT) * (self.g >> VCA_SHIFT)))
        voc = min(max(acc >> VOC_SHIFT, L18), H18)
        a = voc * lv["level"]
        d = int(x_mod) * lv["dry_level"]
        clamp = lambda v: min(max(v >> 14, LO), HI)
        return clamp(a + d), 0, clamp(a)


def vocoder_model(x_mod, x_car, **params):
    m = VocoderModel()
    m.p.update(params)
    out = np.zeros((len(x_mod), 3), dtype=np.int64)
    for k in range(len(x_mod)):
        out[k] = m.step(int(x_mod[k]), int(x_car[k]))
    return out


class Vocoder(wiring.Component):
    """Filterbank vocoder block (4 lanes: in0 voice, in1 carrier; out0 output,
    out1 = 0, out2 band sum alone). See module docstring.

    Microcoded datapath (docs/VOCODER_REWRITE.md, 2026-12-11): one pipelined
    multiplier issuing one multiply per clock from a microcode ROM
    (``voc_micro.schedule``), all band states in a register file (block RAM, three
    read ports, one write port). Per op: clock 0 read addresses, 1 operands,
    2 multiply, 3 saturate / accumulate, 4 write back. ~370 clocks per sample.
    ``voc_micro.MicroVocoder`` simulates exactly this pipeline.
    """

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    level: In(unsigned(17), init=DEFAULTS["level"])      # Q14, up to ~8.0
    env_atk: In(unsigned(16), init=DEFAULTS["env_atk"])
    env_rel: In(unsigned(16), init=DEFAULTS["env_rel"])
    shift: In(signed(5), init=DEFAULTS["shift"])
    rotate: In(1, init=DEFAULTS["rotate"])
    freeze: In(1, init=DEFAULTS["freeze"])
    freeze_mask: In(unsigned(16), init=DEFAULTS["freeze_mask"])
    mute_mask: In(unsigned(16), init=DEFAULTS["mute_mask"])
    dry_level: In(unsigned(16), init=DEFAULTS["dry_level"])

    # microcode field codes
    A_SEL = {"imm": 0, "env_k": 1, "level": 2, "dry_level": 3, "r3": 4, "r3>>10": 5, "noise": 6}
    B_SEL = {"r1": 0, "r1-r2": 1, "abs-r2": 2, "r1<<1": 3, "r1>>10": 4, "esrc-r2": 1, "uv-r2": 5,
             "voc": 6, "xdry": 7}
    POST = {"nop": 0, "add": 1, "sub": 2, "dbl": 3, "mov": 4, "acc": 5, "ya": 6, "yd": 7}
    TAP = {None: 0, "lo": 1, "hi": 2}

    def __init__(self, n=N_BANDS):
        assert n == 16, "band index / masks are 4 / 16 bits"
        self.n = n
        super().__init__()

    @classmethod
    def microcode(cls):
        """(layout, words): the schedule as ROM words."""
        from top.tq_vx import voc_micro as M
        layout = data.StructLayout({
            "r1": unsigned(9), "r2": unsigned(9), "r3": unsigned(9), "w": unsigned(9), "we": 1,
            "a": unsigned(3), "imm": signed(18), "b": unsigned(3), "post": unsigned(3),
            "c3": 1, "band": unsigned(4), "frz": 1, "shifted": 1, "tap": unsigned(2),
        })
        words = []
        for op in M.schedule(M.program()):
            if op is None:
                words.append({"post": cls.POST["nop"]})
                continue
            a_key = op.a[1] if op.a[0] == "par" else op.a[0]
            words.append({
                "r1": op.r1 or 0, "r2": op.r2 or 0, "r3": op.r3 or 0,
                "w": op.w or 0, "we": int(op.w is not None),
                "a": cls.A_SEL[a_key], "imm": op.a[1] if op.a[0] == "imm" else 0,
                "b": cls.B_SEL[op.b], "post": cls.POST[op.post], "c3": int(op.c == "r3"),
                "band": op.band or 0, "frz": int(op.freeze_band), "shifted": int(op.shifted),
                "tap": cls.TAP[op.tap],
            })
        return layout, words

    def elaborate(self, platform):
        from top.tq_vx import voc_micro as M
        m = Module()
        n = self.n
        layout, words = self.microcode()
        n_code = len(words)

        # ---- memories ----
        m.submodules.ucode = ucode = Memory(shape=layout, depth=n_code, init=words)
        urd = ucode.read_port()
        m.submodules.rf = rf = Memory(shape=signed(STATE_W), depth=512, init=[])
        rd = [rf.read_port() for _ in range(3)]
        wr = rf.write_port()

        slew = SharedSlew(m, SLEW_FRAC, SLEW_SHIFT)
        lv = {k: slew.add(k, getattr(self, k), DEFAULTS[k], unsigned(17 + SLEW_FRAC)) for k in LEVELS}

        x_dry = Signal(signed(16))
        x_car = Signal(signed(16))
        lfsr = Signal(32, init=1)
        nz = Signal(signed(16))
        m.d.comb += nz.eq(lfsr[16:].as_signed())
        elo = Signal(signed(STATE_W + 3))
        ehi = Signal(signed(STATE_W))
        acc = Signal(signed(40))
        ya = Signal(signed(36))
        yd = Signal(signed(36))

        # ---- sequencer ----
        pc = Signal(range(n_code + 1))
        run = Signal()                     # a microcode word is issued this clock (stage 0)
        m.d.comb += urd.addr.eq(pc)
        drain = Signal(range(8))

        # stage 0: the issued word (ROM data) -> RF read addresses
        w0 = Signal(layout)
        v0 = Signal()
        m.d.comb += [w0.eq(urd.data)]
        src = Signal(signed(7))
        m.d.comb += src.eq(w0.band - self.shift)
        src_ix = Signal(range(n))
        m.d.comb += src_ix.eq(src[:4])                    # mod 16 (rotate)
        src_ok = Signal()
        m.d.comb += src_ok.eq((self.rotate | ((src >= 0) & (src < n)))
                              & ~self.mute_mask.bit_select(w0.band, 1))
        m.d.comb += [
            rd[0].addr.eq(Mux(w0.shifted, src_ix * M.V_STRIDE + 6, w0.r1)),
            rd[1].addr.eq(w0.r2),
            rd[2].addr.eq(w0.r3),
        ]
        for p in rd:
            m.d.comb += p.en.eq(1)

        # stage 1: operands
        w1a = Signal(layout)
        v1a = Signal()
        ok1 = Signal()
        m.d.sync += [w1a.eq(w0), v1a.eq(v0), ok1.eq(~w0.shifted | src_ok)]
        # RF data registered before the pre-op (block RAM clock-to-out ~5.6 ns
        # left no room for the subtract at 60 MHz): one extra stage, LAT 6
        w1 = Signal(layout)
        v1 = Signal()
        r1 = Signal(signed(STATE_W))
        r2 = Signal(signed(STATE_W))
        r3 = Signal(signed(STATE_W))
        m.d.sync += [r1.eq(Mux(ok1, rd[0].data, 0)), r2.eq(rd[1].data), r3.eq(rd[2].data),
                     w1.eq(w1a), v1.eq(v1a)]
        ar = Signal(signed(STATE_W + 1))
        m.d.comb += ar.eq(Mux(r1 < 0, -r1, r1))
        ars = Signal(signed(STATE_W))
        m.d.comb += ars.eq(Mux(ar > SMAX, SMAX, ar))
        a_val = Signal(signed(18))
        b_val = Signal(signed(30))
        with m.Switch(w1.a):
            with m.Case(self.A_SEL["imm"]):
                m.d.comb += a_val.eq(w1.imm)
            with m.Case(self.A_SEL["env_k"]):
                m.d.comb += a_val.eq(Mux(ars > r2, self.env_atk, self.env_rel))
            with m.Case(self.A_SEL["level"]):
                m.d.comb += a_val.eq(lv["level"] >> SLEW_FRAC)
            with m.Case(self.A_SEL["dry_level"]):
                m.d.comb += a_val.eq(lv["dry_level"] >> SLEW_FRAC)
            with m.Case(self.A_SEL["r3"]):
                m.d.comb += a_val.eq(r3)
            with m.Case(self.A_SEL["r3>>10"]):
                m.d.comb += a_val.eq(r3 >> VCA_SHIFT)
            with m.Default():
                m.d.comb += a_val.eq(nz)
        uv = Signal()
        m.d.comb += uv.eq(ehi > (elo >> 2) + (elo >> 3))
        voc_c = Signal(signed(40))
        m.d.comb += voc_c.eq(acc >> VOC_SHIFT)
        with m.Switch(w1.b):
            with m.Case(self.B_SEL["r1"]):
                m.d.comb += b_val.eq(r1)
            with m.Case(self.B_SEL["r1-r2"]):
                m.d.comb += b_val.eq(r1 - r2)
            with m.Case(self.B_SEL["abs-r2"]):
                m.d.comb += b_val.eq(ars - r2)
            with m.Case(self.B_SEL["r1<<1"]):
                m.d.comb += b_val.eq(r1 << 1)
            with m.Case(self.B_SEL["r1>>10"]):
                m.d.comb += b_val.eq(r1 >> VCA_SHIFT)
            with m.Case(self.B_SEL["uv-r2"]):
                m.d.comb += b_val.eq(Mux(uv, U_ONE, 0) - r2)
            with m.Case(self.B_SEL["voc"]):
                m.d.comb += b_val.eq(Mux(voc_c > H18, H18, Mux(voc_c < L18, L18, voc_c)))
            with m.Default():
                m.d.comb += b_val.eq(x_dry)
        frozen1 = Signal()
        m.d.comb += frozen1.eq(w1.frz & (self.freeze | self.freeze_mask.bit_select(w1.band, 1)))

        # stage 2: multiply
        a_r = Signal(signed(18))
        b_r = Signal(signed(30))
        c_r = Signal(signed(STATE_W))
        w2 = Signal(layout)
        v2 = Signal()
        f2 = Signal()
        m.d.sync += [a_r.eq(a_val), b_r.eq(b_val), c_r.eq(Mux(w1.c3, r3, r2)),
                     w2.eq(w1), v2.eq(v1), f2.eq(frozen1)]
        p_r = Signal(signed(48))
        c3 = Signal(signed(STATE_W))
        w3 = Signal(layout)
        v3 = Signal()
        f3 = Signal()
        m.d.sync += [p_r.eq(a_r * b_r), c3.eq(c_r), w3.eq(w2), v3.eq(v2), f3.eq(f2)]

        # stage 3: post-op
        ps = Signal(signed(33))
        m.d.comb += ps.eq(p_r >> COEF_FRAC)
        pre = Signal(signed(35))
        with m.Switch(w3.post):
            with m.Case(self.POST["add"]):
                m.d.comb += pre.eq(c3 + ps)
            with m.Case(self.POST["sub"]):
                m.d.comb += pre.eq(ps - c3)
            with m.Case(self.POST["dbl"]):
                m.d.comb += pre.eq(ps << 1)
            with m.Default():
                m.d.comb += pre.eq(ps)
        res = Signal(signed(STATE_W))
        m.d.comb += res.eq(Mux(pre > SMAX, SMAX, Mux(pre < SMIN, SMIN, pre)))
        with m.If(v3):
            with m.Switch(w3.post):
                with m.Case(self.POST["acc"]):
                    m.d.sync += acc.eq(acc + p_r)
                with m.Case(self.POST["ya"]):
                    m.d.sync += ya.eq(p_r)
                with m.Case(self.POST["yd"]):
                    m.d.sync += yd.eq(p_r)
        res4 = Signal(signed(STATE_W))
        held4 = Signal(signed(STATE_W))
        w4 = Signal(layout)
        v4 = Signal()
        f4 = Signal()
        m.d.sync += [res4.eq(res), held4.eq(c3), w4.eq(w3), v4.eq(v3), f4.eq(f3)]

        # stage 4: write back, V/UV taps (frozen envelopes keep and tap the held value)
        in_w = Signal()                    # sequencer writes x_m / x_c (pipeline idle)
        in_addr = Signal(9)
        in_data = Signal(signed(STATE_W))
        tap_val = Signal(signed(STATE_W))
        m.d.comb += tap_val.eq(Mux(f4, held4, res4))
        with m.If(in_w):
            m.d.comb += [wr.addr.eq(in_addr), wr.data.eq(in_data), wr.en.eq(1)]
        with m.Else():
            m.d.comb += [wr.addr.eq(w4.w), wr.data.eq(res4), wr.en.eq(v4 & w4.we & ~f4)]
        with m.If(v4):
            with m.Switch(w4.tap):
                with m.Case(self.TAP["lo"]):
                    m.d.sync += elo.eq(elo + tap_val)
                with m.Case(self.TAP["hi"]):
                    m.d.sync += ehi.eq(tap_val)

        def clamp16(expr):
            sig = Signal(signed(16))
            m.d.comb += sig.eq(Mux(expr > HI, HI, Mux(expr < LO, LO, expr)))
            return sig
        y0 = clamp16((ya + yd) >> 14)
        y2 = clamp16(ya >> 14)

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += [
                        x_dry.eq(self.i.payload[0].as_value().as_signed()),
                        x_car.eq(self.i.payload[1].as_value().as_signed()),
                        acc.eq(0), elo.eq(0), pc.eq(0),
                        lfsr.eq((lfsr >> 1) ^ Mux(lfsr[0], LFSR_TAPS, 0)),
                    ]
                    m.next = "LV0"
            slew.emit("LV", "IN_M")
            with m.State("IN_M"):
                m.d.comb += [in_w.eq(1), in_addr.eq(M.XM), in_data.eq(x_dry << IN_SHIFT)]
                m.next = "IN_C"
            with m.State("IN_C"):
                m.d.comb += [in_w.eq(1), in_addr.eq(M.XC), in_data.eq(x_car << IN_SHIFT)]
                m.d.sync += pc.eq(1)
                m.d.comb += urd.addr.eq(0)                  # word 0 ready in RUN's first clock
                m.next = "RUN"
            with m.State("RUN"):
                m.d.comb += v0.eq(1)
                with m.If(pc == n_code):
                    m.d.sync += drain.eq(0)
                    m.next = "DRAIN"
                with m.Else():
                    m.d.sync += pc.eq(pc + 1)
            with m.State("DRAIN"):
                m.d.sync += drain.eq(drain + 1)
                with m.If(drain == M.WRITE_AT + 1):
                    m.next = "SEND"
            with m.State("SEND"):
                m.d.comb += [
                    self.o.valid.eq(1),
                    self.o.payload.as_value().eq(Cat(y0, Const(0, 16), y2, Const(0, 16))),
                ]
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m
