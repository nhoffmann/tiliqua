# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Filterbank channel vocoder (PLAN.md "FX set" 3) with the Sennheiser VSM 201
voicing (docs/VSM201.md; user decisions 2026-12-10: variant f + channel
emphasis, the earlier "classic" voicing dropped): 16 bark-spaced bands 150 Hz ..
7 kHz, 3rd-order Butterworth band-passes, the same filter on voice and carrier,
envelope follower per band, voiced / unvoiced switch to hiss. Sample by sample
(no buffering), but 1178 of the 1250 clocks per sample: in the chain the output
leaves one frame later (1 sample, accepted 2026-12-10).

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

    One shared multiplier (registered operands and product, 3 clocks per
    multiply). Per sample a voice pass (filter states + envelopes) and a carrier
    pass (filter states + VCA with the shifted envelope) over the 16 bands;
    states in small RAMs. ~16 * 15 + 10 multiplies -> ~850 clocks per sample.
    """

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    level: In(unsigned(16), init=DEFAULTS["level"])
    env_atk: In(unsigned(16), init=DEFAULTS["env_atk"])
    env_rel: In(unsigned(16), init=DEFAULTS["env_rel"])
    shift: In(signed(5), init=DEFAULTS["shift"])
    rotate: In(1, init=DEFAULTS["rotate"])
    freeze: In(1, init=DEFAULTS["freeze"])
    freeze_mask: In(unsigned(16), init=DEFAULTS["freeze_mask"])
    mute_mask: In(unsigned(16), init=DEFAULTS["mute_mask"])
    dry_level: In(unsigned(16), init=DEFAULTS["dry_level"])

    def __init__(self, n=N_BANDS):
        assert n == 16, "band index / masks are 4 / 16 bits"
        self.n = n
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        n = self.n
        v_secs, kc_tab, _ = vsm_coefs(n)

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
        hp = reg("hp")
        xm, xc = reg("xm"), reg("xc")
        acc = Signal(signed(40))
        ya = Signal(signed(36))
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

        # per-stage coefficients (three sections per band) and the band constant
        rom = lambda vals: Array(Const(v, 18) for v in vals)[band]
        fb = [Signal(signed(18), name=f"fb{k}") for k in range(3)]
        qb = [Signal(signed(18), name=f"qb{k}") for k in range(3)]
        kcb = Signal(signed(18))
        for k in range(3):
            m.d.comb += [fb[k].eq(rom([b[k][0] for b in v_secs])),
                         qb[k].eq(rom([b[k][1] for b in v_secs]))]
        m.d.comb += kcb.eq(rom(kc_tab))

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

        def path_ops(x_in):
            return (stage_ops(x_in, st["lp1"], st["bp1"], fb[0], qb[0])
                    + stage_ops(st["bp1"], st["lp2"], st["bp2"], fb[1], qb[1])
                    + stage_ops(st["bp2"], st["lp3"], st["bp3"], fb[2], qb[2]))
        bpo = st["bp3"]                                           # the band's filter output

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
        m.d.comb += xin.eq(Mux(car, xe, xm))
        path_prog = path_ops(xin)
        voice_prog = [(k_env, rect_s - env, env_consume)]
        acc_add = lambda: m.d.sync.__iadd__(acc.eq(acc + p_r))
        car_prog = [                                              # hp: scratch for kc * bp3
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

        voc = Signal(signed(18))
        voc_raw = Signal(signed(40))
        m.d.comb += voc_raw.eq(acc >> VOC_SHIFT)
        m.d.comb += voc.eq(Mux(voc_raw > H18, H18, Mux(voc_raw < L18, L18, voc_raw)))
        out_prog = [
            (lv["level"] >> SLEW_FRAC, voc, lambda: m.d.sync.__iadd__(ya.eq(p_r))),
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

        y0 = clamp16((ya + yd) >> 14)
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
                    m.next = "C0_L"
                with m.Else():
                    m.next = "V0_L"
            emit(path_prog, "P", after_path)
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
                    m.next = "U0_L"
                with m.Else():
                    m.next = "RD"
            emit(uv_prog, "U", "RD")
            emit(car_prog, "C", "CST")
            with m.State("CST"):
                m.d.comb += cwr.en.eq(1)
                with m.If(band == n - 1):
                    m.next = "O0_L"
                with m.Else():
                    m.d.sync += band.eq(band + 1)
                    m.next = "RD"
            emit(out_prog, "O", "SEND")
            with m.State("SEND"):
                m.d.comb += [
                    self.o.valid.eq(1),
                    self.o.payload.as_value().eq(Cat(y0, Const(0, 16), y2, Const(0, 16))),
                ]
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m
