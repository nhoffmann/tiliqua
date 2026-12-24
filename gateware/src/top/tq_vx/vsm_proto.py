# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Floating-point prototype of a Sennheiser VSM 201 voicing for the filterbank
vocoder (docs/VSM201.md, step V1). Each ingredient is switchable so listening
can decide which ones carry the character. Not bit-exact with anything.

Ingredients (docs/VSM201.md §2.1 / §2.2):
  layout   "log": today's 16 bands, 120 Hz .. 7.5 kHz, evenly log-spaced;
           "bark": critical-band centres (Zwicker bands 2..21 = 150 .. 7000 Hz,
           Traunmueller's Bark formula), resampled to ``n_bands``;
           "measured": the 20 centres measured from Elektor 5/1978 fig. 1.
  filt     "same2": two identical 2nd-order resonators (today's block, cascade
           -3 dB width = ``bw`` x band spacing); "butter2": 2nd-order
           Butterworth band-pass (two stagger-tuned sections: today's cycle
           count); "butter3": 3rd-order
           Butterworth band-pass (6 poles; the VSM fit), -3 dB width = ``bw`` x
           spacing (0.75: neighbours cross at ~-8 dB, as in the figure).
  env_hz   envelope low-pass cut-off after full-wave rectification (today
           10 ms = 15.9 Hz; VSM 20..50 Hz).
  uv       voiced / unvoiced: "off"; "switch" (the excitation becomes noise
           while channel 19's envelope exceeds ``uv_k`` (0.32 = -10 dB: vowels sit at -40 .. -57 dB, sibilants above 0) x channel 0's, a low-pass
           at ``lp0_hz``); "add" (noise added to the carrier instead: the VSM with
           pause filling on). Noise level follows the carrier's (as the VSM's
           hiss); ``pink`` colours it. 2 ms crossfade (click-free).
  fill     pause filling: a floor added to every band envelope, full in pauses
           (speech envelope ``fill_thr`` dB under the active level), fading out
           over ``fill_range`` dB towards strong speech; ``fill`` = floor level
           relative to the mean active band envelope (0 = off).
  tilt     band emphasis, dB / octave around 1 kHz (0 = flat).
  sib      today's sibilance pass-through (voice high-passed at 6 kHz, 6 dB
           under the band sum at 1.0); off in the VSM variants.

Outputs (``build/vx_vsm_proto``):
  ``ref/``     the reference dry voice through each filter-bank variant with a
               noise-only excitation, compared with the noise-carrier recording
               ``corpus/vsm201/sennheiser_demo-1-wet-noise.wav`` (printed table).
  ``listen/``  corpus clips with the carrier chord: voice, 0.5 s pause, vocoder.
  ``abx/``     16 vs 20 bands (everything else equal): A, B and X1..X8 with the
               answers in ``abx/key.txt`` (don't open it before listening).

Usage (from ``gateware/``)::

    pdm run python -m top.tq_vx.vsm_proto [--corpus ../../corpus] [--only ref|listen|abx] [--variants j k]
"""

import argparse
import os
import random

import numpy as np
from scipy import signal

from top.tq_vx import wavio

FS = wavio.FS

MEASURED = [141, 238, 340, 448, 563, 689, 830, 992, 1168, 1376,
            1598, 1860, 2170, 2526, 2905, 3406, 4041, 4842, 5843, 7328]


def bark(f):
    return 26.81 * f / (1960.0 + f) - 0.53


def bark_inv(z):
    return 1960.0 * (z + 0.53) / (26.28 - z)


def centres(layout, n):
    if layout == "log":
        return np.geomspace(120.0, 7500.0, n)
    if layout == "bark":
        return bark_inv(np.linspace(bark(150.0), bark(7000.0), n))
    if layout == "measured":
        assert n == 20
        return np.array(MEASURED, dtype=float)
    raise ValueError(layout)


def spacing_oct(c):
    """Local band spacing in octaves (mean of the neighbouring gaps)."""
    g = np.diff(np.log2(c))
    s = np.empty_like(c)
    s[0], s[-1] = g[0], g[-1]
    s[1:-1] = (g[:-1] + g[1:]) / 2
    return s


def rbj_bp(fc, q):
    """2nd-order band-pass, 0 dB peak (RBJ cookbook) as one sos row."""
    w0 = 2 * np.pi * fc / FS
    al = np.sin(w0) / (2 * q)
    b = np.array([al, 0, -al])
    a = np.array([1 + al, -2 * np.cos(w0), 1 - al])
    return np.concatenate([b / a[0], a / a[0]])


def band_sos(c, width_oct, filt):
    if filt == "same2":
        # cascade of two identical resonators: -3 dB width of the cascade = width
        r = 2 ** width_oct
        q_target = 1 / (np.sqrt(r) - 1 / np.sqrt(r))
        q_stage = q_target * np.sqrt(np.sqrt(2) - 1)       # (vocoder.py stores 1 / this)
        row = rbj_bp(c, q_stage)
        return np.vstack([row, row])
    if filt in ("butter2", "butter3"):
        lo, hi = c * 2 ** (-width_oct / 2), min(c * 2 ** (width_oct / 2), 0.45 * FS)
        return signal.butter(int(filt[-1]), [lo, hi], btype="bandpass", fs=FS, output="sos")
    raise ValueError(filt)


def bank(layout="log", n_bands=16, filt="same2", bw=1.0):
    c = centres(layout, n_bands)
    w = bw * spacing_oct(c)
    return c, [band_sos(ci, wi, filt) for ci, wi in zip(c, w)]


def crossing_db(c, sos):
    """Level where neighbouring bands cross (dB), per adjacent pair."""
    out = []
    for i in range(len(c) - 1):
        f = np.geomspace(c[i], c[i + 1], 400)
        h1 = np.abs(signal.sosfreqz(sos[i], worN=f, fs=FS)[1])
        h2 = np.abs(signal.sosfreqz(sos[i + 1], worN=f, fs=FS)[1])
        k = np.argmin(np.abs(20 * np.log10(h1 + 1e-12) - 20 * np.log10(h2 + 1e-12)))
        out.append(20 * np.log10(h1[k] + 1e-12))
    return np.array(out)


def onepole(x, fc):
    a = np.exp(-2 * np.pi * fc / FS)
    return signal.lfilter([1 - a], [1, -a], x)


def pink(n, rng):
    """Pink noise (Voss-McCartney-ish via 1/f filter), unit RMS."""
    w = rng.standard_normal(n)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    p = signal.lfilter(b, a, w)
    return p / np.sqrt(np.mean(p ** 2))


DEFAULTS = dict(layout="log", n_bands=16, filt="same2", bw=1.0, env_hz=1000 / (2 * np.pi * 10),
                uv="off", uv_k=0.32, lp0_hz=800.0, pink=False,
                fill=0.0, fill_thr=25.0, fill_range=30.0, tilt=0.0, sib=0.0, seed=1)


def vocode(mod, car, excite_noise_only=False, **kw):
    """mod, car: float arrays (full scale 1.0). Returns (y, info)."""
    p = dict(DEFAULTS, **kw)
    rng = np.random.default_rng(p["seed"])
    c, sos = bank(p["layout"], p["n_bands"], p["filt"], p["bw"])
    n = len(mod)

    # analysis: band envelopes
    env = np.array([onepole(np.abs(signal.sosfilt(s, mod)), p["env_hz"]) for s in sos])

    # excitation
    noise = pink(n, rng) if p["pink"] else rng.standard_normal(n)
    if excite_noise_only:
        exc = noise
        u = np.ones(n)
    else:
        car_env = onepole(np.abs(car), 30.0)
        hiss = noise * car_env / 0.798                       # mean |noise| ~ mean |carrier|
        u = np.zeros(n)
        if p["uv"] != "off":
            k19 = int(np.argmin(np.abs(c - 5800.0)))
            lp0 = signal.butter(3, p["lp0_hz"], btype="lowpass", fs=FS, output="sos")
            e0 = onepole(np.abs(signal.sosfilt(lp0, mod)), p["env_hz"])
            uv_raw = (env[k19] > p["uv_k"] * e0).astype(float)
            u = onepole(uv_raw, 1000 / (2 * np.pi * 2.0))    # 2 ms crossfade
        if p["uv"] == "switch":
            exc = car * (1 - u) + hiss * u
        elif p["uv"] == "add":
            exc = car + hiss * u
        else:
            exc = car

    # pause filling: a floor on every band envelope
    if p["fill"] > 0:
        sp = onepole(np.abs(mod), 30.0)
        sp_db = 20 * np.log10(sp + 1e-9)
        active = sp_db > (np.max(sp_db) - 40)
        strong_db = np.percentile(sp_db[active], 75)
        f = np.clip((strong_db - sp_db) / p["fill_range"], 0, 1)
        f[sp_db < strong_db - p["fill_thr"]] = 1.0             # pause: full bridging
        f = onepole(f, 20.0)
        ref_env = np.mean(env[:, active])
        env = env + p["fill"] * ref_env * f[None, :]

    # synthesis
    gains = 10 ** (p["tilt"] * np.log2(c / 1000.0) / 20)
    y = np.zeros(n)
    for s, e, g in zip(sos, env, gains):
        y += g * e * signal.sosfilt(s, exc)
    if p["sib"]:
        hp = signal.butter(4, 6000.0, btype="highpass", fs=FS, output="sos")
        hf = signal.sosfilt(hp, mod)
        y += p["sib"] * hf * np.sqrt(np.mean(y ** 2) / max(np.mean(hf ** 2), 1e-12)) * 0.5
    info = dict(centres=c, uv_frac=float(np.mean(u > 0.5)) if not excite_noise_only else None)
    return y, info


# ---- variants ----------------------------------------------------------------

TODAY = dict(layout="log", n_bands=16, filt="same2", bw=1.0, sib=1.0)
VSM_BANK = dict(layout="bark", filt="butter3", bw=0.75)
BW2 = 0.66   # butter2 width for the same ~-8 dB neighbour crossing
BWS = 0.50   # same2 (today's two identical stages) on the bark layout, same crossing
VSM16 = dict(VSM_BANK, n_bands=16, env_hz=30.0, uv="switch", sib=0.0)

LISTEN = [
    ("a_today", TODAY),
    ("b_bank", dict(TODAY, **VSM_BANK)),                       # layout + Butterworth only
    ("c_uv_switch", dict(TODAY, uv="switch", sib=0.0)),
    ("d_uv_add_fill", dict(TODAY, uv="add", fill=0.1, sib=0.0)),
    ("e_env30", dict(TODAY, env_hz=30.0)),
    ("f_vsm16", VSM16),
    ("g_vsm16_fill", dict(VSM16, uv="add", fill=0.1)),
    ("h_vsm20", dict(VSM16, n_bands=20)),
    ("i_vsm16_butter2", dict(VSM16, filt="butter2", bw=BW2)),    # 2 sections: today's cycle count
    ("j_vsm16_same2", dict(VSM16, filt="same2", bw=BWS)),        # today's filter type, new layout only
    # after listening 2026-12-10 (b, e closest; f = i = j): coefficients + envelope only, no V/UV
    # noise, today's sibilance path kept -> no new gateware; compare with j to hear the V/UV noise
    ("k_coef_only", dict(TODAY, layout="bark", filt="same2", bw=BWS, env_hz=30.0)),
]
REF_BANKS = [
    ("today_log16_same2_10ms", dict(layout="log", n_bands=16, filt="same2", bw=1.0)),
    ("log16_same2_30hz", dict(layout="log", n_bands=16, filt="same2", bw=1.0, env_hz=30.0)),
    ("bark16_butter3_30hz", dict(VSM_BANK, n_bands=16, env_hz=30.0)),
    ("bark20_butter3_30hz", dict(VSM_BANK, n_bands=20, env_hz=30.0)),
    ("measured20_butter3_30hz", dict(VSM_BANK, layout="measured", n_bands=20, env_hz=30.0)),
    ("measured20_butter3_10ms", dict(VSM_BANK, layout="measured", n_bands=20)),
    ("bark16_butter2_30hz", dict(VSM_BANK, filt="butter2", bw=BW2, n_bands=16, env_hz=30.0)),
    ("bark16_same2_30hz", dict(VSM_BANK, filt="same2", bw=BWS, n_bands=16, env_hz=30.0)),
]
CLIPS = [("spoken_m2_tenor", 9.0), ("spoken_f5_mezzo", 9.0), ("spoken_f8_mezzo", 10.0),
         ("spoken_m5_baritone", 9.0), ("spoken_de_vsm_demo", 9.0)]


# ---- analysis against the reference --------------------------------------------

THIRD_OCT = 1000.0 * 2 ** (np.arange(-10, 11) / 3)            # 100 Hz .. 10 kHz


def third_oct_spectrogram(x, hop=480):
    rows = []
    for fc in THIRD_OCT:
        sos = signal.butter(2, [fc * 2 ** (-1 / 6), min(fc * 2 ** (1 / 6), 0.45 * FS)],
                            btype="bandpass", fs=FS, output="sos")
        e = onepole(signal.sosfilt(sos, x) ** 2, 30.0)
        rows.append(10 * np.log10(e[::hop] + 1e-12))
    return np.array(rows)                                      # bands x frames (dB)


def align(ref, y):
    """Shift y so its envelope lines up with ref; returns y trimmed / padded."""
    er = onepole(np.abs(ref), 20.0)[::240]
    ey = onepole(np.abs(y), 20.0)[::240]
    er, ey = er - er.mean(), ey - ey.mean()
    cc = signal.correlate(er, ey, mode="full")
    lag = (np.argmax(cc) - (len(ey) - 1)) * 240
    out = np.zeros_like(ref)
    if lag >= 0:
        m = min(len(ref) - lag, len(y))
        out[lag:lag + m] = y[:m]
    else:
        m = min(len(ref), len(y) + lag)
        out[:m] = y[-lag:-lag + m]
    return out, lag


def compare(ref, y):
    """(long-term spectrum rms dB, same with tilt removed, t-f correlation) of
    y against ref, on active frames."""
    S_r, S_y = third_oct_spectrogram(ref), third_oct_spectrogram(y)
    tot = 10 * np.log10(np.sum(10 ** (S_r / 10), axis=0))
    act = tot > np.max(tot) - 35
    lt_r = 10 * np.log10(np.mean(10 ** (S_r[:, act] / 10), axis=1))
    lt_y = 10 * np.log10(np.mean(10 ** (S_y[:, act] / 10), axis=1))
    d = (lt_y - lt_r)
    d -= d.mean()
    x = np.log2(THIRD_OCT)
    d_tilt = d - np.polyval(np.polyfit(x, d, 1), x)
    a = S_r[:, act] - S_r[:, act].mean(axis=1, keepdims=True)
    b = S_y[:, act] - S_y[:, act].mean(axis=1, keepdims=True)
    corr = float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sqrt(np.mean(d ** 2))), float(np.sqrt(np.mean(d_tilt ** 2))), corr, d


# ---- main ------------------------------------------------------------------------

def to_i16(y):
    return np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16)


def level_match(y, ref):
    return y * np.sqrt(np.mean(ref ** 2) / max(np.mean(y ** 2), 1e-12))


def run_ref(args):
    out = os.path.join(args.out, "ref")
    os.makedirs(out, exist_ok=True)
    rd = os.path.join(args.corpus, "vsm201")
    dry = wavio.read_wav(os.path.join(rd, "sennheiser_demo-1.wav"), lanes=2).mean(axis=1) / 32768
    wet = wavio.read_wav(os.path.join(rd, "sennheiser_demo-1-wet-noise.wav"), lanes=2).mean(axis=1) / 32768
    print("bank                       |  spectrum rms dB | tilt removed | t-f corr | lag ms | neighbour crossing dB")
    dry_al, lag = align(wet, dry)
    lt, ltt, corr, _ = compare(wet, dry_al)
    print(f"{'(dry voice itself)':27s}|  {lt:15.1f} | {ltt:12.1f} | {corr:8.3f} | {lag / 48:6.0f} |")
    for name, kw in REF_BANKS:
        y, _ = vocode(dry, None, excite_noise_only=True, **kw)
        y_al, lag = align(wet, y)
        lt, ltt, corr, d = compare(wet, y_al)
        c, sos = bank(kw.get("layout", "log"), kw.get("n_bands", 16), kw.get("filt", "same2"), kw.get("bw", 1.0))
        cr = crossing_db(c, sos)
        print(f"{name:27s}|  {lt:15.1f} | {ltt:12.1f} | {corr:8.3f} | {lag / 48:6.0f} | "
              f"{np.median(cr):.1f} (median), {cr.min():.1f} .. {cr.max():.1f}")
        wavio.write_wav(os.path.join(out, f"{name}.wav"), to_i16(level_match(y_al, wet)))
    wavio.write_wav(os.path.join(out, "reference_wet_noise.wav"), to_i16(wet))
    wavio.write_wav(os.path.join(out, "reference_dry.wav"), to_i16(dry))
    print(f"-> {out}")


def load_clip(args, clip, secs):
    mod = wavio.read_wav(os.path.join(args.corpus, "vocal", clip + ".wav"))[: int(secs * FS), 0] / 32768
    car_full = wavio.read_wav(os.path.join(args.corpus, args.carrier))[:, 0] / 32768
    car = np.tile(car_full, int(np.ceil(len(mod) / len(car_full))))[: len(mod)]
    return mod, car


def run_listen(args):
    out = os.path.join(args.out, "listen")
    os.makedirs(out, exist_ok=True)
    for clip, secs in CLIPS:
        mod, car = load_clip(args, clip, secs)
        for name, kw in LISTEN:
            if args.variants and name.split("_")[0] not in args.variants:
                continue
            y, info = vocode(mod, car, **kw)
            y = level_match(y, mod)
            wavio.write_wav(os.path.join(out, f"{clip}_{name}.wav"), to_i16(y))   # vocoder only (user)
            uv = f", unvoiced {info['uv_frac'] * 100:.0f} %" if kw.get("uv", "off") != "off" else ""
            print(f"{clip:24s} {name:14s}{uv}", flush=True)
    print(f"-> {out}")


def run_abx(args):
    out = os.path.join(args.out, "abx")
    os.makedirs(out, exist_ok=True)
    rnd = random.Random(args.abx_seed)
    clip, secs = CLIPS[0]
    mod, car = load_clip(args, clip, secs)
    ya, _ = vocode(mod, car, **VSM16)
    yb, _ = vocode(mod, car, **dict(VSM16, n_bands=20))
    ya, yb = level_match(ya, mod), level_match(yb, mod)
    wavio.write_wav(os.path.join(out, "A.wav"), to_i16(ya))
    wavio.write_wav(os.path.join(out, "B.wav"), to_i16(yb))
    key = []
    for i in range(1, 9):
        pick = rnd.choice("AB")
        wavio.write_wav(os.path.join(out, f"X{i}.wav"), to_i16(ya if pick == "A" else yb))
        key.append(f"X{i} = {pick}")
    with open(os.path.join(out, "key.txt"), "w") as f:
        f.write(f"A = 16 bands, B = 20 bands ({clip}, VSM16 otherwise)\n" + "\n".join(key) + "\n")
    print(f"-> {out} (A = 16, B = 20 bands; answers in key.txt)")


# ---- hardware-shaped VSM voicing (V3 build check, 2026-12-10) -----------------
#
# What the gateware will do, in float: the 3rd-order Butterworth band-passes as
# three Chamberlin SVF band-pass stages (poles mapped exactly: 1 - f q = r^2,
# f^2 = 1 + r^2 - 2 r cos(theta)), the cascade gain correction and the channel
# emphasis folded into one constant per band on the carrier side, V/UV from band
# envelopes (the band nearest 5.8 kHz against the sum of the bands <= 800 Hz:
# no extra low-pass), uniform hiss (LFSR) following the carrier envelope.

def chamberlin_from_sos(sos):
    """(f, q) per 2nd-order section from the sections' poles."""
    out = []
    for row in sos:
        p = np.roots(row[3:])[0]
        r, th = abs(p), abs(np.angle(p))
        fq = 1 - r * r
        f = np.sqrt(1 + r * r - 2 * r * np.cos(th))
        out.append((f, fq / f))
    return out


def chamberlin_ba(f, q):
    """One Chamberlin band-pass stage as (b, a): f q (1 - z^-1) / (1 + (f^2 + f q - 2) z^-1 + (1 - f q) z^-2)."""
    return [f * q, -f * q], [1.0, f * f + f * q - 2, 1 - f * q]


def hw_bank(n=16, bw=0.75):
    c, sos = bank("bark", n, "butter3", bw)
    fq = [chamberlin_from_sos(s) for s in sos]
    g = []
    for ci, st in zip(c, fq):
        h = 1.0
        for f, q in st:
            b, a = chamberlin_ba(f, q)
            h = h * signal.freqz(b, a, worN=[ci], fs=FS)[1][0]
        g.append(abs(h))
    return c, fq, np.array(g)


def hw_cascade(x, st):
    for f, q in st:
        b, a = chamberlin_ba(f, q)
        x = signal.lfilter(b, a, x)
    return x


HW = dict(n_bands=16, bw=0.75, env_hz=30.0, uv_k=0.375, lo_hz=800.0, hi_hz=5800.0, xfade_ms=2.0)


def vocode_hw(mod, car, emph_db=None, excite_noise_only=False, seed=1, **kw):
    p = dict(HW, **kw)
    c, fq, g = hw_bank(p["n_bands"], p["bw"])
    n = len(mod)
    e = np.zeros(len(c)) if emph_db is None else np.asarray(emph_db)
    k_car = 10 ** (e / 20) / g ** 2
    k_car /= k_car.max()
    env = np.array([onepole(np.abs(hw_cascade(mod, st)), p["env_hz"]) for st in fq])
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-1, 1, n)
    if excite_noise_only:
        exc, u = noise, np.zeros(n)
    else:
        hi = int(np.argmin(np.abs(c - p["hi_hz"])))
        lo = c <= p["lo_hz"]
        uv_raw = (env[hi] > p["uv_k"] * env[lo].sum(axis=0)).astype(float)
        u = onepole(uv_raw, 1000 / (2 * np.pi * p["xfade_ms"]))
        hiss = noise * onepole(np.abs(car), 30.0) / 0.5          # mean |uniform| = 0.5
        exc = car + u * (hiss - car)
    y = np.zeros(n)
    for st, en, k in zip(fq, env, k_car):
        y += k * en * hw_cascade(exc, st)
    return y, dict(centres=c, f_q=fq, g=g, k_car=k_car, uv_frac=float(np.mean(u > 0.5)))


def fit_emphasis(dry, wet_noise, n=16, bw=0.75):
    """Per-band emphasis (dB, mean 0, lightly smoothed) that makes the
    noise-excited hw voicing match the real VSM's noise-carrier recording."""
    c, fq, _ = hw_bank(n, bw)
    y, _ = vocode_hw(dry, None, excite_noise_only=True, n_bands=n, bw=bw)
    d = np.array([10 * np.log10(np.mean(hw_cascade(wet_noise, st) ** 2) / np.mean(hw_cascade(y, st) ** 2))
                  for st in fq])
    d -= d.mean()
    return np.clip(np.convolve(np.pad(d, 1, mode="edge"), [0.25, 0.5, 0.25], "valid"), -12, 12)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--corpus", default=os.path.join("..", "..", "corpus"))
    ap.add_argument("--carrier", default="synth/carrier_chord.wav")
    ap.add_argument("--out", default=os.path.join("build", "vx_vsm_proto"))
    ap.add_argument("--only", choices=["ref", "listen", "abx"])
    ap.add_argument("--abx-seed", type=int, default=None)
    ap.add_argument("--variants", nargs="*", help="listen: only these letters, e.g. j k")
    args = ap.parse_args()
    if args.only in (None, "ref"):
        run_ref(args)
    if args.only in (None, "listen"):
        run_listen(args)
    if args.only in (None, "abx"):
        run_abx(args)


if __name__ == "__main__":
    main()
