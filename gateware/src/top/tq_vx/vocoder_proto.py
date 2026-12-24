# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Floating-point filterbank vocoder prototype (phase 2, before the fixed-point
block): pick band count, filter order, envelope time and sibilance pass-through
by ear. Not bit-exact with anything; scipy filters.

Per band (log-spaced centres between ``F_LO`` and ``F_HI``): modulator (voice)
and carrier through the same band-pass, envelope = rectified modulator band
smoothed by a one-pole low-pass, output += carrier band * envelope. Optional
sibilance: the modulator high-passed above ``sib_hz`` mixed in directly.

Usage (from ``gateware/``)::

    pdm run python -m top.tq_vx.vocoder_proto [--corpus ../../corpus]
"""

import argparse
import os

import numpy as np
from scipy import signal

from top.tq_vx import wavio

FS = wavio.FS
F_LO, F_HI = 120.0, 7500.0


def band_edges(n):
    centres = np.geomspace(F_LO, F_HI, n)
    ratio = (F_HI / F_LO) ** (1 / (2 * (n - 1)))      # half a band spacing
    return [(c / ratio, min(c * ratio, 0.45 * FS)) for c in centres]


def vocode(mod, car, n_bands=16, order=2, env_ms=10.0, sib=0.0, sib_hz=6000.0):
    """``order``: Butterworth band-pass prototype order (1 -> 2nd-order band,
    2 -> 4th-order band)."""
    mod = mod.astype(np.float64) / 32768
    car = car.astype(np.float64) / 32768
    a = np.exp(-1.0 / (env_ms * 1e-3 * FS))
    out = np.zeros_like(mod)
    for lo, hi in band_edges(n_bands):
        sos = signal.butter(order, [lo, hi], btype="bandpass", fs=FS, output="sos")
        mb = signal.sosfilt(sos, mod)
        cb = signal.sosfilt(sos, car)
        env = signal.lfilter([1 - a], [1, -a], np.abs(mb))
        out += cb * env
    if sib:
        sos = signal.butter(4, sib_hz, btype="highpass", fs=FS, output="sos")
        hf = signal.sosfilt(sos, mod)
        # match the band sum's level so ``sib`` is relative
        out += sib * hf * np.sqrt(np.mean(out ** 2) / max(np.mean(hf ** 2), 1e-12)) * 0.5
    return out


VARIANTS = [
    ("a_10band_2nd_10ms", dict(n_bands=10, order=1, env_ms=10.0)),
    ("b_16band_4th_10ms", dict(n_bands=16, order=2, env_ms=10.0)),
    ("c_20band_4th_5ms", dict(n_bands=20, order=2, env_ms=5.0)),
    ("d_16band_4th_10ms_sib", dict(n_bands=16, order=2, env_ms=10.0, sib=1.0)),
]
CLIPS = [("spoken_m2_tenor", 9.0), ("sung_f5_dona_vibrato", 10.0), ("spoken_f5_mezzo", 9.0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--corpus", default=os.path.join("..", "..", "corpus"))
    ap.add_argument("--carrier", default="synth/carrier_chord.wav")
    ap.add_argument("--out", default=os.path.join("build", "vx_vocoder_proto"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    car_full = wavio.read_wav(os.path.join(args.corpus, args.carrier))[:, 0]
    for clip, secs in CLIPS:
        mod = wavio.read_wav(os.path.join(args.corpus, "vocal", clip + ".wav"))[: int(secs * FS), 0]
        car = np.tile(car_full, int(np.ceil(len(mod) / len(car_full))))[: len(mod)]
        for name, kw in VARIANTS:
            y = vocode(mod, car, **kw)
            # level-match to the voice for listening
            y *= np.sqrt(np.mean((mod / 32768.0) ** 2) / max(np.mean(y ** 2), 1e-12))
            y = np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16)
            ab = np.concatenate([mod, np.zeros(FS // 2, dtype=np.int16), y])
            path = os.path.join(args.out, f"{name}_{clip}.wav")
            wavio.write_wav(path, ab)
            print(path, flush=True)


if __name__ == "__main__":
    main()
