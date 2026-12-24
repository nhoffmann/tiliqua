# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Vocoder loudness against the played note (feedback 2026-12-16: high notes are
louder). One saw voice per note (the carrier's plain waveform, in numpy) and
spoken corpus clips through the ``Vocoder`` block in Verilator; A-weighted RMS
per clip, averaged in dB over the clips.

    pdm run python -m top.tq_vx.explore_level [--even] [--step 1] [--wav]

``--even`` applies the carrier's per-note gain (``carrier.EVEN_LUT``). Writes
``build/vx_level/level[_even].csv``; ``--wav`` also writes one WAV that steps
through C2 .. C6 in octaves.
"""

import argparse
import glob
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from top.tq_vx import block_render, wavio

FS = 48000
CORPUS = os.path.join("..", "..", "corpus", "vocal")
OUT = os.path.join("build", "vx_level")
VOICE_RMS = 10 ** (-20 / 20) * 32768      # about a compressed voice
CLIP_S = 2.0
CORE = "top.tq_vx.vocoder:Vocoder"
MAKEUP_DB = 5.7                           # mean cut over C3 .. B4
PARAMS = dict(env_rel=54)                 # 40 ms release, as factory F1


def voices():
    """{name: CLIP_S of speech at VOICE_RMS}, starting at the first word."""
    out = {}
    for p in sorted(glob.glob(os.path.join(CORPUS, "spoken_*.wav"))):
        x = wavio.read_wav(p)[:, 0].astype(float)
        a = int(np.argmax(np.abs(x) > 0.2 * np.abs(x).max()))
        x = x[a:a + int(CLIP_S * FS)]
        x *= VOICE_RMS / np.sqrt(np.mean(x ** 2))
        out[os.path.basename(p)[:-4]] = np.clip(np.round(x), -32768, 32767)
    return out


def saw(note, n, gain=1.0, level=0.25):
    """The carrier's waveform: naive saw, +-0.5 per voice x level."""
    ph = (np.arange(1, n + 1) * 440 * 2 ** ((note - 69) / 12) / FS) % 1.0
    return np.round((2 * ph - 1) * 16384 * level * gain)


def a_weight(y):
    """A-weighted RMS in dBFS."""
    f2 = np.fft.rfftfreq(len(y), 1 / FS) ** 2
    w = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
                                * (f2 + 12194 ** 2)) * 1.2589
    s = np.abs(np.fft.rfft(y / 32768)) * w
    return 10 * np.log10(2 * np.sum(s ** 2) / len(y) ** 2 + 1e-12)


def render(vs, note, gain=1.0):
    x = np.concatenate(list(vs.values()))
    f = np.zeros((len(x), 4), dtype=np.int16)
    f[:, 0], f[:, 1] = x, saw(note, len(x), gain)
    return block_render.render(CORE, f, params=PARAMS)[0][:, 0].astype(float)


def sweep(vs, notes, gain=lambda n: 1.0):
    """(len(notes), clips) A-weighted levels."""
    block_render.build(CORE, None, PARAMS)          # once, before the threads

    def one(note):
        y = render(vs, note, gain(note)).reshape(len(vs), -1)
        return [a_weight(r[4800:]) for r in y]
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        return np.array(list(ex.map(one, notes)))


def octaves(notes, lv):
    """{octave: mean level} (C4 = 60)."""
    return {o: float(np.mean([l for n, l in zip(notes, lv) if n // 12 - 1 == o]))
            for o in sorted({n // 12 - 1 for n in notes})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--even", action="store_true")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--wav", action="store_true")
    args = ap.parse_args()
    gain = lambda n: 1.0
    if args.even:
        from top.tq_vx.carrier import EVEN_LUT
        gain = lambda n: EVEN_LUT[n] / 32768
    os.makedirs(OUT, exist_ok=True)
    vs = voices()
    notes = list(range(24, 97, args.step))
    lv = sweep(vs, notes, gain)
    tag = "_even" if args.even else ""
    np.savetxt(os.path.join(OUT, f"level{tag}.csv"), np.column_stack([notes, lv]), delimiter=",",
               fmt="%.2f", header="note," + ",".join(vs))
    mean = lv.mean(axis=1)
    for o, l in octaves(notes, mean).items():
        sel = mean[[n // 12 - 1 == o for n in notes]]
        print(f"C{o}: {l:6.1f} dBA   within octave {np.ptp(sel):4.1f} dB")
    if args.wav:
        v = {k: vs[k] for k in list(vs)[-2:]}
        y = np.concatenate([render(v, n, gain(n)) for n in (36, 48, 60, 72, 84)])
        if args.even:
            y *= 10 ** (MAKEUP_DB / 20)          # as the firmware's base vocoder level
        wavio.write_wav(os.path.join(OUT, f"octaves{tag}.wav"), np.round(np.clip(y, -32768, 32767)))


if __name__ == "__main__":
    main()
