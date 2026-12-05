# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Filterbank vocoder on the corpus (phase 2): bit-exact model ``vocoder_model``
(Verilator == model, see tests/test_tq_vx_vocoder.py). Renders (dry voice,
0.5 s gap, vocoded; mono) and output / voice RMS in ``build/vx_vocoder/``.

Carriers: ``synth/carrier_chord.wav`` (saw chord), and the internal carrier's
chord sequence if ``build/vx_carrier/chord_sequence.wav`` exists.

Usage (from ``gateware/``)::

    pdm run python -m top.tq_vx.explore_vocoder [--corpus ../../corpus]
"""

import argparse
import os

import numpy as np

from top.tq_vx import vocoder, wavio

FS = wavio.FS
CLIPS = [("spoken_m2_tenor", 8), ("spoken_f5_mezzo", 8), ("sung_f5_dona_vibrato", 10),
         ("sung_m2_caro_straight", 10), ("arp_m8_belt", 5.6)]


def db(x):
    return 20 * np.log10(max(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)), 1e-9) / 32768)


def tile(c, n):
    return np.tile(c, int(np.ceil(n / len(c))))[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--corpus", default=os.path.join("..", "..", "corpus"))
    ap.add_argument("--out", default=os.path.join("build", "vx_vocoder"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    carriers = {"chord": wavio.read_wav(os.path.join(args.corpus, "synth", "carrier_chord.wav"))[:, 0]}
    seq = os.path.join("build", "vx_carrier", "chord_sequence.wav")
    if os.path.exists(seq):
        carriers["sequence"] = wavio.read_wav(seq)[:, 0]

    rows = []
    for clip, secs in CLIPS:
        x = wavio.read_wav(os.path.join(args.corpus, "vocal", clip + ".wav"))[: int(secs * FS), 0]
        for cname, c in carriers.items():
            if cname == "sequence" and clip != "spoken_m2_tenor":
                continue
            y = vocoder.vocoder_model(x, tile(c, len(x)))
            rows.append((clip, cname, db(x), db(y[:, 0]), db(y[:, 2]), db(y[:, 1]),
                         int(np.sum(np.abs(y[:, 0]) >= 32767))))
            wavio.write_wav(os.path.join(args.out, f"{clip}_{cname}.wav"),
                            np.concatenate([x, np.zeros(FS // 2, dtype=np.int16), y[:, 0].astype(np.int16)]))
            print(rows[-1], flush=True)

    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write("| Clip | Carrier | Voice (dBFS RMS) | Out | Band sum | Sibilance | Clipped samples |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[0]} | {r[1]} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:.1f} | {r[5]:.1f} | {r[6]} |\n")
    print(open(os.path.join(args.out, "results.md")).read())


if __name__ == "__main__":
    main()
