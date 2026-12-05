# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Drive on the corpus (phase 2): loudness change per mode / setting (trim 1.0,
all wet) and the trim that would match the dry RMS. Uses the bit-exact model
``DriveModel`` (Verilator == model, see tests/test_tq_vx_drive.py).

Renders (dry, 0.5 s gap, driven; mono) in ``build/vx_drive/``.

Usage (from ``gateware/``)::

    pdm run python -m top.tq_vx.explore_drive [--corpus ../../corpus]
"""

import argparse
import os

import numpy as np

from top.tq_vx import drive, wavio
from top.tq_vx.drive import CRUSH, FOLD, HARD, SOFT

FS = wavio.FS
CLIPS = ["spoken_m2_tenor", "sung_f5_dona_vibrato", "arp_m8_belt", "spoken_f5_mezzo"]
SECONDS = 8

SETTINGS = [
    ("soft_x1", dict(mode=SOFT, drive=1 << 12)),
    ("soft_x2", dict(mode=SOFT, drive=2 << 12)),
    ("soft_x4", dict(mode=SOFT, drive=4 << 12)),
    ("soft_x8", dict(mode=SOFT, drive=8 << 12)),
    ("hard_x2", dict(mode=HARD, drive=2 << 12)),
    ("hard_x4", dict(mode=HARD, drive=4 << 12)),
    ("hard_x8", dict(mode=HARD, drive=8 << 12)),
    ("fold_x2", dict(mode=FOLD, drive=2 << 12)),
    ("fold_x4", dict(mode=FOLD, drive=4 << 12)),
    ("fold_x8", dict(mode=FOLD, drive=8 << 12)),
    ("crush_6bit", dict(mode=CRUSH, drive=1 << 12, bits=6, decimate=1)),
    ("crush_4bit_dec4", dict(mode=CRUSH, drive=1 << 12, bits=4, decimate=4)),
    ("crush_8bit_dec12", dict(mode=CRUSH, drive=1 << 12, bits=8, decimate=12)),
]


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def render(x, params):
    # start the model already in the target state (no duck / slew in renders)
    m = drive.DriveModel()
    m.mode = params.get("mode", drive.DEFAULTS["mode"])
    m.drive = params.get("drive", drive.DEFAULTS["drive"]) << drive.SLEW_FRAC
    m.p.update(params)
    return np.array([m.step(int(s)) for s in x], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--corpus", default=os.path.join("..", "..", "corpus"))
    ap.add_argument("--out", default=os.path.join("build", "vx_drive"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    clips = {c: wavio.read_wav(os.path.join(args.corpus, "vocal", c + ".wav"))[: SECONDS * FS, 0].astype(np.int64)
             for c in CLIPS}
    rows = []
    for name, params in SETTINGS:
        gains, clipped = [], 0
        for c, x in clips.items():
            y = render(x, params)
            gains.append(20 * np.log10(rms(y) / rms(x)))
            clipped += int(np.sum(np.abs(y) >= 32767))
            if c == CLIPS[0] or name in ("soft_x4", "fold_x4", "crush_4bit_dec4"):
                wavio.write_wav(os.path.join(args.out, f"{name}_{c}.wav"),
                                np.concatenate([x, np.zeros(FS // 2, dtype=np.int64), y]).astype(np.int16))
        g = float(np.mean(gains))
        trim = int(round((1 << drive.TRIM_BITS) * 10 ** (-g / 20)))
        rows.append((name, gains, g, min(trim, 65535), clipped))
        print(name, [round(v, 1) for v in gains], flush=True)

    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write("| Setting | Gain per clip (dB) | Mean (dB) | Trim to match dry (raw, 16384 = 1.0) | Samples at full scale |\n")
        f.write("|---|---|---|---|---|\n")
        for name, gains, g, trim, clipped in rows:
            f.write(f"| {name} | {', '.join(f'{v:+.1f}' for v in gains)} | {g:+.1f} | {trim} | {clipped} |\n")
        f.write(f"\nClips: {', '.join(CLIPS)} (first {SECONDS} s, peak -6 dBFS).\n")
    print(open(os.path.join(args.out, "results.md")).read())


if __name__ == "__main__":
    main()
