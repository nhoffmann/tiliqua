# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Listening renders of TQ-CUT: a stereo WAV through the bit-exact ``CutModel``
(``core.py``; the block and the core match it sample for sample in
``tests/test_tq_cut_*.py``), with the performance keys played from a script
in beats.

Usage (from ``gateware/``)::

    pdm run python -m top.tq_cut.render_keys --in ../../corpus/music/techno.wav \\
        --bpm 128 --scene tour --out build/cut_render/techno_tour.wav

``--bpm 0`` estimates the tempo from the input (onset autocorrelation,
80..160 BPM); the estimate also sets the free tempo, as if the module got
MIDI clock at that tempo. Scenes (``SCENES``): lists of (start beat, length
in beats, keys); keys are note names of the two performance octaves:
``C`` .. ``B`` the lower (rates), ``C'`` .. ``B'`` the upper (``C'`` reverse,
``D'`` half, ``E'`` double, ``F'`` freeze, ``G'`` tape stop, ``A'`` beat
repeat, ``B'`` smear), all held for the step. ``--script`` takes the same as a text file,
one step per line: ``<start> <beats> <key> [<key> ...]``.
"""

import argparse
import os

import numpy as np

from top.tq_cut import wavio
from top.tq_cut.core import CutModel

FS = 48000
_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTES = {**{n: k for k, n in enumerate(_NAMES)}, **{n + "'": 12 + k for k, n in enumerate(_NAMES)}}

# A tour of the keys: one bar dry between steps (the buffer fills first).
SCENES = {
    "tour": [
        (4, 4, ["E"]),            # stutter 1/4
        (12, 4, ["F"]),           # 1/8
        (20, 4, ["G"]),           # 1/16
        (28, 4, ["A"]),           # 1/32 roll
        (36, 4, ["C'"]),          # reverse (1 beat slices)
        (44, 4, ["D'"]),          # half speed
        (52, 4, ["E'"]),          # double speed
        (60, 2, ["G", "C'"]),     # reversed 1/16
        (62, 2, ["A", "E'"]),     # 1/32 up an octave
        (68, 4, ["E", "D'"]),     # 1/4 at half speed
        (76, 1, ["E"]), (77, 1, ["F"]), (78, 1, ["G"]), (79, 1, ["A"]),   # build-up
        (84, 2, ["C'", "D'"]),    # reverse, half speed
        (90, 8, ["C"]),           # 1 bar
        (102, 4, ["D"]),          # 1/2
        (110, 4, ["F#"]),         # 1/8 triplets
        (118, 2, ["G#"]), (120, 2, ["A#"]), (122, 2, ["B"]),   # 1/16T, 1/32T, 1/64
    ],
    # phase 2: freeze, tape stop, beat repeat (fits 30 s at up to 128 bpm)
    "effects": [
        (4, 4, ["F'"]),               # freeze
        (10, 3, ["G'"]),              # tape stop over 1 beat, spin-up on release
        (16, 8, ["A'"]),              # beat repeat, 1/16 slices
        (26, 4, ["E", "A'"]),         # beat repeat, 1/4 slices
        (32, 4, ["G", "A'", "C'"]),   # reversed 1/16 repeats
        (38, 6, ["C", "G'"]),         # 1-bar tape stop
        (48, 4, ["A'", "E'"]),        # repeats an octave up
        (54, 2, ["A'"]), (56, 2, ["A'", "F'"]),   # repeat, then freeze pressed over it (last wins)
    ],
    # phase 3: granular smear (fits 30 s at up to 128 bpm)
    "smear": [
        (4, 6, ["B'"]),               # smear, 1/32 grains
        (12, 4, ["G", "B'"]),         # 1/16 grains
        (18, 4, ["C", "B'"]),         # longest grains (clamped to 8192)
        (24, 4, ["B", "B'"]),         # shortest grains (1/64 -> 512)
        (30, 4, ["B'", "D'"]),        # an octave down
        (36, 4, ["B'", "E'"]),        # an octave up
        (42, 4, ["B'", "C'"]),        # reversed grains
        (48, 6, ["B'"]), (51, 3, ["A'"]),   # smear, beat repeat over it, back to smear
    ],
    # quick rate changes while held: retrigger seams
    "rolls": [(4 + 2 * k, 1, [["E", "F", "G", "A"][k % 4]]) for k in range(24)],
}


def parse_script(path):
    steps = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            start, beats, *keys = line.split()
            steps.append((float(start), float(beats), keys))
    return steps


def keys_per_frame(steps, n, beat):
    """(n,) key bit masks from the steps (start / length in beats)."""
    keys = np.zeros(n, dtype=np.int64)
    for start, length, names in steps:
        a, b = int(round(start * beat)), int(round((start + length) * beat))
        mask = sum(1 << NOTES[k.upper()] for k in names)
        keys[a:min(b, n)] |= mask
    return keys


def estimate_bpm(x, lo=80, hi=160):
    """Tempo from the onset envelope's autocorrelation (mono sum)."""
    m = x.astype(np.float64).mean(axis=1)
    hop = 480                                              # 10 ms
    frames = len(m) // hop
    e = np.sqrt((m[:frames * hop].reshape(frames, hop) ** 2).mean(axis=1) + 1e-9)
    onset = np.maximum(np.diff(np.log(e)), 0)
    onset -= onset.mean()
    ac = np.correlate(onset, onset, "full")[len(onset) - 1:]
    lags = np.arange(len(ac))
    ok = (lags >= 6000 / hi) & (lags <= 6000 / lo)
    best = lags[ok][np.argmax(ac[ok])]
    return 6000.0 / best


def render(x, keys, beat):
    model = CutModel()
    y = np.zeros((len(x), 2), dtype=np.int16)
    for k in range(len(x)):
        y[k] = model.step(x[k], int(keys[k]), beat)
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bpm", type=float, default=0, help="0 = estimate")
    ap.add_argument("--scene", default="tour", choices=sorted(SCENES))
    ap.add_argument("--script", help="text file instead of --scene")
    ap.add_argument("--seconds", type=float, default=0, help="cut the input (0 = all)")
    args = ap.parse_args()

    x = wavio.read_wav(args.inp, lanes=2)
    if args.seconds:
        x = x[:int(args.seconds * FS)]
    bpm = args.bpm or estimate_bpm(x)
    beat = int(round(FS * 60 / bpm))
    steps = parse_script(args.script) if args.script else SCENES[args.scene]
    keys = keys_per_frame(steps, len(x), beat)
    print(f"{args.inp}: {len(x) / FS:.1f} s, {bpm:.1f} BPM (beat {beat} samples), "
          f"{len(steps)} steps")
    y = render(x, keys, beat)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    wavio.write_wav(args.out, y)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
