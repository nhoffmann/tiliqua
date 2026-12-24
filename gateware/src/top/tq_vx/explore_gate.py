# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Noise gate on the corpus (phase 2). Uses the bit-exact model ``gate_model``
(the Verilator render equals it, see tests/test_tq_vx_gate.py; ``--verify``
re-checks one clip through Verilator).

Per vocal clip the threshold is set the way a player would: +6 dB over the
noise floor's envelope peak (the 99th percentile of the envelope in the
quietest 10 % of 50 ms windows). Reported:

- floor_db / floor_out_db: RMS of those quiet windows before / after the gate
- voice_db: RMS change over the loud windows (top 50 %), ~0 = voice untouched
- total_db: overall energy change (onsets / tails cut show up here)
- opens: gate openings (gain crossing 0.5 upward); chatter shows as many

Renders (dry, 0.5 s gap, gated; mono) in ``build/vx_gate/``.

Usage (from ``gateware/``)::

    pdm run python -m top.tq_vx.explore_gate [--corpus ../../corpus] [--verify]
"""

import argparse
import glob
import os

import numpy as np

from top.tq_vx import gate, wavio

FS = wavio.FS
WIN = FS // 20


def db(v):
    return 20 * np.log10(max(v, 1e-9))


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))) if len(x) else 0.0


def windows(x):
    n = len(x) // WIN
    return np.asarray(x[: n * WIN], dtype=np.float64).reshape(n, WIN)


def pick_threshold(x):
    _, _, env = gate.gate_model(x, threshold=0)
    w = windows(x)
    r = np.sqrt((w ** 2).mean(1))
    quiet = np.argsort(r)[: max(1, len(r) // 10)]
    ew = windows(env)[quiet]
    peak = float(np.percentile(ew, 99))
    return int(min(max(2 * peak, 16), 32767)), peak


def evaluate(x, y, g):
    w, wy = windows(x), windows(y)
    r = np.sqrt((w ** 2).mean(1))
    order = np.argsort(r)
    quiet, loud = order[: max(1, len(r) // 10)], order[len(r) // 2:]
    half = (np.asarray(g) >= (1 << 15)).astype(np.int8)
    return dict(
        floor_db=round(db(rms(w[quiet])) - db(32768), 1),
        floor_out_db=round(db(rms(wy[quiet])) - db(32768), 1),
        voice_db=round(db(rms(wy[loud])) - db(rms(w[loud])), 2),
        total_db=round(db(rms(y)) - db(rms(x)), 2),
        opens=int(np.sum(np.diff(half) == 1)),
    )


def write_ab(path, x, y):
    wavio.write_wav(path, np.concatenate([x, np.zeros(FS // 2, dtype=np.int64), y])
                    .astype(np.int16).reshape(-1, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--corpus", default=os.path.join("..", "..", "corpus"))
    ap.add_argument("--out", default=os.path.join("build", "vx_gate"))
    ap.add_argument("--verify", action="store_true", help="also render one clip through Verilator")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for path in sorted(glob.glob(os.path.join(args.corpus, "vocal", "*.wav"))):
        name = os.path.splitext(os.path.basename(path))[0]
        x = wavio.read_wav(path)[:, 0].astype(np.int64)
        thr, peak = pick_threshold(x)
        y, g, _ = gate.gate_model(x, threshold=thr)
        r = dict(clip=name, threshold=thr, threshold_db=round(db(thr) - db(32768), 1), **evaluate(x, y, g))
        rows.append(r)
        write_ab(os.path.join(args.out, f"{name}.wav"), x, y)
        print(r, flush=True)

    # synthetic level steps at the default threshold (-45 dBFS)
    x = wavio.read_wav(os.path.join(args.corpus, "synth", "gate_steps.wav"))[:, 0].astype(np.int64)
    y, g, _ = gate.gate_model(x)
    write_ab(os.path.join(args.out, "gate_steps_default.wav"), x, y)
    steps = []
    for k, level in enumerate([-70, -60, -50, -40, -30, -20, -12, -6, -12, -20, -30, -40, -50, -60, -70]):
        a = int(0.25 * FS + k * 0.5 * FS)         # bursts start at 250 ms, every 500 ms
        seg = slice(a + FS // 20, a + int(0.3 * FS))
        steps.append((level, round(db(rms(y[seg])) - db(rms(x[seg])), 1)))

    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write("| Clip | Threshold (dBFS) | Floor in → out (dBFS RMS) | Voice (dB) | Total (dB) | Opens |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['clip']} | {r['threshold_db']} | {r['floor_db']} → {r['floor_out_db']} | "
                    f"{r['voice_db']:+.2f} | {r['total_db']:+.2f} | {r['opens']} |\n")
        f.write("\nGate steps (default threshold -45 dBFS), burst level → gain over the burst body (dB):\n\n")
        f.write(", ".join(f"{lv}: {gd}" for lv, gd in steps) + "\n")
    print(open(os.path.join(args.out, "results.md")).read())

    if args.verify:
        from top.tq_vx import block_render
        r = rows[0]
        x = wavio.read_wav(os.path.join(args.corpus, "vocal", r["clip"] + ".wav"))[:, 0].astype(np.int64)
        frames = np.zeros((len(x), 4), dtype=np.int16)
        frames[:, 0] = x
        yv, _ = block_render.render("top.tq_vx.gate:NoiseGate4", frames, params={"threshold": r["threshold"]})
        ym, _, _ = gate.gate_model(x, threshold=r["threshold"])
        print(f"verify {r['clip']}: Verilator == model: {bool(np.array_equal(yv[:, 0], ym))}")


if __name__ == "__main__":
    main()
