# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Integrated audio core (``top/tq_vx/core.py``): parameter table, and the whole
chain in Verilator == the composed block models (``ChainModel``)."""

import shutil
import unittest

import numpy as np

from top.tq_vx import block_render
from top.tq_vx.core import ChainModel, VxCore

FS = 48000


def voice_like(n, seed=1):
    """Bursts of a buzzy vowel-ish tone and noise, with gaps (gate opens / closes)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    f0 = 140 + 40 * np.sin(2 * np.pi * 3 * t)
    ph = 2 * np.pi * np.cumsum(f0) / FS
    tone = sum(np.sin(k * ph) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * 4 * t) > -0.2).astype(float)
    x = 9000 * tone * env + 600 * rng.normal(size=n) * (1 - env)
    return np.clip(np.round(x), -32768, 32767).astype(np.int64)


def saw(n, f=110.0):
    ph = (np.arange(n) * f / FS) % 1.0
    return np.round(12000 * (2 * ph - 1)).astype(np.int64)


class TableTests(unittest.TestCase):

    def test_param_table(self):
        t = VxCore().param_table()
        names = [n for n, _ in t]
        self.assertEqual(len(names), len(set(names)))
        self.assertLessEqual(len(t), 256)
        self.assertTrue(all(len(p) <= 24 for _, p in t))
        for must in ("gate_threshold", "comp_makeup", "voc_shift", "dly_feedback", "lim_threshold",
                     "voc_dry_level", "lim_makeup", "car_src", "body_level", "body_follow",
                     "body_drive"):
            self.assertIn(must, names)


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class ChainTests(unittest.TestCase):

    def test_chain_matches_model(self):
        """Whole chain, driven hard (drive x16 fold, heavy compression, band
        shift, bass channel half following the voice, saturation, hot mix into
        the limiter); delay transparent."""
        n = 12000
        frames = np.zeros((n, 4), dtype=np.int64)
        frames[:, 0] = voice_like(n)
        frames[:, 2] = saw(n)
        params = dict(car_src=1, dly_level=0,
                      gate_threshold=300, comp_slope=230, comp_makeup=400,
                      drive_mode=2, drive_drive=16 << 8, voc_shift=2,
                      voc_dry_level=10000, voc_level=40000, lim_makeup=-80,
                      body_level=1 << 15, body_follow=1 << 14, body_drive=1 << 13)
        y, rec = block_render.render("top.tq_vx.core:VxCore", frames.astype(np.int16),
                                     kwargs=dict(overrides=params), tail=2)
        self.assertGreaterEqual(len(rec), n)
        out = rec["lanes"][:n].astype(np.int64)                      # chain outputs in order
        m = ChainModel(params)
        exp = np.array([m.step(f) for f in frames])
        self.assertTrue(np.array_equal(out[:, 0], exp[:, 1]))        # out0 = carrier (in2)
        # 0 samples added (again since the microcoded vocoder, 2026-12-11; 1 sample
        # 2026-12-10..11): the codec takes sample k's result in frame k
        self.assertTrue(np.all(rec["stamp"][:n] == np.arange(n)))
        self.assertTrue(np.array_equal(y[:n, 3], out[:, 3]))
        bad = np.flatnonzero(out[:, 3] != exp[:, 0])
        self.assertEqual(len(bad), 0, f"first mismatch at {bad[:5]}")
        self.assertGreater(np.abs(out[:, 3]).max(), 10000)            # something actually came out


if __name__ == "__main__":
    unittest.main()
