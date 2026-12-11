# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Vocoder rewrite step 2: the microcode schedule (``voc_micro.py``) run on the
cycle-level datapath simulation equals ``VocoderModel`` bit for bit."""

import unittest

import numpy as np

from top.tq_vx import vocoder as V
from top.tq_vx import voc_micro as M

FS = V.FS


def voice_like(n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    gate = (np.sin(2 * np.pi * 4 * t / FS) > -0.3).astype(float)
    x = gate * (7000 * np.sin(2 * np.pi * 220 * t / FS) + 3000 * np.sin(2 * np.pi * 2300 * t / FS))
    burst = (np.arange(n) // 1200) % 3 == 2                          # sibilant-like bursts: V/UV
    x[burst] = rng.normal(0, 9000, burst.sum())
    x[n // 2] = 32767
    x[n // 2 + 1] = -32768
    return np.clip(np.round(x), -32768, 32767).astype(np.int64)


class MicrocodeTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.code = M.schedule(M.program())

    def test_schedule_is_dense(self):
        ops = [c for c in self.code if c is not None]
        self.assertEqual(len(ops), len(M.program()))
        self.assertLess(len(self.code), 380)                          # vs 1178 clocks today

    def test_matches_model(self):
        n = 6000
        xm = voice_like(n, 1)
        t = np.arange(n)
        xc = (9000 * (((t * 110 / FS) % 1.0) * 2 - 1)).astype(np.int64)
        cases = [{}, dict(shift=3, freeze_mask=0x0410, mute_mask=0x8001, env_atk=4000, env_rel=60,
                          dry_level=5000, level=30000),
                 dict(shift=-5, rotate=1), dict(shift=15, rotate=1, env_atk=65535, env_rel=1),
                 dict(freeze=1)]
        for params in cases:
            with self.subTest(params=params):
                a = V.vocoder_model(xm, xc, **params)
                b = M.micro_model(xm, xc, self.code, **params)
                bad = np.flatnonzero((a != b).any(axis=1))
                self.assertEqual(len(bad), 0, f"first mismatch at sample {bad[:1]}")


if __name__ == "__main__":
    unittest.main()
