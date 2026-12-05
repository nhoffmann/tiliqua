# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Generic block renderer (``top/tq_vx/block_render.py``, Verilator): zero-latency
unity path, build-time parameters, a stock core. The integrated core has its own
tests (``test_tq_vx_core.py``)."""

import shutil
import unittest

import numpy as np

from top.tq_vx import block_render, wavio


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class BlockRenderTests(unittest.TestCase):

    def impulse(self, n=2000, at=500, value=20000):
        x = np.zeros((n, 4), dtype=np.int16)
        x[at, 0] = value
        return x

    def test_zero_latency_unity(self):
        x = self.impulse()
        y, rec = block_render.render("top.tq_vx.mix:Mix1", x)
        self.assertEqual(len(rec), len(x))
        self.assertTrue(np.array_equal(rec["stamp"], np.arange(len(x))))
        self.assertEqual(wavio.latency_samples(x[:, 0], y[:, 0]), 0)
        self.assertTrue(np.array_equal(y[:, 0], x[:, 0]))

    def test_param_level(self):
        x = np.full((3000, 4), 0, dtype=np.int16)
        x[:, 0] = 16000
        y, _ = block_render.render("top.tq_vx.mix:Mix1", x, params={"level0": 1 << 14})
        self.assertEqual(y[-1, 0], 8000)

    def test_mirror(self):
        x = self.impulse()
        x[:, 1] = 123
        y, _ = block_render.render("top.dsp.top:Mirror", x)
        self.assertTrue(np.array_equal(y, x))


if __name__ == "__main__":
    unittest.main()
