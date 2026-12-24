# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Mixer (``top/tq_vx/mix.py``): model properties, block == model, Verilator == model."""

import shutil
import unittest

import numpy as np
from amaranth.sim import Simulator

from top.tq_vx import block_render
from top.tq_vx.mix import ONE, Mix, mix_model

MASK = 0xFFFF
FS = 48000


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def frames(n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 4), dtype=np.int64)
    t = np.arange(n)
    x[:, 0] = np.round(20000 * np.sin(2 * np.pi * 220 * t / FS))
    x[:, 1] = np.clip(np.round(rng.normal(0, 9000, n)), -32768, 32767)
    x[:, 2] = 1234
    x[:, 3] = -4321
    x[n // 2, :2] = [32767, 32767]
    return x


class ModelTests(unittest.TestCase):

    def test_unity_single_input_is_exact(self):
        x = frames(2000)
        y = mix_model(x, 1)
        self.assertTrue(np.array_equal(y, x[:, 0]))

    def test_levels_slew_and_sum(self):
        x = frames(3000)
        y = mix_model(x, 2, sched={0: dict(level0=ONE // 2, level1=0)})
        # after the slew settles: half of input 0
        self.assertLessEqual(np.abs(y[2000:] - (x[2000:, 0] // 2)).max(), 1)
        # the level glides (no step): first sample still near unity mix
        self.assertGreater(abs(y[1]), abs(x[1, 0]) * 0.9)

    def test_clamps(self):
        x = frames(2000)
        y = mix_model(x, 2, level0=2 * ONE - 1, level1=2 * ONE - 1)
        self.assertEqual(y.max(), 32767)


def run_block(n, x, sched):
    dut = Mix(n)
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        for k, row in enumerate(x):
            for name, v in sched.get(k, {}).items():
                ctx.set(getattr(dut, name), v)
            ctx.set(dut.i.payload.as_value(), sum((int(v) & MASK) << (16 * j) for j, v in enumerate(row)))
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            p = ctx.get(dut.o.payload.as_value())
            await ctx.tick()
            out.append([to_signed(p >> (16 * j)) for j in range(4)])

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        x = frames(1500)
        for n, sched in ((1, {300: dict(level0=5000), 900: dict(level0=2 * ONE - 1)}),
                         (2, {200: dict(level0=0, level1=50000), 800: dict(level0=ONE, level1=7)})):
            with self.subTest(n=n):
                got = run_block(n, x, sched)
                self.assertTrue(np.array_equal(got[:, 0], mix_model(x, n, sched)))
                self.assertTrue(np.array_equal(got[:, 1:], x[:, 1:]))


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model(self):
        x = frames(4000)
        y, rec = block_render.render("top.tq_vx.mix:Mix2", x.astype(np.int16),
                                     params=dict(level0=20000, level1=40000))
        self.assertEqual(len(rec), len(x))
        self.assertTrue(np.array_equal(y[:, 0], mix_model(x, 2, level0=20000, level1=40000)))


if __name__ == "__main__":
    unittest.main()
