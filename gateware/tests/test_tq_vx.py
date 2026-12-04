# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Tests for the TQ-VX skeleton core (``top/tq_vx/top.py``, ``VxCore``)."""

import unittest

from amaranth.sim import Simulator

from tiliqua.dsp import ASQ
from top.tq_vx.top import VxCore

W = ASQ.as_shape().width
MASK = (1 << W) - 1


def to_signed(v):
    v &= MASK
    return v - (1 << W) if v >> (W - 1) else v


def run(samples, levels):
    """Feed ``samples`` (raw in0 values) one per sample period; ``levels[n]`` is
    the level register before sample n. Returns the out0..out3 raw values."""
    dut = VxCore()
    out = []

    async def testbench(ctx):
        ctx.set(dut.o.ready, 1)
        for x, level in zip(samples, levels):
            ctx.set(dut.level, level)
            ctx.set(dut.i.payload.as_value(), x & MASK)
            ctx.set(dut.i.valid, 1)
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            assert ctx.get(dut.o.valid)
            p = ctx.get(dut.o.payload.as_value())
            out.append([to_signed(p >> (W * ch)) for ch in range(4)])
            for _ in range(3):      # idle cycles between samples
                await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(testbench)
    sim.run()
    return out


class VxCoreTests(unittest.TestCase):

    def test_unity_passthrough(self):
        xs = [0, 1, -1, 12345, -12345, (1 << (W - 1)) - 1, -(1 << (W - 1))]
        out = run(xs, [1 << 15] * len(xs))
        for x, o in zip(xs, out):
            self.assertEqual(o[3], x)
            self.assertEqual(o[:3], [0, 0, 0])

    def test_level_slews(self):
        # level 1.0 -> 0.5: the gain glides (no step), reaches 0.5 exactly
        n = 1000
        x = 16000
        out = [o[3] for o in run([x] * n, [1 << 15] * 2 + [1 << 14] * (n - 2))]
        self.assertEqual(out[0], x)
        steps = [a - b for a, b in zip(out, out[1:])]
        self.assertTrue(all(s >= 0 for s in steps))
        self.assertLess(max(steps), x // 32)
        self.assertEqual(out[-1], x // 2)
        # ~1.3 ms time constant: well over halfway after 64 samples
        self.assertLess(out[2 + 64], x * 3 // 4)

    def test_level_rises_exactly(self):
        out = [o[3] for o in run([20000] * 1200, [0] * 2 + [1 << 15] * 1198)]
        self.assertEqual(out[-1], 20000)


if __name__ == "__main__":
    unittest.main()
