# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Lo-fi voice (``top/tq_vx/lofi.py``): model properties (band, off = pass-through,
crossfade), Amaranth block == model with on / off switching."""

import unittest

import numpy as np
from amaranth.sim import Simulator

from top.tq_vx.lofi import LofiModel, Lofi, lofi_model

MASK = 0xFFFF


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def tone(n, f, a=8000):
    return np.round(a * np.sin(2 * np.pi * f * np.arange(n) / 48000)).astype(np.int64)


def run_block(x, ons):
    dut = Lofi()
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        for v, on in zip(x, ons):
            ctx.set(dut.on, on)
            ctx.set(dut.i.payload.as_value(), int(v) & MASK)
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            pl = ctx.get(dut.o.payload.as_value())
            out.append([to_signed(pl), to_signed(pl >> 16)])
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


class LofiTests(unittest.TestCase):

    def test_off_is_passthrough(self):
        x = tone(3000, 300) + tone(3000, 5000, 3000)
        np.testing.assert_array_equal(lofi_model(x)[:, 0], x)

    def test_band(self):
        # wet: lows and highs well below the mid band
        def wet_rms(f):
            w = lofi_model(tone(9600, f, 2000), on=1)[4800:, 1]
            return np.sqrt(np.mean(w.astype(float) ** 2))
        mid = wet_rms(1000)
        self.assertGreater(mid, 3000)
        self.assertLess(wet_rms(80), mid / 3)
        self.assertLess(wet_rms(9000), mid / 3)

    def test_crushed(self):
        w = lofi_model(tone(4000, 1000), on=1)[:, 1]
        self.assertTrue(np.all(w % 256 == 0))

    def test_switch_is_a_crossfade(self):
        x = tone(4000, 700)
        m = LofiModel()
        ys = [m.step(int(v), on=int(1000 <= k < 2500))[0] for k, v in enumerate(x)]
        d = np.abs(np.diff(ys))
        # never a step bigger than the dry or the (clipped) wet signal's own
        wet = lofi_model(x, on=1)[:, 0]
        bound = max(np.abs(np.diff(x)).max(), np.abs(np.diff(wet[500:])).max())
        self.assertLessEqual(d.max(), bound + 64)

    def test_block_matches_model(self):
        n = 2500
        rng = np.random.default_rng(1)
        x = tone(n, 440, 12000) + tone(n, 3100, 6000) + np.round(rng.normal(0, 300, n)).astype(np.int64)
        x = np.clip(x, -32768, 32767)
        ons = [int(300 <= k < 1400 or k >= 1900) for k in range(n)]
        m = LofiModel()
        exp = np.array([m.step(int(v), on=o) for v, o in zip(x, ons)])
        np.testing.assert_array_equal(run_block(x, ons), exp)


if __name__ == "__main__":
    unittest.main()
