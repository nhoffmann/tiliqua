# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Slapback (``top/tq_vx/slap.py``): model properties, Amaranth block == model
with parameter changes (time fade, level, clamps, buffer wrap)."""

import unittest

import numpy as np
from amaranth.sim import Simulator

from top.tq_vx.slap import MAX_SLAP, ONE, SlapModel, Slapback, slap_model

MASK = 0xFFFF


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def burst_signal(n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=np.int64)
    for start in range(30, n, 400):
        k = np.arange(min(80, n - start))
        x[start:start + len(k)] = np.round(20000 * np.sin(2 * np.pi * 660 * k / 48000)
                                           * np.hanning(len(k)) + rng.normal(0, 80, len(k)))
    return x


def schedule(n):
    s = [dict() for _ in range(n)]
    s[0] = dict(time=100, level=ONE)
    s[600] = dict(time=250)                     # fade out, move, fade in
    s[1100] = dict(level=40000)                 # capped at 1.0
    s[1300] = dict(level=9000, time=0)          # time 0 -> 1
    s[1600] = dict(level=0, time=MAX_SLAP - 1)  # off: the tap follows at once
    s[1700] = dict(level=20000)
    return s


def run_model(x, sched):
    m = SlapModel()
    return np.array([m.step(int(v), **p) for v, p in zip(x, sched)])


def run_block(x, sched):
    dut = Slapback()
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        for v, p in zip(x, sched):
            for k, val in p.items():
                ctx.set(getattr(dut, k), val)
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


class SlapTests(unittest.TestCase):

    def test_model_single_echo(self):
        x = np.zeros(1400, dtype=np.int64)
        x[1000] = 10000
        y = slap_model(x, time=100, level=ONE)
        # the level has slewed in from 0 long before (64-sample time constant)
        self.assertEqual(y[1000, 0], 10000)
        self.assertGreater(y[1100, 0], 9990)
        self.assertEqual(int(np.count_nonzero(y[:, 0])), 2, "one echo, no feedback")

    def test_model_off_is_passthrough(self):
        x = burst_signal(3000)
        y = slap_model(x)
        np.testing.assert_array_equal(y[:, 0], x)

    def test_model_time_change_dips_not_clicks(self):
        # a steady tone through the slap: changing the time fades the echo out
        # and back in; no sample-to-sample step bigger than the tone's own
        n = 4000
        x = np.round(8000 * np.sin(2 * np.pi * 200 * np.arange(n) / 48000)).astype(np.int64)
        m = SlapModel(time=300, level=ONE)
        ys = [m.step(int(v), **({"time": 700} if k == 2000 else {}))[0] for k, v in enumerate(x)]
        d = np.abs(np.diff(ys[1500:]))
        self.assertLess(d.max(), 2 * np.abs(np.diff(x)).max() + 64)
        self.assertEqual(m.t, 700)

    def test_block_matches_model(self):
        n = 2200
        x = burst_signal(n)
        sched = schedule(n)
        np.testing.assert_array_equal(run_block(x, sched), run_model(x, sched))

    def test_block_wraps(self):
        # the longest time across the buffer wrap
        n = MAX_SLAP + 600
        x = burst_signal(n, seed=3)
        sched = [dict() for _ in range(n)]
        sched[0] = dict(time=MAX_SLAP - 1, level=ONE)
        np.testing.assert_array_equal(run_block(x, sched), run_model(x, sched))


if __name__ == "__main__":
    unittest.main()
