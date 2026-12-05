# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Delay time control from in1 (``top/tq_vx/dtime.py``): CV / clock / MIDI
modes, block == model, ratios, hysteresis."""

import unittest

import numpy as np
from amaranth.sim import Simulator

from top.tq_vx.dtime import HYST, T_MAX, DelayTimeCtl, DelayTimeModel, apply_ratio

PERIOD = 40          # clocks per sample in the testbench


def run_block(cvs, sched, midi=(0, 0)):
    dut = DelayTimeCtl()
    out = []

    async def tb(ctx):
        ctx.set(dut.midi_period, midi[0])
        ctx.set(dut.midi_valid, midi[1])
        for k, cv in enumerate(cvs):
            for name, v in sched.get(k, {}).items():
                ctx.set(getattr(dut, name), v)
            ctx.set(dut.cv, int(cv))
            ctx.set(dut.tick, 1)
            await ctx.tick()
            ctx.set(dut.tick, 0)
            await ctx.tick().repeat(PERIOD - 1)
            out.append((ctx.get(dut.time), ctx.get(dut.valid)))

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


def run_model(cvs, sched, midi=(0, 0)):
    m = DelayTimeModel()
    out = []
    for k, cv in enumerate(cvs):
        t, v = m.step(int(cv), midi[0], midi[1], **sched.get(k, {}))
        out.append((t if v or k else 0, v))
    return np.array(out)


class DelayTimeTests(unittest.TestCase):

    def check(self, cvs, sched, midi=(0, 0)):
        got = run_block(cvs, sched, midi)
        exp = run_model(cvs, sched, midi)
        valid = exp[:, 1] == 1
        self.assertTrue(np.array_equal(got[:, 1], exp[:, 1]))
        self.assertTrue(np.array_equal(got[valid, 0], exp[valid, 0]))
        return got

    def test_cv_mode(self):
        n = 600
        cvs = np.concatenate([np.linspace(-2000, 32767, n // 2), 16000 + 10 * np.sin(np.arange(n // 2))])
        got = self.check(cvs, {0: dict(mode=1, t_min=48, t_max=96000)})
        self.assertAlmostEqual(got[n // 2 - 1, 0], 96000, delta=HYST + 3)
        # a jittery CV (+-10 counts ~ +-29 samples) stays put by hysteresis
        self.assertLessEqual(len(set(got[n // 2 + 5:, 0])), 2)

    def test_clock_mode_and_ratios(self):
        n = 2000
        cvs = np.zeros(n)
        for e in range(0, n, 300):
            cvs[e:e + 20] = 20000                       # 5 V pulses every 300 samples
        sched = {0: dict(mode=2, ratio=3), 900: dict(ratio=0), 1400: dict(ratio=7)}
        got = self.check(cvs, sched)
        self.assertEqual(got[800, 0], 300)
        self.assertEqual(got[1300, 0], 75)
        self.assertEqual(got[1900, 0], 1200)

    def test_midi_mode(self):
        got = self.check(np.zeros(50), {0: dict(mode=3, ratio=4)}, midi=(1000, 1))
        self.assertEqual(got[-1, 0], apply_ratio(24000, 4))            # dotted quarter: 36000
        got = self.check(np.zeros(20), {0: dict(mode=3)}, midi=(1000, 0))
        self.assertFalse(got[:, 1].any())

    def test_ratio_clamp(self):
        self.assertEqual(apply_ratio(T_MAX, 7), T_MAX)
        self.assertEqual(apply_ratio(1, 0), 1)


if __name__ == "__main__":
    unittest.main()
