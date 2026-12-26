# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Delay time control from in1 (``top/tq_vx/dtime.py``): CV / clock / MIDI
modes, block == model, ratios, hysteresis, clock averaging (no retrigger on a
steady clock, user 2026-12-26)."""

import unittest

import numpy as np
from amaranth.sim import Simulator

from top.tq_vx.dtime import HYST, SYNC_HYST_SHIFT, T_MAX, DelayTimeCtl, DelayTimeModel, apply_ratio

PERIOD = 40          # clocks per sample in the testbench


def midi_const(n, period, valid, every=0):
    """Per-sample MIDI inputs: (period, valid, stb); a tick every ``every`` samples."""
    return [(period, valid, int(bool(every) and k % every == 0)) for k in range(n)]


def run_block(cvs, sched, midi=None):
    dut = DelayTimeCtl()
    out = []
    midi = midi or midi_const(len(cvs), 0, 0)

    async def tb(ctx):
        for k, cv in enumerate(cvs):
            for name, v in sched.get(k, {}).items():
                ctx.set(getattr(dut, name), v)
            ctx.set(dut.midi_period, midi[k][0])
            ctx.set(dut.midi_valid, midi[k][1])
            ctx.set(dut.midi_stb, midi[k][2])
            ctx.set(dut.cv, int(cv))
            ctx.set(dut.tick, 1)
            await ctx.tick()
            ctx.set(dut.tick, 0)
            ctx.set(dut.midi_stb, 0)
            await ctx.tick().repeat(PERIOD - 1)
            out.append((ctx.get(dut.time), ctx.get(dut.valid)))

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


def run_model(cvs, sched, midi=None):
    m = DelayTimeModel()
    out = []
    midi = midi or midi_const(len(cvs), 0, 0)
    for k, cv in enumerate(cvs):
        t, v = m.step(int(cv), *midi[k], **sched.get(k, {}))
        out.append((t if v or k else 0, v))
    return np.array(out)


class DelayTimeTests(unittest.TestCase):

    def check(self, cvs, sched, midi=None):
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
        got = self.check(np.zeros(50), {0: dict(mode=3, ratio=4)}, midi=midi_const(50, 1000, 1, 10))
        self.assertEqual(got[-1, 0], apply_ratio(24000, 4))            # dotted quarter: 36000
        got = self.check(np.zeros(20), {0: dict(mode=3)}, midi=midi_const(20, 1000, 0, 10))
        self.assertFalse(got[:, 1].any())

    @staticmethod
    def clock(n, periods):
        """5 V pulses with the given periods, repeated to fill ``n`` samples."""
        cvs = np.zeros(n)
        e, i = 5, 0
        while e < n:
            cvs[e:e + 10] = 20000
            e += periods[i % len(periods)]
            i += 1
        return cvs

    def test_steady_clock_does_not_retrigger(self):
        # a 1000-sample clock measured as 1000 / 1001 (sample grid) and +-3
        # jitter: the delay time is set once and stays (no crossfade restarts)
        cvs = self.clock(9000, [1000, 1001, 997, 1003, 1000, 999])
        got = self.check(cvs, {0: dict(mode=2, ratio=3)})
        valid = got[:, 1] == 1
        times = got[valid, 0]
        self.assertEqual(len(set(times[1:])), 1, f"times: {sorted(set(times))}")
        self.assertAlmostEqual(times[-1], 1000, delta=1000 >> SYNC_HYST_SHIFT)

    def test_tempo_change_is_one_jump(self):
        # 1000 -> 800 samples per beat: the time moves to the new tempo in one
        # step (the average restarts), not a string of small crossfades
        cvs = np.concatenate([self.clock(6000, [1000]), self.clock(8000, [800])])
        got = self.check(cvs, {0: dict(mode=2, ratio=3)})
        self.assertEqual(got[5900, 0], 1000)
        self.assertEqual(got[-1, 0], 800)
        after = got[6000:, 0]
        self.assertEqual(len(set(after)), 2, f"times: {sorted(set(after))}")   # 1000, 800

    def test_slow_tempo_drift_is_followed(self):
        # 1000 -> 980 in small steps (DAW tempo ramp): tracked within the hysteresis
        periods = [1000 - (i // 3) for i in range(60)]
        cvs = self.clock(int(sum(periods)), periods)
        got = self.check(cvs, {0: dict(mode=2, ratio=3)})
        self.assertAlmostEqual(got[-1, 0], periods[-2], delta=(periods[-2] >> SYNC_HYST_SHIFT) + 2)

    def test_jittery_midi_clock_does_not_retrigger(self):
        # MIDI ticks 1000 +- 8 samples (one tick's jitter counts 24x per quarter)
        rng = np.random.default_rng(1)
        n = 4000
        midi, k = [], 0
        jit = iter(1000 + rng.integers(-8, 9, size=n))
        nxt, per = 0, 1000
        for k in range(n):
            stb = int(k == nxt)
            if stb:
                per = next(jit)
                nxt = k + 10                       # the testbench needs no real spacing
            midi.append((int(per), 1, stb))
        got = self.check(np.zeros(n), {0: dict(mode=3, ratio=3)}, midi=midi)
        late = got[n // 2:, 0]
        self.assertEqual(len(set(late)), 1, f"times: {sorted(set(late))}")
        self.assertAlmostEqual(late[-1], 24000, delta=24000 >> SYNC_HYST_SHIFT)

    def test_ratio_clamp(self):
        self.assertEqual(apply_ratio(T_MAX, 7), T_MAX)
        self.assertEqual(apply_ratio(1, 0), 1)


if __name__ == "__main__":
    unittest.main()
