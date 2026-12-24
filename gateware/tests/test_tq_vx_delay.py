# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Simple digital delay (``top/tq_vx/delay.py``): model properties, Amaranth
block (+ PSRAM model) == model with parameter changes, Verilator render ==
model."""

import shutil
import unittest

import numpy as np
from amaranth import Module
from amaranth.lib import wiring
from amaranth.sim import Simulator

from top.tq_vx import block_render
from top.tq_vx.block_render import SimPSRAM
from top.tq_vx.delay import XF, DelayModel, DigitalDelay, delay_model

MASK = 0xFFFF
SMALL = 512            # max_delay for the fast tests (buffer wraps every 512 samples)


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def burst_signal(n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=np.int64)
    for start in range(50, n, 700):
        k = np.arange(min(120, n - start))
        x[start:start + len(k)] = np.round(9000 * np.sin(2 * np.pi * 440 * k / 48000)
                                           * np.hanning(len(k)) + rng.normal(0, 50, len(k)))
    return x


def schedule(n):
    s = [dict() for _ in range(n)]
    s[0] = dict(time=150, feedback=20000, level=30000)
    s[200] = dict(time=400)                     # crossfade 150 -> 400
    s[700] = dict(time=900)                     # clamped to 511
    s[900] = dict(freeze=1)
    s[1250] = dict(freeze=0, feedback=5000, level=12000)
    s[1400] = dict(time=1)
    s[1480] = dict(send=0)
    return s


def run_model(x, sched, max_delay=SMALL):
    m = DelayModel(max_delay)
    return np.array([m.step(int(v), **p) for v, p in zip(x, sched)])


def run_block(x, sched, max_delay=SMALL):
    top = Module()
    top.submodules.dut = dut = DigitalDelay(max_delay=max_delay)
    top.submodules.psram = psram = SimPSRAM(storage_words=1 << 12)
    wiring.connect(top, dut.bus, psram.bus)
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        while not ctx.get(dut.delayln._mem_zeroed):
            await ctx.tick()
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

    sim = Simulator(top)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


class ModelTests(unittest.TestCase):

    def test_echo_time_and_dry(self):
        x = np.zeros(2000, dtype=np.int64)
        x[100] = 20000
        y = delay_model(x, 2048, time=250, feedback=0, level=1 << 15)
        self.assertEqual(y[100, 0], 20000)                       # dry, same sample
        self.assertEqual(int(np.flatnonzero(y[:, 1])[0]), 350)   # first echo 250 later

    def test_feedback_decays(self):
        x = np.zeros(4000, dtype=np.int64)
        x[100] = 20000
        y = delay_model(x, 2048, time=500, feedback=16384, level=1 << 15)
        peaks = [abs(y[100 + 500 * k, 1]) for k in range(1, 6)]
        self.assertTrue(all(b < a for a, b in zip(peaks, peaks[1:])))
        self.assertAlmostEqual(peaks[1] / peaks[0], 0.5, delta=0.03)

    def test_feedback_above_unity_runs_away(self):
        """Feedback 1.5: echoes grow and saturate at full scale (no cap)."""
        x = np.zeros(6000, dtype=np.int64)
        x[100] = 2000
        y = delay_model(x, 2048, time=300, feedback=49152, level=1 << 15)
        peaks = [abs(y[100 + 300 * k, 1]) for k in range(1, 8)]
        self.assertTrue(all(b > a for a, b in zip(peaks, peaks[1:])))
        self.assertEqual(np.abs(y[:, 1]).max(), 32767)

    def test_freeze_loops_exactly(self):
        x = burst_signal(6000)
        sched = [dict() for _ in range(6000)]
        sched[0] = dict(time=600, feedback=16000)
        sched[1500] = dict(freeze=1)
        y = run_model(x, sched, 2048)
        # after the slews settle the wet signal repeats with the delay period
        self.assertTrue(np.array_equal(y[3000:3600, 1], y[3600:4200, 1]))
        self.assertGreater(np.abs(y[3000:3600, 1]).max(), 1000)

    def test_send_off_rings_out(self):
        """Delay switched off (send 0): dry exact, nothing new in the loop, the
        echoes already in it decay to silence."""
        n = 12000
        x = burst_signal(n)
        sched = [dict() for _ in range(n)]
        sched[0] = dict(time=600, feedback=16384, level=1 << 15)
        sched[1500] = dict(send=0)
        y = run_model(x, sched, 2048)
        self.assertGreater(np.abs(y[1500:2200, 1]).max(), 1000)      # still ringing
        self.assertLessEqual(np.abs(y[11000:, 1]).max(), 2)          # gone, input goes on
        self.assertLessEqual(np.abs(y[11000:, 0] - x[11000:]).max(), 2)

    def test_time_change_crossfades(self):
        """Steady tone; changing the time crossfades over XF samples: no jump
        larger than the tone's own slope."""
        n = 4000
        x = np.round(8000 * np.sin(2 * np.pi * 200 * np.arange(n) / 48000)).astype(np.int64)
        sched = [dict() for _ in range(n)]
        sched[0] = dict(time=200, feedback=0, level=1 << 15)
        sched[1500] = dict(time=900)
        y = run_model(x, sched, 2048)
        slope = np.abs(np.diff(x)).max()
        self.assertLessEqual(np.abs(np.diff(y[1000:, 1])).max(), 2 * slope)
        # after the fade the wet signal is the input 900 samples earlier
        k = 1500 + XF + 100
        self.assertTrue(np.array_equal(y[k:k + 200, 1], x[k - 900:k - 700]))


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        n = 1600
        x = burst_signal(n, seed=1)
        x[600] = 32767
        x[601] = -32768
        sched = schedule(n)
        self.assertTrue(np.array_equal(run_block(x, sched), run_model(x, sched)))


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model_after_ready(self):
        n = 8000
        x = burst_signal(n, seed=2)
        frames = np.zeros((n, 4), dtype=np.int16)
        frames[:, 0] = x
        params = dict(time=1500, feedback=18000, level=25000)
        y, rec = block_render.render("top.tq_vx.delay:DigitalDelay", frames,
                                     kwargs=dict(max_delay=4096), params=params)
        self.assertEqual(len(rec), n)
        k0 = int(np.argmax(y[:, 3] == 32767))
        self.assertGreater(k0, 0)
        self.assertTrue(np.array_equal(y[:k0, 0], x[:k0]))        # dry until the PSRAM is zeroed
        exp = delay_model(x[k0:], 4096, **params)
        self.assertTrue(np.array_equal(y[k0:, 0], exp[:, 0]))
        self.assertTrue(np.array_equal(y[k0:, 1], exp[:, 1]))


if __name__ == "__main__":
    unittest.main()
