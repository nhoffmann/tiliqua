# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Capture buffer (``top/tq_vx/capture.py``): stutter / reverse / speed /
retrigger behaviour of the model, Amaranth block (+ PSRAM model) == model,
Verilator render == model."""

import shutil
import unittest

import numpy as np
from amaranth import Module
from amaranth.lib import wiring
from amaranth.sim import Simulator

from top.tq_vx import block_render
from top.tq_vx.block_render import SimPSRAM
from top.tq_vx.capture import R, Capture, CaptureModel, capture_model

MASK = 0xFFFF
FS = 48000


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def ramp_signal(n):
    """Distinct value per sample (slow ramp + index) so slice contents are traceable."""
    return (np.arange(n) % 20000).astype(np.int64)


def sine(n, f=330.0, amp=8000):
    return np.round(amp * np.sin(2 * np.pi * f * np.arange(n) / FS)).astype(np.int64)


class ModelTests(unittest.TestCase):

    def test_idle_is_passthrough(self):
        x = sine(3000)
        y = capture_model(x, buf=4096)
        self.assertTrue(np.array_equal(y[:, 0], x))

    def test_stutter_plays_the_slice(self):
        x = ramp_signal(6000)
        E, L = 3000, 500
        y = capture_model(x, {E: dict(active=1)}, buf=4096, length=L)
        # after the engage ramp, inside the slice window: the slice x[E-L .. E-1]
        for k in range(E + R, E + L - R):
            self.assertEqual(y[k, 1], x[E - L + (k - E)], k)
        # it loops with period L
        self.assertTrue(np.array_equal(y[E + L:E + 3 * L, 1], y[E + 2 * L:E + 4 * L, 1]))
        self.assertTrue(np.array_equal(y[E + L + R:E + 2 * L - R, 0], y[E + L + R:E + 2 * L - R, 1]))

    def test_reverse_plays_backwards(self):
        x = ramp_signal(6000)
        E, L = 3000, 500
        y = capture_model(x, {E: dict(active=1, mode=1)}, buf=4096, length=L)
        for k in range(E + R, E + L - R):
            self.assertEqual(y[k, 1], x[E - 1 - (k - E)], k)

    def test_double_speed(self):
        x = ramp_signal(6000)
        E, L = 3000, 800
        y = capture_model(x, {E: dict(active=1)}, buf=4096, length=L, speed=512)
        for k in range(E + R, E + L // 2 - R):
            self.assertEqual(y[k, 1], x[E - L + 2 * (k - E)], k)

    def test_no_clicks(self):
        """Engage, loop seams, speed sweep, retrigger and release on a sine: no
        step beyond the signal's own slope plus one window step."""
        n = 20000
        x = sine(n)
        sched = {3000: dict(active=1), 7000: dict(speed=700), 9000: dict(retrig=1),
                 9100: dict(retrig=0, speed=100), 13000: dict(active=0)}
        y = capture_model(x, sched, buf=8192, length=1234)
        slope = np.abs(np.diff(x)).max() * 700 / 256      # fastest playback in the schedule
        self.assertLessEqual(np.abs(np.diff(y[:, 0])).max(), slope + 2 * 8000 // R + 2)

    def test_retrigger_grabs_fresh_slice(self):
        x = ramp_signal(8000)
        L = 400
        y = capture_model(x, {2000: dict(active=1), 5000: dict(retrig=1)}, buf=4096, length=L)
        k = 5000 + 200
        self.assertEqual(y[k, 1], x[5000 - L + 200])

    def test_long_hold_regrabs(self):
        x = ramp_signal(6000)
        y = capture_model(x, {100: dict(active=1)}, buf=1024, length=300)
        # still producing the windowed slice signal (no stale / silent output)
        self.assertGreater(np.abs(y[5000:5600, 1]).max(), 1000)


def run_block(x, sched, buf=512):
    top = Module()
    top.submodules.dut = dut = Capture(buf=buf)
    top.submodules.psram = psram = SimPSRAM(storage_words=1 << 12)
    wiring.connect(top, dut.bus, psram.bus)
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        while not ctx.get(dut.delayln._mem_zeroed):
            await ctx.tick()
        for k, v in enumerate(x):
            for name, val in sched.get(k, {}).items():
                ctx.set(getattr(dut, name), val)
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


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        n = 1500
        x = sine(n, f=900) + ramp_signal(n) // 8
        sched = {0: dict(length=150), 300: dict(active=1), 500: dict(speed=600),
                 650: dict(retrig=1), 660: dict(retrig=0, mode=1, length=999),
                 700: dict(retrig=1), 710: dict(retrig=0, speed=90),
                 1000: dict(active=0), 1100: dict(active=1, speed=0)}
        got = run_block(x, sched)
        m = CaptureModel(512)
        exp = np.array([m.step(int(v), **sched.get(k, {})) for k, v in enumerate(x)])
        self.assertTrue(np.array_equal(got, exp))


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model_after_ready(self):
        n = 9000
        x = sine(n, f=440)
        frames = np.zeros((n, 4), dtype=np.int16)
        frames[:, 0] = x
        params = dict(active=1, length=700, speed=300, mode=1)
        y, rec = block_render.render("top.tq_vx.capture:Capture", frames,
                                     kwargs=dict(buf=2048), params=params)
        self.assertEqual(len(rec), n)
        k0 = int(np.argmax(y[:, 3] == 32767))
        self.assertTrue(np.array_equal(y[:k0, 0], x[:k0]))
        exp = capture_model(x[k0:], buf=2048, **params)
        self.assertTrue(np.array_equal(y[k0:, 0], exp[:, 0]))
        self.assertTrue(np.array_equal(y[k0:, 1], exp[:, 1]))


if __name__ == "__main__":
    unittest.main()
