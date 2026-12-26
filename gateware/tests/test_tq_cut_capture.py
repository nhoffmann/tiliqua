# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Stereo capture buffer (``top/tq_cut/capture.py``): stutter / reverse /
speed / retrigger behaviour of the model per channel, Amaranth block (+ PSRAM
model) == model, Verilator render == model. Adapted from
``test_tq_vx_capture.py``."""

import shutil
import unittest

import numpy as np
from amaranth import Module
from amaranth.lib import wiring
from amaranth.sim import Simulator

from top.tq_cut import block_render
from top.tq_cut.block_render import SimPSRAM
from top.tq_cut.capture import R, Capture, CaptureModel, capture_model

MASK = 0xFFFF
FS = 48000


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def ramp_signal(n):
    """Distinct value per sample so slice contents are traceable."""
    return (np.arange(n) % 20000).astype(np.int64)


def sine(n, f=330.0, amp=8000):
    return np.round(amp * np.sin(2 * np.pi * f * np.arange(n) / FS)).astype(np.int64)


def stereo(left, right):
    return np.stack([left, right], axis=1)


def lr_ramps(n):
    """Left: ramp up, right: negative ramp (different on every sample)."""
    r = ramp_signal(n)
    return stereo(r, -r - 1)


class ModelTests(unittest.TestCase):

    def test_idle_is_passthrough(self):
        x = stereo(sine(3000), sine(3000, f=550))
        y = capture_model(x, buf=4096)
        self.assertTrue(np.array_equal(y[:, :2], x))

    def test_stutter_plays_the_slice_on_both_sides(self):
        x = lr_ramps(6000)
        E, L = 3000, 500
        y = capture_model(x, {E: dict(active=1)}, buf=4096, length=L)
        for c in range(2):
            for k in range(E + R, E + L - R):
                self.assertEqual(y[k, 2 + c], x[E - L + (k - E), c], (c, k))
            # it loops with period L
            self.assertTrue(np.array_equal(y[E + L:E + 3 * L, 2 + c], y[E + 2 * L:E + 4 * L, 2 + c]))
            self.assertTrue(np.array_equal(y[E + L + R:E + 2 * L - R, c], y[E + L + R:E + 2 * L - R, 2 + c]))

    def test_reverse_plays_backwards(self):
        x = lr_ramps(6000)
        E, L = 3000, 500
        y = capture_model(x, {E: dict(active=1, mode=1)}, buf=4096, length=L)
        for c in range(2):
            for k in range(E + R, E + L - R):
                self.assertEqual(y[k, 2 + c], x[E - 1 - (k - E), c], (c, k))

    def test_double_and_half_speed(self):
        x = lr_ramps(8000)
        E, L = 3000, 800
        y = capture_model(x, {E: dict(active=1)}, buf=4096, length=L, speed=512)
        for k in range(E + R, E + L // 2 - R):
            self.assertEqual(y[k, 2], x[E - L + 2 * (k - E), 0], k)
        y = capture_model(x, {E: dict(active=1)}, buf=4096, length=L, speed=128)
        for k in range(E + 2 * R, E + 2 * L - 2 * R, 2):     # window lasts 2x as long
            self.assertEqual(y[k, 3], x[E - L + (k - E) // 2, 1], k)

    def test_no_clicks(self):
        """Engage, loop seams, speed sweep, retrigger and release on a sine: no
        step beyond the signal's own slope plus one window step."""
        n = 20000
        x = stereo(sine(n), sine(n, f=440))
        sched = {3000: dict(active=1), 7000: dict(speed=700), 9000: dict(retrig=1),
                 9100: dict(retrig=0, speed=100), 13000: dict(active=0)}
        y = capture_model(x, sched, buf=8192, length=1234)
        slope = np.abs(np.diff(x[:, 1])).max() * 700 / 256      # fastest playback in the schedule
        for c in range(2):
            self.assertLessEqual(np.abs(np.diff(y[:, c])).max(), slope + 2 * 8000 // R + 2)

    def test_retrigger_grabs_fresh_slice(self):
        x = lr_ramps(8000)
        L = 400
        y = capture_model(x, {2000: dict(active=1), 5000: dict(retrig=1)}, buf=4096, length=L)
        k = 5000 + 200
        self.assertEqual(y[k, 2], x[5000 - L + 200, 0])
        self.assertEqual(y[k, 3], x[5000 - L + 200, 1])

    def test_long_hold_regrabs(self):
        x = lr_ramps(6000)
        y = capture_model(x, {100: dict(active=1)}, buf=1024, length=300)
        self.assertGreater(np.abs(y[5000:5600, 2]).max(), 1000)


def run_block(x, sched, buf=512):
    top = Module()
    top.submodules.dut = dut = Capture(buf=buf)
    top.submodules.psram = psram = SimPSRAM(storage_words=1 << 12)
    wiring.connect(top, dut.bus, psram.bus)
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        while not ctx.get(dut.ready):
            await ctx.tick()
        for k, (l, r) in enumerate(x):
            for name, val in sched.get(k, {}).items():
                ctx.set(getattr(dut, name), val)
            ctx.set(dut.i.payload.as_value(), (int(l) & MASK) | ((int(r) & MASK) << 16))
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            pl = ctx.get(dut.o.payload.as_value())
            out.append([to_signed(pl >> (16 * k)) for k in range(4)])
            await ctx.tick()

    sim = Simulator(top)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        n = 1500
        left = sine(n, f=900) + ramp_signal(n) // 8
        x = stereo(left, -left // 2 + sine(n, f=230))
        sched = {0: dict(length=150), 300: dict(active=1), 500: dict(speed=600),
                 650: dict(retrig=1), 660: dict(retrig=0, mode=1, length=999),
                 700: dict(retrig=1), 710: dict(retrig=0, speed=90),
                 1000: dict(active=0), 1100: dict(active=1, speed=0)}
        got = run_block(x, sched)
        exp = capture_model(x, sched, buf=512)
        self.assertTrue(np.array_equal(got, exp))


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model_after_ready(self):
        n = 9000
        x = stereo(sine(n, f=440), sine(n, f=660, amp=5000))
        frames = np.zeros((n, 4), dtype=np.int16)
        frames[:, :2] = x
        params = dict(active=1, length=700, speed=300, mode=1)
        y, rec = block_render.render("top.tq_cut.capture:Capture", frames,
                                     kwargs=dict(buf=2048), params=params)
        self.assertEqual(len(rec), n)
        # the PSRAM clear ends at an unknown frame: the first frame that differs
        # from the input is the engage (or one or two later, on small samples)
        d = int(np.argmax(np.any(y[:, :2] != x, axis=1)))
        self.assertGreater(d, 0)
        self.assertTrue(np.array_equal(y[:d - 4, :2], x[:d - 4]))
        for k0 in range(d - 4, d + 1):
            exp = capture_model(x[k0:k0 + 3000], buf=2048, **params)
            if np.array_equal(y[k0:k0 + 3000], exp):
                return
        self.fail("render does not match the model from any start frame near the engage")


if __name__ == "__main__":
    unittest.main()
