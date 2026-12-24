# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Body (``top/tq_vx/body.py``: bass channel + output saturation): model
properties, Amaranth block == model bit-exact (parameter changes mid-stream),
Verilator render == model."""

import shutil
import unittest

import numpy as np

from amaranth.sim import Simulator

from top.tq_vx import block_render, body
from top.tq_vx.body import ONE, Body, BodyModel, body_model

MASK = 0xFFFF
FS = 48000


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def tone(n, f, amp):
    return np.round(amp * np.sin(2 * np.pi * f * np.arange(n) / FS)).astype(np.int64)


def saw(n, f, amp):
    return np.round(amp * (2 * ((f * np.arange(n) / FS) % 1.0) - 1)).astype(np.int64)


def voice(n, amp=3000, burst=2400):
    """Bursts of a 300 Hz tone (syllables), silence between."""
    x = tone(n, 300, amp)
    on = (np.arange(n) // burst) % 2 == 0
    return x * on


def inputs(n=3000):
    x = tone(n, 700, 9000)
    x[n // 2] = 32767
    x[n // 2 + 1] = -32768
    c = saw(n, 65.4, 20000)
    v = voice(n, 4000)
    v[n // 3] = -32768
    return x, c, v


def schedule(n):
    s = [dict() for _ in range(n)]
    s[0] = dict(level=3 * ONE, follow=ONE, drive=0)
    s[400] = dict(follow=0, drive=ONE)
    s[1200] = dict(level=(1 << 17) - 1, follow=ONE // 2, drive=ONE // 3)
    s[2200] = dict(level=0, drive=ONE)
    return s


def run_block(x, c, v, sched):
    dut = Body()
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        for a, b, d, ps in zip(x, c, v, sched):
            for k, val in ps.items():
                ctx.set(getattr(dut, k), val)
            ctx.set(dut.i.payload.as_value(),
                    (int(a) & MASK) | ((int(b) & MASK) << 16) | ((int(d) & MASK) << 32))
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            p = ctx.get(dut.o.payload.as_value())
            out.append([to_signed(p >> (16 * k)) for k in range(4)])
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


def run_model(x, c, v, sched):
    m = BodyModel()
    return np.array([m.step(int(a), int(b), int(d), **ps) for a, b, d, ps in zip(x, c, v, sched)])


def settled(x, c, v, **params):
    m = BodyModel(**params)
    for k in body.PARAMS:
        m.acc[k] = m.p[k] << body.SLEW_FRAC
    return np.array([m.step(int(a), int(b), int(d)) for a, b, d in zip(x, c, v)])


class ModelTests(unittest.TestCase):

    def test_defaults_are_exact_passthrough(self):
        x, c, v = inputs()
        y = body_model(x, c, v)
        self.assertTrue(np.array_equal(y[:, 0], x))

    def test_bass_is_lowpassed_carrier(self):
        n = FS // 2
        c = tone(n, 65.4, 12000) + tone(n, 1000, 12000)
        out = settled(np.zeros(n), c, np.full(n, 20000), level=ONE, follow=ONE)
        b = out[4800:, 1].astype(float)
        spec = np.abs(np.fft.rfft(b * np.hanning(len(b))))
        f = np.fft.rfftfreq(len(b), 1 / FS)
        lo = spec[(f > 60) & (f < 70)].max()
        hi = spec[(f > 990) & (f < 1010)].max()
        self.assertGreater(20 * np.log10(lo / hi), 20)      # 12 dB / octave above ~155 Hz

    def test_follow_gates_bass_with_the_voice(self):
        n = FS
        c = saw(n, 65.4, 16000)
        v = voice(n, burst=9600)                    # 200 ms on / off
        fol = settled(np.zeros(n), c, v, level=ONE, follow=ONE)[:, 1]
        free = settled(np.zeros(n), c, v, level=ONE, follow=0)[:, 1]
        # on: end of the 2nd burst; off: 150..200 ms after it (43 ms release)
        on, off = slice(9600 * 2 + 4800, 9600 * 3), slice(9600 * 3 + 7200, 9600 * 4)
        self.assertLess(np.abs(fol[off]).max(), 0.1 * np.abs(fol[on]).max())
        self.assertGreater(np.abs(free[off]).max(), 0.9 * np.abs(free[on]).max())

    def test_drive_saturates_and_is_bounded(self):
        x = tone(9600, 300, 8000)
        clean = settled(x, np.zeros(len(x)), np.zeros(len(x)), drive=0)[:, 0]
        full = settled(x, np.zeros(len(x)), np.zeros(len(x)), drive=ONE)[:, 0]
        self.assertTrue(np.array_equal(clean, x))
        self.assertLessEqual(np.abs(full).max(), 2 * ONE // 3 + 1)
        self.assertGreater(np.abs(full).max(), 21000)          # +24 dB in: clipped
        # odd: negated input gives negated output (within the floor rounding)
        neg = settled(-x, np.zeros(len(x)), np.zeros(len(x)), drive=ONE)[:, 0]
        self.assertLessEqual(np.abs(full + neg).max(), 4)


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        x, c, v = inputs()
        sched = schedule(len(x))
        got = run_block(x, c, v, sched)
        ref = run_model(x, c, v, sched)
        self.assertTrue(np.array_equal(got[:, 0], ref[:, 0]))
        self.assertTrue(np.array_equal(got[:, 1], np.clip(ref[:, 1], -32768, 32767)))
        self.assertTrue(np.array_equal(got[:, 2], np.minimum(ref[:, 2], 32767)))
        self.assertTrue(np.array_equal(got[:, 3], x))


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model_zero_latency(self):
        x, c, v = inputs(6000)
        frames = np.zeros((len(x), 4), dtype=np.int16)
        frames[:, 0], frames[:, 1], frames[:, 2] = x, c, v
        params = dict(level=2 * ONE, follow=ONE // 2, drive=ONE // 2)
        y, rec = block_render.render("top.tq_vx.body:Body", frames, params=params)
        self.assertEqual(len(rec), len(x))
        self.assertTrue(np.array_equal(y[:, 0], body_model(x, c, v, **params)[:, 0]))


if __name__ == "__main__":
    unittest.main()
