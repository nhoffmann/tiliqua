# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Drive (``top/tq_vx/drive.py``, drastic revision): model properties,
Amaranth block == model bit-exact (parameter changes mid-stream, every mode),
Verilator render == model."""

import shutil
import unittest

import numpy as np

from amaranth.sim import Simulator

from top.tq_vx import block_render, drive
from top.tq_vx.drive import CRUSH, FOLD, HARD, RECT, SOFT, Drive, DriveModel, drive_model

MASK = 0xFFFF
FS = 48000
ONE = 1 << drive.DRIVE_BITS


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def sine(n, f=330.0, amp=8000):
    return np.round(amp * np.sin(2 * np.pi * f * np.arange(n) / FS)).astype(np.int64)


def sweep(n=3000, amp=30000):
    """Sine with rising amplitude plus full-scale extremes."""
    t = np.arange(n)
    x = np.round(amp * (t / n) * np.sin(2 * np.pi * 330 * t / FS)).astype(np.int64)
    x[n // 2] = 32767
    x[n // 2 + 1] = -32768
    return x


def schedule(n):
    """Every mode, drive to x256, bias both ways, crush settings, mix / trim."""
    s = [dict() for _ in range(n)]
    s[0] = dict(mode=SOFT, drive=3 * ONE, bias=0, mix=1 << 15, trim=1 << 14, bits=8, decimate=1)
    s[250] = dict(drive=200 * ONE, bias=6000)
    s[450] = dict(mode=FOLD, drive=60 * ONE, bias=-3000)
    s[1150] = dict(mode=CRUSH, bits=3, decimate=200, drive=2 * ONE, bias=0)
    s[1850] = dict(mode=RECT, drive=5 * ONE)
    s[2450] = dict(mix=1 << 14, trim=3 << 13, mode=HARD, drive=65535)
    return s


def run_block(x, sched):
    dut = Drive()
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        for s, ps in zip(x, sched):
            for k, v in ps.items():
                ctx.set(getattr(dut, k), v)
            ctx.set(dut.i.payload.as_value(), int(s) & MASK)
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            out.append(to_signed(ctx.get(dut.o.payload.as_value())))
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


def run_model(x, sched):
    m = DriveModel()
    return np.array([m.step(int(s), **ps) for s, ps in zip(x, sched)])


def settle(params):
    """A model already in the given mode / drive (skips the start-up duck / slews)."""
    m = DriveModel(**params)
    m.mode = params.get("mode", drive.DEFAULTS["mode"])
    for k in ("drive", "bias", "mix", "trim"):
        if k in params:
            setattr(m, k, params[k] << drive.SLEW_FRAC)
    return m


def render(x, **params):
    m = settle(params)
    return np.array([m.step(int(s)) for s in x], dtype=np.int64)


class ModelTests(unittest.TestCase):

    def test_mix_zero_is_bypass(self):
        x = sweep()
        y = render(x, mix=0, drive=200 * ONE)
        self.assertTrue(np.array_equal(y, x))

    def test_hard_unity_is_transparent(self):
        """Hard, drive 1, no bias: only the 10 Hz DC blocker acts."""
        x = sine(9600)
        y = render(x, mode=HARD, drive=ONE)
        # 10 Hz one-pole high-pass at 330 Hz: ~1.7 deg phase lead -> ~3 % difference
        self.assertLess(np.abs(y[4800:] - x[4800:]).max(), 0.04 * 8000)

    def test_soft_is_bounded_and_odd(self):
        x = sweep()
        y = render(x, drive=16 * ONE)
        self.assertTrue(y.min() >= -32768 and y.max() <= 32767)
        yn = render(-np.clip(x, -32767, 32767), drive=16 * ONE)
        self.assertLessEqual(np.abs(y[100:] + yn[100:]).max(), 8)

    def test_fold_reflects(self):
        self.assertEqual(drive.shape(FOLD, 40000, 32767, 8), 32768 * 2 - 40000)
        self.assertEqual(drive.shape(FOLD, -40000, -32768, 8), -(32768 * 2 - 40000))
        self.assertEqual(drive.shape(FOLD, 1000, 1000, 8), 1000)
        # high drive: many folds per cycle
        x = sine(4800)
        y = render(x, mode=FOLD, drive=64 * ONE)
        crossings = np.sum(np.diff(np.sign(y[2400:])) != 0)
        self.assertGreater(crossings, 10 * 2 * 330 * 2400 / FS)      # ~4 folds per quarter cycle

    def test_crush_quantizes_and_holds(self):
        x = sweep()
        m = settle(dict(mode=CRUSH, drive=ONE, bits=4, decimate=200))
        held = []
        for s in x:
            m.step(int(s))
            held.append(m.held)
        tail = np.array(held[2000:])
        self.assertTrue(np.all(tail % (1 << 12) == 0))
        runs = np.diff(np.flatnonzero(np.diff(tail)))
        self.assertTrue(np.all(runs % 200 == 0))

    def test_rect_doubles_pitch(self):
        x = sine(FS // 2, f=220)
        y = render(x, mode=RECT, drive=ONE).astype(float)[4800:]
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        f = np.fft.rfftfreq(len(y), 1 / FS)
        self.assertAlmostEqual(f[np.argmax(spec)], 440, delta=5)

    def test_bias_is_asymmetric_without_dc(self):
        x = sine(FS // 2, amp=16000)
        y = render(x, mode=SOFT, drive=ONE, bias=12000).astype(float)[12000:]
        self.assertGreater(abs(y.max() + y.min()), 3000)        # asymmetric peaks
        self.assertLess(abs(y.mean()), 300)                     # DC removed

    def test_extreme_drive_squares_a_whisper(self):
        x = sine(9600, amp=330)                                 # -40 dBFS
        y = render(x, mode=HARD, drive=65535)[4800:]
        self.assertGreater(np.mean(np.abs(y) > 30000), 0.7)          # x256: clipped ~77 % of the time

    def test_mode_switch_ducks_without_jump(self):
        n = 6000
        x = sine(n, f=220)
        sched = [dict() for _ in range(n)]
        sched[0] = dict(mode=SOFT, drive=ONE)
        sched[3000] = dict(mode=FOLD, drive=ONE)
        y = run_model(x, sched)
        self.assertLess(np.abs(np.diff(y[2500:])).max(), 2.5 * np.abs(np.diff(x)).max())
        self.assertTrue(np.any(np.abs(y[3000:4500]) < 50))


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        x = sweep()
        sched = schedule(len(x))
        self.assertTrue(np.array_equal(run_block(x, sched), run_model(x, sched)))


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model_zero_latency(self):
        x = sweep(6000)
        frames = np.zeros((len(x), 4), dtype=np.int16)
        frames[:, 0] = x
        for params in (dict(mode=FOLD, drive=80 * ONE, bias=-5000),
                       dict(mode=CRUSH, bits=2, decimate=150),
                       dict(mode=RECT, drive=10 * ONE, bias=3000)):
            with self.subTest(params=params):
                y, rec = block_render.render("top.tq_vx.drive:Drive4", frames, params=params)
                self.assertEqual(len(rec), len(x))
                self.assertTrue(np.array_equal(y[:, 0], drive_model(x, **params)))
                self.assertTrue(np.array_equal(y[:, 3], x))


if __name__ == "__main__":
    unittest.main()
