# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Dynamics (``top/tq_vx/dynamics.py``): log / exp tables, static curve,
limiter ceiling, timing, Amaranth block == model, Verilator == model."""

import math
import shutil
import unittest

import numpy as np
from amaranth.sim import Simulator

from top.tq_vx import block_render
from top.tq_vx import dynamics as D
from top.tq_vx.dynamics import (COMP_DEFAULTS, LIMIT_DEFAULTS, DynamicsModel, Dynamics,
                                DynamicsBank, db_to_lg, dynamics_model)

MASK = 0xFFFF
FS = 48000


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def sine(n, amp, f=440.0):
    return np.round(amp * np.sin(2 * np.pi * f * np.arange(n) / FS)).astype(np.int64)


def peak_db(y):
    return 20 * math.log10(max(np.abs(y).max(), 1) / 32768)


class TableTests(unittest.TestCase):

    def test_log2(self):
        for ax in [1, 2, 3, 100, 1000, 12345, 32767]:
            self.assertAlmostEqual(D.log2_q8(ax) / 256, math.log2(ax / 32768), delta=1 / 128)
        self.assertEqual(D.log2_q8(0), D.LG_MIN)

    def test_exp2(self):
        for g in [-4000, -1000, -257, -1, 0, 1, 255, 256, 700, 1024]:
            self.assertAlmostEqual(D.exp2_q16(g) / 65536, 2 ** (g / 256), delta=2 ** (g / 256) * 1e-4 + 2e-5)


class CurveTests(unittest.TestCase):

    def test_unity_is_bit_exact(self):
        x = sine(4800, 20000)
        y, gr = dynamics_model(x, defaults=dict(COMP_DEFAULTS, makeup=0), slope=0)
        self.assertTrue(np.array_equal(y, x))
        self.assertTrue(np.all(gr == 0))

    def test_static_curve(self):
        """Steady sines through 4:1 at -24 dBFS, makeup 0: output peak =
        thr + (in - thr) / 4 above the threshold, unchanged below."""
        thr = -24
        for lvl in (-36, -18, -6):
            with self.subTest(level=lvl):
                x = sine(FS, 32768 * 10 ** (lvl / 20))
                y, _ = dynamics_model(x, threshold=db_to_lg(thr), slope=192, makeup=0,
                                      attack=D.coef_for_ms(1), release=D.coef_for_ms(300))
                exp = lvl if lvl < thr else thr + (lvl - thr) / 4
                self.assertAlmostEqual(peak_db(y[FS // 2:]), exp, delta=0.6)

    def test_makeup_slews(self):
        """A makeup step glides (log domain, ~64 samples) instead of jumping:
        click-free, so the limiter's makeup can be the master level."""
        x = sine(FS // 4, 32768 * 10 ** (-40 / 20))
        sched = {2000: dict(makeup=db_to_lg(-60))}
        y, _ = dynamics_model(x, sched, defaults=dict(COMP_DEFAULTS, makeup=0))
        env = np.abs(y[1900:2600])
        self.assertGreater(env[100:110].max(), 0.5 * env[:90].max())   # not cut at once
        self.assertLess(env[-100:].max(), 2)                            # gone after ~0.5 ms .. 10 ms

    def test_makeup(self):
        x = sine(FS // 2, 32768 * 10 ** (-40 / 20))           # below threshold
        y, _ = dynamics_model(x, makeup=db_to_lg(12))
        self.assertAlmostEqual(peak_db(y[FS // 4:]), -28, delta=0.3)

    def test_limiter_ceiling_never_exceeded(self):
        rng = np.random.default_rng(0)
        x = np.clip(np.round(rng.normal(0, 14000, FS)), -32768, 32767).astype(np.int64)
        x[1000:1010] = 32767
        y, _ = dynamics_model(x, defaults=LIMIT_DEFAULTS)
        ceiling = 32768 * 10 ** (-0.5 / 20)
        self.assertLessEqual(np.abs(y).max(), ceiling * 1.006)      # table resolution: <= 0.05 dB
        # quiet material passes untouched once released
        q = sine(FS, 3000)
        yq, _ = dynamics_model(q, defaults=LIMIT_DEFAULTS)
        self.assertTrue(np.array_equal(yq, q))

    def test_limiter_push_limits_instead_of_clipping(self):
        """Makeup +24 dB into the limiter (pushed F1): the makeup counts in
        the detection, so the output stays at the ceiling (no clipping) and the
        limiter reduces gain; quiet passages come up by the full push."""
        n = FS
        x = np.concatenate([sine(n, 4000), sine(n, 120)])           # -18 / -49 dBFS
        y, gr = dynamics_model(x, defaults=dict(LIMIT_DEFAULTS, makeup=db_to_lg(24)))
        ceiling = 32768 * 10 ** (-0.5 / 20)
        self.assertLessEqual(np.abs(y).max(), ceiling * 1.006)
        self.assertGreater(gr[n // 2], db_to_lg(5))                  # ~5.6 dB limited
        self.assertAlmostEqual(peak_db(y[n + n // 2:]) - peak_db(x[n + n // 2:]), 24, delta=0.3)

    def test_attack_and_release_times(self):
        """Step from -40 to -6 dBFS and back: the reduction rises ~63 % within
        about the attack time and falls ~63 % within about the release time."""
        n = 3 * FS
        x = np.concatenate([sine(FS, 330), sine(FS, 16400), sine(FS, 330)])
        _, gr = dynamics_model(x, attack=D.coef_for_ms(5), release=D.coef_for_ms(100))
        top = gr[2 * FS - 100]
        rise = int(np.argmax(gr[FS:] >= 0.63 * top))
        fall = int(np.argmax(gr[2 * FS:] <= 0.37 * top))
        self.assertLess(rise, 3 * 240)          # peaks ride a sine: within a few attack times
        self.assertAlmostEqual(fall, 4800, delta=1500)

    def test_extreme_squash(self):
        """inf:1, instant attack, +24 dB makeup: whisper and shout come out
        at about the same peak level."""
        p = dict(threshold=db_to_lg(-30), slope=256, attack=D.INSTANT,
                 release=D.coef_for_ms(30), makeup=db_to_lg(24))
        lo, _ = dynamics_model(sine(FS, 32768 * 10 ** (-28 / 20)), **p)
        hi, _ = dynamics_model(sine(FS, 32768 * 10 ** (-3 / 20)), **p)
        self.assertAlmostEqual(peak_db(lo[FS // 2:]), peak_db(hi[FS // 2:]), delta=2.5)


def run_block(x, sched, defaults):
    dut = Dynamics(defaults)
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        for k, s in enumerate(x):
            for name, v in sched.get(k, {}).items():
                ctx.set(getattr(dut, name), v)
            ctx.set(dut.i.payload.as_value(), int(s) & MASK)
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            out.append((to_signed(ctx.get(dut.o.payload.as_value())), ctx.get(dut.gr)))
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


def make_signal(n):
    x = np.concatenate([sine(n // 3, 500), sine(n // 3, 30000, f=150), sine(n - 2 * (n // 3), 4000)])
    x[n // 2] = 32767
    x[n // 2 + 1] = -32768
    x[10:20] = 0
    return x


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        n = 3000
        x = make_signal(n)
        sched = {700: dict(threshold=db_to_lg(-40), slope=256, attack=D.INSTANT),
                 1500: dict(makeup=db_to_lg(30), release=D.coef_for_ms(2)),
                 2200: dict(slope=64, makeup=-300, attack=200000)}
        for defaults in (COMP_DEFAULTS, LIMIT_DEFAULTS):
            with self.subTest(limiter=defaults is LIMIT_DEFAULTS):
                got = run_block(x, sched, defaults)
                m = DynamicsModel(defaults)
                exp = np.array([m.step(int(v), **sched.get(k, {})) for k, v in enumerate(x)])
                self.assertTrue(np.array_equal(got, exp))


class BankTests(unittest.TestCase):

    def test_two_channels_share_one_core(self):
        """Compressor + limiter on one bank, samples arriving on both channels
        at the same time and at offsets: each channel == its own model."""
        n = 600
        xa = make_signal(n)
        xb = np.roll(make_signal(n), 77) // 2 + 9000
        dut = DynamicsBank([COMP_DEFAULTS, LIMIT_DEFAULTS])
        got = {0: [], 1: []}

        async def feeder(ctx, c, x, gap):
            i = dut.port("i", c)
            for k, s in enumerate(x):
                ctx.set(i.payload.as_value(), int(s) & MASK)
                ctx.set(i.valid, 1)
                await ctx.tick().until(i.ready)
                ctx.set(i.valid, 0)
                await ctx.tick().repeat(gap + (k % 5))

        async def sink(ctx, c):
            o = dut.port("o", c)
            ctx.set(o.ready, 1)
            while len(got[c]) < n:
                await ctx.tick().until(o.valid)
                got[c].append((to_signed(ctx.get(o.payload.as_value())), ctx.get(dut.port("gr", c))))

        sim = Simulator(dut)
        sim.add_clock(1 / 60e6)
        def bind(f, *a):
            async def tb(ctx):
                await f(ctx, *a)
            return tb
        sim.add_testbench(bind(feeder, 0, xa, 30))
        sim.add_testbench(bind(feeder, 1, xb, 3))
        sim.add_testbench(bind(sink, 0))
        sim.add_testbench(bind(sink, 1))
        sim.run()
        for c, (x, d) in enumerate(((xa, COMP_DEFAULTS), (xb, LIMIT_DEFAULTS))):
            ey, egr = dynamics_model(x, defaults=d)
            y = np.array(got[c])
            self.assertTrue(np.array_equal(y[:, 0], ey))
            self.assertTrue(np.array_equal(y[:, 1], egr))


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model(self):
        n = 9000
        x = make_signal(n)
        frames = np.zeros((n, 4), dtype=np.int16)
        frames[:, 0] = x
        for core, defaults in (("Compressor4", COMP_DEFAULTS), ("Limiter4", LIMIT_DEFAULTS)):
            with self.subTest(core=core):
                y, rec = block_render.render(f"top.tq_vx.dynamics:{core}", frames)
                self.assertEqual(len(rec), n)
                ey, egr = dynamics_model(x, defaults=defaults)
                self.assertTrue(np.array_equal(y[:, 0], ey))
                self.assertTrue(np.array_equal(y[:, 3], x))


if __name__ == "__main__":
    unittest.main()
