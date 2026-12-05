# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Drive (``top/tq_vx/drive.py``): model properties, Amaranth block == model
bit-exact (with parameter changes mid-stream, incl. a mode switch), Verilator
render == model."""

import shutil
import unittest

import numpy as np

from amaranth.sim import Simulator

from top.tq_vx import block_render, drive
from top.tq_vx.drive import CRUSH, FOLD, HARD, SOFT, Drive, DriveModel, drive_model

MASK = 0xFFFF


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def sweep(n=3000, amp=30000):
    """Sine with rising amplitude plus full-scale extremes."""
    t = np.arange(n)
    x = np.round(amp * (t / n) * np.sin(2 * np.pi * 330 * t / 48000)).astype(np.int64)
    x[n // 2] = 32767
    x[n // 2 + 1] = -32768
    return x


def schedule(n):
    """Per-sample parameter changes: drive / mix / trim jumps, crush settings,
    mode switches (soft -> fold -> crush -> hard)."""
    sched = [dict() for _ in range(n)]
    sched[0] = dict(mode=SOFT, drive=3 << 12, mix=1 << 15, trim=1 << 14, bits=8, decimate=1)
    sched[300] = dict(drive=12 << 12)
    sched[600] = dict(mode=FOLD)
    sched[1400] = dict(mode=CRUSH, bits=4, decimate=5)
    sched[2200] = dict(mix=1 << 14, trim=3 << 13)
    sched[2600] = dict(mode=HARD, bits=16)
    return sched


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


class ModelTests(unittest.TestCase):

    def test_hard_unity_is_passthrough(self):
        x = sweep()
        y = drive_model(x, mode=HARD, drive=1 << 12, trim=1 << 14, mix=1 << 15)
        # params start at DEFAULTS (soft, drive 2): after the mode duck and the
        # drive slew the output is bit-exact
        self.assertTrue(np.array_equal(y[2000:], x[2000:]))

    def test_mix_zero_is_bypass(self):
        x = sweep()
        y = drive_model(x, mix=0)
        self.assertTrue(np.array_equal(y[1500:], x[1500:]))

    def test_soft_is_bounded_and_odd(self):
        x = sweep()
        y = drive_model(x, drive=16 << 12)
        self.assertTrue(y.min() >= -32768 and y.max() <= 32767)
        yn = drive_model(-np.clip(x, -32767, 32767), drive=16 << 12)
        self.assertLessEqual(np.abs(y[100:] + yn[100:]).max(), 2)   # floor shifts: 2 LSB

    def test_fold_reflects(self):
        self.assertEqual(drive.shape(FOLD, 40000, 32767, 8), 32768 * 2 - 40000)
        self.assertEqual(drive.shape(FOLD, -40000, -32768, 8), -(32768 * 2 - 40000))
        self.assertEqual(drive.shape(FOLD, 1000, 1000, 8), 1000)

    def test_crush_quantizes_and_holds(self):
        x = sweep()
        y = drive_model(x, mode=CRUSH, drive=1 << 12, bits=4, decimate=8)
        tail = y[2000:]
        self.assertTrue(np.all(tail % (1 << 12) == 0))
        runs = np.diff(np.flatnonzero(np.diff(tail)))
        self.assertTrue(np.all(runs % 8 == 0))

    def test_mode_switch_ducks_without_jump(self):
        """While switching the output goes through 0: no step larger than the
        signal's own slope plus the drive change."""
        n = 6000
        x = np.round(8000 * np.sin(2 * np.pi * 220 * np.arange(n) / 48000)).astype(np.int64)
        sched = [dict() for _ in range(n)]
        sched[0] = dict(mode=SOFT, drive=1 << 12)
        sched[3000] = dict(mode=FOLD, drive=1 << 12)
        y = run_model(x, sched)
        self.assertLess(np.abs(np.diff(y[2500:])).max(), 1.5 * np.abs(np.diff(x)).max() * 1.5)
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
        for params in (dict(mode=FOLD, drive=6 << 12), dict(mode=CRUSH, bits=5, decimate=3)):
            with self.subTest(params=params):
                y, rec = block_render.render("top.tq_vx.drive:Drive4", frames, params=params)
                self.assertEqual(len(rec), len(x))
                self.assertTrue(np.array_equal(y[:, 0], drive_model(x, **params)))
                self.assertTrue(np.array_equal(y[:, 3], x))


if __name__ == "__main__":
    unittest.main()
