# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Noise gate (``top/tq_vx/gate.py``): model properties, Amaranth block ==
model bit-exact, Verilator render == model."""

import shutil
import unittest

import numpy as np

from amaranth.sim import Simulator

from top.tq_vx import block_render, gate
from top.tq_vx.gate import GateModel, NoiseGate, gate_model

MASK = 0xFFFF


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def stimulus(n=30000, seed=0):
    """Low noise floor (~-64 dBFS), a burst just above the default threshold,
    a loud tone burst with a decaying tail, full-scale extremes, then a long
    quiet stretch (the gate closes fully). All events in the first 8000
    samples (the Amaranth block test uses those)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = rng.normal(0, 20, n)
    x[300:700] += 250 * np.sin(2 * np.pi * 300 * t[300:700] / 48000)
    x[1500:2700] += 12000 * np.sin(2 * np.pi * 220 * t[1500:2700] / 48000)
    x[2700:3300] += 12000 * np.exp(-(t[2700:3300] - 2700) / 150) * np.sin(2 * np.pi * 220 * t[2700:3300] / 48000)
    x[3500] = 32767
    x[3501] = -32768
    return np.clip(np.round(x), -32768, 32767).astype(np.int64)


PARAMS = [
    gate.DEFAULTS,
    dict(threshold=300, hold=100, attack=0, release=6, floor=0),
    dict(threshold=150, hold=0, attack=2, release=9, floor=1 << 13),   # -18 dB range
    dict(threshold=0, hold=10, attack=4, release=11, floor=0),          # bypass
    dict(threshold=40000, hold=0, attack=4, release=3, floor=1 << 16),  # never opens, floor unity
]


def run_block(x, params):
    dut = NoiseGate()
    out, gains, envs, opens = [], [], [], []

    async def tb(ctx):
        for k, v in params.items():
            ctx.set(getattr(dut, k), v)
        ctx.set(dut.o.ready, 1)
        for s in x:
            ctx.set(dut.i.payload.as_value(), int(s) & MASK)
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            out.append(to_signed(ctx.get(dut.o.payload.as_value())))
            gains.append(ctx.get(dut.gain))
            envs.append(ctx.get(dut.env))
            opens.append(ctx.get(dut.is_open))
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    run_block.opens = np.array(opens)
    return np.array(out), np.array(gains), np.array(envs)


class ModelTests(unittest.TestCase):

    def test_bypass_is_bit_exact(self):
        x = stimulus()
        y, g, _ = gate_model(x, threshold=0)
        self.assertTrue(np.array_equal(y, x))
        self.assertTrue(np.all(g == 1 << 16))

    def test_loud_signal_passes_unchanged(self):
        x = stimulus()
        y, g, _ = gate_model(x)
        self.assertTrue(np.array_equal(y[1600:2700], x[1600:2700]))

    def test_closes_to_silence(self):
        x = stimulus()
        y, g, _ = gate_model(x)
        # a burst just above the threshold opens it
        self.assertTrue(np.any(g[300:700] == 1 << 16))
        # noise floor long after the last event (hold + release): muted exactly
        self.assertTrue(np.all(y[27000:] == 0))
        self.assertTrue(np.all(g[27000:] == 0))

    def test_floor_range(self):
        x = stimulus()
        _, g, _ = gate_model(x, **PARAMS[2])
        self.assertEqual(g[-1], 1 << 13)

    def test_opens_fast(self):
        """attack 4: gain from 0 to > 0.9 within 40 samples of a loud onset."""
        x = np.zeros(32000, dtype=np.int64)
        x[30000:] = 10000
        _, g, _ = gate_model(x)
        self.assertEqual(g[29999], 0)
        self.assertGreater(g[30040], 0.9 * (1 << 16))


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        x = stimulus()[:8000]
        for p in PARAMS:
            with self.subTest(params=p):
                y, g, e = run_block(x, p)
                ry, rg, re = gate_model(x, **p)
                self.assertTrue(np.array_equal(e, re), "envelope")
                self.assertTrue(np.array_equal(g, rg), "gain")
                self.assertTrue(np.array_equal(y, ry), "output")
                # gate state: gain heads for unity exactly while open
                target_up = np.diff(np.concatenate([[1 << 16], rg])) > 0
                self.assertTrue(np.all(run_block.opens[1:][target_up[1:]] == 1), "is_open")


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model_zero_latency(self):
        x = stimulus()
        frames = np.zeros((len(x), 4), dtype=np.int16)
        frames[:, 0] = x
        y, rec = block_render.render("top.tq_vx.gate:NoiseGate4", frames)
        self.assertEqual(len(rec), len(x))
        ry, rg, re = gate_model(x)
        self.assertTrue(np.array_equal(y[:, 0], ry))
        self.assertTrue(np.array_equal(y[:, 2], re))
        self.assertTrue(np.array_equal(y[:, 3], x))
        self.assertTrue(np.array_equal(y[:, 1], np.where(rg >= 1 << 16, 32767, rg >> 1)))


if __name__ == "__main__":
    unittest.main()


def run_block_sched(x, sched):
    """Amaranth block with per-sample parameter changes -> (y, gain)."""
    dut = NoiseGate()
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
            out.append((to_signed(ctx.get(dut.o.payload.as_value())), ctx.get(dut.gain)))
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


def tone(n, amp=12000):
    return np.round(amp * np.sin(2 * np.pi * 220 * np.arange(n) / 48000)).astype(np.int64)


class ChopperTests(unittest.TestCase):

    def test_chop_pattern(self):
        """Period 1000, duty 1/4: gain ~1 in the first 250 samples of every
        period, ~0 in the rest (edge 0 = fastest)."""
        x = tone(6000)
        _, g, _ = gate_model(x, {1000: dict(chop=1)}, threshold=0, chop_period=1000,
                             chop_duty=64, chop_edge=0)
        for p in range(1, 5):
            a = 1000 + 1000 * p
            self.assertTrue(np.all(g[a + 20:a + 240] == 1 << 16), p)
            self.assertTrue(np.all(g[a + 280:a + 990] == 0), p)

    def test_sync_restarts_phase(self):
        x = tone(6000)
        _, g, _ = gate_model(x, {500: dict(chop=1), 2300: dict(chop_sync=1)}, threshold=0,
                             chop_period=1000, chop_duty=128, chop_edge=0)
        # without the sync, 2300 would be in the off half (phase 800); with it the
        # gate reopens right away
        self.assertEqual(g[2330], 1 << 16)

    def test_edges_never_jump(self):
        """Chop edges go through the gain one-pole: with edge 2 the gain moves at
        most a quarter of full scale per sample (edge 0 is a one-sample step,
        the deliberately hardest setting)."""
        x = tone(8000)
        _, g, _ = gate_model(x, {0: dict(chop=1)}, threshold=0, chop_period=700,
                             chop_duty=100, chop_edge=2)
        self.assertLessEqual(np.abs(np.diff(g)).max(), (1 << 16) // 4 + 1)

    def test_gate_still_applies_while_chopping(self):
        x = np.zeros(30000, dtype=np.int64)          # silence: the gate closes
        _, g, _ = gate_model(x, {100: dict(chop=1)}, chop_period=1000, chop_duty=200)
        self.assertTrue(np.all(g[27000:] == 0))

    def test_block_matches_model_with_chopper(self):
        n = 2500
        x = tone(n)
        sched = {0: dict(threshold=0), 200: dict(chop=1, chop_period=300, chop_duty=90, chop_edge=1),
                 900: dict(chop_sync=1), 910: dict(chop_sync=0, chop_duty=200, chop_edge=5),
                 1700: dict(chop=0), 2000: dict(chop=1, chop_period=0)}
        got = run_block_sched(x, sched)
        m = GateModel()
        exp = np.array([m.step(int(v), **sched.get(k, {}))[:2] for k, v in enumerate(x)])
        self.assertTrue(np.array_equal(got, exp))

    @unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
    def test_render_matches_model_with_chopper(self):
        x = tone(9000)
        frames = np.zeros((len(x), 4), dtype=np.int16)
        frames[:, 0] = x
        params = dict(threshold=0, chop=1, chop_period=1500, chop_duty=96, chop_edge=2)
        y, _ = block_render.render("top.tq_vx.gate:NoiseGate4", frames, params=params)
        ry, _, _ = gate_model(x, **params)
        self.assertTrue(np.array_equal(y[:, 0], ry))
