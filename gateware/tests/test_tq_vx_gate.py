# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Noise gate (``top/tq_vx/gate.py``): model properties, Amaranth block ==
model bit-exact, Verilator render == model."""

import shutil
import unittest

import numpy as np

from amaranth.sim import Simulator

from top.tq_vx import block_render, gate
from top.tq_vx.gate import NoiseGate, gate_model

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
