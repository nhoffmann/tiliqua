# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Integrated audio core (``top/tq_vx/core.py``): parameter table, and the whole
chain in Verilator == the composed block models (``ChainModel``)."""

import shutil
import unittest

import numpy as np
from amaranth import Signal
from amaranth.sim import Simulator

from top.tq_vx import block_render
from top.tq_vx.core import ChainModel, VxCore

FS = 48000


def voice_like(n, seed=1):
    """Bursts of a buzzy vowel-ish tone and noise, with gaps (gate opens / closes)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    f0 = 140 + 40 * np.sin(2 * np.pi * 3 * t)
    ph = 2 * np.pi * np.cumsum(f0) / FS
    tone = sum(np.sin(k * ph) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * 4 * t) > -0.2).astype(float)
    x = 9000 * tone * env + 600 * rng.normal(size=n) * (1 - env)
    return np.clip(np.round(x), -32768, 32767).astype(np.int64)


def saw(n, f=110.0):
    ph = (np.arange(n) * f / FS) % 1.0
    return np.round(12000 * (2 * ph - 1)).astype(np.int64)


class TableTests(unittest.TestCase):

    def test_param_table(self):
        t = VxCore().param_table()
        names = [n for n, _ in t]
        self.assertEqual(len(names), len(set(names)))
        self.assertLessEqual(len(t), 256)
        self.assertTrue(all(len(p) <= 24 for _, p in t))
        for must in ("gate_threshold", "comp_makeup", "voc_shift", "dly_feedback", "lim_threshold",
                     "voc_dry_level", "lim_makeup", "car_src", "body_level", "body_follow",
                     "body_drive", "dly_send", "car_even", "perf_mask", "gate_cv_step",
                     "slap_time", "slap_level", "lofi_on"):
            self.assertIn(must, names)


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class ChainTests(unittest.TestCase):

    def test_chain_matches_model(self):
        """Whole chain, driven hard (heavy compression, band
        shift, lo-fi, slapback, bass channel half following the voice, saturation, hot mix
        into the limiter); delay transparent."""
        n = 12000
        frames = np.zeros((n, 4), dtype=np.int64)
        frames[:, 0] = voice_like(n)
        frames[9000:, 0] = 0                                         # silence: the gate closes
        frames[:, 2] = saw(n)
        params = dict(car_src=1, dly_level=0,
                      gate_threshold=300, comp_slope=230, comp_makeup=400,
                      voc_shift=2, slap_time=700, slap_level=20000, lofi_on=1,
                      voc_dry_level=10000, voc_level=70000, lim_makeup=-80,
                      body_level=1 << 15, body_follow=1 << 14, body_drive=1 << 13)
        y, rec = block_render.render("top.tq_vx.core:VxCore", frames.astype(np.int16),
                                     kwargs=dict(overrides=params), tail=2)
        self.assertGreaterEqual(len(rec), n)
        out = rec["lanes"][:n].astype(np.int64)                      # chain outputs in order
        m = ChainModel(params)
        exp = np.array([m.step(f) for f in frames])
        self.assertTrue(np.array_equal(out[:, 0], exp[:, 1]))        # out0 = carrier (in2)
        # out2 = gate CV: ramps (no 5 V jumps), opens and closes
        bad2 = np.flatnonzero(out[:, 2] != exp[:, 2])
        self.assertEqual(len(bad2), 0, f"out2 first mismatch at {bad2[:5]}")
        self.assertLessEqual(np.abs(np.diff(out[:, 2])).max(), 209)
        self.assertEqual(out[:, 2].max(), 20000)
        self.assertGreater(np.count_nonzero(np.diff(out[:, 2]) < 0), 0)
        # 0 samples added (again since the microcoded vocoder, 2026-12-11; 1 sample
        # 2026-12-10..11): the codec takes sample k's result in frame k
        self.assertTrue(np.all(rec["stamp"][:n] == np.arange(n)))
        self.assertTrue(np.array_equal(y[:n, 3], out[:, 3]))
        bad = np.flatnonzero(out[:, 3] != exp[:, 0])
        self.assertEqual(len(bad), 0, f"first mismatch at {bad[:5]}")
        self.assertGreater(np.abs(out[:, 3]).max(), 10000)            # something actually came out


class KeyMaskTests(unittest.TestCase):

    def test_masked_keys_do_not_act(self):
        """Key E (carrier octave up) works, unless perf_mask blocks it."""
        dut = VxCore()
        dut.fx_keys = keys = Signal(12)      # instead of the MIDI block's
        got = {}

        async def tb(ctx):
            async def param(name, value):
                ctx.set(dut.param.payload.index, [n for n, _ in dut.param_table()].index(name))
                ctx.set(dut.param.payload.value, value)
                ctx.set(dut.param.valid, 1)
                await ctx.tick()
                ctx.set(dut.param.valid, 0)
                await ctx.tick()
            await param("car_transpose", 3)
            for name, k, mask in (("free", 0, 0xFFF), ("held", 1 << 4, 0xFFF),
                                  ("masked", 1 << 4, 0xFFF & ~(1 << 4)), ("other", 1 << 0, 0xFEF)):
                await param("perf_mask", mask)
                ctx.set(keys, k)
                await ctx.tick().repeat(3)
                got[name] = (ctx.get(dut.carrier.transpose), ctx.get(dut.delay.freeze))

        sim = Simulator(dut)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(tb)
        sim.run()
        self.assertEqual(got["held"][0], 15)
        self.assertEqual(got["masked"], got["free"])
        self.assertEqual(got["free"][0], 3)
        self.assertEqual(got["other"], (3, 1))

    def test_new_keys_reach_the_blocks(self):
        """C# D D# E F G#: send, feedback, time / 2, octave up / down (v0.2: no longer
        stack octaves), hold."""
        dut = VxCore(overrides={"dly_send": 0, "dly_feedback": 13107, "dly_time": 24000,
                                "midi_stack": 1, "midi_octs": 0o3, "car_transpose": 2})
        dut.fx_keys = keys = Signal(12)
        got = {}

        def read(ctx):
            return (ctx.get(dut.delay.send), ctx.get(dut.delay.feedback), ctx.get(dut.delay.time),
                    ctx.get(dut.midi.stack), ctx.get(dut.midi.octs), ctx.get(dut.midi.hold),
                    ctx.get(dut.carrier.transpose))

        async def tb(ctx):
            await ctx.tick().repeat(3)
            got["none"] = read(ctx)
            ctx.set(keys, 0b1100111110)
            await ctx.tick().repeat(3)
            got["all"] = read(ctx)
            for name, k in (("up", 1 << 4), ("down", 1 << 5)):
                ctx.set(keys, k)
                await ctx.tick().repeat(3)
                got[name] = read(ctx)

        sim = Simulator(dut)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(tb)
        sim.run()
        self.assertEqual(got["none"], (0, 13107, 24000, 1, 0o3, 0, 2))
        self.assertEqual(got["all"], (1, 36045, 12000, 1, 0o3, 1, 2), "E + F cancel")
        self.assertEqual(got["up"][6], 14)
        self.assertEqual(got["down"][6], -10)

    def test_whisper_formant_lofi_keys(self):
        """G whisper, A formant up, A# lo-fi (v0.2)."""
        dut = VxCore(overrides={"car_level": 8192, "voc_shift": -1})
        dut.fx_keys = keys = Signal(12)
        got = {}

        def read(ctx):
            c = dut.carrier
            return (ctx.get(c.saw_en), ctx.get(c.noise_gain), ctx.get(c.level),
                    ctx.get(dut.vocoder.shift), ctx.get(dut.lofi.on))

        async def tb(ctx):
            await ctx.tick().repeat(3)
            got["none"] = read(ctx)
            ctx.set(keys, 1 << 7 | 1 << 9 | 1 << 10)
            await ctx.tick().repeat(3)
            got["all"] = read(ctx)

        sim = Simulator(dut)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(tb)
        sim.run()
        self.assertEqual(got["none"], (1, 0, 8192, -1, 0))
        self.assertEqual(got["all"], (0, 1 << 15, 32768, 2, 1))


if __name__ == "__main__":
    unittest.main()
