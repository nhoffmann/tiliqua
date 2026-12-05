# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Filterbank vocoder (``top/tq_vx/vocoder.py``): band tuning, model
properties, Amaranth block == model, Verilator render == model."""

import shutil
import unittest

import numpy as np
from amaranth.sim import Simulator

from top.tq_vx import block_render
from top.tq_vx import vocoder as V
from top.tq_vx.vocoder import Vocoder, VocoderModel, vocoder_model

FS = V.FS
MASK = 0xFFFF


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def signals(n, seed=0):
    """Voice-like modulator (two formant-ish tones, gated) and a saw-ish carrier."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    env = (np.sin(2 * np.pi * 3 * t / FS) > 0).astype(float)
    xm = env * (6000 * np.sin(2 * np.pi * 700 * t / FS) + 3000 * np.sin(2 * np.pi * 2500 * t / FS))
    xm += rng.normal(0, 300, n)
    xc = 8000 * (((t * 130.81 / FS) % 1.0) * 2 - 1)
    q = lambda a: np.clip(np.round(a), -32768, 32767).astype(np.int64)
    return q(xm), q(xc)


def run_block(xm, xc, params=None):
    dut = Vocoder()
    out = []

    async def tb(ctx):
        for k, v in (params or {}).items():
            ctx.set(getattr(dut, k), v)
        ctx.set(dut.o.ready, 1)
        for a, b in zip(xm, xc):
            ctx.set(dut.i.payload.as_value(), (int(a) & MASK) | ((int(b) & MASK) << 16))
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            p = ctx.get(dut.o.payload.as_value())
            out.append([to_signed(p >> (16 * k)) for k in range(3)])
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


class TuningTests(unittest.TestCase):

    def test_bands_peak_at_centres(self):
        f, q, centres = V.band_coefs()
        grid = np.geomspace(50, 20000, 40000)
        for b in range(V.N_BANDS):
            h = np.abs(V.stage_response(f[b] / 65536, q[b] / 65536, grid)) ** 2
            pk = grid[np.argmax(h)]
            self.assertLess(abs(np.log2(pk / centres[b])) * 1200, 10, f"band {b}")   # < 10 cents
            self.assertLess(abs(20 * np.log10(h.max())), 2.5, f"band {b}")


class ModelTests(unittest.TestCase):

    def test_sibilance_is_butterworth_highpass(self):
        """Sine through the sibilance path: -3 dB at 6 kHz, < -40 dB at 1 kHz,
        no rise towards Nyquist."""
        def gain(freq):
            n = 4800
            x = np.round(8000 * np.sin(2 * np.pi * freq * np.arange(n) / FS)).astype(np.int64)
            y = vocoder_model(x, np.zeros(n, dtype=np.int64), sib_level=1 << 12)[2400:, 1]   # x4 path gain
            return 20 * np.log10(np.sqrt(np.mean(y.astype(float) ** 2)) / (8000 / np.sqrt(2)))
        self.assertAlmostEqual(gain(6000), -3.0, delta=0.5)
        self.assertLess(gain(1000), -40)
        self.assertAlmostEqual(gain(15000), 0.0, delta=0.5)
        self.assertAlmostEqual(gain(22000), 0.0, delta=0.5)

    def test_silence(self):
        y = vocoder_model(np.zeros(500, dtype=np.int64), np.zeros(500, dtype=np.int64))
        self.assertTrue(np.all(y == 0))

    def test_carrier_alone_is_silent(self):
        _, xc = signals(2000)
        y = vocoder_model(np.zeros(2000, dtype=np.int64), xc)
        self.assertTrue(np.all(y[:, 2] == 0))

    def test_follows_voice(self):
        """Band sum: energy where the voice sounds, (near) none where it doesn't
        (the sibilance path passes the test signal's hiss on purpose)."""
        xm, xc = signals(FS // 2)
        y = vocoder_model(xm, xc)[:, 2].astype(float)
        on = slice(int(0.03 * FS), int(0.16 * FS))         # voice on 0 .. 0.167 s
        off = slice(int(0.21 * FS), int(0.33 * FS))        # off 0.167 .. 0.333 s (after release)
        self.assertGreater(np.sqrt(np.mean(y[on] ** 2)), 30 * np.sqrt(np.mean(y[off] ** 2)) + 1)

    def test_zero_latency(self):
        """A voice onset changes the output in the same sample."""
        n = 400
        xm = np.zeros(n, dtype=np.int64)
        xm[200:] = 20000
        _, xc = signals(n)
        y = vocoder_model(xm, xc)
        self.assertTrue(np.all(y[:200, 0] == 0))
        self.assertNotEqual(y[200, 1], 0)       # sibilance path: same sample

    def test_freeze_holds_envelopes(self):
        xm, xc = signals(6000)
        m = VocoderModel()
        for k in range(3000):
            m.step(int(xm[k]), int(xc[k]))
        env = m.env.copy()
        for k in range(3000, 6000):
            m.step(0, int(xc[k]), freeze=1)
        self.assertTrue(np.array_equal(m.env, env))


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        xm, xc = signals(250, seed=1)
        xm[100] = 32767
        xm[101] = -32768
        params = dict(level=30000, sib_level=12000, env_coef=900)
        got = run_block(xm, xc, params)
        exp = vocoder_model(xm, xc, **params)
        self.assertTrue(np.array_equal(got, exp))


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model_zero_latency(self):
        xm, xc = signals(6000, seed=2)
        frames = np.zeros((len(xm), 4), dtype=np.int16)
        frames[:, 0], frames[:, 1] = xm, xc
        y, rec = block_render.render("top.tq_vx.vocoder:Vocoder", frames)
        self.assertEqual(len(rec), len(xm))
        self.assertTrue(np.array_equal(y[:, :3], vocoder_model(xm, xc)))


if __name__ == "__main__":
    unittest.main()
