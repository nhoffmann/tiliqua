# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Filterbank vocoder (``top/tq_vx/vocoder.py``): band tuning, model
properties, Amaranth block == model, Verilator render == model."""

import shutil
import unittest

import numpy as np
from amaranth.sim import Simulator

from top.tq_vx import block_render
from top.tq_vx import vocoder as V
from top.tq_vx.vocoder import U_ONE, Vocoder, VocoderModel, env_coef_for_ms, vocoder_model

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

    def cascade(self, b, grid):
        secs, _, _ = V.vsm_coefs()
        h = np.ones(len(grid), dtype=complex)
        for f, q in secs[b]:
            h = h * V.stage_response(f / 65536, q / 65536, grid)
        return np.abs(h)

    def test_bands_centred(self):
        """Each band's pass region (-3 dB) contains its centre, close to the middle (log)."""
        _, _, centres = V.vsm_coefs()
        grid = np.geomspace(50, 20000, 40000)
        for b in range(V.N_BANDS):
            h = self.cascade(b, grid)
            band = grid[h > h.max() / np.sqrt(2)]
            mid = np.sqrt(band[0] * band[-1])
            self.assertLess(abs(np.log2(mid / centres[b])) * 12, 1.0, f"band {b}")   # < 1 semitone

    def test_neighbours_cross_near_minus_8_db(self):
        _, _, centres = V.vsm_coefs()
        for b in range(V.N_BANDS - 1):
            grid = np.geomspace(centres[b], centres[b + 1], 400)
            h1, h2 = self.cascade(b, grid), self.cascade(b + 1, grid)
            n1 = h1 / self.cascade(b, [centres[b]])[0]
            n2 = h2 / self.cascade(b + 1, [centres[b + 1]])[0]
            k = np.argmin(np.abs(np.log(n1) - np.log(n2)))
            self.assertTrue(-11 < 20 * np.log10(n1[k]) < -5, f"bands {b}/{b + 1}: {20 * np.log10(n1[k]):.1f} dB")

    def test_coefficients_fit_the_multiplier(self):
        secs, kc, _ = V.vsm_coefs()
        for v in [x for b in secs for st in b for x in st] + list(kc):
            self.assertTrue(0 < v < (1 << 17))


class ModelTests(unittest.TestCase):

    def test_silence(self):
        y = vocoder_model(np.zeros(500, dtype=np.int64), np.zeros(500, dtype=np.int64))
        self.assertTrue(np.all(y == 0))

    def test_carrier_alone_is_silent(self):
        _, xc = signals(2000)
        y = vocoder_model(np.zeros(2000, dtype=np.int64), xc)
        self.assertTrue(np.all(y[:, 2] == 0))

    def test_follows_voice(self):
        """Band sum: energy where the voice sounds, (near) none where it doesn't."""
        xm, xc = signals(FS // 2)
        y = vocoder_model(xm, xc)[:, 2].astype(float)
        on = slice(int(0.03 * FS), int(0.16 * FS))         # voice on 0 .. 0.167 s
        off = slice(int(0.21 * FS), int(0.33 * FS))        # off 0.167 .. 0.333 s (after release)
        self.assertGreater(np.sqrt(np.mean(y[on] ** 2)), 30 * np.sqrt(np.mean(y[off] ** 2)) + 1)

    def test_zero_latency(self):
        """A voice onset changes the output in the same sample."""
        n = 400
        xm = np.zeros(n, dtype=np.int64)
        xm[200:] = np.round(20000 * np.sin(2 * np.pi * 1000 * (np.arange(n - 200) + 1) / FS))
        _, xc = signals(n)
        y = vocoder_model(xm, xc, dry_level=8192)
        self.assertTrue(np.all(y[:200, 0] == 0))
        self.assertNotEqual(y[200, 0], 0)                  # dry path: same sample
        self.assertTrue(np.any(y[200:248, 2] != 0))        # band sum: within 1 ms (envelope + 0.5 ms VCA glide)

    def test_freeze_holds_envelopes(self):
        xm, xc = signals(6000)
        m = VocoderModel()
        for k in range(3000):
            m.step(int(xm[k]), int(xc[k]))
        env = m.env.copy()
        for k in range(3000, 6000):
            m.step(0, int(xc[k]), freeze=1)
        self.assertTrue(np.array_equal(m.env, env))


class VsmTests(unittest.TestCase):

    def _run(self, xm, xc):
        m = VocoderModel()
        m.p.update(env_atk=env_coef_for_ms(5), env_rel=env_coef_for_ms(5))
        us = []
        for a, b in zip(xm, xc):
            m.step(int(a), int(b))
            us.append(m.u)
        return np.array(us)

    def test_unvoiced_switches_to_hiss(self):
        n = 4800
        t = np.arange(n)
        rng = np.random.default_rng(7)
        xc = (8000 * (((t * 130.81 / FS) % 1.0) * 2 - 1)).astype(np.int64)
        vowel = (8000 * np.sin(2 * np.pi * 300 * t / FS)).astype(np.int64)
        hiss = rng.normal(0, 1, n)
        sib = (6000 * np.diff(np.concatenate([[0], hiss]))).astype(np.int64)   # differentiated noise: sibilant-like
        self.assertLess(self._run(vowel, xc)[-1000:].max(), 0.05 * U_ONE)
        self.assertGreater(self._run(sib, xc)[-1000:].min(), 0.9 * U_ONE)


class DrasticTests(unittest.TestCase):
    """Band shift / rotate, per-band freeze, mute, attack / release."""

    def band_energy(self, y):
        """Energy of the band-sum output per vocoder band (FFT bins grouped by
        nearest band centre)."""
        _, _, centres = V.vsm_coefs()
        spec = np.abs(np.fft.rfft(y.astype(float) * np.hanning(len(y)))) ** 2
        f = np.fft.rfftfreq(len(y), 1 / FS)
        e = np.zeros(V.N_BANDS)
        ok = (f > 80) & (f < 9000)
        idx = np.argmin(np.abs(np.log(f[ok, None]) - np.log(centres[None, :])), axis=1)
        np.add.at(e, idx, spec[ok])
        return e

    def tone_through(self, band, n=12000, **params):
        _, _, centres = V.vsm_coefs()
        t = np.arange(n)
        xm = np.round(12000 * np.sin(2 * np.pi * centres[band] * t / FS)).astype(np.int64)
        rng = np.random.default_rng(3)
        xc = np.round(rng.normal(0, 6000, n)).astype(np.int64)        # flat carrier
        return vocoder_model(xm, xc, **params)[n // 2:, 2]

    def test_band_shift_moves_formant(self):
        for shift in (0, 4, -3):
            with self.subTest(shift=shift):
                e = self.band_energy(self.tone_through(7, shift=shift))
                self.assertEqual(int(np.argmax(e)), 7 + shift)

    def test_shift_out_of_range_is_silent_unless_rotated(self):
        rms = lambda v: np.sqrt(np.mean(v.astype(float) ** 2))
        y = self.tone_through(14, shift=5)
        self.assertLess(rms(y), 0.1 * rms(self.tone_through(14)))     # only filter-skirt leakage left
        e = self.band_energy(self.tone_through(14, shift=5, rotate=1))
        self.assertEqual(int(np.argmax(e)), (14 + 5) % 16)

    def test_mute_mask(self):
        e0 = self.band_energy(self.tone_through(7))
        e1 = self.band_energy(self.tone_through(7, mute_mask=1 << 7))
        self.assertLess(e1[7], 0.1 * e0[7])      # band 7 > 10 dB down (neighbours 6 / 8 still reach in)

    def test_per_band_freeze(self):
        xm, xc = signals(6000)
        m = VocoderModel()
        for k in range(3000):
            m.step(int(xm[k]), int(xc[k]))
        env = m.env.copy()
        mask = 0b0000_0011_0000_0100
        for k in range(3000, 6000):
            m.step(0, int(xc[k]), freeze_mask=mask)
        held = [(mask >> b) & 1 == 1 for b in range(V.N_BANDS)]
        self.assertTrue(np.array_equal(m.env[held], env[held]))
        self.assertTrue(np.all(m.env[~np.array(held)] < env[~np.array(held)] // 4 + 1))

    def test_shift_change_glides(self):
        """A shift jump moves each band's VCA gain at most GAIN_SLEW / 65536 of
        the remaining distance per sample: no gain step."""
        xm, xc = signals(6000)
        m = VocoderModel()
        hist = []
        for k in range(6000):
            m.step(int(xm[k]), int(xc[k]), shift=0 if k < 3000 else 6, mute_mask=0 if k < 4000 else 0xFFFF)
            hist.append(m.g.copy())
        d = np.abs(np.diff(np.array(hist), axis=0))
        bound = (V.GAIN_SLEW / 65536) * np.abs(np.array(hist)).max() + 2
        self.assertLessEqual(d.max(), bound)

    def test_attack_release(self):
        """Instant attack follows the rectified band at once; a 1-coefficient
        release barely decays in 2000 samples."""
        n = 4000
        xm = np.zeros(n, dtype=np.int64)
        xm[100:2000] = np.round(15000 * np.sin(2 * np.pi * 700 * np.arange(1900) / FS))
        _, xc = signals(n)
        m = VocoderModel()
        peak = 0
        for k in range(n):
            m.step(int(xm[k]), int(xc[k]), env_atk=65535, env_rel=1)
            if k == 1999:
                peak = int(m.env.max())
        self.assertGreater(peak, 1 << 20)                  # 3rd-order bands: ~-12 dB at the centre
        self.assertGreater(int(m.env.max()), 0.95 * peak)


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        xm, xc = signals(250, seed=1)
        xm[100] = 32767
        xm[101] = -32768
        params = dict(level=30000, dry_level=5000, env_atk=4000, env_rel=60, shift=-3,
                      freeze_mask=0x0410, mute_mask=0x8001)
        got = run_block(xm, xc, params)
        exp = vocoder_model(xm, xc, **params)
        self.assertTrue(np.array_equal(got, exp))

    def test_block_matches_model_hiss(self):
        xm, xc = signals(250, seed=4)
        xm[100] = 32767
        xm[101] = -32768
        xm[160:200] = np.random.default_rng(5).integers(-20000, 20000, 40)   # hiss-like burst: V/UV
        params = dict(level=30000, env_atk=4000, env_rel=60, shift=2,
                      freeze_mask=0x0410, mute_mask=0x8001)
        got = run_block(xm, xc, params)
        exp = vocoder_model(xm, xc, **params)
        self.assertTrue(np.array_equal(got, exp))


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model_zero_latency(self):
        xm, xc = signals(6000, seed=2)
        frames = np.zeros((len(xm), 4), dtype=np.int16)
        frames[:, 0], frames[:, 1] = xm, xc
        for params in ({}, dict(shift=5, rotate=1, env_atk=65535, env_rel=20,
                                freeze_mask=0x00F0, mute_mask=0x0101),
                       dict(shift=-4, rotate=1, env_atk=900, env_rel=900, dry_level=4000)):
            with self.subTest(params=params):
                y, rec = block_render.render("top.tq_vx.vocoder:Vocoder", frames, params=params)
                self.assertEqual(len(rec), len(xm))
                self.assertTrue(np.array_equal(y[:, :3], vocoder_model(xm, xc, **params)))


if __name__ == "__main__":
    unittest.main()
