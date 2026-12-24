# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Carrier (``top/tq_vx/carrier.py``, 6 plain oscillators) and ``PitchToInc``
(``osc.py``, copied from TQ-106): PitchToInc == model, Carrier block == model
with gates switching, pitch accuracy, spread, click-free gate fades, Verilator
render == model."""

import random
import shutil
import unittest

import numpy as np
from amaranth import Module
from tiliqua.test import stream
from amaranth.sim import Simulator

from amaranth_future import fixed

from top.tq_vx import block_render
from top.tq_vx.carrier import EVEN_LUT, N_VOICES, RAMP_STEP, Carrier, CarrierModel, carrier_model
from top.tq_vx.osc import PitchToInc

FS = 48000


def gate_schedule(k):
    """Voice 0 on from frame 10, voice 1 on 100..300, voice 2 on from 200,
    voice 3 never, voice 4 on 50..150, voice 5 on from 250."""
    return [int(k >= 10), int(100 <= k < 300), int(k >= 200), 0, int(50 <= k < 150), int(k >= 250)]


NOTES = [48, 52, 55, 60, 64, 67]


def run_block(n_frames, notes, gates, **params):
    """Raw output samples (int) of the Carrier block, one per tick."""
    dut = Carrier()
    out = []

    async def tb(ctx):
        for k, v in params.items():
            ctx.set(getattr(dut, k), v)
        for v in range(N_VOICES):
            ctx.set(dut.notes[v], notes[v])
        await ctx.tick().repeat(8)          # parameters settle (pitch pipeline: n + 1 clocks)
        for k in range(n_frames):
            g = gates(k)
            for v in range(N_VOICES):
                ctx.set(dut.gates[v], g[v])
            await stream.put(ctx, dut.tick, 1)
            ctx.set(dut.o.ready, 1)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            out.append(to_int(ctx.get(dut.o.payload.as_value())))
            await ctx.tick()
            ctx.set(dut.o.ready, 0)

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


def to_int(v):
    return v - (1 << 16) if v >= (1 << 15) else v


class OscTests(unittest.TestCase):

    def test_pitch_to_inc_matches_model(self):
        """PitchToInc gateware is bit-exact with its Python model (incl. clamping),
        and the model is within 0.01 cents of the ideal increment."""
        rng = random.Random(1)
        pitches = [0, 1023, 69 * 1024, 127 * 1024 + 1023, -5000, 140 * 1024]
        pitches += [rng.randrange(-2048, 130 * 1024) for _ in range(40)]
        m = Module()
        m.submodules.dut = dut = PitchToInc()
        results = []

        async def testbench(ctx):
            for raw in pitches:
                ctx.set(dut.pitch.as_value(), raw)
                for _ in range(PitchToInc.LATENCY):
                    await ctx.tick()
                results.append(ctx.get(dut.inc))

        sim = Simulator(m)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(testbench)
        sim.run()
        for raw, got in zip(pitches, results):
            self.assertEqual(got, PitchToInc.model(raw), f"pitch raw {raw}")
            if 0 <= raw < 128 * 1024:
                cents = 1200 * np.log2(got / PitchToInc.exact_inc(raw / 1024))
                self.assertLess(abs(cents), 0.01, f"pitch raw {raw}")


class CarrierModelTests(unittest.TestCase):

    def test_silent_without_gates(self):
        self.assertTrue(np.all(carrier_model(500, NOTES, [0] * 6) == 0))

    def test_pitch(self):
        """One saw voice on A4: spectral peak at 440 Hz."""
        y = carrier_model(FS // 2, [69, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]).astype(np.float64)
        spec = np.abs(np.fft.rfft(y[4800:] * np.hanning(len(y) - 4800)))
        f = np.fft.rfftfreq(len(y) - 4800, 1 / FS)
        self.assertAlmostEqual(f[np.argmax(spec)], 440.0, delta=3.0)

    def test_gate_fade_is_smooth(self):
        """Gate on / off ramps over 128 frames: the envelope of a voice never jumps."""
        m = CarrierModel()
        amps = []
        for k in range(600):
            m.frame(NOTES, [int(50 <= k < 300), 0, 0, 0, 0, 0])
            amps.append(m.amp[0])
        d = np.diff(amps)
        self.assertLessEqual(np.abs(d).max(), RAMP_STEP)
        self.assertEqual(amps[50 + 127], 1 << 15)
        self.assertEqual(amps[300 + 127], 0)

    def test_transpose_and_level(self):
        a = carrier_model(400, [57, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], transpose=12)  # level by sounding note
        b = carrier_model(400, [69, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0])
        self.assertTrue(np.array_equal(a, b))
        c = carrier_model(400, [69, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], level=1 << 15)
        self.assertGreater(np.abs(c).max(), 1.9 * np.abs(b).max())


    def test_even_level(self):
        """The table only cuts, leaves C2 and below alone, and scales the voice."""
        self.assertLessEqual(max(EVEN_LUT), 1 << 15)
        self.assertTrue(all(g == 1 << 15 for g in EVEN_LUT[:37]))
        self.assertLess(max(abs(np.diff(20 * np.log10(EVEN_LUT)))), 0.7)     # dB per semitone
        one = [1, 0, 0, 0, 0, 0]
        on = carrier_model(3000, [60] + [0] * 5, one).astype(float)
        off = carrier_model(3000, [60] + [0] * 5, one, even=0).astype(float)
        self.assertAlmostEqual(np.std(on[500:]) / np.std(off[500:]), EVEN_LUT[60] / 32768, delta=0.002)
        low = [36] + [0] * 5
        self.assertTrue(np.array_equal(carrier_model(500, low, one), carrier_model(500, low, one, even=0)))


class CarrierDrasticTests(unittest.TestCase):

    def peak_freqs(self, y, k=4):
        y = y.astype(float)[4800:]
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        f = np.fft.rfftfreq(len(y), 1 / FS)
        pk = [i for i in range(1, len(spec) - 1) if spec[i] > spec[i - 1] and spec[i] >= spec[i + 1]]
        pk = sorted(pk, key=lambda i: -spec[i])[:k]
        return sorted(f[i] for i in pk)

    def test_fine_tune(self):
        y = carrier_model(FS, [69, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], fine=512)       # +0.5 semitone
        self.assertAlmostEqual(self.peak_freqs(y, 1)[0], 440 * 2 ** (0.5 / 12), delta=2)

    def test_spread_fans_out_voices(self):
        """Six voices on A3 with spread 2 semitones: -5 / -3 / -1 / +1 / +3 / +5 semitones."""
        y = carrier_model(FS, [57] * 6, [1] * 6, spread=2048)
        got = self.peak_freqs(y, 6)
        exp = sorted(220 * 2 ** (d / 12) for d in (-5, -3, -1, 1, 3, 5))
        for g, e in zip(got, exp):
            self.assertAlmostEqual(g, e, delta=3)

    def test_pitch_clamps(self):
        from top.tq_vx.carrier import PITCH_MAX, pitch_raw
        self.assertEqual(pitch_raw(120, 20, spread=16383, v=3), PITCH_MAX)
        self.assertEqual(pitch_raw(2, -10, v=0), 0)


class CarrierBlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        params = dict(transpose=-3, fine=-300, spread=700, level=20000, pulse_en=1, pw_point=20000,
                      sub_gain=30000, noise_gain=8000)
        n = 400
        for even, notes in ((1, NOTES), (0, NOTES), (1, [0, 2, 72, 90, 120, 127])):
            got = run_block(n, notes, gate_schedule, even=even, **params)
            exp = carrier_model(n, notes, gate_schedule, even=even, **params)
            self.assertTrue(np.array_equal(got, exp), (even, notes))
        self.assertGreater(np.std(exp[100:]), 500)


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class CarrierRenderTests(unittest.TestCase):

    def test_render_matches_model(self):
        n = 6000
        x = np.zeros((n, 4), dtype=np.int16)
        params = {"gates[0]": 1, "gates[2]": 1, "gates[5]": 1, "notes[0]": 45, "notes[2]": 64,
                  "notes[5]": 72, "sub_gain": 20000, "spread": 5000, "fine": 100}
        y, rec = block_render.render("top.tq_vx.carrier:Carrier4", x, params=params)
        self.assertEqual(len(rec), n)
        exp = carrier_model(n, [45, 60, 64, 60, 60, 72], [1, 0, 1, 0, 0, 1], sub_gain=20000, spread=5000, fine=100)
        self.assertTrue(np.array_equal(y[:, 0], exp))


if __name__ == "__main__":
    unittest.main()
