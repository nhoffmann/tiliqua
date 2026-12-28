# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Stereo capture buffer (``top/tq_cut/capture.py``): stutter / reverse /
speed / retrigger and freeze / tape stop / beat repeat behaviour of the
model per channel, Amaranth block (+ PSRAM
model) == model, Verilator render == model. Adapted from
``test_tq_vx_capture.py``."""

import shutil
import unittest

import numpy as np
from amaranth import Module
from amaranth.lib import wiring
from amaranth.sim import Simulator

from top.tq_cut import block_render
from top.tq_cut.block_render import SimPSRAM
from top.tq_cut.capture import (FREEZE, GRAIN, N_HEADS, PH_BITS, R, REVERSE, SLOT, STUTTER, TAPE,
                                 TAPE_ONE, Capture, CaptureModel, capture_model, smear_base,
                                 smear_win)

MASK = 0xFFFF
FS = 48000


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def ramp_signal(n):
    """Distinct value per sample so slice contents are traceable."""
    return (np.arange(n) % 20000).astype(np.int64)


def sine(n, f=330.0, amp=8000):
    return np.round(amp * np.sin(2 * np.pi * f * np.arange(n) / FS)).astype(np.int64)


def stereo(left, right):
    return np.stack([left, right], axis=1)


def lr_ramps(n):
    """Left: ramp up, right: negative ramp (different on every sample)."""
    r = ramp_signal(n)
    return stereo(r, -r - 1)


class ModelTests(unittest.TestCase):

    def test_idle_is_passthrough(self):
        x = stereo(sine(3000), sine(3000, f=550))
        y = capture_model(x, buf=4096)
        self.assertTrue(np.array_equal(y[:, :2], x))

    def test_stutter_plays_the_slice_on_both_sides(self):
        x = lr_ramps(6000)
        E, L = 3000, 500
        y = capture_model(x, {E: dict(active=1)}, buf=4096, length=L)
        for c in range(2):
            for k in range(E + R, E + L - R):
                self.assertEqual(y[k, 2 + c], x[E - L + (k - E), c], (c, k))
            # it loops with period L
            self.assertTrue(np.array_equal(y[E + L:E + 3 * L, 2 + c], y[E + 2 * L:E + 4 * L, 2 + c]))
            self.assertTrue(np.array_equal(y[E + L + R:E + 2 * L - R, c], y[E + L + R:E + 2 * L - R, 2 + c]))

    def test_reverse_plays_backwards(self):
        x = lr_ramps(6000)
        E, L = 3000, 500
        y = capture_model(x, {E: dict(active=1, mode=1)}, buf=4096, length=L)
        for c in range(2):
            for k in range(E + R, E + L - R):
                self.assertEqual(y[k, 2 + c], x[E - 1 - (k - E), c], (c, k))

    def test_double_and_half_speed(self):
        x = lr_ramps(8000)
        E, L = 3000, 800
        y = capture_model(x, {E: dict(active=1)}, buf=4096, length=L, speed=512)
        for k in range(E + R, E + L // 2 - R):
            self.assertEqual(y[k, 2], x[E - L + 2 * (k - E), 0], k)
        y = capture_model(x, {E: dict(active=1)}, buf=4096, length=L, speed=128)
        for k in range(E + 2 * R, E + 2 * L - 2 * R, 2):     # window lasts 2x as long
            self.assertEqual(y[k, 3], x[E - L + (k - E) // 2, 1], k)

    def test_no_clicks(self):
        """Engage, loop seams, speed sweep, retrigger and release on a sine: no
        step beyond the signal's own slope plus one window step."""
        n = 20000
        x = stereo(sine(n), sine(n, f=440))
        sched = {3000: dict(active=1), 7000: dict(speed=700), 9000: dict(retrig=1),
                 9100: dict(retrig=0, speed=100), 13000: dict(active=0)}
        y = capture_model(x, sched, buf=8192, length=1234)
        slope = np.abs(np.diff(x[:, 1])).max() * 700 / 256      # fastest playback in the schedule
        for c in range(2):
            self.assertLessEqual(np.abs(np.diff(y[:, c])).max(), slope + 2 * 8000 // R + 2)

    def test_retrigger_grabs_fresh_slice(self):
        x = lr_ramps(8000)
        L = 400
        y = capture_model(x, {2000: dict(active=1), 5000: dict(retrig=1)}, buf=4096, length=L)
        k = 5000 + 200
        self.assertEqual(y[k, 2], x[5000 - L + 200, 0])
        self.assertEqual(y[k, 3], x[5000 - L + 200, 1])

    def test_long_hold_regrabs(self):
        x = lr_ramps(6000)
        y = capture_model(x, {100: dict(active=1)}, buf=1024, length=300)
        self.assertGreater(np.abs(y[5000:5600, 2]).max(), 1000)


class EffectTests(unittest.TestCase):
    """Phase 2: freeze, tape stop, beat repeat (model)."""

    def test_freeze_holds_a_steady_grain(self):
        n, E = 30000, 10000
        x = stereo(np.full(n, 10000), sine(n))
        y = capture_model(x, {E: dict(active=1, mode=FREEZE)}, buf=1 << 15)
        dc = y[E + R:, 2]
        # the two triangle windows sum to 63 / 64 of full scale: no tremolo
        self.assertGreaterEqual(dc.min(), 10000 * 63 // 64 - 1)
        self.assertLessEqual(dc.max(), 10000)
        # it repeats with the grain period, from the grain before the engage
        k = E + GRAIN
        self.assertTrue(np.array_equal(y[k:k + GRAIN, 3], y[k + GRAIN:k + 2 * GRAIN, 3]))
        self.assertGreater(np.abs(y[k:k + GRAIN, 3]).max(), 4000)

    def test_tape_stop_slows_to_silence_and_spins_up_on_release(self):
        n, E, L, U = 12000, 3000, 2000, 7000
        x = stereo(sine(n), sine(n, f=550))
        m = CaptureModel(buf=1 << 14)
        m.p.update(length=L, mode=TAPE)
        ys, wets, sps = [], [], []
        for k in range(n):
            p = {E: dict(active=1), U: dict(active=0)}.get(k, {})
            yy, ww = m.step([int(v) for v in x[k]], **p)
            ys.append(yy), wets.append(ww), sps.append(m.sp)
        ys, wets = np.array(ys), np.array(wets)
        # starts at the live signal (one sample behind), at full speed, fading in
        self.assertEqual(wets[E, 0], 0)
        self.assertEqual(wets[E + 1, 0], (x[E, 0] * 1) >> 6)
        # stopped after the stop length, then silent until the release
        stop = E + int(np.argmax(np.array(sps[E:]) == 0))
        self.assertLessEqual(abs(stop - (E + L)), 2)
        self.assertTrue(np.all(wets[stop + 1:U, :] == 0))
        # release: spins up in a quarter of the stop time, then back to live
        up = U + int(np.argmax(np.array(sps[U:]) == TAPE_ONE))
        self.assertLessEqual(abs(up - (U + L // 4)), 2)
        self.assertGreater(np.abs(wets[up - 100:up, 0]).max(), 4000)
        self.assertTrue(np.array_equal(ys[up + R + 2:], x[up + R + 2:]))

    def test_beat_repeat_picks_slices_of_the_last_bar(self):
        n, E, L, S = 15000, 8000, 300, 2400
        x = lr_ramps(n)
        y = capture_model(x, {E: dict(active=1, repeat=1)}, buf=1 << 14, length=L, span=S)
        starts = []
        for j in range(20):
            a, b = E + j * L + R, E + (j + 1) * L - R
            seg = y[a:b, 2]
            self.assertTrue(np.all(np.diff(seg) == 1), j)          # a clean 1x slice
            self.assertTrue(np.array_equal(y[a:b, 3], -seg - 1), j)  # both sides alike
            self.assertGreaterEqual(seg.min(), E - S - L)
            self.assertLess(seg.max(), E)
            starts.append(int(seg[0]))
        self.assertEqual(starts[0], E - L + R)                       # the first is the latest
        self.assertGreater(len(set(starts)), 10)                     # then random ones

    def test_effects_stay_in_the_buffer(self):
        """Holding each effect for several buffer lengths: fresh slices are
        grabbed (faded) instead of reading past the buffer."""
        n = 20000
        x = stereo(sine(n), sine(n, f=440))
        for mode, extra in ((FREEZE, {}), (TAPE, {}), (STUTTER, dict(repeat=1, span=1500)),
                            (REVERSE, dict(repeat=1, span=1500))):
            y = capture_model(x, {200: dict(active=1, mode=mode, **extra)}, buf=4096,
                              grain_bits=8, length=700)
            slope = np.abs(np.diff(x[:, 0])).max()
            self.assertLessEqual(np.abs(np.diff(y[:, 0])).max(), slope + 2 * 8000 // R + 2, mode)


def run_block(x, sched, buf=512, **kwargs):
    top = Module()
    top.submodules.dut = dut = Capture(buf=buf, **kwargs)
    top.submodules.psram = psram = SimPSRAM(storage_words=1 << 12)
    wiring.connect(top, dut.bus, psram.bus)
    out = []

    async def tb(ctx):
        ctx.set(dut.o.ready, 1)
        while not ctx.get(dut.ready):
            await ctx.tick()
        for k, (l, r) in enumerate(x):
            for name, val in sched.get(k, {}).items():
                ctx.set(getattr(dut, name), val)
            ctx.set(dut.i.payload.as_value(), (int(l) & MASK) | ((int(r) & MASK) << 16))
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            while not ctx.get(dut.o.valid):
                await ctx.tick()
            pl = ctx.get(dut.o.payload.as_value())
            out.append([to_signed(pl >> (16 * k)) for k in range(4)])
            await ctx.tick()

    sim = Simulator(top)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out)


class BlockTests(unittest.TestCase):

    def test_block_matches_model(self):
        n = 1500
        left = sine(n, f=900) + ramp_signal(n) // 8
        x = stereo(left, -left // 2 + sine(n, f=230))
        sched = {0: dict(length=150), 300: dict(active=1), 500: dict(speed=600),
                 650: dict(retrig=1), 660: dict(retrig=0, mode=1, length=999),
                 700: dict(retrig=1), 710: dict(retrig=0, speed=90),
                 1000: dict(active=0), 1100: dict(active=1, speed=0)}
        got = run_block(x, sched)
        exp = capture_model(x, sched, buf=512)
        self.assertTrue(np.array_equal(got, exp))

    def test_block_matches_model_effects(self):
        """Freeze (short grain), tape stop with release spin-up, beat repeat
        with modifiers, mode changes as retriggers, buffer-end regrabs."""
        n = 4000
        left = sine(n, f=700) + ramp_signal(n) // 8
        x = stereo(left, -left // 3 + sine(n, f=170))
        sched = {0: dict(length=150, span=400), 300: dict(active=1, mode=FREEZE),
                 900: dict(retrig=1, mode=TAPE, length=300), 910: dict(retrig=0),
                 1400: dict(active=0), 1700: dict(active=1, mode=STUTTER, repeat=1, length=90),
                 2300: dict(speed=512), 2600: dict(mode=REVERSE, retrig=1), 2610: dict(retrig=0, speed=128),
                 3100: dict(active=0), 3300: dict(active=1, mode=TAPE, repeat=0, length=2000)}
        got = run_block(x, sched, buf=1024, grain_bits=7)
        exp = capture_model(x, sched, buf=1024, grain_bits=7)
        self.assertTrue(np.array_equal(got, exp))

    def test_block_matches_model_smear(self):
        """Smear (short grains, small buffer): engage, speed / reverse live and
        as a retrigger, grain clamp, release and re-engage, back to stutter."""
        n = 4200
        left = sine(n, f=700) + ramp_signal(n) // 8
        x = stereo(left, -left // 3 + sine(n, f=170))
        kw = dict(buf=2048, smear_min=64, smear_max=256)
        sched = {0: dict(length=100, span=256), 1400: dict(active=1, smear=1),
                 1900: dict(speed=512), 2100: dict(mode=REVERSE, retrig=1), 2105: dict(retrig=0),
                 2400: dict(speed=128, length=40, retrig=1), 2405: dict(retrig=0),
                 2800: dict(active=0), 3000: dict(active=1, length=900, speed=256, mode=STUTTER),
                 3600: dict(smear=0, retrig=1), 3605: dict(retrig=0)}
        got = run_block(x, sched, **kw)
        exp = capture_model(x, sched, **kw)
        self.assertTrue(np.array_equal(got, exp))


class SmearTests(unittest.TestCase):
    """Phase 3: granular smear (model)."""

    def test_windows_sum_to_full_scale(self):
        for ph in range(0, 1 << PH_BITS, 4099):
            t = sum(smear_win((ph + (k << (PH_BITS - 2))) % (1 << PH_BITS)) for k in range(N_HEADS))
            self.assertIn(t, (62, 63, 64))

    def run_smear(self, x, E, n, **p):
        m = CaptureModel(buf=1 << 17)
        m.p.update(span=4 * 6000, length=1000, **p)
        ys, starts = [], []
        prev = None
        for k in range(n):
            yy, _ = m.step([int(v) for v in x[k]], **({E: dict(active=1, smear=1)}.get(k, {})))
            ys.append(yy)
            if k > E and prev is not None:
                for c in range(2):
                    for h in range(N_HEADS):
                        if m.hd[c][h] != prev[c][h] + 0 and abs(m.hd[c][h] - prev[c][h]) > 512:
                            starts.append((c, h, m.hd[c][h] >> 8))
            prev = [list(r) for r in m.hd]
        return np.array(ys), starts

    def test_steady_level_and_grains_from_the_last_beat(self):
        n, E = 60000, 20000
        x = stereo(np.full(n, 10000), np.full(n, -6000))
        y, starts = self.run_smear(x, E, n)
        # a constant input stays constant (x 1.5 smear gain): windows sum to
        # full scale, no tremolo
        self.assertGreaterEqual(y[E + R:, 0].min(), 15000 * 62 // 64 - 2)
        self.assertLessEqual(y[E + R:, 0].max(), 15000)
        self.assertLessEqual(y[E + R:, 1].max(), -9000 * 62 // 64 + 2)
        # new grains: about 4 per grain length per channel, within a beat
        # (+ one grain) back, each head on its own cache slot
        self.assertGreater(len(starts), 2 * 4 * (n - E) // 1000 * 9 // 10)
        base = smear_base(1000)
        for c, h, d in starts:
            self.assertGreaterEqual(d, base)
            self.assertLess(d, base + 6000 + 256)
            self.assertEqual(d % 128, SLOT[h])

    def test_channels_draw_their_own_grains(self):
        n, E = 40000, 20000
        rng = np.random.default_rng(3)
        mono = rng.integers(-8000, 8000, n)
        y, starts = self.run_smear(stereo(mono, mono), E, n)
        self.assertTrue(np.array_equal(y[:E, 0], y[:E, 1]))
        diff = np.abs(y[E + 2000:, 0] - y[E + 2000:, 1]).mean()
        self.assertGreater(diff, 1000)
        # each new grain: L and R start at different points (same frame, same head)
        left = [(k, h, d) for k, (c, h, d) in enumerate(starts) if c == 0]
        same = sum(starts[k + 1][2] == d for k, h, d in left)
        self.assertGreater(len(left), 50)
        self.assertLess(same, len(left) // 10)

    def test_engage_starts_at_the_newest_grain(self):
        # on engage every head sits one grain (+ margin) back, at its cache
        # slot: the windowed sum of four delayed copies, at full level, no gap
        n, E = 26000, 20000
        x = stereo(sine(n, f=220), sine(n, f=330))
        y, _ = self.run_smear(x, E, n)
        tstep = (1 << 24) // 1000
        for k in range(E + R, E + 240):
            ph = ((k - E) * tstep) % (1 << PH_BITS)
            exp = sum(int(x[k - ((smear_base(1000) | 127) + 1 + SLOT[h]), 0]) *
                      smear_win((ph + (h << (PH_BITS - 2))) % (1 << PH_BITS)) for h in range(N_HEADS))
            self.assertLessEqual(abs(int(y[k, 0]) - (exp * 3 >> 7)), 2)
        self.assertGreater(np.abs(y[E + R:E + 240, 0]).max(), 5000)


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class RenderTests(unittest.TestCase):

    def test_render_matches_model_after_ready(self):
        n = 9000
        x = stereo(sine(n, f=440), sine(n, f=660, amp=5000))
        frames = np.zeros((n, 4), dtype=np.int16)
        frames[:, :2] = x
        params = dict(active=1, length=700, speed=300, mode=1)
        y, rec = block_render.render("top.tq_cut.capture:Capture", frames,
                                     kwargs=dict(buf=2048), params=params)
        self.assertEqual(len(rec), n)
        # the PSRAM clear ends at an unknown frame: the first frame that differs
        # from the input is the engage (or one or two later, on small samples)
        d = int(np.argmax(np.any(y[:, :2] != x, axis=1)))
        self.assertGreater(d, 0)
        self.assertTrue(np.array_equal(y[:d - 4, :2], x[:d - 4]))
        for k0 in range(d - 4, d + 1):
            exp = capture_model(x[k0:k0 + 3000], buf=2048, **params)
            if np.array_equal(y[k0:k0 + 3000], exp):
                return
        self.fail("render does not match the model from any start frame near the engage")


if __name__ == "__main__":
    unittest.main()
