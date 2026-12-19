# SPDX-License-Identifier: CERN-OHL-S-2.0
"""MIDI front end (``top/tq_vx/midi_in.py``): FX octave split, voice tracker,
pitch bend; carrier pitch with bend (model)."""

import unittest

from amaranth.sim import Simulator

from top.tq_vx.carrier import pitch_raw
from top.tq_vx.midi_in import FX_OCTAVE_OFF, VxMidi, poly, stack_model


def msg(status, b1, b2):
    return status | (b1 << 8) | (b2 << 16)


def note_on(n, v=100, ch=0):
    return msg(0x90 | ch, n, v)


def note_off(n, ch=0):
    return msg(0x80 | ch, n, 0)


def bend(value14):
    return msg(0xE0, value14 & 0x7F, value14 >> 7)


def run(messages, dut_kw=None, **params):
    """Send ``messages``; after each, record (fx_keys, notes, gates, bend,
    fx_latch). An item ``("wait", n)`` waits n clocks, ``("set", name, v)`` sets
    a signal; neither records. The latch is off unless ``dut_kw`` sets it."""
    dut = VxMidi(**(dut_kw or {"tap_ticks": 0}))
    states = []

    async def tb(ctx):
        for k, v in params.items():
            ctx.set(getattr(dut, k), v)
        for mm in messages:
            if isinstance(mm, tuple):
                if mm[0] == "wait":
                    await ctx.tick().repeat(mm[1])
                else:
                    ctx.set(getattr(dut, mm[1]), mm[2])
                    await ctx.tick().repeat(5)
                continue
            ctx.set(dut.i.payload.as_value(), mm)
            ctx.set(dut.i.valid, 1)
            while not ctx.get(dut.i.ready):
                await ctx.tick()
            await ctx.tick()
            ctx.set(dut.i.valid, 0)
            await ctx.tick().repeat(30)
            states.append((ctx.get(dut.fx_keys),
                           [ctx.get(s) for s in dut.notes],
                           [ctx.get(s) for s in dut.gates],
                           ctx.get(dut.bend),
                           ctx.get(dut.fx_latch)))

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return states


class MidiTests(unittest.TestCase):

    def test_fx_octave_split(self):
        # fx_octave 3: notes 36..47 are FX keys
        s = run([note_on(36), note_on(43), note_on(60), note_off(36), note_on(47, v=0), note_on(48)])
        self.assertEqual(s[0][0], 1 << 0)
        self.assertEqual(s[1][0], (1 << 0) | (1 << 7))
        self.assertEqual(s[2][0], (1 << 0) | (1 << 7))
        self.assertIn(60, s[2][1])
        self.assertEqual(sum(s[1][2]), 0)          # FX keys never gate a carrier voice
        self.assertEqual(s[3][0], 1 << 7)
        self.assertEqual(s[4][0], 1 << 7)          # velocity-0 note-on = off (key was not held)
        self.assertIn(48, s[5][1])                 # just above the FX octave: carrier
        self.assertEqual(sum(s[5][2]), 2)

    def test_split_off(self):
        s = run([note_on(36)], fx_octave=FX_OCTAVE_OFF)
        self.assertEqual(s[0][0], 0)
        self.assertIn(36, s[0][1])

    def test_all_notes_off_clears_fx(self):
        s = run([note_on(40), msg(0xB0, 123, 0)])
        self.assertEqual(s[0][0], 1 << 4)
        self.assertEqual(s[1][0], 0)

    # latch: 16 clocks per tick, 4 ticks = a tap shorter than ~64 clocks
    LATCH = {"tap_shift": 4, "tap_ticks": 4}

    def test_tap_latches_and_tap_again_unlatches(self):
        s = run([note_on(37), note_off(37), note_on(37), note_off(37)], dut_kw=self.LATCH)
        self.assertEqual([(x[0], x[4]) for x in s], [(2, 0), (2, 2), (2, 0), (0, 0)])

    def test_long_press_is_momentary(self):
        s = run([note_on(37), ("wait", 200), note_off(37)], dut_kw=self.LATCH)
        self.assertEqual([(x[0], x[4]) for x in s], [(2, 0), (0, 0)])
        # a latched key held long: off on release
        s = run([note_on(38), note_off(38), note_on(38), ("wait", 200), note_off(38)],
                dut_kw=self.LATCH)
        self.assertEqual([x[0] for x in s], [4, 4, 4, 0])

    def test_all_notes_off_clears_latches(self):
        s = run([note_on(36), note_off(36), note_on(47), note_off(47), msg(0xB0, 123, 0)],
                dut_kw=self.LATCH)
        self.assertEqual(s[3][4], (1 << 0) | (1 << 11))
        self.assertEqual((s[4][0], s[4][4]), (0, 0))

    def test_chord_hold(self):
        def on(x):
            return sorted(n for n, g in zip(x[1], x[2]) if g)
        s = run([note_on(60), ("set", "hold", 1), note_off(60), note_on(64), note_off(64),
                 ("set", "hold", 0), note_on(67)])
        self.assertEqual(on(s[1]), [60])
        self.assertEqual(on(s[3]), [60, 64])
        self.assertEqual(on(s[4]), [67])
        # the pedal and the key together: release when both are up
        s = run([msg(0xB0, 64, 127), ("set", "hold", 1), note_on(60), note_off(60),
                 msg(0xB0, 64, 0), ("set", "hold", 0), note_on(62)])
        self.assertEqual(on(s[2]), [60])
        self.assertEqual(on(s[3]), [60], "pedal up, key still holds")
        self.assertEqual(on(s[4]), [62])

    def test_chord_and_release(self):
        s = run([note_on(60), note_on(64), note_on(67), note_off(64)])
        self.assertEqual(sorted(n for n, g in zip(s[2][1], s[2][2]) if g), [60, 64, 67])
        self.assertEqual(sorted(n for n, g in zip(s[3][1], s[3][2]) if g), [60, 67])

    def test_pitch_bend(self):
        s = run([bend(16383), bend(8192), bend(0)], bend_range=2)
        self.assertAlmostEqual(s[0][3], 2048, delta=2)
        self.assertEqual(s[1][3], 0)
        self.assertEqual(s[2][3], -2048)
        s = run([bend(16383)], bend_range=12)
        self.assertAlmostEqual(s[0][3], 12 * 1024, delta=4)

    def test_octave_stack(self):
        def octs(*o):
            return sum((x & 7) << (3 * i) for i, x in enumerate(o))
        # 2 extra octaves (-1, +1): 2 notes, each on 3 voices
        s = run([note_on(60), note_on(64), note_off(60)], stack=2, octs=octs(-1, 1))
        self.assertEqual((s[0][1][:3], s[0][2]), ([60, 48, 72], [1, 1, 1, 0, 0, 0]))
        self.assertEqual((s[1][1], s[1][2]), ([60, 48, 72, 64, 52, 76], [1] * 6))
        self.assertEqual(s[2][2], [0, 0, 0, 1, 1, 1])
        # 5 extra (-3 .. +2, unordered): one note on all six voices
        s = run([note_on(60)], stack=5, octs=octs(2, -3, 1, -1, -2))
        self.assertEqual((s[0][1], s[0][2]), ([60, 84, 24, 72, 48, 36], [1] * 6))
        # 3 extra: one note on 4 voices, 2 idle; out of range stays silent
        s = run([note_on(10)], stack=3, octs=octs(-1, 1, 3))
        self.assertEqual(s[0][2], [1, 0, 1, 1, 0, 0])
        self.assertEqual(s[0][1][:4], [10, 0, 22, 46])

    def test_stack_model_and_poly(self):
        self.assertEqual(poly(), [6, 3, 2, 1, 1, 1])
        n, g = stack_model([60, 64, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], 1, 1)
        self.assertEqual((n, g), ([60, 72, 64, 76, 0, 12], [1, 1, 1, 1, 0, 0]))

    def test_lowering_the_limit_releases_voices(self):
        dut = VxMidi(tap_ticks=0)
        got = {}

        async def tb(ctx):
            for mm in (note_on(60), note_on(62), note_on(64), note_on(65)):
                ctx.set(dut.i.payload.as_value(), mm)
                ctx.set(dut.i.valid, 1)
                await ctx.tick()
                ctx.set(dut.i.valid, 0)
                await ctx.tick().repeat(30)
            got["before"] = [ctx.get(s) for s in dut.gates]
            ctx.set(dut.stack, 1)                       # 3 notes left on 6 voices
            await ctx.tick().repeat(5)
            got["after"] = [ctx.get(s) for s in dut.gates]

        sim = Simulator(dut)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(tb)
        sim.run()
        self.assertEqual(got["before"], [1, 1, 1, 1, 0, 0])
        self.assertEqual(got["after"], [1, 1, 1, 1, 1, 1])

    def test_carrier_pitch_with_bend(self):
        self.assertEqual(pitch_raw(60, 0, bend=-2048), 58 * 1024)
        self.assertEqual(pitch_raw(60, 0, fine=100, bend=512, v=1, spread=0), 60 * 1024 + 612)


if __name__ == "__main__":
    unittest.main()
