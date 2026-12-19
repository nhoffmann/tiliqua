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


def run(messages, **params):
    """Send ``messages``; after each, record (fx_keys, notes, gates, bend)."""
    dut = VxMidi()
    states = []

    async def tb(ctx):
        for k, v in params.items():
            ctx.set(getattr(dut, k), v)
        for mm in messages:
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
                           ctx.get(dut.bend)))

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
        dut = VxMidi()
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
