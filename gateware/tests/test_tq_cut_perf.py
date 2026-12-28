# SPDX-License-Identifier: CERN-OHL-S-2.0
"""TQ-CUT performance keys (two octaves): key rules of ``CutKeysModel``
(PLAN.md "Key layout"), ``CutKeys`` == model, ``CutMidi`` (octave split, latch, CC 123),
and ``CutCore`` end to end (MIDI notes in -> stereo slice out == ``CutModel``)."""

import random
import unittest

import numpy as np
from amaranth import Module
from amaranth.lib import wiring
from amaranth.sim import Simulator

from tiliqua.midi.types import MidiMessage

from top.tq_cut.block_render import SimPSRAM
from top.tq_cut.capture import FREEZE, REVERSE, STUTTER, TAPE
from top.tq_cut.core import CutCore, CutModel, FREE_BEAT, PRIME_FRAMES
from top.tq_cut.midi_in import CutMidi
from tiliqua.midi.types import Status

from top.tq_cut.perf import CLOCK_TIMEOUT, LEN_MAX, CutKeys, CutKeysModel, PerfClock

C, Cs, D, Ds, E, F, Fs, G, Gs, A, As, B = range(12)      # lower octave: rates
REV, HALF, DBL = 12, 14, 16                              # upper C, D, E
FRZ, TAP, REP, SMR = 17, 19, 21, 23                      # upper F, G, A, B
BEAT = 24000


def bits(*keys):
    return sum(1 << k for k in keys)


def run_model(seq, beat=BEAT):
    m = CutKeysModel()
    return [m.step(k, beat) for k in seq]


class KeyRuleTests(unittest.TestCase):

    def test_idle(self):
        out = run_model([0, 0])[-1]
        self.assertEqual(out["active"], 0)
        self.assertEqual(out["speed"], 256)

    def test_rate_keys_set_the_slice(self):
        third = BEAT * 21846 >> 16                       # 8000
        want = {C: 4 * BEAT, D: 2 * BEAT, E: BEAT, F: BEAT // 2, G: BEAT // 4, A: BEAT // 8,
                B: BEAT // 16, Cs: 4 * third, Ds: 2 * third, Fs: third, Gs: third // 2,
                As: third // 4}
        for k, length in want.items():
            out = run_model([0, bits(k)])[-1]
            self.assertEqual((out["active"], out["length"], out["mode"]), (1, length, STUTTER), k)
        self.assertEqual(third, 8000)

    def test_long_slices_saturate(self):
        out = run_model([bits(C)], beat=(1 << 19) - 1)[-1]
        self.assertEqual(out["length"], LEN_MAX)

    def test_last_rate_pressed_wins_then_shortest_held(self):
        seq = [bits(A), bits(A, E), bits(A, E, F), bits(A, E)]
        out = run_model(seq)
        self.assertEqual([o["length"] for o in out], [BEAT // 8, BEAT, BEAT // 2, BEAT // 8])
        # shortest by length, not by key: C# (4/3 beat) is longer than D# (2/3) and E (1)
        seq = [bits(Cs, E), bits(Cs, E, B), bits(Cs, E)]
        self.assertEqual(run_model(seq)[-1]["length"], BEAT)
        seq = [bits(Ds), bits(Ds, D), bits(Ds, D, C), bits(Ds)]
        self.assertEqual([o["length"] for o in run_model(seq)][-1], 2 * (BEAT * 21846 >> 16))

    def test_modifier_alone_uses_one_beat(self):
        out = run_model([bits(REV)])[-1]
        self.assertEqual((out["active"], out["mode"], out["length"]), (1, REVERSE, BEAT))
        out = run_model([bits(HALF)])[-1]
        self.assertEqual((out["active"], out["speed"], out["length"]), (1, 128, BEAT))
        out = run_model([bits(DBL)])[-1]
        self.assertEqual(out["speed"], 512)

    def test_half_double_last_wins(self):
        out = run_model([bits(HALF), bits(HALF, DBL), bits(HALF, DBL), bits(HALF)])
        self.assertEqual([o["speed"] for o in out], [128, 512, 512, 128])
        out = run_model([bits(DBL), bits(HALF, DBL), bits(DBL)])
        self.assertEqual([o["speed"] for o in out], [512, 128, 512])

    def test_retrigger_on_slice_change_not_speed(self):
        seq = [bits(E), bits(E), bits(E, G), bits(E, G), bits(E, G, REV), bits(E, G, REV, DBL),
               bits(E, G, REV, DBL), bits(E, REV, DBL), 0]
        rt = [o["retrig"] for o in run_model(seq)]
        self.assertEqual(rt, [0, 0, 1, 0, 1, 0, 0, 1, 0])

    def test_unbuilt_keys_do_nothing(self):
        out = run_model([bits(13, 15, 18, 20, 22)])[-1]
        self.assertEqual(out["active"], 0)

    def test_effect_keys(self):
        out = run_model([bits(FRZ)])[-1]
        self.assertEqual((out["active"], out["mode"], out["repeat"]), (1, FREEZE, 0))
        # tape stop: 1 beat, or the held rate key's length; reverse is overridden
        out = run_model([bits(TAP, REV)])[-1]
        self.assertEqual((out["mode"], out["length"]), (TAPE, BEAT))
        self.assertEqual(run_model([bits(TAP, C)])[-1]["length"], 4 * BEAT)
        # beat repeat: 1/16 slices of the last bar; rate keys and modifiers stack
        out = run_model([bits(REP)])[-1]
        self.assertEqual((out["mode"], out["repeat"], out["length"], out["span"]),
                         (STUTTER, 1, BEAT // 4, 4 * BEAT))
        out = run_model([bits(REP, F, REV, DBL)])[-1]
        self.assertEqual((out["mode"], out["repeat"], out["length"], out["speed"]),
                         (REVERSE, 1, BEAT // 2, 512))

    def test_last_effect_wins_then_highest_held(self):
        seq = [bits(REP), bits(REP, FRZ), bits(REP, FRZ, TAP), bits(REP, FRZ), bits(FRZ)]
        out = run_model(seq)
        self.assertEqual([(o["mode"], o["repeat"]) for o in out],
                         [(STUTTER, 1), (FREEZE, 0), (TAPE, 0), (STUTTER, 1), (FREEZE, 0)])
        self.assertEqual([o["retrig"] for o in out], [0, 1, 1, 1, 1])

    def test_smear_key(self):
        # upper B alone: smear, 1/32 grains; a rate key sets the grain; modifiers stack
        out = run_model([bits(SMR)])[-1]
        self.assertEqual((out["active"], out["smear"], out["repeat"], out["mode"], out["length"]),
                         (1, 1, 0, STUTTER, BEAT // 8))
        self.assertEqual(run_model([bits(SMR, 7)])[-1]["length"], BEAT // 4)     # + lower G: 1/16
        out = run_model([bits(SMR, 12, 16)])[-1]                                 # + reverse, double
        self.assertEqual((out["smear"], out["mode"], out["speed"]), (1, REVERSE, 512))

    def test_smear_is_the_highest_effect(self):
        # last pressed wins; on its release the highest held (smear) takes over
        seq = [bits(FRZ), bits(FRZ, SMR), bits(FRZ, SMR, REP), bits(FRZ, SMR), bits(FRZ)]
        out = run_model(seq)
        self.assertEqual([(o["smear"], o["repeat"], o["mode"]) for o in out],
                         [(0, 0, FREEZE), (1, 0, STUTTER), (0, 1, STUTTER), (1, 0, STUTTER),
                          (0, 0, FREEZE)])
        # every change of effect retriggers
        self.assertEqual([o["retrig"] for o in out], [0, 1, 1, 1, 1])


def run_keys_block(seq, beats):
    dut = CutKeys()
    out = []

    async def tb(ctx):
        for keys, beat in zip(seq, beats):
            ctx.set(dut.keys, keys)
            ctx.set(dut.beat, beat)
            await ctx.tick()            # ``third`` follows ``beat`` one cycle later
            ctx.set(dut.tick, 1)
            await ctx.tick()
            ctx.set(dut.tick, 0)
            out.append(dict(active=ctx.get(dut.active), retrig=ctx.get(dut.retrig),
                            mode=ctx.get(dut.mode), repeat=ctx.get(dut.repeat),
                            smear=ctx.get(dut.smear),
                            length=ctx.get(dut.length), span=ctx.get(dut.span),
                            speed=ctx.get(dut.speed)))
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return out


class KeysBlockTests(unittest.TestCase):

    def test_block_matches_model_random(self):
        rng = random.Random(7)
        seq, k = [], 0
        for _ in range(600):
            if rng.random() < 0.3:
                k ^= 1 << rng.randrange(24)
            seq.append(k)
        beats = [rng.choice([BEAT, 12345, 1 << 19, (1 << 20) - 1]) for _ in seq]
        got = run_keys_block(seq, beats)
        m = CutKeysModel()
        exp = [m.step(s, b) for s, b in zip(seq, beats)]
        self.assertEqual(got, exp)


def note_on(n, v=100):
    return (0x90, n, v)


def note_off(n):
    return (0x80, n, 0)


def send_midi(ctx, port, msg):
    """One MIDI message into a ``MidiMessage`` stream (status, data bytes)."""
    word = msg[0] | (msg[1] << 8) | (msg[2] << 16)
    ctx.set(port.payload.as_value(), word)
    ctx.set(port.valid, 1)


class MidiTests(unittest.TestCase):

    def run_midi(self, events, tap_shift=4, tap_ticks=4):
        """``events``: [(gap in cycles, message)]; returns (fx_keys, fx_latch)
        after each event."""
        dut = CutMidi(tap_shift=tap_shift, tap_ticks=tap_ticks)
        out = []

        async def tb(ctx):
            for gap, msg in events:
                for _ in range(gap):
                    await ctx.tick()
                send_midi(ctx, dut.i, msg)
                await ctx.tick()
                ctx.set(dut.i.valid, 0)
                await ctx.tick()
                out.append((ctx.get(dut.fx_keys), ctx.get(dut.fx_latch)))

        sim = Simulator(dut)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(tb)
        sim.run()
        return out

    def test_hold_is_momentary(self):
        # notes 36.. = C2..: hold D (38) longer than the tap time (4 x 16 cycles)
        out = self.run_midi([(0, note_on(38)), (200, note_off(38))])
        self.assertEqual(out, [(bits(D), 0), (0, 0)])

    def test_tap_latches_and_next_press_unlatches(self):
        out = self.run_midi([(0, note_on(40)), (5, note_off(40)),
                             (100, note_on(40)), (200, note_off(40))])
        self.assertEqual(out, [(bits(E), 0), (bits(E), bits(E)), (bits(E), 0), (0, 0)])

    def test_outside_octaves_ignored_and_cc123_clears(self):
        # two octaves from 36: 35 and 60 are outside, 59 (B3) is the top key
        out = self.run_midi([(0, note_on(60)), (0, note_on(35)), (0, note_on(36)), (5, note_off(36)),
                             (200, note_on(59)), (0, (0xB0, 123, 0))])
        self.assertEqual(out, [(0, 0), (0, 0), (bits(C), 0), (bits(C), bits(C)),
                               (bits(C, 23), bits(C)), (0, 0)])


MASK = 0xFFFF


def to_signed(v):
    v &= MASK
    return v - (1 << 16) if v >> 15 else v


def run_clock(periods, gap_after=None):
    """Drive ``PerfClock``: one sample tick every 2 cycles, a clock message
    on the cycle between (never with a tick), ``periods`` = samples between
    clock messages. ``gap_after``: (index, samples) pause the clock (timeout).
    Returns (after each clock message: beat, beat_valid, valid)."""
    dut = PerfClock()
    out = []

    async def tb(ctx):
        async def clock_msg():
            ctx.set(dut.rt.valid, 1)
            ctx.set(dut.rt.payload, Status.RT.CLOCK)
            await ctx.tick()
            ctx.set(dut.rt.valid, 0)
            out.append((ctx.get(dut.beat), ctx.get(dut.beat_valid), ctx.get(dut.valid)))

        async def samples(n):
            for _ in range(n):
                ctx.set(dut.tick, 1)
                await ctx.tick()
                ctx.set(dut.tick, 0)
                await ctx.tick()

        await clock_msg()
        for k, p in enumerate(periods):
            await samples(p)
            if gap_after and k == gap_after[0]:
                await samples(gap_after[1])
            await clock_msg()

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(tb)
    sim.run()
    return out


class ClockTests(unittest.TestCase):

    def test_beat_is_the_24_tick_sum(self):
        """Jittered ticks (128 bpm = 937.5 samples, +-12): the beat is the sum
        of the 24 periods, not 24 x the last one; valid after one quarter."""
        rng = random.Random(3)
        periods = [937 + rng.randint(-12, 12) for _ in range(24 * 3)]
        out = run_clock(periods)
        for i, (beat, bv, valid) in enumerate(out):
            n = i                       # periods measured so far
            self.assertEqual(valid, int(n >= 1))
            self.assertEqual(bv, int(n >= 24), i)
            if n >= 24:
                q = n // 24
                self.assertEqual(beat, sum(periods[24 * (q - 1):24 * q]), i)

    def test_restart_after_timeout_counts_a_fresh_quarter(self):
        periods = [940] * 30 + [930] * 30
        out = run_clock(periods, gap_after=(29, CLOCK_TIMEOUT))
        self.assertEqual(out[24][:2], (940 * 24, 1))
        # after the pause: clock seen anew at message 30, a quarter later valid again
        self.assertEqual(out[30][1:], (0, 0))
        self.assertEqual(out[53][1], 0)
        self.assertEqual(out[54][:2], (930 * 24, 1))   # 24 periods after the restart message


class CoreTests(unittest.TestCase):

    def test_core_matches_model(self):
        """MIDI keys (no clock: free tempo) -> CutCore out0 / out1 == CutModel."""
        buf = 1024
        beat = 400                      # short free beat so slices fit the buffer
        n = 2600
        t = np.arange(n)
        left = np.round(7000 * np.sin(2 * np.pi * 700 * t / 48000)).astype(np.int64) + (t % 300) * 3
        right = np.round(5000 * np.sin(2 * np.pi * 310 * t / 48000)).astype(np.int64) - (t % 170) * 5
        # frame -> MIDI note events (C2 = 36), sent before that frame
        events = {500: [note_on(36)], 900: [note_on(38)], 1100: [note_on(40)],
                  1300: [note_on(43), note_on(48)], 1500: [note_off(40)], 1700: [note_off(36), note_off(38)],
                  1900: [note_off(43), note_off(48)], 2100: [note_on(41)], 2400: [note_off(41)]}
        core = CutCore(overrides=dict(cut_free_beat=beat), buf=buf,
                       midi_kwargs=dict(tap_shift=30, tap_ticks=1))   # no latching in this test
        top = Module()
        top.submodules.core = core
        top.submodules.psram = psram = SimPSRAM(storage_words=1 << 20)
        wiring.connect(top, core.bus, psram.bus)
        out, keys_at, primed, cycles, tmax = [], [], [], [], []

        async def tb(ctx):
            ctx.set(core.o.ready, 1)
            while not ctx.get(core.capture.ready):
                await ctx.tick()
            # the DAC FIFO prime: PRIME_FRAMES silent frames, then nothing
            for _ in range(8):
                if ctx.get(core.o.valid):
                    primed.append(ctx.get(core.o.payload.as_value()))
                await ctx.tick()
            for k in range(n):
                for msg in events.get(k, []):
                    send_midi(ctx, core.i_midi, msg)
                    await ctx.tick()
                    ctx.set(core.i_midi.valid, 0)
                    await ctx.tick()
                keys_at.append(ctx.get(core.fx_keys))
                ctx.set(core.i.payload.as_value(),
                        (int(left[k]) & MASK) | ((int(right[k]) & MASK) << 16))
                ctx.set(core.i.valid, 1)
                while not ctx.get(core.i.ready):
                    await ctx.tick()
                await ctx.tick()
                ctx.set(core.i.valid, 0)
                c = 0
                while not ctx.get(core.o.valid):
                    await ctx.tick()
                    c += 1
                cycles.append(c)
                pl = ctx.get(core.o.payload.as_value())
                out.append([to_signed(pl), to_signed(pl >> 16), to_signed(pl >> 32), to_signed(pl >> 48)])
                await ctx.tick()
                if k == 1000:
                    # the window max so far; clear it (as the firmware does)
                    tmax.append(ctx.get(core.time_max))
                    ctx.set(core.time_clear, 1)
                    await ctx.tick()
                    ctx.set(core.time_clear, 0)
            await ctx.tick()
            tmax.append(ctx.get(core.time_max))
            tmax.append(ctx.get(core.time_over))
            tmax.append(ctx.get(core.time_late))

        sim = Simulator(top)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(tb)
        sim.run()
        self.assertEqual(primed, [0] * PRIME_FRAMES)
        # core time counter: the testbench's own count (frames 0..999 before
        # the clear, after frame 1000's output), none over a frame, none late
        self.assertEqual(tmax[0], max(cycles[:1001]))
        self.assertEqual(tmax[1], max(cycles[1001:]))
        self.assertEqual(tmax[2:], [0, 0])
        got = np.array(out)
        self.assertTrue(np.array_equal(got[:, 2:], got[:, :2]))     # out2 / out3 = out0 / out1 (main out)
        model = CutModel(buf=buf)
        exp = np.array([model.step((left[k], right[k]), keys_at[k], beat) for k in range(n)])
        self.assertTrue(np.array_equal(got[:, :2], exp))
        # it did something: dry before the first key, not dry while keys act
        self.assertTrue(np.array_equal(got[:500, 0], left[:500]))
        self.assertFalse(np.array_equal(got[1000:1700, 0], left[1000:1700]))


if __name__ == "__main__":
    unittest.main()
