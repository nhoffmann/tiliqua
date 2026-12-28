# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Performance octave (``top/tq_vx/perf.py``): MIDI clock follower, synced
lengths, key overrides == model (all keys, stacking, E + F chaining)."""

import random
import unittest

from amaranth import *
from amaranth.lib import wiring
from amaranth.sim import Simulator

from tiliqua.midi.types import Status
from top.tq_vx.perf import (ACTIONS, CLOCK_TIMEOUT, PerfClock, apply_overrides, overridden_params,
                            perf_model, sync_lengths,
                            sync_lengths_model, RUNAWAY)

WIDTHS = {"dly_freeze": 1, "dly_send": 1, "dly_feedback": 16, "car_transpose": 8, "gate_chop": 1,
          "gate_chop_period": 17, "voc_freeze": 1,
          "car_saw_en": 1, "car_pulse_en": 1, "car_sub_gain": 16, "car_noise_gain": 16, "car_level": 16,
          "voc_shift": 5, "lofi_on": 1}


class Overrides(Elaboratable):
    def __init__(self):
        self.keys = Signal(12)
        self.period = Signal(16)
        self.valid = Signal()
        self.base = {p: Signal(WIDTHS[p], name=f"b_{p}") for p in overridden_params()}
        self.out = None

    def elaborate(self, platform):
        m = Module()
        lengths = sync_lengths(m, self.period, self.valid, self.base["gate_chop_period"])
        self.out = apply_overrides(m, self.keys, self.base, lengths)
        # keep a sync domain
        dummy = Signal()
        m.d.sync += dummy.eq(~dummy)
        return m


class PerfTests(unittest.TestCase):

    def test_every_param_has_a_width(self):
        self.assertEqual(set(overridden_params()), set(WIDTHS))

    def test_overrides_match_model(self):
        dut = Overrides()
        rng = random.Random(3)
        cases = [(1 << k) for k in range(12)] + [rng.getrandbits(12) for _ in range(40)] + [0, 0xFFF]

        async def tb(ctx):
            for keys in cases:
                base = {p: rng.getrandbits(WIDTHS[p]) for p in WIDTHS}
                base["gate_chop_period"] = rng.randrange(480, 30000)
                period, valid = rng.randrange(200, 4000), rng.getrandbits(1)
                for p, v in base.items():
                    ctx.set(dut.base[p], v)
                ctx.set(dut.keys, keys)
                ctx.set(dut.period, period)
                ctx.set(dut.valid, valid)
                await ctx.tick()
                exp = perf_model(keys, base, sync_lengths_model(period, valid, base["gate_chop_period"]))
                got = {p: ctx.get(dut.out[p]) for p in WIDTHS}
                for p in WIDTHS:
                    self.assertEqual(got[p], exp[p] & ((1 << WIDTHS[p]) - 1), (keys, p))

        dut.elaborate(None)       # build self.out before the simulator elaborates again
        sim = Simulator(dut)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(tb)
        sim.run()

    def test_model_layout(self):
        # keys stack: C (delay freeze) + B (chop, synced 1/16)
        m = perf_model(1 << 0 | 1 << 11,
                       {"dly_freeze": 0, "gate_chop": 0, "gate_chop_period": 9},
                       {"s32": 1, "s16": 2})
        self.assertEqual(m, {"dly_freeze": 1, "gate_chop": 1, "gate_chop_period": 2})
        # E / F: carrier octave up / down; both together cancel (v0.2, user 2026-12-27)
        for keys, t in ((1 << 4, 15), (1 << 5, -9), (1 << 4 | 1 << 5, 3)):
            self.assertEqual(perf_model(keys, {"car_transpose": 3}, {})["car_transpose"], t)
        # G whisper, A formant up (+3, at most +15), A# lo-fi
        w = perf_model(1 << 7, {"car_saw_en": 1, "car_noise_gain": 0, "car_level": 20000}, {})
        self.assertEqual(w, {"car_saw_en": 0, "car_noise_gain": 1 << 15, "car_level": 0xFFFF})
        self.assertEqual(perf_model(1 << 9, {"voc_shift": -2}, {})["voc_shift"], 1)
        self.assertEqual(perf_model(1 << 9, {"voc_shift": 14}, {})["voc_shift"], 15)
        self.assertEqual(perf_model(1 << 10, {"lofi_on": 0}, {})["lofi_on"], 1)
        # fixed layout; D# G# act in core.py
        self.assertEqual(sorted(ACTIONS), [0, 1, 2, 4, 5, 6, 7, 9, 10, 11])
        b = {"dly_send": 0, "dly_feedback": 20000, "car_transpose": -5}
        self.assertEqual(perf_model(0b100110, b, {}),
                         {"dly_send": 1, "dly_feedback": RUNAWAY, "car_transpose": -17})
        self.assertEqual(perf_model(1 << 2, {"dly_feedback": 50000}, {})["dly_feedback"], 50000,
                         "runaway never lowers the menu feedback")

    def test_clock_follower(self):
        dut = PerfClock()
        res = {}

        async def tb(ctx):
            async def samples(n):
                for _ in range(n):
                    ctx.set(dut.tick, 1)
                    await ctx.tick()
                    ctx.set(dut.tick, 0)
                    await ctx.tick()

            async def clock():
                ctx.set(dut.rt.payload, Status.RT.CLOCK)
                ctx.set(dut.rt.valid, 1)
                await ctx.tick()
                ctx.set(dut.rt.valid, 0)

            res["start"] = ctx.get(dut.valid)
            for _ in range(4):                # 120 BPM: 1000 samples per tick
                await clock()
                await samples(1000)
            await clock()
            res["running"] = (ctx.get(dut.valid), ctx.get(dut.period))
            await samples(CLOCK_TIMEOUT + 5)
            res["stopped"] = ctx.get(dut.valid)

        sim = Simulator(dut)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(tb)
        sim.run()
        self.assertEqual(res["start"], 0)
        self.assertEqual(res["running"], (1, 1000))
        self.assertEqual(res["stopped"], 0)


if __name__ == "__main__":
    unittest.main()
