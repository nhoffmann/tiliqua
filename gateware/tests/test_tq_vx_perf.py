# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Performance octave (``top/tq_vx/perf.py``): MIDI clock follower, synced
lengths, key overrides == model (all keys, stacking)."""

import random
import unittest

from amaranth import *
from amaranth.lib import wiring
from amaranth.sim import Simulator

from tiliqua.midi.types import Status
from top.tq_vx.perf import (ACTIONS, CLOCK_TIMEOUT, PerfClock, apply_overrides, overridden_params,
                            perf_model, sync_lengths, sync_lengths_model)

WIDTHS = {"dly_freeze": 1, "drive_bits": 5,
          "drive_decimate": 8, "drive_drive": 16, "drive_mode": 3, "gate_chop": 1,
          "gate_chop_period": 17, "voc_dry_level": 16, "voc_freeze": 1}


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
        # keys stack: E (drive boost) + F (bitcrush) + B (chop, synced 1/16)
        m = perf_model(1 << 4 | 1 << 5 | 1 << 11,
                       {"drive_drive": 256, "drive_mode": 0, "gate_chop": 0, "gate_chop_period": 9},
                       {"s32": 1, "s16": 2})
        self.assertEqual(m, {"drive_drive": 65535, "drive_mode": 3, "gate_chop": 1,
                             "gate_chop_period": 2})
        for k in (1, 2, 3):                   # C# D D# free (stutter removed)
            self.assertNotIn(k, ACTIONS)
        self.assertEqual(perf_model(1 << 7, {"voc_dry_level": 16384}, {})["voc_dry_level"], 0)
        self.assertNotIn(8, ACTIONS)          # G# free (tape stop deferred)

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
