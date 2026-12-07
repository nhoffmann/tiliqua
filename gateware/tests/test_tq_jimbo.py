# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Tests for TQ-Jimbo (``top/tq_jimbo``), the personal TQ-106 variant. The shared blocks
(oscillator, ADSR, LFO, glide, tracker, chorus, output stage) are tested in
``test_juno_voice.py``; this file covers what TQ-Jimbo changes.
"""

import os
import sys
import unittest

import random

import numpy as np
from amaranth import Module
from amaranth.sim import Simulator

from tiliqua.midi.types import Status
from tiliqua.test import stream

import top.tq_jimbo
from top.tq_106.sim_render import Note, Params, prepare
from top.tq_jimbo.jimbo_voice import MultiVca
from top.tq_jimbo.vca_model import VcaModel

# top.py imports its sibling modules by bare name (it runs as a script).
sys.path.append(os.path.dirname(top.tq_jimbo.__file__))


def render_top_level(synth_cls, n_samples=300):
    """Whole synth as on hardware (MIDI tracker -> core -> output stage -> 4-channel
    merge): one MIDI note-on, returns out2 / out3 samples."""
    _, settings, _ = prepare([Note(0, 60, 0.0, 1.0)], 0.01, Params(sustain=1.0, cutoff=0.6))
    dut = synth_cls()
    out = []

    async def testbench(ctx):
        for name, raw in settings.items():
            if name in ("cutoff_cv", "pitch_bend", "voice_detune") or not hasattr(dut, name):
                continue
            port = getattr(dut, name)
            ctx.set(port.as_value() if hasattr(port, "as_value") else port, raw)
        ctx.set(dut.drive, 6636)            # fw out.rs: default level, drive off
        for v in range(synth_cls.N_VOICES):
            ctx.set(dut.voice_cutoff_base[v].as_value(), int(0.6 * 32768))
        ctx.set(dut.i.valid, 1)
        ctx.set(dut.o.ready, 1)
        await ctx.tick().repeat(10)
        await stream.put(ctx, dut.i_midi, {
            'status': {'kind': Status.Kind.NOTE_ON, 'nibble': {'channel': 0}},
            'midi_payload': {'note_on': {'note': 60, 'velocity': 0x64}}})
        while len(out) < n_samples:
            await ctx.tick()
            if ctx.get(dut.o.valid):
                out.append([ctx.get(dut.o.payload[k].as_value()) for k in (2, 3)])

    sim = Simulator(dut)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(testbench)
    sim.run()
    return np.array(out)


def render_core(core_cls, notes, seconds, params):
    """JunoCore-style render (TQ-106 ``sim_render.render``, any core class; settings the
    core has no port for are skipped). Returns float (n_samples, 2)."""
    n_samples, settings, events = prepare(notes, seconds, params)
    out = np.zeros((n_samples, 2))
    m = Module()
    m.submodules.dut = dut = core_cls(n_voices=6)

    async def testbench(ctx):
        for name, raw in settings.items():
            if hasattr(dut, name):
                port = getattr(dut, name)
                ctx.set(port.as_value() if hasattr(port, "as_value") else port, raw)
        await ctx.tick()
        ev = 0
        for i in range(n_samples):
            while ev < len(events) and events[ev][0] <= i:
                _, voice, gate, pitch, vel, cut = events[ev]
                if gate:
                    ctx.set(dut.voice_pitch_base[voice].as_value(), pitch)
                    ctx.set(dut.voice_velocity[voice].as_value(), vel)
                    if hasattr(dut, "voice_cutoff_base"):
                        ctx.set(dut.voice_cutoff_base[voice].as_value(), cut)
                ctx.set(dut.voice_gates[voice], gate)
                ev += 1
            sample = await stream.get(ctx, dut.o)
            out[i, 0] = sample[0].as_float()
            out[i, 1] = sample[1].as_float()

    sim = Simulator(m)
    sim.add_clock(1 / 60e6)
    sim.add_testbench(testbench)
    sim.run()
    return out


class TqJimboTests(unittest.TestCase):

    def test_vca_bit_exact(self):
        """MultiVca (DC block, envelope / gate VCA) matches vca_model sample by sample."""
        N = 6
        dut = MultiVca(n=N)
        model = VcaModel(N)
        rng = random.Random(1)
        errs = []

        async def testbench(ctx):
            ctx.set(dut.o.ready, 1)
            for frame in range(120):
                gate_mode = 1 if frame >= 60 else 0
                ctx.set(dut.vca_gate_mode, gate_mode)
                gates = [int(rng.random() < 0.6) for _ in range(N)]
                vels = [rng.randrange(1 << 16) for _ in range(N)]
                for v in range(N):
                    ctx.set(dut.voice_gates[v], gates[v])
                    ctx.set(dut.voice_velocity[v].as_value(), vels[v])
                for v in range(N):
                    x = rng.randrange(-(1 << 17), 1 << 17)
                    env = rng.randrange(1 << 16)
                    ctx.set(dut.i.payload.first, int(v == 0))
                    ctx.set(dut.i.payload.sample.x.as_value(), x)
                    ctx.set(dut.i.payload.sample.env.as_value(), env)
                    ctx.set(dut.i.valid, 1)
                    while True:                     # transfer on the tick where ready is high
                        ready = ctx.get(dut.i.ready)
                        await ctx.tick()
                        if ready:
                            break
                    ctx.set(dut.i.valid, 0)
                    while not ctx.get(dut.o.valid):
                        await ctx.tick()
                    got = ctx.get(dut.o.payload.sample.as_value())
                    exp = model.step(v, x, env, gates[v], vels[v], gate_mode)
                    if got != exp:
                        errs.append((frame, v, got, exp))
                    await ctx.tick()

        sim = Simulator(dut)
        sim.add_clock(1 / 60e6)
        sim.add_testbench(testbench)
        sim.run()
        self.assertEqual(errs[:3], [])

    def test_level_matches_tq106_open_filter(self):
        """Gain staging: with TQ-106's filter wide open (no resonance, no env / kbd) the
        voice levels match (RMS within 1 dB): saw, and the full mixer."""
        from top.tq_106.juno_core import JunoCore as Ref
        from top.tq_jimbo.jimbo_core import JunoCore as Jimbo
        notes = [Note(v, 48 + 4 * v, 0.0, 1.0) for v in range(3)]
        for mix in (dict(), dict(pulse=True, pw=0.5, sub=1.0)):
            p = Params(attack=0.001, sustain=1.0, res=0.0, cutoff=1.0, env_amt=0.0, kbd=0.0, **mix)
            a = render_core(Jimbo, notes, 0.03, p)[600:, 0]
            b = render_core(Ref, notes, 0.03, p)[600:, 0]
            ra, rb = np.sqrt(np.mean(a ** 2)), np.sqrt(np.mean(b ** 2))
            self.assertGreater(rb, 0.02, mix)
            self.assertLess(abs(20 * np.log10(ra / rb)), 1.0, (mix, ra, rb))

    def test_top_level_audio(self):
        """A MIDI note-on reaches out2 / out3 through the whole TQ-Jimbo synth."""
        from top.tq_jimbo.top import JunoSynth
        a = render_top_level(JunoSynth)[100:]
        self.assertGreater(np.abs(a).max(), 500)            # audible, not silence
        self.assertTrue(np.array_equal(a[:, 0], a[:, 1]))   # chorus off: L == R
