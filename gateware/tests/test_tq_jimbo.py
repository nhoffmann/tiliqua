# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Tests for TQ-Jimbo (``top/tq_jimbo``), the personal TQ-106 variant. The shared blocks
(oscillator, ADSR, LFO, glide, tracker, chorus, output stage) are tested in
``test_juno_voice.py``; this file covers what TQ-Jimbo changes.
"""

import os
import sys
import unittest

import numpy as np
from amaranth.sim import Simulator

from tiliqua.midi.types import Status
from tiliqua.test import stream

import top.tq_jimbo
from top.tq_106.sim_render import Note, Params, prepare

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


class TqJimboTests(unittest.TestCase):

    def test_top_level_audio(self):
        """A MIDI note-on reaches out2 / out3 through the whole TQ-Jimbo synth."""
        from top.tq_jimbo.top import JunoSynth
        a = render_top_level(JunoSynth)[100:]
        self.assertGreater(np.abs(a).max(), 500)            # audible, not silence
        self.assertTrue(np.array_equal(a[:, 0], a[:, 1]))   # chorus off: L == R

    def test_identical_to_tq106(self):
        """TQ-Jimbo keeps the TQ-106 engine (ladder + HPF, decided 2026-12-09): the whole
        synth is bit-identical to TQ-106 for the same MIDI and settings."""
        import importlib.util
        from top.tq_jimbo.top import JunoSynth as JimboSynth
        tq106 = os.path.join(os.path.dirname(top.tq_jimbo.__file__), "..", "tq_106", "top.py")
        spec = importlib.util.spec_from_file_location("tq106_top", tq106)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["tq106_top"] = mod          # top.py reads its own docstring from sys.modules
        try:
            spec.loader.exec_module(mod)
        finally:
            del sys.modules["tq106_top"]
        a = render_top_level(JimboSynth, n_samples=600)
        b = render_top_level(mod.JunoSynth, n_samples=600)
        self.assertGreater(np.abs(a[100:]).max(), 500)
        self.assertTrue(np.array_equal(a, b))
