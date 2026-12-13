# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
MIDI front end of the core (phase 4, step 2): performance-octave split, voice
tracker, pitch bend.

- **FX octave (key range split, PLAN.md "Performance octave"):** NOTE_ON /
  NOTE_OFF with a note in ``fx_octave * 12 .. fx_octave * 12 + 11`` set / clear
  bit ``note % 12`` of ``fx_keys`` (held keys) and do not reach the tracker.
  ``fx_octave`` >= 11 disables the split. CC 123 (all notes off) also clears
  ``fx_keys``.
- **Everything else** goes to the voice tracker (copy of TQ-106's, 6 voices):
  ``notes`` / ``gates`` per carrier voice. ``unison`` (2026-12-14): every note
  goes to all voices (last-note priority, mono); with the carrier ``spread``
  the six voices become one detuned stack.
- **Pitch bend:** ``bend`` = tracker bend (-1 .. 1) x ``bend_range``
  semitones, in 1/1024 semitones (carrier pitch units).
"""

from amaranth import *
from amaranth.lib import stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.midi.types import MidiMessage, Status

from top.tq_vx.carrier import N_VOICES
from top.tq_vx.tracker import JunoVoiceTracker

FX_OCTAVE_OFF = 15


class VxMidi(wiring.Component):

    i: In(stream.Signature(MidiMessage))
    fx_octave: In(unsigned(4), init=3)          # notes 36 .. 47 (C2 .. B2)
    bend_range: In(unsigned(5), init=2)         # semitones
    unison: In(1, init=0)                       # all voices on the last note
    fx_keys: Out(unsigned(12))
    bend: Out(signed(16))                       # 1/1024 semitones

    def __init__(self, n=N_VOICES):
        self.n = n
        self.notes = [Signal(unsigned(7), init=60, name=f"trk_note{v}") for v in range(n)]
        self.gates = [Signal(name=f"trk_gate{v}") for v in range(n)]
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        m.submodules.tracker = trk = JunoVoiceTracker(max_voices=self.n)
        m.d.comb += trk.unison.eq(self.unison)

        msg = self.i.payload
        kind = msg.status.kind
        is_on = kind == Status.Kind.NOTE_ON
        is_off = kind == Status.Kind.NOTE_OFF
        note = Mux(is_on, msg.midi_payload.note_on.note, msg.midi_payload.note_off.note)
        lo = Signal(unsigned(8))
        m.d.comb += lo.eq(self.fx_octave * 12)
        rel = Signal(signed(9))
        m.d.comb += rel.eq(note - lo)
        in_fx = Signal()
        m.d.comb += in_fx.eq((is_on | is_off) & (self.fx_octave < 11) & (rel >= 0) & (rel < 12))
        key = rel[:4]

        # FX notes are consumed here, the rest is forwarded to the tracker
        m.d.comb += [
            trk.i.payload.eq(msg),
            trk.i.valid.eq(self.i.valid & ~in_fx),
            self.i.ready.eq(Mux(in_fx, 1, trk.i.ready)),
        ]
        with m.If(self.i.valid & in_fx):
            press = is_on & (msg.midi_payload.note_on.velocity != 0)
            m.d.sync += self.fx_keys.bit_select(key, 1).eq(press)
        with m.If(self.i.valid & self.i.ready & (kind == Status.Kind.CONTROL_CHANGE)
                  & (msg.midi_payload.control_change.controller_number == 123)):
            m.d.sync += self.fx_keys.eq(0)

        for v in range(self.n):
            m.d.comb += [
                self.notes[v].eq(trk.o[v].note),
                self.gates[v].eq(trk.o[v].gate),
                trk.voice_active[v].eq(trk.o[v].gate),
            ]
        # bend: (-1 .. 1, Q15) x range x 1024
        bprod = Signal(signed(32))
        m.d.sync += bprod.eq(trk.pitch_bend.as_value() * self.bend_range)
        m.d.comb += self.bend.eq(bprod >> 5)                  # x 1024 / 32768
        return m
