# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
MIDI front end of TQ-CUT: the performance keys (two octaves). Copied from
``top/tq_vx/midi_in.py`` without the voice tracker (TQ-CUT plays no notes).

- NOTE_ON / NOTE_OFF with a note in ``fx_octave * 12 .. fx_octave * 12 + 23``
  (two octaves, user 2026-12-27) set / clear bit ``note - 12 * fx_octave``
  of the held keys. ``fx_octave`` >= 11: all
  keys off. Notes outside the octave and other messages are ignored.
- **Latch:** a tap (key released within ~245 ms) latches the key: it stays on
  after the release. The next press of a latched key unlatches it (the key
  still acts while held, as a momentary press). Holding a key longer acts
  momentarily. ``fx_keys`` = held | latched, ``fx_latch`` = latched.
- CC 123 (all notes off) clears held and latched keys.
"""

from amaranth import *
from amaranth.lib import stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.midi.types import MidiMessage, Status

FX_OCTAVE_OFF = 15
# latch: a key released within TAP_TICKS x 2^TAP_SHIFT clocks (60 MHz: 14 x
# 17.5 ms = 245 ms) latches
TAP_SHIFT = 20
TAP_TICKS = 14


class CutMidi(wiring.Component):

    i: In(stream.Signature(MidiMessage))
    fx_octave: In(unsigned(4), init=3)          # notes 36 .. 59 (C2 .. B3)
    fx_keys: Out(unsigned(24))                  # held or latched
    fx_latch: Out(unsigned(24))                 # latched (display)

    def __init__(self, tap_shift=TAP_SHIFT, tap_ticks=TAP_TICKS):
        self.tap_shift, self.tap_ticks = tap_shift, tap_ticks     # tests: shorter
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        msg = self.i.payload
        kind = msg.status.kind
        is_on = kind == Status.Kind.NOTE_ON
        is_off = kind == Status.Kind.NOTE_OFF
        note = Mux(is_on, msg.midi_payload.note_on.note, msg.midi_payload.note_off.note)
        lo = Signal(unsigned(8))
        m.d.comb += lo.eq((self.fx_octave << 3) + (self.fx_octave << 2))   # x 12 without a multiplier
        rel = Signal(signed(9))
        m.d.comb += rel.eq(note - lo)
        in_fx = Signal()
        m.d.comb += in_fx.eq((is_on | is_off) & (self.fx_octave < 11) & (rel >= 0) & (rel < 24))
        key = rel[:5]
        m.d.comb += self.i.ready.eq(1)

        held = Signal(24)
        latch = Signal(24)
        unlatch = Signal(24)          # this press unlatched the key: its release doesn't latch
        m.d.comb += [self.fx_keys.eq(held | latch), self.fx_latch.eq(latch)]
        pre = Signal(self.tap_shift)
        strobe = Signal()
        m.d.sync += pre.eq(pre + 1)
        m.d.comb += strobe.eq(pre == (1 << self.tap_shift) - 1)
        press = is_on & (msg.midi_payload.note_on.velocity != 0)
        for k in range(24):
            cnt = Signal(range(self.tap_ticks + 1), name=f"tap{k}")
            with m.If(strobe & held[k] & (cnt != self.tap_ticks)):
                m.d.sync += cnt.eq(cnt + 1)
            with m.If(self.i.valid & in_fx & (key == k)):
                with m.If(press):
                    m.d.sync += [held[k].eq(1), cnt.eq(0)]
                    with m.If(latch[k]):
                        m.d.sync += [latch[k].eq(0), unlatch[k].eq(1)]
                with m.Elif(held[k]):
                    m.d.sync += [held[k].eq(0), unlatch[k].eq(0)]
                    with m.If(~unlatch[k] & (cnt != self.tap_ticks)):
                        m.d.sync += latch[k].eq(1)
        with m.If(self.i.valid & (kind == Status.Kind.CONTROL_CHANGE)
                  & (msg.midi_payload.control_change.controller_number == 123)):
            m.d.sync += [held.eq(0), latch.eq(0), unlatch.eq(0)]
        # fx_octave changed to "off": nothing may stay on
        with m.If(self.fx_octave >= 11):
            m.d.sync += [held.eq(0), latch.eq(0), unlatch.eq(0)]
        return m
