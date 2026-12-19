# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
MIDI front end of the core (phase 4, step 2): performance-octave split, voice
tracker, pitch bend.

- **FX octave (key range split, PLAN.md "Performance octave"):** NOTE_ON /
  NOTE_OFF with a note in ``fx_octave * 12 .. fx_octave * 12 + 11`` set / clear
  bit ``note % 12`` of ``fx_keys`` (held keys) and do not reach the tracker.
  ``fx_octave`` >= 11 disables the split. CC 123 (all notes off) also clears
  ``fx_keys``.
- **Latch (2026-12-19, PLAN.md "Performance octave rethink"):** a tap (key
  released within ``TAP_MS``, ~250 ms) latches the key: it stays on after the
  release. The next press of a latched key unlatches it (the key still acts
  while held, as a momentary press). Holding a key longer acts momentarily, as
  before. ``fx_keys`` = held | latched, ``fx_latch`` = latched. CC 123 clears
  both.
- **Everything else** goes to the voice tracker (copy of TQ-106's, 6 voices):
  ``notes`` / ``gates`` per carrier voice.
- **Octave stacking (2026-12-19, PLAN.md "Rework"):** each played note also
  sounds ``stack`` (0 .. 5) extra octaves, ``octs`` = the offsets (signed
  3-bit fields, slot ``i`` at bits ``3 i``, -3 .. +3 octaves; the firmware packs
  the active CARRIER oct slots). The tracker then holds
  ``POLY[stack]`` = 6 // (1 + stack) notes; carrier voice ``v`` plays tracker
  note ``v // (1 + stack)`` with offset 0 (slot 0) or ``octs`` slot
  ``v % (1 + stack) - 1``. A shifted note outside 0 .. 127 stays silent.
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
# latch: a key released within TAP_TICKS x 2^TAP_SHIFT clocks (60 MHz: 14 x
# 17.5 ms = 245 ms) latches
TAP_SHIFT = 20
TAP_TICKS = 14


def poly(n=N_VOICES):
    """Notes the tracker holds for ``stack`` = 0 .. n - 1 extra octaves."""
    return [n // (1 + k) for k in range(n)]


def stack_model(notes, gates, stack, octs, n=N_VOICES):
    """Carrier (notes, gates) from the tracker's voices (model of the fan-out)."""
    stack = min(stack, n - 1)
    offs = [0] + [((octs >> (3 * i)) & 7) - (8 if (octs >> (3 * i)) & 4 else 0) for i in range(n - 1)]
    out_n, out_g = [], []
    for v in range(n):
        src, slot = divmod(v, stack + 1)
        if src >= poly(n)[stack]:
            out_n.append(notes[0]); out_g.append(0); continue
        sh = notes[src] + 12 * offs[slot]
        out_n.append(min(max(sh, 0), 127)); out_g.append(int(gates[src] and 0 <= sh <= 127))
    return out_n, out_g


class VxMidi(wiring.Component):

    i: In(stream.Signature(MidiMessage))
    fx_octave: In(unsigned(4), init=3)          # notes 36 .. 47 (C2 .. B2)
    stack: In(unsigned(3), init=0)              # extra octaves per note (0 .. 5)
    octs: In(unsigned(15), init=0)              # their offsets, 5 x signed 3 bits
    bend_range: In(unsigned(5), init=2)         # semitones
    fx_keys: Out(unsigned(12))                  # held or latched
    fx_latch: Out(unsigned(12))                 # latched (display)
    bend: Out(signed(16))                       # 1/1024 semitones

    def __init__(self, n=N_VOICES, tap_shift=TAP_SHIFT, tap_ticks=TAP_TICKS):
        self.n = n
        self.tap_shift, self.tap_ticks = tap_shift, tap_ticks     # tests: shorter
        self.hold = Signal(name="midi_hold")    # chord hold (key G#), not a parameter
        self.notes = [Signal(unsigned(7), init=60, name=f"trk_note{v}") for v in range(n)]
        self.gates = [Signal(name=f"trk_gate{v}") for v in range(n)]
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        m.submodules.tracker = trk = JunoVoiceTracker(max_voices=self.n)
        m.d.comb += trk.hold.eq(self.hold)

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
        m.d.comb += in_fx.eq((is_on | is_off) & (self.fx_octave < 11) & (rel >= 0) & (rel < 12))
        key = rel[:4]

        # FX notes are consumed here, the rest is forwarded to the tracker
        m.d.comb += [
            trk.i.payload.eq(msg),
            trk.i.valid.eq(self.i.valid & ~in_fx),
            self.i.ready.eq(Mux(in_fx, 1, trk.i.ready)),
        ]
        held = Signal(12)
        latch = Signal(12)
        unlatch = Signal(12)          # this press unlatched the key: its release doesn't latch
        m.d.comb += [self.fx_keys.eq(held | latch), self.fx_latch.eq(latch)]
        pre = Signal(self.tap_shift)
        strobe = Signal()
        m.d.sync += pre.eq(pre + 1)
        m.d.comb += strobe.eq(pre == (1 << self.tap_shift) - 1)
        press = is_on & (msg.midi_payload.note_on.velocity != 0)
        for k in range(12):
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
        with m.If(self.i.valid & self.i.ready & (kind == Status.Kind.CONTROL_CHANGE)
                  & (msg.midi_payload.control_change.controller_number == 123)):
            m.d.sync += [held.eq(0), latch.eq(0), unlatch.eq(0)]

        # octave stacking: tracker voice limit, then fan-out to the carrier voices
        stack = Signal(range(self.n))
        m.d.comb += stack.eq(Mux(self.stack >= self.n, self.n - 1, self.stack))
        m.d.comb += trk.n_voices.eq(Array(Const(p, range(self.n + 1)) for p in poly(self.n))[stack])
        # semitone offset per slot, once (x 12 = x 8 + x 4: no multiplier)
        semis = [Const(0, signed(7))]
        for i in range(self.n - 1):
            o = self.octs[3 * i:3 * i + 3].as_signed()
            s_i = Signal(signed(7), name=f"st_semi{i + 1}")
            m.d.comb += s_i.eq((o << 3) + (o << 2))
            semis.append(s_i)
        for v in range(self.n):
            m.d.comb += trk.voice_active[v].eq(trk.o[v].gate)
            # per voice: pick the source note and the slot's offset, then one adder
            src_note = Signal(unsigned(7), name=f"st_src{v}")
            src_gate = Signal(name=f"st_sgate{v}")
            semi = Signal(signed(7), name=f"st_off{v}")
            with m.Switch(stack):
                for k in range(self.n):
                    src, slot = divmod(v, k + 1)
                    with m.Case(k):
                        if src < poly(self.n)[k]:
                            m.d.comb += [src_note.eq(trk.o[src].note),
                                         src_gate.eq(trk.o[src].gate),
                                         semi.eq(semis[slot])]
                        else:       # unused voice: silent, parked on note 0's pitch
                            m.d.comb += src_note.eq(trk.o[0].note)
            sh = Signal(signed(9), name=f"st_sh{v}")
            note = Signal(unsigned(7), name=f"st_note{v}")
            gate = Signal(name=f"st_gate{v}")
            m.d.comb += [sh.eq(src_note + semi),
                         note.eq(Mux(sh < 0, 0, Mux(sh > 127, 127, sh))),
                         gate.eq(src_gate & (sh >= 0) & (sh <= 127))]
            # registered: the carrier reads notes / gates once per sample
            m.d.sync += [self.notes[v].eq(note), self.gates[v].eq(gate)]
        # bend: (-1 .. 1, Q15) x range x 1024
        bprod = Signal(signed(32))
        m.d.sync += bprod.eq(trk.pitch_bend.as_value() * self.bend_range)
        m.d.comb += self.bend.eq(bprod >> 5)                  # x 1024 / 32768
        return m
