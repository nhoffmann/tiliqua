# Copyright (c) 2024 S. Holzapfel <me@sebholzapfel.com>
#
# SPDX-License-Identifier: CERN-OHL-S-2.0

"""
``PitchToInc`` for the TQ-VX carrier, copied unchanged from
``top/tq_106/juno_voice.py`` (TQ-106, itself derived from upstream
``tiliqua.dsp.voice_block``). The Juno oscillator (``MultiJunoOsc``,
``PipelinedMAC``, ``osc_model.py``) was removed 2026-12-10 with the carrier
simplification (``carrier.py``).
"""

from amaranth import *
from amaranth.lib import data, wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from amaranth_future import fixed


class PitchToInc(wiring.Component):

    """
    Log-domain pitch -> 32-bit phase increment (Juno port).

    ``pitch`` is in semitones on the MIDI note scale (69.0 = A4 = 440 Hz), with
    1/1024-semitone resolution. ``inc`` is the per-sample phase increment as a
    fraction of a cycle in UQ(0, 32), i.e. f / FS * 2**32.

    Two lookup tables:

    - note table (128 entries): increment of each integer note, normalized to a
      32-bit mantissa in [2**31, 2**32) plus a right-shift, so even the lowest notes
      keep full precision;
    - fine table (1024 entries): 2**(k / 1024 / 12) - 1 for the fractional semitone.

    ``inc = (mant + mant * fine) >> shift``, with one 17x17 multiply.
    Pitch is clamped to notes 0..127 (+ fraction).

    Fixed latency: hold ``pitch`` stable; ``inc`` is valid ``LATENCY`` cycles later.
    """

    PitchSQ = fixed.SQ(9, 10)
    FINE_BITS = 10
    LATENCY = 3
    FS = 48000
    N_NOTES = 128
    # fine table scale: value * 2**FINE_SCALE (max 0.0595 * 2**21 < 2**17)
    FINE_SCALE = 21
    MANT_SHIFT = 15   # mantissa bits dropped before the 17x17 multiply

    @classmethod
    def exact_inc(cls, pitch):
        """Ideal (float) increment for a pitch in semitones."""
        return 440.0 * 2 ** ((pitch - 69) / 12) / cls.FS * 2 ** 32

    @classmethod
    def note_table(cls):
        table = []
        for n in range(cls.N_NOTES):
            inc = cls.exact_inc(n)
            shift = 0
            while inc * 2 ** (shift + 1) < 2 ** 32:
                shift += 1
            mant = min(round(inc * 2 ** shift), 2 ** 32 - 1)
            table.append((mant, shift))
        return table

    @classmethod
    def fine_table(cls):
        n = 1 << cls.FINE_BITS
        return [round((2 ** (k / n / 12) - 1) * 2 ** cls.FINE_SCALE) for k in range(n)]

    @classmethod
    def model(cls, pitch_raw):
        """Bit-exact Python model. ``pitch_raw`` = pitch * 1024 (integer)."""
        semi, frac = pitch_raw >> cls.FINE_BITS, pitch_raw & ((1 << cls.FINE_BITS) - 1)
        if semi < 0:
            semi, frac = 0, 0
        elif semi >= cls.N_NOTES:
            semi, frac = cls.N_NOTES - 1, (1 << cls.FINE_BITS) - 1
        mant, shift = cls.note_table()[semi]
        prod = (mant >> cls.MANT_SHIFT) * cls.fine_table()[frac]
        full = mant + (prod >> (cls.FINE_SCALE - cls.MANT_SHIFT))
        return (full >> shift) & 0xFFFFFFFF

    def __init__(self):
        super().__init__({
            "pitch": In(self.PitchSQ),
            "inc":   Out(unsigned(32)),
        })

    def elaborate(self, platform):
        m = Module()

        notes = self.note_table()
        shift_bits = max(s for _, s in notes).bit_length()
        note_layout = data.StructLayout({"mant": unsigned(32), "shift": unsigned(shift_bits)})
        m.submodules.note_mem = note_mem = Memory(
            shape=note_layout, depth=self.N_NOTES,
            init=[{"mant": mt, "shift": sh} for mt, sh in notes])
        m.submodules.fine_mem = fine_mem = Memory(
            shape=unsigned(17), depth=1 << self.FINE_BITS, init=self.fine_table())
        note_rd = note_mem.read_port()
        fine_rd = fine_mem.read_port()
        m.d.comb += [note_rd.en.eq(1), fine_rd.en.eq(1)]

        # Cycle 0: clamp and address the tables
        raw = self.pitch.as_value()
        semi = raw >> self.FINE_BITS
        frac = raw[:self.FINE_BITS]
        with m.If(semi < 0):
            m.d.comb += [note_rd.addr.eq(0), fine_rd.addr.eq(0)]
        with m.Elif(semi >= self.N_NOTES):
            m.d.comb += [note_rd.addr.eq(self.N_NOTES - 1),
                         fine_rd.addr.eq((1 << self.FINE_BITS) - 1)]
        with m.Else():
            m.d.comb += [note_rd.addr.eq(semi), fine_rd.addr.eq(frac)]

        # Cycle 1: 17x17 multiply on the mantissa top bits
        prod = Signal(34)
        mant = Signal(32)
        shift = Signal(shift_bits)
        m.d.sync += [
            prod.eq((note_rd.data.mant >> self.MANT_SHIFT) * fine_rd.data),
            mant.eq(note_rd.data.mant),
            shift.eq(note_rd.data.shift),
        ]

        # Cycle 2: add and shift down by the octave
        full = Signal(33)
        m.d.comb += full.eq(mant + (prod >> (self.FINE_SCALE - self.MANT_SHIFT)))
        m.d.sync += self.inc.eq(full >> shift)

        return m
