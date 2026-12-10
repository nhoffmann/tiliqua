# Copyright (c) 2024 S. Holzapfel <me@sebholzapfel.com>
#
# SPDX-License-Identifier: CERN-OHL-S-2.0

"""
Carrier oscillators for TQ-VX: ``PipelinedMAC``, ``PitchToInc`` and
``MultiJunoOsc`` copied unchanged from ``top/tq_106/juno_voice.py`` (TQ-106,
itself derived from upstream ``tiliqua.dsp.voice_block``), so TQ-VX can change
them without touching TQ-106. Bit-exact model: ``top.tq_vx.osc_model``.
"""

from amaranth import *
from amaranth.lib import data, enum, stream, wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from amaranth_future import fixed

from tiliqua.dsp import ASQ, mac
from tiliqua.dsp.block import Block


class PipelinedMAC(mac.MAC):

    """
    Juno port: a dedicated multiplier with registered operands and result.

    ``mac.MuxMAC`` (the library default) is purely combinational, so a block with
    many multiply steps ends up with a long path: FSM-driven operand mux ->
    multiplier -> accumulate -> register. This version registers the operands and
    the product, so ``valid`` comes 2 cycles after the operands are presented.
    ``MAC.Multiply`` already supports latency (operands are held until ``valid``).

    Back-to-back ``Multiply`` calls in consecutive FSM states keep ``strobe`` high;
    the stage counter wraps on ``valid`` so the next operation starts fresh.
    """

    LATENCY = 2

    def elaborate(self, platform):
        m = Module()
        a = Signal.like(self.operands.a)
        b = Signal.like(self.operands.b)
        stage = Signal(range(self.LATENCY + 1))
        m.d.sync += [
            a.eq(self.operands.a),
            b.eq(self.operands.b),
            self.result.z.eq(a * b),
        ]
        with m.If(self.strobe):
            with m.If(stage == self.LATENCY):
                m.d.sync += stage.eq(0)
            with m.Else():
                m.d.sync += stage.eq(stage + 1)
        with m.Else():
            m.d.sync += stage.eq(0)
        m.d.comb += self.valid.eq(self.strobe & (stage == self.LATENCY))
        return m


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


class MultiJunoOsc(wiring.Component):

    """
    N Juno DCOs (Juno port): curved saw, pulse, sub-oscillator and shared noise
    with the Juno mixer, band-limited with 2-point PolyBLEP.

    Bit-exact with ``top.tq_106.osc_model.OscModel`` (see there for the algorithm).
    Pitch per voice in semitones (``PitchToInc``); mixer settings are global:
    ``saw_en``, ``pulse_en``, ``pw_point`` (UQ(0,16) phase of the pulse rising edge),
    ``sub_gain`` and ``noise_gain`` (UQ(0,16)).

    One ``PipelinedMAC`` for 6 multiplies per voice, plus a 16-cycle restoring
    divider used twice per voice (~70 cycles per voice).

    Free-running: sample rate is determined by backpressure on ``self.o``.
    """

    DIV_BITS = 16
    LFSR_TAPS = 0x80200003
    LFSR_SEED = 0xACE1ACE1
    CURVE = 4915        # 0.15 * 2**15
    ONE = 1 << 15

    # Output is 18-bit (SQNative, +-4.0): the full Juno mix (saw + pulse + sub +
    # noise, up to +-2.67) reaches the ladder unclipped, like the analog mixer.
    OUT_SAT = (1 << 17) - 1

    def __init__(self, n, sq=mac.SQNative):
        self.n = n
        self.sq = sq
        super().__init__({
            "voice_pitch": In(data.ArrayLayout(PitchToInc.PitchSQ, n)),
            "saw_en":      In(1),
            "pulse_en":    In(1),
            "pw_point":    In(unsigned(16)),
            "sub_gain":    In(unsigned(16)),
            "noise_gain":  In(unsigned(16)),
            "go":          In(1, init=1),     # hold the next LOAD (start-up: pitches not valid yet)
            "o": Out(stream.Signature(Block(sq))),
        })

    def elaborate(self, platform):
        m = Module()
        N = self.n
        ONE = self.ONE
        W = 20  # internal signed width for 15-bit fixed point audio values

        state_layout = data.StructLayout({
            "phase":  unsigned(32),
            "sub":    unsigned(1),
            "sub_lp": signed(W),
        })
        m.submodules.state_mem = state_mem = Memory(shape=state_layout, depth=N, init=[])
        st_rport = state_mem.read_port()
        st_wport = state_mem.write_port()
        m.d.comb += st_rport.en.eq(1)

        m.submodules.pitch2inc = p2i = PitchToInc()
        m.submodules.macp = mp = PipelinedMAC()

        voice_ix   = Signal(range(N))
        cur_pitch  = Signal(PitchToInc.PitchSQ)
        pitch_wait = Signal(range(PitchToInc.LATENCY + 1))
        m.d.comb += p2i.pitch.eq(cur_pitch)

        phase   = Signal(32)
        sub     = Signal(1)
        sub_lp  = Signal(signed(W))
        inc     = Signal(32)
        t       = Signal(32)

        # shared noise
        lfsr     = Signal(32, init=self.LFSR_SEED)
        noise_lp = Signal(signed(W))

        # PolyBLEP bookkeeping
        w_point   = Signal(32)
        wrap_near = Signal()
        wrap_after = Signal()
        d_wrap    = Signal(32)
        pw_near   = Signal()
        pw_after  = Signal()
        d_pw      = Signal(32)
        c_w       = Signal(signed(W))
        c_p       = Signal(signed(W))

        # restoring divider: q = floor(num * 2**16 / den), num < den
        div_rem = Signal(34)
        div_q   = Signal(self.DIV_BITS)
        div_cnt = Signal(range(self.DIV_BITS + 1))

        # MAC operands (held until valid) and helpers
        mac_a = Signal(mac.SQNative)
        mac_b = Signal(mac.SQNative)
        mac_z = Signal(signed(40))
        m.d.comb += mac_z.eq(mp.result.z.as_value() >> 15)

        p_lin  = Signal(signed(W))
        q_curv = Signal(signed(W))
        ramp   = Signal(signed(W))
        saw    = Signal(signed(W))
        pulse  = Signal(signed(W))
        acc    = Signal(signed(W + 2))
        out    = Signal(signed(18))

        def corr(near, after, c, after_sign):
            """+-c (after_sign for 'after the edge', opposite before), 0 if not near."""
            v = Signal(signed(W))
            with m.If(near):
                with m.If(after):
                    m.d.comb += v.eq(c if after_sign > 0 else -c)
                with m.Else():
                    m.d.comb += v.eq(-c if after_sign > 0 else c)
            return v

        corr_wrap = corr(wrap_near, wrap_after, c_w, +1)   # saw reset / pulse fall
        corr_pw   = corr(pw_near, pw_after, c_p, -1)       # pulse rise

        with m.FSM():

            with m.State('LOAD'):
                m.d.comb += st_rport.addr.eq(voice_ix)
                with m.If(self.go):
                    m.next = 'LATCH'

            with m.State('LATCH'):
                m.d.sync += [
                    phase.eq(st_rport.data.phase),
                    sub.eq(st_rport.data.sub),
                    sub_lp.eq(st_rport.data.sub_lp),
                    pitch_wait.eq(0),
                    w_point.eq(self.pw_point << 16),
                ]
                with m.Switch(voice_ix):
                    for n in range(N):
                        with m.Case(n):
                            m.d.sync += cur_pitch.eq(self.voice_pitch[n])
                with m.If(voice_ix == 0):
                    # shared noise: advance once per frame, one-pole tilt
                    nxt = Signal(32)
                    with m.If(lfsr[0]):
                        m.d.comb += nxt.eq((lfsr >> 1) ^ self.LFSR_TAPS)
                    with m.Else():
                        m.d.comb += nxt.eq(lfsr >> 1)
                    n16 = nxt[16:32].as_signed()
                    m.d.sync += [
                        lfsr.eq(nxt),
                        noise_lp.eq(noise_lp + ((n16 - noise_lp) >> 1)),
                    ]
                m.next = 'PITCH-WAIT'

            with m.State('PITCH-WAIT'):
                m.d.sync += pitch_wait.eq(pitch_wait + 1)
                with m.If(pitch_wait == PitchToInc.LATENCY - 1):
                    m.next = 'ADVANCE'

            with m.State('ADVANCE'):
                t_full = Signal(33)
                t_new = Signal(32)
                m.d.comb += [
                    t_full.eq(phase + p2i.inc),
                    t_new.eq(t_full[:32]),
                ]
                inv_t = Signal(33)
                m.d.comb += inv_t.eq((1 << 32) - t_new)
                m.d.sync += [
                    inc.eq(p2i.inc),
                    t.eq(t_new),
                    phase.eq(t_new),
                    sub.eq(sub ^ t_full[32]),
                    # wrap edge
                    wrap_after.eq(t_new < p2i.inc),
                    wrap_near.eq((t_new < p2i.inc) | (inv_t < p2i.inc)),
                    d_wrap.eq(Mux(t_new < p2i.inc, t_new, inv_t)),
                    # pulse rising edge
                    pw_after.eq(t_new >= w_point),
                    pw_near.eq(Mux(t_new >= w_point,
                                   (t_new - w_point) < p2i.inc,
                                   (w_point - t_new) < p2i.inc)),
                    d_pw.eq(Mux(t_new >= w_point, t_new - w_point, w_point - t_new)),
                ]
                m.next = 'DIV-W-INIT'

            # --- PolyBLEP for the wrap edge ---------------------------------
            with m.State('DIV-W-INIT'):
                m.d.sync += [div_rem.eq(d_wrap), div_q.eq(0), div_cnt.eq(0)]
                m.next = 'DIV-W'

            with m.State('DIV-W'):
                self._div_step(m, div_rem, div_q, div_cnt, inc, 'SQ-W')

            with m.State('SQ-W'):
                om = ((1 << self.DIV_BITS) - div_q) >> 1
                m.d.comb += [mac_a.as_value().eq(om), mac_b.as_value().eq(om)]
                with mp.Multiply(m, a=mac_a, b=mac_b):
                    m.d.sync += c_w.eq(Mux(wrap_near, mac_z, 0))
                    m.next = 'DIV-P-INIT'

            # --- PolyBLEP for the pulse rising edge --------------------------
            with m.State('DIV-P-INIT'):
                m.d.sync += [div_rem.eq(d_pw), div_q.eq(0), div_cnt.eq(0)]
                m.next = 'DIV-P'

            with m.State('DIV-P'):
                self._div_step(m, div_rem, div_q, div_cnt, inc, 'SQ-P')

            with m.State('SQ-P'):
                om = ((1 << self.DIV_BITS) - div_q) >> 1
                m.d.comb += [mac_a.as_value().eq(om), mac_b.as_value().eq(om)]
                with mp.Multiply(m, a=mac_a, b=mac_b):
                    m.d.sync += [
                        c_p.eq(Mux(pw_near, mac_z, 0)),
                        p_lin.eq(t >> 17),
                    ]
                    m.next = 'CURVE-1'

            # --- curved saw: ramp = p + 0.15 p (1 - p) -----------------------
            with m.State('CURVE-1'):
                m.d.comb += [mac_a.as_value().eq(p_lin), mac_b.as_value().eq(ONE - p_lin)]
                with mp.Multiply(m, a=mac_a, b=mac_b):
                    m.d.sync += q_curv.eq(mac_z)
                    m.next = 'CURVE-2'

            with m.State('CURVE-2'):
                m.d.comb += [mac_a.as_value().eq(q_curv), mac_b.as_value().eq(self.CURVE)]
                with mp.Multiply(m, a=mac_a, b=mac_b):
                    m.d.sync += ramp.eq(p_lin + mac_z)
                    m.next = 'SHAPE'

            with m.State('SHAPE'):
                sub_x = Signal(signed(W))
                m.d.comb += sub_x.eq(Mux(sub, ONE - c_w, -ONE + c_w))
                m.d.sync += [
                    saw.eq(2 * ramp - ONE + corr_wrap),
                    pulse.eq(Mux(t >= w_point, ONE, -ONE) + corr_wrap + corr_pw),
                    sub_lp.eq(sub_lp + ((sub_x - sub_lp) >> 1)),
                ]
                m.next = 'MIX-SUB'

            # --- mixer --------------------------------------------------------
            with m.State('MIX-SUB'):
                m.d.comb += [mac_a.as_value().eq(sub_lp),
                             mac_b.as_value().eq(self.sub_gain >> 1)]
                with mp.Multiply(m, a=mac_a, b=mac_b):
                    m.d.sync += acc.eq(
                        Mux(self.saw_en, saw >> 1, 0) +
                        Mux(self.pulse_en, pulse >> 1, 0) +
                        mac_z)
                    m.next = 'MIX-NOISE'

            with m.State('MIX-NOISE'):
                m.d.comb += [mac_a.as_value().eq(noise_lp),
                             mac_b.as_value().eq(self.noise_gain >> 1)]
                with mp.Multiply(m, a=mac_a, b=mac_b):
                    total = acc + mac_z
                    with m.If(total > self.OUT_SAT):
                        m.d.sync += out.eq(self.OUT_SAT)
                    with m.Elif(total < -self.OUT_SAT):
                        m.d.sync += out.eq(-self.OUT_SAT)
                    with m.Else():
                        m.d.sync += out.eq(total)
                    m.next = 'STORE'

            with m.State('STORE'):
                m.d.comb += [
                    st_wport.addr.eq(voice_ix),
                    st_wport.data.phase.eq(phase),
                    st_wport.data.sub.eq(sub),
                    st_wport.data.sub_lp.eq(sub_lp),
                    st_wport.en.eq(1),
                ]
                m.next = 'EMIT'

            with m.State('EMIT'):
                m.d.comb += [
                    self.o.valid.eq(1),
                    self.o.payload.sample.as_value().eq(out),
                    self.o.payload.first.eq(voice_ix == 0),
                ]
                with m.If(self.o.ready):
                    with m.If(voice_ix == N - 1):
                        m.d.sync += voice_ix.eq(0)
                    with m.Else():
                        m.d.sync += voice_ix.eq(voice_ix + 1)
                    m.next = 'LOAD'

        return m

    def _div_step(self, m, rem, q, cnt, den, next_state):
        """One iteration of the restoring divider per cycle."""
        shifted = Signal(34, name=f"div_shift_{next_state.lower().replace('-', '_')}")
        m.d.comb += shifted.eq(rem << 1)
        with m.If(shifted >= den):
            m.d.sync += [rem.eq(shifted - den), q.eq((q << 1) | 1)]
        with m.Else():
            m.d.sync += [rem.eq(shifted), q.eq(q << 1)]
        m.d.sync += cnt.eq(cnt + 1)
        with m.If(cnt == self.DIV_BITS - 1):
            m.next = next_state

