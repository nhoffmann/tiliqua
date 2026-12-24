# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Internal carrier (PLAN.md "Internal carrier (simple)"): paraphonic,
``N_VOICES`` = 6 oscillators (4 until 2026-12-10) (saw / pulse / sub / noise) gated on / off per
voice and summed. No filters or envelopes: the vocoder imposes the voice's
envelope.

Simplified 2026-12-10 (user, by ear: the Juno curve and the PolyBLEP
anti-aliasing made no audible difference through the vocoder): plain,
non-band-limited waveforms instead of the TQ-106 ``MultiJunoOsc`` (curved saw,
PolyBLEP with a restoring divider), to free LUTs / multipliers.

Per audio frame (one ``tick``), for each voice ``v`` in order:

1. Pitch ``note[v] + transpose`` semitones plus ``fine``, ``bend`` and the
   voice's share of ``spread`` (``pitch_raw``: voices fan out by -2.5 / -1.5 /
   -0.5 / +0.5 / +1.5 / +2.5 ``spread``) -> phase increment (``PitchToInc``, in tune to
   < 0.1 cent). Oscillators run while gated off, so phases stay continuous.
2. Voice 0 first advances the shared noise: 32-bit Galois LFSR, top 16 bits,
   one-pole low-pass ``nlp += (n - nlp) >> 1``.
3. ``t = phase + inc`` (wraps at 2**32; the sub flip-flop toggles on the wrap).
   ``saw = 2 (t >> 17) - 1.0``, ``pulse = t >= pw_point << 16 ? 1.0 : -1.0``,
   sub = +-1.0 square one octave down through ``slp += (sub - slp) >> 1``.
4. Voice sample ``s = sat18(saw / 2 [saw_en] + pulse / 2 [pulse_en]
   + (slp * (sub_gain >> 1)) >> 15 + (nlp * (noise_gain >> 1)) >> 15)``.
5. Gate fade: ``amp`` moves ``RAMP_STEP`` per frame toward 1.0 (gate on) or
   0 (gate off): 128 frames = 2.7 ms, no clicks. ``s = (s * amp) >> 15``.
6. Even level: ``acc += (s * g) >> 15``, ``g = EVEN_LUT[note + transpose]``
   (clamped to 0 .. 127; without fine / spread / bend, so they never step it)
   with ``even``, else 1.0 (exact). A saw of constant amplitude is ~6 dB
   louder through the vocoder at C4 .. C5 than at C2 (measured,
   ``explore_level.py``); the table only cuts, so low chords keep their
   headroom, and the firmware makes up the level in the vocoder.

Output ``y = clamp((acc * level) >> 15)``; ``level`` Q15 (default 0.25: a
four-voice saw chord peaks around -6 dBFS, six voices about 3 dB hotter).

Voice allocation from MIDI (note / gate per voice) is not part of this block
(``midi_in.py`` / ``tracker.py`` feed ``notes`` / ``gates`` / ``bend``).

``CarrierModel`` is the bit-exact Python reference, ``Carrier`` the block (one
shared multiplier), ``Carrier4`` the 4-lane render
wrapper (out0 = carrier, one sample per input frame; parameters ``notes[v]`` /
``gates[v]`` via ``block_render --param``).
"""

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

from top.tq_vx.osc import PitchToInc

N_VOICES = 6
ONE = 1 << 15
RAMP_STEP = 256         # 128 frames from 0 to 1.0 (2.7 ms)
LO, HI = -(1 << 15), (1 << 15) - 1
OUT_SAT = (1 << 17) - 1  # voice sample: 18-bit (the full mix peaks at +-2.5)
LFSR_TAPS = 0x80200003   # 32-bit maximal-length Galois LFSR
LFSR_SEED = 0xACE1ACE1

DEFAULTS = dict(transpose=0, fine=0, spread=0, level=1 << 13, saw_en=1, pulse_en=0, pw_point=1 << 15,
                sub_gain=0, noise_gain=0, even=1)
# Even level (dB at every 6th note from C1): smoothed measurement of
# explore_level.py over the spoken corpus, relative to C2
EVEN_DB = {24: 0.0, 30: 0.0, 36: 0.0, 42: -1.5, 48: -3.0, 54: -4.5, 60: -5.9, 66: -7.4,
           72: -8.1, 78: -6.8, 84: -4.6, 90: -1.3, 96: 0.0}
EVEN_LUT = [round(ONE * 10 ** (np.interp(n, list(EVEN_DB), list(EVEN_DB.values())) / 20))
            for n in range(128)]
OSC_CFG = ("saw_en", "pulse_en", "pw_point", "sub_gain", "noise_gain")


PITCH_MAX = 128 * 1024 - 1


def pitch_raw(note, transpose, fine=0, spread=0, v=0, bend=0):
    """Pitch of voice ``v`` in 1/1024 semitones, clamped to 0 .. 127.999:
    ``(note + transpose) * 1024 + fine + bend + ((2 v - (N_VOICES - 1)) * spread >> 1)`` -
    the six voices fan out by -2.5 .. +2.5 ``spread`` in steps of 1; ``bend``
    (MIDI pitch bend x range, 1/1024 semitones) comes from the voice tracker."""
    raw = (note + transpose) * 1024 + fine + bend + (((2 * v - (N_VOICES - 1)) * spread) >> 1)
    return min(max(raw, 0), PITCH_MAX)


def _s16(x):
    x &= 0xFFFF
    return x - 0x10000 if x & 0x8000 else x


class CarrierModel:

    def __init__(self, n=N_VOICES):
        self.n = n
        self.phase = [0] * n
        self.sub = [0] * n
        self.slp = [0] * n
        self.amp = [0] * n
        self.lfsr = LFSR_SEED
        self.nlp = 0

    def voice(self, v, inc, saw_en, pulse_en, pw_point, sub_gain, noise_gain):
        if v == 0:
            self.lfsr = (self.lfsr >> 1) ^ (LFSR_TAPS if self.lfsr & 1 else 0)
            self.nlp += (_s16(self.lfsr >> 16) - self.nlp) >> 1
        t_full = self.phase[v] + inc
        t = t_full & 0xFFFFFFFF
        self.phase[v] = t
        if t_full >> 32:
            self.sub[v] ^= 1
        self.slp[v] += ((ONE if self.sub[v] else -ONE) - self.slp[v]) >> 1
        acc = 0
        if saw_en:
            acc += (2 * (t >> 17) - ONE) >> 1
        if pulse_en:
            acc += (ONE if t >= (pw_point << 16) else -ONE) >> 1
        acc += (self.slp[v] * (sub_gain >> 1)) >> 15
        acc += (self.nlp * (noise_gain >> 1)) >> 15
        return max(-OUT_SAT, min(OUT_SAT, acc))

    def frame(self, notes, gates, bend=0, **params):
        p = dict(DEFAULTS, **params)
        cfg = {k: p[k] for k in OSC_CFG}
        acc = 0
        for v in range(self.n):
            pr = pitch_raw(notes[v], p["transpose"], p["fine"], p["spread"], v, bend)
            s = self.voice(v, PitchToInc.model(pr), **cfg)
            if gates[v]:
                self.amp[v] = min(self.amp[v] + RAMP_STEP, ONE)
            else:
                self.amp[v] = max(self.amp[v] - RAMP_STEP, 0)
            g = EVEN_LUT[min(max(notes[v] + p["transpose"], 0), 127)] if p["even"] else ONE
            acc += (((s * self.amp[v]) >> 15) * g) >> 15
        return min(max((acc * p["level"]) >> 15, LO), HI)


def carrier_model(n_frames, notes, gates, **params):
    """Static notes / gates (lists of N_VOICES), or callables frame -> list."""
    m = CarrierModel()
    out = np.zeros(n_frames, dtype=np.int64)
    for k in range(n_frames):
        out[k] = m.frame(notes(k) if callable(notes) else notes,
                         gates(k) if callable(gates) else gates, **params)
    return out


class Carrier(wiring.Component):
    """Paraphonic carrier; one output sample per ``tick``. Per-voice ``notes``
    (MIDI note numbers) and ``gates`` are signal lists (written by the voice
    tracker in the integration)."""

    tick: In(stream.Signature(unsigned(1)))
    o: Out(stream.Signature(ASQ))

    transpose: In(signed(8), init=DEFAULTS["transpose"])
    fine: In(signed(11), init=DEFAULTS["fine"])          # 1/1024 semitone, +-1 semitone
    spread: In(unsigned(14), init=DEFAULTS["spread"])    # 1/1024 semitone, up to 16 (outer voices +-40)
    level: In(unsigned(16), init=DEFAULTS["level"])
    saw_en: In(1, init=DEFAULTS["saw_en"])
    pulse_en: In(1, init=DEFAULTS["pulse_en"])
    pw_point: In(unsigned(16), init=DEFAULTS["pw_point"])
    sub_gain: In(unsigned(16), init=DEFAULTS["sub_gain"])
    noise_gain: In(unsigned(16), init=DEFAULTS["noise_gain"])
    even: In(1, init=DEFAULTS["even"])                   # per-note level correction

    def __init__(self, n=N_VOICES):
        self.n = n
        self.notes = [Signal(unsigned(7), init=60, name=f"note{v}") for v in range(n)]
        self.bend = Signal(signed(16), name="bend")        # 1/1024 semitones (+-32)
        self.gates = [Signal(name=f"gate{v}") for v in range(n)]
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        n = self.n

        m.submodules.p2i = p2i = PitchToInc()
        # voice pitches: one shared adder / clamp, one voice per clock (round
        # robin, two pipeline steps for timing); a pitch follows its note /
        # parameters within n + 1 clocks
        pv = Signal(range(n))
        pv_d = Signal(range(n))
        m.d.sync += [pv.eq(Mux(pv == n - 1, 0, pv + 1)), pv_d.eq(pv)]
        # start-up: no frame before every voice's pitch went through the pipeline
        settle = Signal(range(n + 3))
        with m.If(settle != n + 2):
            m.d.sync += settle.eq(settle + 1)
        settled = Signal()
        m.d.comb += settled.eq(settle == n + 2)
        spread_t = Signal(signed(18))
        m.d.comb += spread_t.eq(Array(Const(2 * v - (n - 1), signed(4)) * self.spread
                                      for v in range(n))[pv] >> 1)
        base = Signal(signed(22))                          # step 1: note + parameters, spread term
        spread_r = Signal(signed(18))
        m.d.sync += [base.eq((Array(self.notes)[pv] + self.transpose) * 1024 + self.fine + self.bend),
                     spread_r.eq(spread_t)]
        raw = Signal(signed(22))                           # step 2: sum, clamp, store
        m.d.comb += raw.eq(base + spread_r)
        pitch_c = Signal(unsigned(17))
        m.d.comb += pitch_c.eq(Mux(raw < 0, 0, Mux(raw > PITCH_MAX, PITCH_MAX, raw)))
        pitches = [Signal(unsigned(17), name=f"pitch{v}",
                          init=pitch_raw(60, DEFAULTS["transpose"], DEFAULTS["fine"],
                                         DEFAULTS["spread"], v)) for v in range(n)]
        for v in range(n):
            with m.If(pv_d == v):
                m.d.sync += pitches[v].eq(pitch_c)

        # per-voice state
        idx = Signal(range(n))
        phase = Array(Signal(32, name=f"phase{v}") for v in range(n))
        sub = Array(Signal(name=f"sub{v}") for v in range(n))
        slp = Array(Signal(signed(18), name=f"slp{v}") for v in range(n))
        amps = Array(Signal(unsigned(16), name=f"amp{v}") for v in range(n))
        lfsr = Signal(32, init=LFSR_SEED)
        nlp = Signal(signed(18))
        m.d.comb += p2i.pitch.as_value().eq(Array(pitches)[idx])

        # even level: gain of the current voice's note (settled long before EVN)
        m.submodules.even_rom = even_rom = Memory(shape=unsigned(16), depth=128, init=EVEN_LUT)
        erd = even_rom.read_port()
        semi = Signal(signed(10))
        semi_c = Signal(unsigned(7))
        m.d.comb += semi.eq(Array(self.notes)[idx] + self.transpose)
        m.d.sync += semi_c.eq(Mux(semi < 0, 0, Mux(semi > 127, 127, semi)))
        m.d.comb += [erd.addr.eq(semi_c), erd.en.eq(1)]

        # step 3 (comb on the increment, consumed in ADV)
        t_full = Signal(33)
        t_new = Signal(32)
        m.d.comb += [t_full.eq(phase[idx] + p2i.inc), t_new.eq(t_full[:32])]
        sub_new = Signal()
        m.d.comb += sub_new.eq(sub[idx] ^ t_full[32])
        slp_new = Signal(signed(18))
        m.d.comb += slp_new.eq(slp[idx] + ((Mux(sub_new, ONE, -ONE) - slp[idx]) >> 1))
        saw = Signal(signed(17))
        pulse = Signal(signed(17))
        m.d.comb += [saw.eq((t_new >> 17) * 2 - ONE),
                     pulse.eq(Mux(t_new >= (self.pw_point << 16), ONE, -ONE))]
        nxt = Signal(32)
        m.d.comb += nxt.eq(Mux(lfsr[0], (lfsr >> 1) ^ LFSR_TAPS, lfsr >> 1))

        # gate fade
        amp_new = Signal(unsigned(16))
        amp_cur = Signal(unsigned(16))
        m.d.comb += amp_cur.eq(amps[idx])
        with m.If(Array(self.gates)[idx]):
            m.d.comb += amp_new.eq(Mux(amp_cur >= ONE - RAMP_STEP, ONE, amp_cur + RAMP_STEP))
        with m.Else():
            m.d.comb += amp_new.eq(Mux(amp_cur <= RAMP_STEP, 0, amp_cur - RAMP_STEP))

        # shared multiplier: operands latched, product registered (3 clocks per multiply)
        a_r = Signal(signed(24))
        b_r = Signal(signed(18))
        p_r = Signal(signed(42))
        m.d.sync += p_r.eq(a_r * b_r)
        ps = Signal(signed(27))
        m.d.comb += ps.eq(p_r >> 15)

        vs = Signal(signed(21))                            # voice sample accumulator
        vsat = Signal(signed(18))
        m.d.comb += vsat.eq(Mux(vs > OUT_SAT, OUT_SAT, Mux(vs < -OUT_SAT, -OUT_SAT, vs)))
        acc = Signal(signed(24))
        last = Signal()

        def mul(name, a, b, consume, nxt_state):
            with m.State(f"{name}_L"):
                m.d.sync += [a_r.eq(a), b_r.eq(b)]
                m.next = f"{name}_M"
            with m.State(f"{name}_M"):
                m.next = f"{name}_C"
            with m.State(f"{name}_C"):
                consume()
                if callable(nxt_state):
                    nxt_state()
                else:
                    m.next = nxt_state

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.tick.ready.eq(settled)
                with m.If(self.tick.valid & settled):
                    m.d.sync += [acc.eq(0), idx.eq(0)]
                    m.next = "W0"
            # PitchToInc: the voice's increment is valid LATENCY clocks after idx changed
            for k in range(PitchToInc.LATENCY):
                with m.State(f"W{k}"):
                    m.next = f"W{k + 1}" if k + 1 < PitchToInc.LATENCY else "ADV"
            with m.State("ADV"):
                m.d.sync += [
                    phase[idx].eq(t_new), sub[idx].eq(sub_new), slp[idx].eq(slp_new),
                    vs.eq(Mux(self.saw_en, saw >> 1, 0) + Mux(self.pulse_en, pulse >> 1, 0)),
                    amps[idx].eq(amp_new), last.eq(idx == n - 1),
                ]
                with m.If(idx == 0):
                    m.d.sync += [lfsr.eq(nxt), nlp.eq(nlp + ((nxt[16:].as_signed() - nlp) >> 1))]
                m.next = "SUB_L"
            mul("SUB", slp[idx], self.sub_gain >> 1, lambda: m.d.sync.__iadd__(vs.eq(vs + ps)), "NOI_L")
            mul("NOI", nlp, self.noise_gain >> 1, lambda: m.d.sync.__iadd__(vs.eq(vs + ps)), "AMP_L")

            def next_voice():
                with m.If(last):
                    m.next = "LVL_L"
                with m.Else():
                    m.d.sync += idx.eq(idx + 1)
                    m.next = "W0"
            mul("AMP", vsat, amps[idx], lambda: None, "EVN_L")
            mul("EVN", ps, Mux(self.even, erd.data, ONE),
                lambda: m.d.sync.__iadd__(acc.eq(acc + ps)), next_voice)
            out = Signal(signed(27))
            mul("LVL", acc, self.level, lambda: m.d.sync.__iadd__(out.eq(ps)), "OUT")
            with m.State("OUT"):
                m.d.comb += self.o.valid.eq(1)
                m.d.comb += self.o.payload.as_value().eq(Mux(out > HI, HI, Mux(out < LO, LO, out)))
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m


class Carrier4(wiring.Component):
    """4-lane render wrapper: each input frame ticks the carrier, out0 = carrier."""

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    transpose: In(signed(8), init=DEFAULTS["transpose"])
    fine: In(signed(11), init=DEFAULTS["fine"])          # 1/1024 semitone, +-1 semitone
    spread: In(unsigned(14), init=DEFAULTS["spread"])    # 1/1024 semitone, up to 16 (outer voices +-40)
    level: In(unsigned(16), init=DEFAULTS["level"])
    saw_en: In(1, init=DEFAULTS["saw_en"])
    pulse_en: In(1, init=DEFAULTS["pulse_en"])
    pw_point: In(unsigned(16), init=DEFAULTS["pw_point"])
    sub_gain: In(unsigned(16), init=DEFAULTS["sub_gain"])
    noise_gain: In(unsigned(16), init=DEFAULTS["noise_gain"])
    even: In(1, init=DEFAULTS["even"])                   # per-note level correction

    def __init__(self):
        super().__init__()
        self.notes = [Signal(unsigned(7), init=60, name=f"w_note{v}") for v in range(N_VOICES)]
        self.gates = [Signal(name=f"w_gate{v}") for v in range(N_VOICES)]

    def elaborate(self, platform):
        m = Module()
        m.submodules.carrier = c = Carrier()
        for k in DEFAULTS:
            m.d.comb += getattr(c, k).eq(getattr(self, k))
        for v in range(N_VOICES):
            m.d.comb += [c.notes[v].eq(self.notes[v]), c.gates[v].eq(self.gates[v])]
        m.d.comb += [
            c.tick.valid.eq(self.i.valid),
            self.i.ready.eq(c.tick.ready),
            self.o.valid.eq(c.o.valid),
            c.o.ready.eq(self.o.ready),
            self.o.payload.as_value().eq(c.o.payload.as_value()),
        ]
        return m
