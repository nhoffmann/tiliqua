# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Internal carrier (PLAN.md "Internal carrier (simple)", phase 2): paraphonic,
``N_VOICES`` = 4 oscillators (band-limited saw / pulse / sub / noise, the
TQ-106 ``MultiJunoOsc`` copied into ``osc.py``) gated on / off per voice and
summed. No filters or envelopes: the vocoder imposes the voice's envelope.

Per audio frame (one ``tick``), for each voice ``v`` in order:

1. Oscillator sample ``s`` (``OscModel.voice``), pitch ``note[v] + transpose``
   semitones plus ``fine`` and the voice's share of ``spread`` (``pitch_raw``:
   voices fan out by -1.5 / -0.5 / +0.5 / +1.5 ``spread``: chorus thickness
   to wide clusters) (``PitchToInc``, in tune to < 0.1 cent). Oscillators run while
   gated off, so phases stay continuous.
2. Gate fade: ``amp`` moves ``RAMP_STEP`` per frame toward 1.0 (gate on) or
   0 (gate off): 128 frames = 2.7 ms, no clicks.
3. ``acc += (s * amp) >> 15``

Output ``y = clamp((acc * level) >> 15)``; ``level`` Q15 (default 0.25: a
four-voice saw chord peaks around -6 dBFS; saw + pulse + sub mixes need less).

Voice allocation from MIDI (note / gate per voice) is not part of this block:
the TQ-106 voice tracker feeds ``notes`` / ``gates`` in the integration
(phase 4). Pitch changes take effect within one frame (the oscillators
compute ahead); gate changes on the next tick exactly.

``CarrierModel`` is the bit-exact Python reference, ``Carrier`` the block,
``Carrier4`` the 4-lane render wrapper (out0 = carrier, one sample per input
frame; parameters ``notes[v]`` / ``gates[v]`` via ``block_render --param``).
"""

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

from top.tq_vx.osc import MultiJunoOsc, PitchToInc
from top.tq_vx.osc_model import OscModel

N_VOICES = 4
ONE = 1 << 15
RAMP_STEP = 256         # 128 frames from 0 to 1.0 (2.7 ms)
LO, HI = -(1 << 15), (1 << 15) - 1

DEFAULTS = dict(transpose=0, fine=0, spread=0, level=1 << 13, saw_en=1, pulse_en=0, pw_point=1 << 15,
                sub_gain=0, noise_gain=0)
OSC_CFG = ("saw_en", "pulse_en", "pw_point", "sub_gain", "noise_gain")


PITCH_MAX = 128 * 1024 - 1


def pitch_raw(note, transpose, fine=0, spread=0, v=0, bend=0):
    """Pitch of voice ``v`` in 1/1024 semitones, clamped to 0 .. 127.999:
    ``(note + transpose) * 1024 + fine + bend + ((2 v - 3) * spread >> 1)`` -
    the four voices fan out by -1.5 / -0.5 / +0.5 / +1.5 ``spread``; ``bend``
    (MIDI pitch bend x range, 1/1024 semitones) comes from the voice tracker."""
    raw = (note + transpose) * 1024 + fine + bend + (((2 * v - 3) * spread) >> 1)
    return min(max(raw, 0), PITCH_MAX)


class CarrierModel:

    def __init__(self, n=N_VOICES):
        self.n = n
        self.osc = OscModel(n)
        self.amp = [0] * n

    def frame(self, notes, gates, bend=0, **params):
        p = dict(DEFAULTS, **params)
        cfg = {k: p[k] for k in OSC_CFG}
        acc = 0
        for v in range(self.n):
            pr = pitch_raw(notes[v], p["transpose"], p["fine"], p["spread"], v, bend)
            s = self.osc.voice(v, PitchToInc.model(pr), **cfg)
            if gates[v]:
                self.amp[v] = min(self.amp[v] + RAMP_STEP, ONE)
            else:
                self.amp[v] = max(self.amp[v] - RAMP_STEP, 0)
            acc += (s * self.amp[v]) >> 15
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
    spread: In(unsigned(14), init=DEFAULTS["spread"])    # 1/1024 semitone, up to 16 (outer voices +-24)
    level: In(unsigned(16), init=DEFAULTS["level"])
    saw_en: In(1, init=DEFAULTS["saw_en"])
    pulse_en: In(1, init=DEFAULTS["pulse_en"])
    pw_point: In(unsigned(16), init=DEFAULTS["pw_point"])
    sub_gain: In(unsigned(16), init=DEFAULTS["sub_gain"])
    noise_gain: In(unsigned(16), init=DEFAULTS["noise_gain"])

    def __init__(self, n=N_VOICES):
        self.n = n
        self.notes = [Signal(unsigned(7), init=60, name=f"note{v}") for v in range(n)]
        self.bend = Signal(signed(16), name="bend")        # 1/1024 semitones (+-32)
        self.gates = [Signal(name=f"gate{v}") for v in range(n)]
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        n = self.n

        m.submodules.osc = osc = MultiJunoOsc(n=n)
        for k in OSC_CFG:
            m.d.comb += getattr(osc, k).eq(getattr(self, k))
        # voice pitches: one shared adder / clamp, one voice per clock (round
        # robin, two pipeline steps for timing); a pitch follows its note /
        # parameters within n + 1 clocks
        pv = Signal(range(n))
        pv_d = Signal(range(n))
        m.d.sync += [pv.eq(pv + 1), pv_d.eq(pv)]
        # start-up: the oscillator waits until every voice's pitch went through the pipeline
        settle = Signal(range(n + 3))
        with m.If(settle != n + 2):
            m.d.sync += settle.eq(settle + 1)
        m.d.comb += osc.go.eq(settle == n + 2)
        spread_t = Signal(signed(18))
        m.d.comb += spread_t.eq(Array(Const(2 * v - 3, signed(3)) * self.spread
                                      for v in range(n))[pv] >> 1)
        base = Signal(signed(22))                          # step 1: note + parameters, spread term
        spread_r = Signal(signed(18))
        m.d.sync += [base.eq((Array(self.notes)[pv] + self.transpose) * 1024 + self.fine + self.bend),
                     spread_r.eq(spread_t)]
        raw = Signal(signed(22))                           # step 2: sum, clamp, store
        m.d.comb += raw.eq(base + spread_r)
        pitch_c = Signal(unsigned(17))
        m.d.comb += pitch_c.eq(Mux(raw < 0, 0, Mux(raw > PITCH_MAX, PITCH_MAX, raw)))
        for v in range(n):
            pitch = Signal(unsigned(17), name=f"pitch{v}",
                           init=pitch_raw(60, DEFAULTS["transpose"], DEFAULTS["fine"],
                                          DEFAULTS["spread"], v))
            with m.If(pv_d == v):
                m.d.sync += pitch.eq(pitch_c)
            m.d.comb += osc.voice_pitch[v].as_value().eq(pitch)

        amps = [Signal(unsigned(16), name=f"amp{v}") for v in range(n)]
        idx = Signal(range(n))
        amp_cur = Signal(unsigned(16))
        gate_cur = Signal()
        m.d.comb += [amp_cur.eq(Array(amps)[idx]), gate_cur.eq(Array(self.gates)[idx])]
        amp_new = Signal(unsigned(16))
        with m.If(gate_cur):
            m.d.comb += amp_new.eq(Mux(amp_cur >= ONE - RAMP_STEP, ONE, amp_cur + RAMP_STEP))
        with m.Else():
            m.d.comb += amp_new.eq(Mux(amp_cur <= RAMP_STEP, 0, amp_cur - RAMP_STEP))

        sample = Signal(signed(18))
        m.d.comb += sample.eq(osc.o.payload.sample.as_value())
        # registered operands / products (timing): voice term, then output level
        smp_r = Signal(signed(18))
        amp_r = Signal(unsigned(16))
        term_p = Signal(signed(35))
        acc = Signal(signed(22))
        last = Signal()

        prod = Signal(signed(40))
        scaled = Signal(signed(25))
        m.d.comb += scaled.eq(prod >> 15)

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.tick.ready.eq(1)
                with m.If(self.tick.valid):
                    m.d.sync += [acc.eq(0), idx.eq(0)]
                    m.next = "ACC"
            with m.State("ACC"):
                m.d.comb += osc.o.ready.eq(1)
                with m.If(osc.o.valid):
                    m.d.sync += [smp_r.eq(sample), amp_r.eq(amp_new), idx.eq(idx + 1),
                                 last.eq(idx == n - 1)]
                    with m.Switch(idx):
                        for v in range(n):
                            with m.Case(v):
                                m.d.sync += amps[v].eq(amp_new)
                    m.next = "ACC_M"
            with m.State("ACC_M"):
                m.d.sync += term_p.eq(smp_r * amp_r)
                m.next = "ACC_C"
            with m.State("ACC_C"):
                m.d.sync += acc.eq(acc + (term_p >> 15))
                with m.If(last):
                    m.next = "OUT_M"
                with m.Else():
                    m.next = "ACC"
            with m.State("OUT_M"):
                m.d.sync += prod.eq(acc * self.level)
                m.next = "OUT"
            with m.State("OUT"):
                m.d.comb += self.o.valid.eq(1)
                with m.If(scaled > HI):
                    m.d.comb += self.o.payload.as_value().eq(HI)
                with m.Elif(scaled < LO):
                    m.d.comb += self.o.payload.as_value().eq(LO)
                with m.Else():
                    m.d.comb += self.o.payload.as_value().eq(scaled)
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m


class Carrier4(wiring.Component):
    """4-lane render wrapper: each input frame ticks the carrier, out0 = carrier."""

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    transpose: In(signed(8), init=DEFAULTS["transpose"])
    fine: In(signed(11), init=DEFAULTS["fine"])          # 1/1024 semitone, +-1 semitone
    spread: In(unsigned(14), init=DEFAULTS["spread"])    # 1/1024 semitone, up to 16 (outer voices +-24)
    level: In(unsigned(16), init=DEFAULTS["level"])
    saw_en: In(1, init=DEFAULTS["saw_en"])
    pulse_en: In(1, init=DEFAULTS["pulse_en"])
    pw_point: In(unsigned(16), init=DEFAULTS["pw_point"])
    sub_gain: In(unsigned(16), init=DEFAULTS["sub_gain"])
    noise_gain: In(unsigned(16), init=DEFAULTS["noise_gain"])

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
