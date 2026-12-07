# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-Jimbo filter CV (step 3): one external filter for all voices, so the filter is
paraphonic: one global filter envelope and one CV output for the filter cutoff.

``FilterEnv``: one Juno-style ADSR (TQ-106's ``MultiADSR`` with n = 1, same curves as
the voice envelope, own A / D / S / R) and its trigger logic:

- gate = any voice gate high;
- ``legato`` = 0 (retrig): every new note (rising edge of any voice gate, including a
  stolen voice) pulls the envelope gate low for at least one envelope sample, so the
  envelope restarts its attack from the current level (Juno-style, no reset to 0);
- ``legato`` = 1: only the first note after all keys are up triggers it.

The envelope runs one sample per audio frame (``tick``).

``FilterCv``: the cutoff CV, in normalized octaves ``c`` (32768 = 10 octaves, as the
TQ-106 cutoff path), then scaled to volts:

    c   = base + (env * env_amt) >> 16 + lfo + cv_in * 0.8203
    out = clamp16((clamp18(c) * gain) >> 14)            ASQ raw, 4000 counts = 1 V

- ``base`` (firmware): cutoff knob (linear, centre = 0 V) + keyboard tracking (last
  note) + bend / mod wheel, normalized octaves.
- ``env_amt``: bipolar, full envelope x amount 1.0 = 10 octaves.
- ``lfo``: ``JunoLfo.cutoff_mod`` (normalized octaves).
- ``cv_in``: ASQ raw from the CV router (1 V/oct at amount 1.0): x 0.8203 = 3281
  counts per volt ~ 3276.8 per octave, the TQ-106 ladder's ``cv_scaled``.
- ``gain``: Q2.14 volts per normalized unit, firmware ``scale * 20000`` (1 V/oct:
  32768 raw = 10 octaves -> 40000 counts = 10 V, so 40000 / 32768 * 16384 = 20000).

Pipelined, 4 clocks; updates continuously (the env holds between samples).
"""

from amaranth import *
from amaranth.lib import data, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

try:
    from juno_voice import MultiADSR, clamp_bits
except ImportError:
    from top.tq_106.juno_voice import MultiADSR, clamp_bits

GAIN_1V_OCT = 20000
RETRIG_SAMPLES = 2      # envelope samples the gate is held low on a retrigger


def cv_scaled(cv):
    return cv - (cv >> 3) - (cv >> 4) + (cv >> 7)


def fcv_model(base, env, env_amt, lfo, cv_in, gain):
    """Bit-exact model of ``FilterCv`` (all raw integers)."""
    c = base + ((env * env_amt) >> 16) + lfo + cv_scaled(cv_in)
    c = max(-(1 << 17), min((1 << 17) - 1, c))
    return max(-(1 << 15), min((1 << 15) - 1, (c * gain) >> 14))


class FilterGate(wiring.Component):

    """Envelope gate from the voice gates. ``sample``: one envelope sample was taken
    (handshake on the ADSR output)."""

    def __init__(self, n):
        self.n = n
        super().__init__({
            "voice_gates": In(data.ArrayLayout(unsigned(1), n)),
            "legato":      In(1),
            "sample":      In(1),
            "gate":        Out(1),
        })

    def elaborate(self, platform):
        m = Module()
        gates = Cat(*[self.voice_gates[i] for i in range(self.n)])
        prev = Signal(self.n)
        hold = Signal(range(RETRIG_SAMPLES + 1))
        m.d.sync += prev.eq(gates)
        any_gate = gates.any()
        new_note = (gates & ~prev).any()
        # retrig: a new note while another key is held (or the envelope still runs
        # with this gate) pulls the gate low for RETRIG_SAMPLES envelope samples; the
        # first sample may already have been computed with the gate high.
        with m.If(new_note & ~self.legato & prev.any()):
            m.d.sync += hold.eq(RETRIG_SAMPLES)
        with m.Elif(self.sample & (hold != 0)):
            m.d.sync += hold.eq(hold - 1)
        m.d.comb += self.gate.eq(any_gate & (hold == 0))
        return m


class FilterEnv(wiring.Component):

    def __init__(self, n):
        self.n = n
        super().__init__({
            "tick":          In(1),          # one per audio frame
            "voice_gates":   In(data.ArrayLayout(unsigned(1), n)),
            "legato":        In(1),
            "attack_rate":   In(unsigned(32)),
            "decay_rate":    In(unsigned(17)),
            "sustain_level": In(MultiADSR.EnvUQ),
            "release_rate":  In(unsigned(17)),
            "env":           Out(unsigned(16)),
        })

    def elaborate(self, platform):
        m = Module()
        m.submodules.gate = gate = FilterGate(self.n)
        m.submodules.adsr = adsr = MultiADSR(n=1)
        want = Signal()
        take = Signal()
        m.d.comb += [
            take.eq(adsr.o.valid & adsr.o.ready),
            adsr.o.ready.eq(want),
            gate.voice_gates.eq(self.voice_gates),
            gate.legato.eq(self.legato),
            gate.sample.eq(take),
            adsr.voice_gates[0].eq(gate.gate),
            adsr.voice_velocity[0].as_value().eq(0xFFFF),
            adsr.attack_rate.eq(self.attack_rate),
            adsr.decay_rate.eq(self.decay_rate),
            adsr.sustain_level.eq(self.sustain_level),
            adsr.release_rate.eq(self.release_rate),
        ]
        with m.If(take):
            m.d.sync += [want.eq(self.tick), self.env.eq(adsr.o.payload.sample.as_value())]
        with m.Elif(self.tick):
            m.d.sync += want.eq(1)
        return m


class FilterCv(wiring.Component):

    def __init__(self):
        super().__init__({
            "base":    In(signed(16)),
            "env":     In(unsigned(16)),
            "env_amt": In(signed(16)),
            "lfo":     In(signed(16)),
            "cv_in":   In(signed(16)),
            "gain":    In(signed(16)),
            "out":     Out(ASQ),
        })

    def elaborate(self, platform):
        m = Module()
        env_t = Signal(signed(33))
        sum0 = Signal(signed(19))
        c = Signal(signed(20))
        prod = Signal(signed(36))
        cv = self.cv_in
        m.d.sync += [
            env_t.eq(self.env * self.env_amt),
            sum0.eq(self.base + self.lfo + (cv - (cv >> 3) - (cv >> 4) + (cv >> 7))),
            c.eq(sum0 + (env_t >> 16)),
            prod.eq(clamp_bits(m, c, 18) * self.gain),
            self.out.as_value().eq(clamp_bits(m, prod >> 14, 16)),
        ]
        return m
