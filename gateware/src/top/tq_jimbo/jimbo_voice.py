# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-Jimbo voice engine: TQ-106's ``JunoVoice`` without the ladder filter (filtering is done
externally). Oscillator, ADSR and mixer are TQ-106's blocks, imported from ``top/tq_106``.

    .. code-block:: text

        MultiJunoOsc ───────┐
                            ├── BlockMerge ──> MultiVca (DC block, VCA) ──> VoiceMixer
        MultiADSR ──────────┘

The whole path stays 18 bit (``mac.SQNative``, +-4) up to the mono sum.
"""

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ, mac
from tiliqua.dsp.block import Block, BlockMerge

# top.py runs as a script (bare sibling imports, top/tq_106 on the path); tests import
# the package.
try:
    from juno_voice import MultiADSR, MultiJunoOsc, PitchToInc, VoiceMixer, clamp_bits
    import vca_model as VM
except ImportError:
    from top.tq_106.juno_voice import MultiADSR, MultiJunoOsc, PitchToInc, VoiceMixer, clamp_bits
    from top.tq_jimbo import vca_model as VM


class MultiVca(wiring.Component):

    """
    N voices: DC block, VCA (envelope, or gate x velocity in VCA Gate mode). The tail of
    TQ-106's ``MultiLadder`` without the filter. Bit-exact with ``vca_model.VcaModel``.
    One 18 x 18 multiply per voice.
    """

    def __init__(self, n, env_uq=MultiADSR.EnvUQ):
        self.n = n
        super().__init__({
            "i": In(stream.Signature(Block(data.StructLayout({"x": mac.SQNative, "env": env_uq})))),
            "vca_gate_mode":  In(1),
            "voice_gates":    In(data.ArrayLayout(unsigned(1), n)),
            "voice_velocity": In(data.ArrayLayout(env_uq, n)),
            "o": Out(stream.Signature(Block(mac.SQNative))),
        })

    def elaborate(self, platform):
        m = Module()
        N = self.n
        W = 22

        state_layout = data.StructLayout({
            "dc_x": signed(W), "dc_y": signed(W), "gate_env": unsigned(16),
        })
        m.submodules.state_mem = state_mem = Memory(shape=state_layout, depth=N, init=[])
        rd = state_mem.read_port()
        wr = state_mem.write_port()
        m.d.comb += rd.en.eq(1)

        voice_ix = Signal(range(N))
        first = Signal()
        x = Signal(signed(W))
        env15 = Signal(16)
        dc_x = Signal(signed(W))
        dc_y = Signal(signed(W))
        gate_env = Signal(16)
        vca = Signal(16)
        prod = Signal(signed(36))
        out = Signal(signed(18))

        with m.FSM():

            with m.State('WAIT-VALID'):
                m.d.comb += [self.i.ready.eq(1), rd.addr.eq(voice_ix)]
                with m.If(self.i.valid):
                    m.d.sync += [
                        x.eq(self.i.payload.sample.x.as_value()),
                        env15.eq(self.i.payload.sample.env.as_value() >> 1),
                        first.eq(self.i.payload.first),
                    ]
                    m.next = 'DC-BLOCK'

            with m.State('DC-BLOCK'):
                m.d.sync += [
                    dc_y.eq(x - rd.data.dc_x + rd.data.dc_y - (rd.data.dc_y >> VM.DC_SHIFT)),
                    dc_x.eq(x),
                ]
                cur_gate = Signal()
                cur_vel = Signal(16)
                with m.Switch(voice_ix):
                    for n in range(N):
                        with m.Case(n):
                            m.d.comb += [
                                cur_gate.eq(self.voice_gates[n]),
                                cur_vel.eq(self.voice_velocity[n].as_value() >> 1),
                            ]
                ge = rd.data.gate_env
                target = Signal(16)
                new_ge = Signal(16)
                m.d.comb += target.eq(Mux(cur_gate, cur_vel, 0))
                with m.If(ge + VM.GATE_STEP <= target):
                    m.d.comb += new_ge.eq(ge + VM.GATE_STEP)
                with m.Elif(ge >= target + VM.GATE_STEP):
                    m.d.comb += new_ge.eq(ge - VM.GATE_STEP)
                with m.Else():
                    m.d.comb += new_ge.eq(target)
                m.d.sync += [
                    gate_env.eq(new_ge),
                    vca.eq(Mux(self.vca_gate_mode, new_ge, env15)),
                ]
                m.next = 'MUL'

            with m.State('MUL'):
                m.d.sync += prod.eq(clamp_bits(m, dc_y, 18) * vca)
                m.next = 'SCALE'

            with m.State('SCALE'):
                m.d.sync += out.eq(clamp_bits(m, prod >> (15 + VM.VOICE_SHIFT), 18))
                m.d.comb += [
                    wr.addr.eq(voice_ix),
                    wr.data.dc_x.eq(dc_x),
                    wr.data.dc_y.eq(dc_y),
                    wr.data.gate_env.eq(gate_env),
                    wr.en.eq(1),
                ]
                m.next = 'EMIT'

            with m.State('EMIT'):
                m.d.comb += [
                    self.o.valid.eq(1),
                    self.o.payload.first.eq(first),
                    self.o.payload.sample.as_value().eq(out),
                ]
                with m.If(self.o.ready):
                    m.d.sync += voice_ix.eq(Mux(voice_ix == N - 1, 0, voice_ix + 1))
                    m.next = 'WAIT-VALID'

        return m


class JimboVoice(wiring.Component):

    def __init__(self, n_voices):
        self.n_voices = n_voices
        super().__init__({
            # Mono voice sum, 18 bit (+-4) into the chorus
            "o": Out(stream.Signature(mac.SQNative)),

            "voice_gates":     In(data.ArrayLayout(unsigned(1), self.n_voices)),
            "voice_pitch":     In(data.ArrayLayout(PitchToInc.PitchSQ, self.n_voices)),
            "voice_velocity":  In(data.ArrayLayout(MultiADSR.EnvUQ, self.n_voices)),

            "vca_gate_mode":  In(1),
            "attack_rate":    In(unsigned(32)),
            "decay_rate":     In(unsigned(17)),
            "sustain_level":  In(MultiADSR.EnvUQ),
            "release_rate":   In(unsigned(17)),

            "saw_en":         In(1),
            "pulse_en":       In(1),
            "pw_point":       In(unsigned(16)),
            "sub_gain":       In(unsigned(16)),
            "noise_gain":     In(unsigned(16)),

            "voice_active":   Out(data.ArrayLayout(unsigned(1), self.n_voices)),
            # Per-voice envelope level (top 8 bits of ADSR output)
            "voice_cutoffs":  Out(data.ArrayLayout(unsigned(8), self.n_voices)),
            # Full envelope of one voice (CV output)
            "env_tap_voice":  In(range(self.n_voices)),
            "env_tap":        Out(MultiADSR.EnvUQ),
        })

    def elaborate(self, platform):
        m = Module()
        N = self.n_voices

        m.submodules.osc = osc = MultiJunoOsc(n=N)
        m.submodules.adsr = adsr = MultiADSR(n=N)
        m.submodules.merge = merge = BlockMerge({"x": mac.SQNative, "env": MultiADSR.EnvUQ})
        m.submodules.vca = vca = MultiVca(n=N)
        m.submodules.mixer = mixer = VoiceMixer(n=N, sq=mac.SQNative, osq=mac.SQNative)

        for n in range(N):
            m.d.comb += [
                osc.voice_pitch[n].eq(self.voice_pitch[n]),
                adsr.voice_gates[n].eq(self.voice_gates[n]),
                adsr.voice_velocity[n].eq(self.voice_velocity[n]),
                self.voice_active[n].eq(adsr.voice_active[n]),
                vca.voice_gates[n].eq(self.voice_gates[n]),
                vca.voice_velocity[n].eq(self.voice_velocity[n]),
            ]
        m.d.comb += [
            osc.saw_en.eq(self.saw_en),
            osc.pulse_en.eq(self.pulse_en),
            osc.pw_point.eq(self.pw_point),
            osc.sub_gain.eq(self.sub_gain),
            osc.noise_gain.eq(self.noise_gain),
            adsr.attack_rate.eq(self.attack_rate),
            adsr.decay_rate.eq(self.decay_rate),
            adsr.sustain_level.eq(self.sustain_level),
            adsr.release_rate.eq(self.release_rate),
            vca.vca_gate_mode.eq(self.vca_gate_mode),
        ]

        wiring.connect(m, osc.o, merge.x)
        wiring.connect(m, adsr.o, merge.env)
        wiring.connect(m, merge.o, vca.i)
        wiring.connect(m, vca.o, mixer.i)
        wiring.connect(m, mixer.o, wiring.flipped(self.o))

        # Tap ADSR output (voices arrive in order 0..N-1), as JunoVoice
        env_voice_ix = Signal(range(N))
        with m.If(adsr.o.valid & adsr.o.ready):
            with m.Switch(env_voice_ix):
                for n in range(N):
                    with m.Case(n):
                        m.d.sync += self.voice_cutoffs[n].eq(adsr.o.payload.sample.as_value() >> 8)
            with m.If(env_voice_ix == self.env_tap_voice):
                m.d.sync += self.env_tap.eq(adsr.o.payload.sample)
            m.d.sync += env_voice_ix.eq(Mux(env_voice_ix == N - 1, 0, env_voice_ix + 1))

        return m
