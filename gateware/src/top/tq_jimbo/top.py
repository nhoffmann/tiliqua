# Copyright (c) 2024 Seb Holzapfel <me@sebholzapfel.com>
#
# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-Jimbo: personal TQ-106 variant (no internal VCF / HPF; external filter). Copied from
``top/tq_106/top.py``; shared blocks are imported from ``top/tq_106``.

    .. code-block:: text

              Audio / CV
           ┌────┐
           │in0 │◄─ CV (CV IN page; default pitch 1V/oct) / filter return (`loop`)
           │in1 │◄─ CV (CV IN page; default filter cutoff 1V/oct)
           │in2 │◄─ CV (CV IN page; default off)
           │in3 │◄─ CV (CV IN page; default off)
           └────┘
           ┌────┐
           │out0│─► CV out (CV OUT page; default filter CV) / dry send (`loop`)
           │out1│─► CV out (CV OUT page; default LFO)
           │out2│─► audio out (L)
           │out3│─► audio out (R)
           └────┘

Voices are controlled using a MIDI keyboard (TRS MIDI or USB host is
supported, selected on the MISC page).

Encoder: turn = select, press = edit (turn changes the value; fast turns take
bigger steps, MISC `accel`), press again = done. Hold + turn = jump to another
page from anywhere. PERF page: six slots for the controls used while playing;
press + turn edits the parameter, hold the button on a slot to assign it (turn
picks the parameter, press = done). The menu hides after MISC `menu` (2..16 s
or always); values are shown with units under the controls.

    - Voice mix is sent to output channels 2 and 3 (last 2 jacks).

    - Note velocity is ignored, as on the Juno-106: every note uses the full
      envelope (filter and VCA).

    - No internal filter: the output goes to an external filter (Shakmat Dual
      Dagger). The envelope drives a per-voice VCA. The filter is paraphonic:
      one filter envelope (FENV page, retrig or legato) and one filter CV (FCV
      page: offset + env + LFO + kbd tracking + bend / wheel + CV in), on a CV
      output (source `fcv`, default out0), scaled by `scale` (V/oct, CV OUT page).

    - Routing (CV OUT page `route`): `direct` = chorus -> out2 / out3 -> filter;
      `loop` = insert loop: dry mono mix on out0 -> filter -> in0 -> chorus.

    - Oscillator: Juno DCO per voice (curved saw, pulse with width, sub-oscillator
      one octave down, shared noise), band-limited (PolyBLEP), mixed with the
      DCO page settings.

    - CV inputs (CV IN page): each jack has a target and a bipolar amount. Pitch and
      cutoff (1V/oct at amount 1.0) are applied in gateware at audio rate; the
      other targets (PW, env amount, LFO rate / vibrato / VCF depth,
      portamento, level, drive) by the firmware at its 200 Hz tick (+-5 V at
      amount 1.0 = the whole knob range). Unpatched jacks do nothing.

All 6 voices are summed to mono (Juno-style); the stereo image comes from the
chorus. End of chain: BBD-style chorus (off / I / II / I+II),
then the output stage (level, optional drive into a soft limiter).

    .. code-block:: text

              USB MIDI   TRS MIDI
                 ─────┐ ┌─────  (`usb-host` setting)
                ┌─────▼─▼─────┐
                │Voice Tracker├──►┌─────────┐
                └─────────────┘   │ Voices  │ (x6, LFO: vibrato / PWM / VCF)
                                  │   DCO   │ (saw / pulse / sub / noise)
                                  │    ▼    │
                                  │   VCA   │ (ADSR or gate)
                                  └────┬────┘
                                  ┌────▼────┐
                                  │Mix mono │
                                  └────┬────┘
                                  ┌────▼────┐
                                  │ Chorus  │ (`chorus` setting, mono -> stereo)
                                  └────┬────┘
                                  ┌────▼────┐
                                  │ Output  │ (`level`, `drive`: soft limiter)
                                  └────┬────┘
                                  ┌────┴───┐
                                  │Audio   │
                                  │OUT (4x)├──────► out2 (L)
                                  └────────┴──────► out3 (R)

CV outputs out0 / out1 (CV OUT page): LFO (+-5 V), envelope of the last-played voice
(0..8 V), its gate (0 / 5 V), its note as 1V/oct pitch (C4 = 0 V), the filter CV
(`fcv`, +-8 V) or the filter envelope (`fenv`, 0..8 V). MIDI clock is not used.

The following options are tweakable in the menu. Note that the USB/TRS MIDI
can also be used to control most of these through CCs as follows:

    .. code-block:: text

        Page    Parameter     CC  Description
        ────    ─────────     ──  ───────────
        HELP    scroll         -  scroll help text up/down

        PERF    p1..p6         -  performance slots (any sound parameter;
                                   default cutoff, env amt, filter decay,
                                   amp release, LFO rate, chorus)

        PRESET  group          -  user (A1..H8) / 60 A / 60 B (Juno-60 factory,
                                   banks 1..7) / 106 A / 106 B (Juno-106 factory)
                                   factory groups need the factory bank (made
                                   from Roland's tapes, factory/README.md)
        PRESET  bank           -  A..H / 1..8 (selecting group / bank / patch loads it)
        PRESET  patch          -  1..8 (MIDI: CC 0 = 0, program 0-63 = A1..H8;
                                   CC 0 = 1, program 0-127 = 106 A11..B88;
                                   CC 0 = 2, program 0-111 = 60 A11..B78)
        PRESET  status         -  active preset, `*` = edited since load
        PRESET  write          -  press twice: store the sound to a user slot
                                   (pick the target in between)
        PRESET  init           -  load the default sound

        VOICE   assign        14  poly / unison (all voices, last note, legato)
        VOICE   porta          5  portamento (per-voice glide, 0 = off .. 3 s)
        VOICE   detune        94  unison spread (0 .. +-25 cents)
        VOICE   variance       9  per-voice tolerances (pitch +-3 ct, cutoff +-5 %)
        VOICE   bend          42  pitch bend range (0 .. 12 semitones)
        VOICE   bend-vcf      43  pitch bend -> filter cutoff (0 .. +-2 octaves)
        VOICE   wheel         44  mod wheel -> vibrato depth (Juno-106 LFO lever)
        VOICE   wheel-vcf     45  mod wheel -> filter cutoff (0 .. +5 octaves)

        LFO     rate          24  LFO rate (0.05 .. 29.5 Hz)
        LFO     delay         25  LFO fade-in after a new note (0 .. 3.4 s)
        LFO     mode          46  auto / manual (manual: LFO only as far as the
                                   mod wheel is up, Juno-60 LFO trigger)

        DCO     range         15  16' / 8' / 4' (octave)
        DCO     lfo           22  LFO -> pitch (vibrato depth)
        DCO     pwm-mode      16  pulse width source: manual / LFO
        DCO     saw           17  saw on/off (Juno curved ramp)
        DCO     pulse         18  pulse on/off
        DCO     pw            19  pulse width (0 = square .. narrow)
        DCO     sub           20  sub-oscillator level
        DCO     noise         21  noise level

        FCV     cutoff        26  filter CV offset (0.5 = 0 V, +-5 octaves)
        FCV     env-amt       27  filter envelope -> filter CV amount
        FCV     env-pol       28  envelope polarity (+/-)
        FCV     kbd-track     29  keyboard tracking, last note (1 = 100 %)
        FCV     lfo           34  LFO -> filter CV
        FCV     trig          47  filter envelope: retrig (every note) / legato

        FENV    attack        48  filter envelope attack
        FENV    decay         49  filter envelope decay
        FENV    sustain       50  filter envelope sustain
        FENV    release       51  filter envelope release

        ENV     vca-mode      35  VCA follows envelope or gate
        ENV     attack        30  envelope attack (VCF + VCA)
        ENV     decay         31  envelope decay
        ENV     sustain       32  envelope sustain
        ENV     release       33  envelope release

        FX      chorus        41  chorus off / I / II / I+II (stereo from the mono voice sum)
        FX      level          7  output level (clean up to ~5 V, soft limit above)
        FX      drive         40  extra gain into the limiter (0 = off, clean Juno)

        MISC    cc-highlight   -  highlight changed on CC input
        MISC    midi-ch        -  filter MIDI to specific channel (default: all)
        MISC    usb-host       -  enable USB host MIDI (disables TRS)
        MISC    serial-debug   -  dump MIDI data out serial port
        MISC    theme          -  menu colours: normal / contrast (default)
        MISC    menu           -  menu timeout: 2 / 4 / 8 / 16 s / always
        MISC    accel          -  encoder acceleration on / off
        MISC    save-opts      -  save the system options (PERF, CV, MISC) to flash
        MISC    wipe-opts      -  reset all options to defaults (keeps presets)

    MIDI CC 1 (mod wheel) adds vibrato (Juno-106 LFO lever, VOICE `wheel`
    sensitivity) and opens the filter (VOICE `wheel-vcf`, default off). With
    LFO `mode` manual it also brings in the patch's LFO (DCO and VCF depth). Pitch bend: range 0..12 semitones (VOICE `bend`), optionally
    also to the filter (VOICE `bend-vcf`). CC 64 (sustain pedal) holds voices.

    Presets store the VOICE, LFO, DCO, FCV, FENV, ENV and FX pages. The current
    sound (edit buffer) and preset location are saved automatically 2 s after
    the last change and restored at power-on.

"""

import math
import os
import sys

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.fifo import SyncFIFOBuffered
from amaranth.lib.wiring import In, Out, connect, flipped
from amaranth_soc import csr

from amaranth_future import fixed

from guh.engines.midi import USBMIDIHost

from tiliqua import dsp, midi
from tiliqua.build import sim
from tiliqua.build.cli import top_level_cli
from tiliqua.build.types import BitstreamHelp
from tiliqua.dsp import ASQ
from tiliqua.tiliqua_soc import TiliquaSoc

# top.py is run as a script (pdm run tq-jimbo), so import the sibling modules directly.
# The shared TQ-106 blocks are imported from top/tq_106 by bare name (appended to the path,
# so files here come first; files here are prefixed jimbo_ to avoid shadowing).
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "tq_106"))
from juno_voice import MultiADSR, PitchToInc
from jimbo_core import JunoCore
from juno_tracker import JunoVoiceState, JunoVoiceTracker
from juno_output import knee
from juno_cv import JunoCvRouter, JunoCvOut
from jimbo_fcv import FilterCv, FilterEnv, GAIN_1V_OCT
from ladder_model import VELOCITY_RAW

class JunoSynth(wiring.Component):

    N_VOICES = 6

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    i_midi: In(stream.Signature(midi.MidiMessage))

    drive: In(unsigned(16))       # output pre-gain (level x drive, juno_output)
    out_gain: In(unsigned(16), init=65535)   # output post-gain UQ(0,16) (drive compensation)
    env_amt: In(ASQ)              # filter envelope -> filter CV amount (bipolar)
    attack_rate: In(unsigned(32))
    decay_rate: In(unsigned(17))
    sustain_level: In(MultiADSR.EnvUQ)
    release_rate: In(unsigned(17))

    # Juno DCO mixer (global)
    saw_en: In(1)
    pulse_en: In(1)
    pw_knob: In(unsigned(16))
    pwm_lfo: In(1)
    sub_gain: In(unsigned(16))
    noise_gain: In(unsigned(16))

    # VCA mode, DCO range, chorus and LFO
    vca_gate_mode: In(1)
    dco_range: In(2)
    chorus_mode: In(2)
    lfo_rate_inc: In(unsigned(32))
    lfo_delay_step: In(unsigned(32))
    lfo_dco_depth: In(unsigned(16))
    lfo_vcf_depth: In(unsigned(16))
    # portamento (juno_glide coef, 0 = off), unison, per-voice detune
    glide_coef: In(unsigned(18))
    unison: In(1)
    detune_we: In(1)
    detune_voice: In(3)
    detune_value: In(signed(10))
    # pitch bend range in semitones (0..12) and the raw bend (for bender -> VCF)
    bend_range: In(4, init=2)
    pitch_bend: Out(signed(16))
    # CV routing (juno_cv): audio-rate pitch / cutoff from a selectable jack
    # (0 off, 1..4 = jack 0..3, amount SQ(2,14)); CV outputs out0 / out1 sources
    cv_pitch_src: In(3, init=1)
    cv_pitch_amt: In(signed(16), init=1 << 14)
    cv_cutoff_src: In(3, init=2)
    cv_cutoff_amt: In(signed(16), init=1 << 14)
    cv_out0_src: In(3)
    cv_out1_src: In(3)


    # Jack detection (directly from pmod hardware)
    jack: In(unsigned(8))

    # Filter CV (jimbo_fcv): base = cutoff knob + kbd tracking + bend / wheel
    # (firmware, normalized octaves), volts per unit (Q2.14), filter envelope,
    # trigger mode; routing B (insert loop); last played note (kbd tracking)
    fcv_base: In(signed(16))
    fcv_gain: In(signed(16), init=GAIN_1V_OCT)
    fenv_attack: In(unsigned(32))
    fenv_decay: In(unsigned(17))
    fenv_sustain: In(MultiADSR.EnvUQ)
    fenv_release: In(unsigned(17))
    fenv_legato: In(1)
    route_b: In(1)
    fcv_note: Out(unsigned(8))

    voice_states: Out(JunoVoiceState).array(N_VOICES)
    voice_cutoffs: Out(unsigned(8)).array(N_VOICES)

    def __init__(self):
        super().__init__()

    def elaborate(self, platform):
        m = Module()

        n_voices = self.N_VOICES

        m.submodules.voice_tracker = voice_tracker = JunoVoiceTracker(
            max_voices=n_voices, zero_velocity_gate=False)

        # Pitch bend range: +-2 semitones (exact, log domain).
        # PitchSQ raw = semitones * 1024; ASQ raw bend = +-32768 -> +-2048 = +-2 semitones.
        # pitch bend (-1..1, raw +-32768) x range (semitones) -> PitchSQ raw
        # (1/1024 semitone): bend * range * 1024 / 32768
        bend_prod = Signal(signed(21))
        bend_pitch = Signal(signed(17))
        m.d.sync += bend_prod.eq(voice_tracker.pitch_bend.as_value() * self.bend_range)
        m.d.comb += bend_pitch.eq(bend_prod >> 5)

        # Connect MIDI stream -> voice tracker
        wiring.connect(m, wiring.flipped(self.i_midi), voice_tracker.i)

        # Juno voices + global LFO (same wiring as sim_render.py)
        m.submodules.voice_block = voice_block = JunoCore(n_voices=n_voices)

        # latch CV ins
        cv = Signal.like(self.i.payload)
        m.d.comb += self.i.ready.eq(1)
        with m.If(self.i.valid):
            m.d.sync += cv.eq(self.i.payload)

        # Audio-rate CV routing (pitch, cutoff); other CV targets are applied by
        # the firmware (fw cv.rs), which reads the jacks through the pmod CSRs.
        m.submodules.cv_router = cv_router = JunoCvRouter()
        m.d.comb += [
            cv_router.cv.eq(cv),
            cv_router.jack.eq(self.jack[:4]),
            cv_router.pitch_src.eq(self.cv_pitch_src),
            cv_router.pitch_amt.eq(self.cv_pitch_amt),
            cv_router.cutoff_src.eq(self.cv_cutoff_src),
            cv_router.cutoff_amt.eq(self.cv_cutoff_amt),
        ]
        pitch_off = Signal(signed(PitchToInc.PitchSQ.as_shape().width))
        m.d.comb += pitch_off.eq(bend_pitch + cv_router.pitch)

        # CV outputs (out0 / out1): LFO, envelope / gate / note of the last voice
        m.submodules.cv_out = cv_out = JunoCvOut()
        last_voice = voice_tracker.last_voice
        m.d.comb += [
            cv_out.src0.eq(self.cv_out0_src),
            cv_out.src1.eq(self.cv_out1_src),
            cv_out.lfo.eq(voice_block.lfo),
            cv_out.env.eq(voice_block.env_tap.as_value()),
            cv_out.gate.eq(Array(voice_tracker.o[n].gate for n in range(n_voices))[last_voice]),
            cv_out.note.eq(Array(voice_tracker.o[n].note for n in range(n_voices))[last_voice]),
            voice_block.env_tap_voice.eq(last_voice),
        ]

        # Filter envelope (one per synth, one sample per audio frame) and filter CV
        m.submodules.fenv = fenv = FilterEnv(n_voices)
        m.submodules.fcv = fcv = FilterCv()
        m.d.comb += [
            fenv.tick.eq(voice_block.o.valid & voice_block.o.ready),
            fenv.legato.eq(self.fenv_legato),
            fenv.attack_rate.eq(self.fenv_attack),
            fenv.decay_rate.eq(self.fenv_decay),
            fenv.sustain_level.eq(self.fenv_sustain),
            fenv.release_rate.eq(self.fenv_release),
            fcv.base.eq(self.fcv_base),
            fcv.env.eq(fenv.env),
            fcv.env_amt.eq(self.env_amt.as_value()),
            fcv.lfo.eq(voice_block.cutoff_mod),
            fcv.cv_in.eq(cv_router.cutoff.as_value()),
            fcv.gain.eq(self.fcv_gain),
        ]
        for n in range(n_voices):
            m.d.comb += fenv.voice_gates[n].eq(voice_tracker.o[n].gate)
        m.d.sync += self.fcv_note.eq(Array(voice_tracker.o[n].note for n in range(n_voices))[last_voice])

        # Routing B (insert loop): dry mono sum out on out0, in0 back into the chorus
        m.d.comb += [
            voice_block.route_b.eq(self.route_b),
            voice_block.ret.eq(cv[0]),
        ]

        # out0 / out1 sources beyond JunoCvOut's: 5 = filter CV, 6 = filter envelope
        # (0..8 V); out0 carries the send in routing B
        cv_outs = []
        for ch, src, base in ((0, self.cv_out0_src, cv_out.out0), (1, self.cv_out1_src, cv_out.out1)):
            v = Signal(ASQ, name=f"cv_out{ch}")
            with m.If((ch == 0) & self.route_b):
                m.d.comb += v.eq(voice_block.send)
            with m.Elif(src == 5):
                m.d.comb += v.eq(fcv.out)
            with m.Elif(src == 6):
                m.d.comb += v.as_value().eq(fenv.env >> 1)
            with m.Else():
                m.d.comb += v.eq(base)
            cv_outs.append(v)

        # output pre-gain (level x drive, juno_output), SQ(3,15)
        SQDrive = dsp.mac.SQNative  # SQ(3, 15)
        drive_val = Signal(SQDrive)
        m.d.comb += drive_val.as_value().eq(Mux(self.drive[15], 0x1FFFF, self.drive << 2))

        # per-voice detune (variance + unison spread), latched one voice per write
        for n in range(n_voices):
            detune = Signal(signed(10), name=f"detune_{n}")
            with m.If(self.detune_we & (self.detune_voice == n)):
                m.d.sync += detune.eq(self.detune_value)
            m.d.comb += voice_block.voice_detune[n].eq(detune)

        # per-voice params
        for n in range(n_voices):
            # No velocity (Juno-106): a fixed 0.5 for every note. 0.5 is the
            # envelope scale the gain staging and the VCF env amount are set for
            # (ladder_model.env_scale); velocity 127 used to give 0.496.
            vel_out = Signal(MultiADSR.EnvUQ, name=f"vel_out_{n}")
            m.d.comb += vel_out.as_value().eq(VELOCITY_RAW)
            # Log-domain note pitch = glide target (bend, vibrato, range added
            # after the glide in JunoCore)
            pitch = Signal(PitchToInc.PitchSQ, name=f"pitch_{n}")
            m.d.comb += pitch.as_value().eq(voice_tracker.o[n].note << PitchToInc.FINE_BITS)
            m.d.comb += [
                self.voice_states[n].eq(voice_tracker.o[n]),
                self.voice_cutoffs[n].eq(voice_block.voice_cutoffs[n]),
                voice_block.voice_gates[n].eq(voice_tracker.o[n].gate),
                voice_block.voice_pitch_base[n].eq(pitch),
                voice_block.voice_velocity[n].eq(vel_out),
                voice_tracker.voice_active[n].eq(voice_block.voice_active[n]),
            ]

        # global params
        m.d.comb += [
            voice_block.attack_rate.eq(self.attack_rate),
            voice_block.decay_rate.eq(self.decay_rate),
            voice_block.sustain_level.eq(self.sustain_level),
            voice_block.release_rate.eq(self.release_rate),
            voice_block.saw_en.eq(self.saw_en),
            voice_block.pulse_en.eq(self.pulse_en),
            voice_block.pw_knob.eq(self.pw_knob),
            voice_block.pwm_lfo.eq(self.pwm_lfo),
            voice_block.sub_gain.eq(self.sub_gain),
            voice_block.noise_gain.eq(self.noise_gain),
            voice_block.vca_gate_mode.eq(self.vca_gate_mode),
            voice_block.dco_range.eq(self.dco_range),
            voice_block.chorus_mode.eq(self.chorus_mode),
            voice_block.lfo_rate_inc.eq(self.lfo_rate_inc),
            voice_block.lfo_delay_step.eq(self.lfo_delay_step),
            voice_block.pitch_bend.as_value().eq(pitch_off),
            self.pitch_bend.eq(voice_tracker.pitch_bend.as_value()),
            voice_block.glide_coef.eq(self.glide_coef),
            voice_tracker.unison.eq(self.unison),
            voice_block.lfo_dco_depth.eq(self.lfo_dco_depth),
            voice_block.lfo_vcf_depth.eq(self.lfo_vcf_depth),
        ]

        # JunoCore stereo output (chorus inside) -> output stage (juno_output):
        # pre-gain (level x drive) -> soft-knee limiter LUT -> post-gain
        m.submodules.vb_split2 = vb_split2 = dsp.Split(n_channels=2, source=voice_block.o)
        post_gain = Signal(dsp.mac.SQNative)
        m.d.comb += post_gain.as_value().eq(self.out_gain >> 1)

        m.submodules.mac_server = mac_server = dsp.mac.RingMACServer()

        outs = []
        for lr in [0, 1]:
            vca = dsp.VCA(macp=mac_server.new_client())
            waveshaper = dsp.WaveShaper(lut_function=knee,
                                        macp=mac_server.new_client())
            post = dsp.VCA(macp=mac_server.new_client())
            setattr(m.submodules, f"out_gainvca_{lr}", vca)
            setattr(m.submodules, f"out_waveshaper_{lr}", waveshaper)
            setattr(m.submodules, f"out_postvca_{lr}", post)

            # dsp.VCA reads i.payload one cycle *after* the handshake (MAC state),
            # but JunoCore's output doesn't hold its payload after a transfer, so
            # the VCA multiplied 0 and out2/out3 were silent on hardware. Latch the
            # sample on the handshake and feed the VCA from the latch.
            src = vb_split2.o[lr]
            held = Signal(ASQ, name=f"out_held_{lr}")
            with m.If(src.valid & src.ready):
                m.d.sync += held.eq(src.payload)
            m.d.comb += [
                vca.i.valid.eq(src.valid),
                src.ready.eq(vca.i.ready),
                vca.i.payload[0].eq(held << 2),
                vca.i.payload[1].eq(drive_val),
            ]

            wiring.connect(m, vca.o, waveshaper.i)
            dsp.connect_remap(m, waveshaper.o, post.i, lambda o, i : [
                i.payload[0].eq(o.payload),
                i.payload[1].eq(post_gain)
            ])
            outs.append(post.o)

        # Final outputs on channel 2, 3
        m.submodules.merge4 = merge4 = dsp.Merge(
                n_channels=4, sink=wiring.flipped(self.o))
        # out0 / out1: CV outputs (always valid, latest value)
        for ch, v in ((0, cv_outs[0]), (1, cv_outs[1])):
            cv_stream = stream.Signature(ASQ, always_valid=True).create()
            wiring.connect(m, cv_stream, merge4.i[ch])
            m.d.comb += cv_stream.payload.eq(v)
        wiring.connect(m, outs[0], merge4.i[2])
        wiring.connect(m, outs[1], merge4.i[3])

        return m

class SynthPeripheral(wiring.Component):

    class Drive(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(16))

    class OutGain(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(16))

    class AttackRate(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(32))

    class DecayRate(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(17))

    class SustainLevel(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(16))

    class ReleaseRate(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(17))

    class Dco(csr.Register, access="w"):
        saw:      csr.Field(csr.action.W, unsigned(1))
        pulse:    csr.Field(csr.action.W, unsigned(1))
        pwm_lfo:  csr.Field(csr.action.W, unsigned(1))
        vca_gate: csr.Field(csr.action.W, unsigned(1))
        range:    csr.Field(csr.action.W, unsigned(2))   # 0 = 16', 1 = 8', 2 = 4'

    class PwKnob(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(16))

    class LfoRate(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(32))

    class LfoDelay(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(32))

    class Glide(csr.Register, access="w"):
        coef: csr.Field(csr.action.W, unsigned(18))

    class VoiceCfg(csr.Register, access="w"):
        # per-voice detune (1/1024 semitones), written one voice at a time
        detune: csr.Field(csr.action.W, signed(10))
        voice:  csr.Field(csr.action.W, unsigned(3))
        unison: csr.Field(csr.action.W, unsigned(1))
        bend_range: csr.Field(csr.action.W, unsigned(4))

    class Bend(csr.Register, access="r"):
        value: csr.Field(csr.action.R, signed(16))

    class CvRoute(csr.Register, access="w"):
        # 0 = off, 1..4 = jack 0..3 (pitch / cutoff); CV out sources (juno_cv)
        pitch_src:  csr.Field(csr.action.W, unsigned(3))
        cutoff_src: csr.Field(csr.action.W, unsigned(3))
        out0_src:   csr.Field(csr.action.W, unsigned(3))
        out1_src:   csr.Field(csr.action.W, unsigned(3))

    class CvAmt(csr.Register, access="w"):
        # SQ(2,14): 16384 = 1.0 = 1V/oct
        pitch:  csr.Field(csr.action.W, signed(16))
        cutoff: csr.Field(csr.action.W, signed(16))

    class LfoDepths(csr.Register, access="w"):
        dco: csr.Field(csr.action.W, unsigned(16))
        vcf: csr.Field(csr.action.W, unsigned(16))

    class MixLevels(csr.Register, access="w"):
        sub:   csr.Field(csr.action.W, unsigned(16))
        noise: csr.Field(csr.action.W, unsigned(16))

    class EnvAmt(csr.Register, access="w"):
        value: csr.Field(csr.action.W, signed(16))

    class S16(csr.Register, access="w"):
        value: csr.Field(csr.action.W, signed(16))

    class FcvCfg(csr.Register, access="w"):
        legato:  csr.Field(csr.action.W, unsigned(1))   # filter env trigger: 0 retrig, 1 legato
        route_b: csr.Field(csr.action.W, unsigned(1))   # 0 chorus -> out2/3 (A), 1 insert loop (B)

    class FcvNote(csr.Register, access="r"):
        note: csr.Field(csr.action.R, unsigned(8))

    class Voice(csr.Register, access="r"):
        note:   csr.Field(csr.action.R, unsigned(8))
        cutoff: csr.Field(csr.action.R, unsigned(8))

    class Fx(csr.Register, access="w"):
        """Chorus (0 off, 1 I, 2 II, 3 I+II)."""
        chorus: csr.Field(csr.action.W, unsigned(2))

    class MidiWrite(csr.Register, access="w"):
        msg: csr.Field(csr.action.W, unsigned(32))

    class MidiRead(csr.Register, access="r"):
        msg: csr.Field(csr.action.R, unsigned(32))

    class UsbMidiHost(csr.Register, access="w"):
        """USB MIDI host settings."""
        # 0 = off. 1 = enable VBUS and forward USB MIDI.
        host:     csr.Field(csr.action.W, unsigned(1))

    class UsbMidiCfg(csr.Register, access="w"):
        # Hardcoded MIDI streaming endpoint location (device specific)
        value: csr.Field(csr.action.W, unsigned(4))

    class MidiChannelFilter(csr.Register, access="w"):
        """Channel filter. 0 = no filter, 1..16 = single MIDI channel."""
        value: csr.Field(csr.action.W, unsigned(5))

    def __init__(self, synth=None):
        self.synth = synth
        # 8-bit address space (256 B): the 128 B window filled up with the LFO registers
        regs = csr.Builder(addr_width=8, data_width=8)
        voices_csr_end = 0x8+JunoSynth.N_VOICES*4
        self._drive         = regs.add("drive",         self.Drive(),         offset=0x0)
        # 0x4 was the ladder resonance (TQ-106)
        self._voices        = [regs.add(f"voices{i}",   self.Voice(),
                               offset=0x8+i*4) for i in range(JunoSynth.N_VOICES)]
        # +0x0 / +0x4 were the Diffuser matrix registers (Diffuser replaced by JunoFx)
        self._fx            = regs.add("fx",            self.Fx(),            offset=voices_csr_end + 0x0)
        self._midi_write    = regs.add("midi_write",    self.MidiWrite(),     offset=voices_csr_end + 0x8)
        self._midi_read     = regs.add("midi_read",     self.MidiRead(),      offset=voices_csr_end + 0xC)
        self._midi_host     = regs.add("usb_midi_host", self.UsbMidiHost(),   offset=voices_csr_end + 0x10)
        self._midi_cfg      = regs.add("usb_midi_cfg",  self.UsbMidiCfg(),    offset=voices_csr_end + 0x14)
        self._midi_endp     = regs.add("usb_midi_endp", self.UsbMidiCfg(),    offset=voices_csr_end + 0x18)
        self._attack_rate   = regs.add("attack_rate",   self.AttackRate(),    offset=voices_csr_end + 0x1C)
        self._decay_rate    = regs.add("decay_rate",    self.DecayRate(),     offset=voices_csr_end + 0x20)
        self._sustain_level = regs.add("sustain_level", self.SustainLevel(),  offset=voices_csr_end + 0x24)
        self._release_rate  = regs.add("release_rate",  self.ReleaseRate(),   offset=voices_csr_end + 0x28)
        # 0x2C..0x34 were wavetable addr/data + LFO (removed with the wavetable oscillator)
        self._dco           = regs.add("dco",           self.Dco(),           offset=voices_csr_end + 0x2C)
        self._pw_knob       = regs.add("pw_knob",       self.PwKnob(),        offset=voices_csr_end + 0x30)
        self._mix_levels    = regs.add("mix_levels",    self.MixLevels(),     offset=voices_csr_end + 0x34)
        self._midi_ch_filt  = regs.add("midi_ch_filter",self.MidiChannelFilter(), offset=voices_csr_end + 0x38)
        self._env_amt       = regs.add("env_amt",       self.EnvAmt(),        offset=voices_csr_end + 0x3C)
        # 0x40..0x57 were the per-voice cutoff bases (TQ-106)
        self._fcv_base      = regs.add("fcv_base",      self.S16(),           offset=voices_csr_end + 0x40)
        self._fcv_gain      = regs.add("fcv_gain",      self.S16(),           offset=voices_csr_end + 0x44)
        self._fenv_attack   = regs.add("fenv_attack",   self.AttackRate(),    offset=voices_csr_end + 0x48)
        self._fenv_decay    = regs.add("fenv_decay",    self.DecayRate(),     offset=voices_csr_end + 0x4C)
        self._fenv_sustain  = regs.add("fenv_sustain",  self.SustainLevel(),  offset=voices_csr_end + 0x50)
        self._fenv_release  = regs.add("fenv_release",  self.ReleaseRate(),   offset=voices_csr_end + 0x54)
        self._lfo_rate      = regs.add("lfo_rate",      self.LfoRate(),       offset=voices_csr_end + 0x58)
        self._lfo_delay     = regs.add("lfo_delay",     self.LfoDelay(),      offset=voices_csr_end + 0x5C)
        self._lfo_depths    = regs.add("lfo_depths",    self.LfoDepths(),     offset=voices_csr_end + 0x60)
        self._glide         = regs.add("glide",         self.Glide(),         offset=voices_csr_end + 0x64)
        self._voice_cfg     = regs.add("voice_cfg",     self.VoiceCfg(),      offset=voices_csr_end + 0x68)
        self._out_gain      = regs.add("out_gain",      self.OutGain(),       offset=voices_csr_end + 0x6C)
        self._bend          = regs.add("bend",          self.Bend(),          offset=voices_csr_end + 0x70)
        self._cv_route      = regs.add("cv_route",      self.CvRoute(),       offset=voices_csr_end + 0x74)
        self._cv_amt        = regs.add("cv_amt",        self.CvAmt(),         offset=voices_csr_end + 0x78)
        self._fcv_cfg       = regs.add("fcv_cfg",       self.FcvCfg(),        offset=voices_csr_end + 0x7C)
        self._fcv_note      = regs.add("fcv_note",      self.FcvNote(),       offset=voices_csr_end + 0x80)
        self._bridge = csr.Bridge(regs.as_memory_map())
        super().__init__({
            "bus": In(csr.Signature(addr_width=regs.addr_width, data_width=regs.data_width)),
            "i_midi": In(stream.Signature(midi.MidiMessage)),
            "usb_midi_host": Out(1),
            "usb_midi_cfg_id": Out(4),
            "usb_midi_endpt_id": Out(4),
        })
        self.bus.memory_map = self._bridge.bus.memory_map

    def elaborate(self, platform):
        m = Module()
        m.submodules.bridge = self._bridge
        connect(m, flipped(self.bus), self._bridge.bus)

        # top-level tweakables
        with m.If(self._drive.f.value.w_stb):
            m.d.sync += self.synth.drive.eq(self._drive.f.value.w_data)
        with m.If(self._out_gain.f.value.w_stb):
            m.d.sync += self.synth.out_gain.eq(self._out_gain.f.value.w_data)
        with m.If(self._env_amt.f.value.w_stb):
            m.d.sync += self.synth.env_amt.as_value().eq(self._env_amt.f.value.w_data)
        for reg, port in ((self._fcv_base, self.synth.fcv_base), (self._fcv_gain, self.synth.fcv_gain),
                          (self._fenv_attack, self.synth.fenv_attack), (self._fenv_decay, self.synth.fenv_decay),
                          (self._fenv_release, self.synth.fenv_release)):
            with m.If(reg.f.value.w_stb):
                m.d.sync += port.eq(reg.f.value.w_data)
        with m.If(self._fenv_sustain.f.value.w_stb):
            m.d.sync += self.synth.fenv_sustain.as_value().eq(self._fenv_sustain.f.value.w_data)
        with m.If(self._fcv_cfg.element.w_stb):
            m.d.sync += [
                self.synth.fenv_legato.eq(self._fcv_cfg.f.legato.w_data),
                self.synth.route_b.eq(self._fcv_cfg.f.route_b.w_data),
            ]
        m.d.comb += self._fcv_note.f.note.r_data.eq(self.synth.fcv_note)

        # ADSR parameters
        with m.If(self._attack_rate.f.value.w_stb):
            m.d.sync += self.synth.attack_rate.eq(self._attack_rate.f.value.w_data)
        with m.If(self._decay_rate.f.value.w_stb):
            m.d.sync += self.synth.decay_rate.eq(self._decay_rate.f.value.w_data)
        with m.If(self._sustain_level.f.value.w_stb):
            m.d.sync += self.synth.sustain_level.eq(self._sustain_level.f.value.w_data)
        with m.If(self._release_rate.f.value.w_stb):
            m.d.sync += self.synth.release_rate.eq(self._release_rate.f.value.w_data)

        # Juno DCO mixer
        with m.If(self._dco.element.w_stb):
            m.d.sync += [
                self.synth.saw_en.eq(self._dco.f.saw.w_data),
                self.synth.pulse_en.eq(self._dco.f.pulse.w_data),
                self.synth.pwm_lfo.eq(self._dco.f.pwm_lfo.w_data),
                self.synth.vca_gate_mode.eq(self._dco.f.vca_gate.w_data),
                self.synth.dco_range.eq(self._dco.f.range.w_data),
            ]
        with m.If(self._pw_knob.f.value.w_stb):
            m.d.sync += self.synth.pw_knob.eq(self._pw_knob.f.value.w_data)
        # LFO
        with m.If(self._lfo_rate.f.value.w_stb):
            m.d.sync += self.synth.lfo_rate_inc.eq(self._lfo_rate.f.value.w_data)
        with m.If(self._lfo_delay.f.value.w_stb):
            m.d.sync += self.synth.lfo_delay_step.eq(self._lfo_delay.f.value.w_data)
        m.d.sync += self.synth.detune_we.eq(self._voice_cfg.element.w_stb)
        with m.If(self._voice_cfg.element.w_stb):
            m.d.sync += [
                self.synth.unison.eq(self._voice_cfg.f.unison.w_data),
                self.synth.bend_range.eq(self._voice_cfg.f.bend_range.w_data),
                self.synth.detune_voice.eq(self._voice_cfg.f.voice.w_data),
                self.synth.detune_value.eq(self._voice_cfg.f.detune.w_data),
            ]
        with m.If(self._glide.f.coef.w_stb):
            m.d.sync += self.synth.glide_coef.eq(self._glide.f.coef.w_data)
        with m.If(self._lfo_depths.element.w_stb):
            m.d.sync += [
                self.synth.lfo_dco_depth.eq(self._lfo_depths.f.dco.w_data),
                self.synth.lfo_vcf_depth.eq(self._lfo_depths.f.vcf.w_data),
            ]
        with m.If(self._mix_levels.element.w_stb):
            m.d.sync += [
                self.synth.sub_gain.eq(self._mix_levels.f.sub.w_data),
                self.synth.noise_gain.eq(self._mix_levels.f.noise.w_data),
            ]

        # USB MIDI flags
        with m.If(self._midi_host.f.host.w_stb):
            m.d.sync += self.usb_midi_host.eq(self._midi_host.f.host.w_data)
        with m.If(self._midi_cfg.f.value.w_stb):
            m.d.sync += self.usb_midi_cfg_id.eq(self._midi_cfg.f.value.w_data)
        with m.If(self._midi_endp.f.value.w_stb):
            m.d.sync += self.usb_midi_endpt_id.eq(self._midi_endp.f.value.w_data)

        m.d.comb += self._bend.f.value.r_data.eq(self.synth.pitch_bend)
        with m.If(self._cv_route.element.w_stb):
            m.d.sync += [
                self.synth.cv_pitch_src.eq(self._cv_route.f.pitch_src.w_data),
                self.synth.cv_cutoff_src.eq(self._cv_route.f.cutoff_src.w_data),
                self.synth.cv_out0_src.eq(self._cv_route.f.out0_src.w_data),
                self.synth.cv_out1_src.eq(self._cv_route.f.out1_src.w_data),
            ]
        with m.If(self._cv_amt.element.w_stb):
            m.d.sync += [
                self.synth.cv_pitch_amt.eq(self._cv_amt.f.pitch.w_data),
                self.synth.cv_cutoff_amt.eq(self._cv_amt.f.cutoff.w_data),
            ]

        # voice tracking
        for i, voice in enumerate(self._voices):
            m.d.comb += [
                voice.f.note.r_data  .eq(self.synth.voice_states[i].note),
                voice.f.cutoff.r_data.eq(self.synth.voice_cutoffs[i])
            ]

        # chorus
        with m.If(self._fx.element.w_stb):
            m.d.sync += self.synth.chorus_mode.eq(self._fx.f.chorus.w_data)

        m.submodules.midi_ch_filt = midi_ch_filt = midi.MidiChannelFilter()
        wiring.connect(m, wiring.flipped(self.i_midi), midi_ch_filt.i)
        with m.If(self._midi_ch_filt.f.value.w_stb):
            m.d.sync += midi_ch_filt.channel.eq(self._midi_ch_filt.f.value.w_data)

        # MIDI injection and arbiter between SoC MIDI and HW MIDI -> synth MIDI.
        m.submodules.soc_midi_fifo = soc_midi_fifo = SyncFIFOBuffered(
            width=24, depth=8)
        m.d.comb += [
            soc_midi_fifo.w_data.eq(self._midi_write.f.msg.w_data),
            soc_midi_fifo.w_en.eq(self._midi_write.element.w_stb),
        ]
        wiring.connect(m, midi_ch_filt.o, self.synth.i_midi)
        with m.If(soc_midi_fifo.r_stream.valid):
            wiring.connect(m, soc_midi_fifo.r_stream, self.synth.i_midi)

        # Pipe filtered MIDI -> SoC read FIFO so SoC can inspect external
        # MIDI traffic.
        m.submodules.read_midi_fifo = read_midi_fifo = SyncFIFOBuffered(
            width=24, depth=8)
        m.d.comb += [
            read_midi_fifo.w_data.eq(midi_ch_filt.o.payload),
            read_midi_fifo.w_en.eq(midi_ch_filt.o.valid & midi_ch_filt.o.ready),
            read_midi_fifo.r_en.eq(self._midi_read.element.r_stb),
        ]

        with m.If(read_midi_fifo.r_level != 0):
            m.d.comb += self._midi_read.f.msg.r_data.eq(read_midi_fifo.r_data)
        with m.Else():
            m.d.comb += self._midi_read.f.msg.r_data.eq(0)


        return m

def help_text(doc):
    """Module docstring for the on-screen help page: without the RST directive
    lines (``.. code-block:: text``) and the blank line after each, which only
    mean something to the Sphinx docs."""
    out, skip_blank = [], False
    for line in doc.splitlines():
        if line.strip().startswith(".. ") and line.strip().endswith("::") or \
           line.strip().startswith(".. code-block::"):
            skip_blank = True
            continue
        if skip_blank and not line.strip():
            skip_blank = False
            continue
        skip_blank = False
        out.append(line)
    return "\n".join(out)


class JunoSoc(TiliquaSoc):

    # Used by `tiliqua_soc.py` to create a MODULE_DOCSTRING rust constant used by the 'help' page.
    module_docstring = help_text(sys.modules[__name__].__doc__)

    # Stored in manifest and used by bootloader for brief summary of each bitstream.
    bitstream_help = BitstreamHelp(
        brief="TQ-Jimbo: TQ-106 variant, external filter",
        io_left=['cv: pitch / return', 'cv: cutoff', 'cv', 'cv', 'filter cv / send', 'cv: lfo', 'out L', 'out R'],
        io_right=['navigate menu', 'MIDI host', 'video out', '', '', 'TRS MIDI in']
    )

    def __init__(self, **kwargs):

        # don't finalize the CSR bridge in TiliquaSoc, we're adding more peripherals.
        super().__init__(finalize_csr_bridge=False, **kwargs)

        # WARN: TiliquaSoc ends at 0x00000900
        self.synth_periph_base   = 0x00001100

        # synth controls
        self.synth_periph = SynthPeripheral()
        self.csr_decoder.add(self.synth_periph.bus, addr=self.synth_periph_base, name="synth_periph")

        self.add_rust_constant(
            f"pub const N_VOICES: usize = {JunoSynth.N_VOICES};\n")

        # Simulation only (`tq-jimbo sim`, harness sim_jimbo.cpp): TRS MIDI serial line
        # driven by the harness, and a tap of the synth's 4-channel output stream
        # (the exact samples handed to the codec, before DAC calibration).
        self.sim_midi_rx    = Signal(init=1)
        self.sim_audio_stb  = Signal()
        self.sim_audio      = Signal(64)    # 4 x ASQ, channel 0 in the low bits

        # now we can freeze the memory map
        self.finalize_csr_bridge()

    def elaborate(self, platform):

        m = Module()

        m.submodules.synth = synth = JunoSynth()
        self.synth_periph.synth = synth

        m.submodules.synth_periph = self.synth_periph

        m.submodules += super().elaborate(platform)

        pmod0 = self.pmod0_periph.pmod

        if sim.is_hw(platform):
            # Synth hardware MIDI sources

            # TRS MIDI (serial)
            midi_pins = platform.request("midi")
            m.submodules.serialrx = serialrx = midi.SerialRx(
                    system_clk_hz=60e6, pins=midi_pins)
            m.submodules.midi_decode_trs = midi_decode_trs = midi.MidiDecodeSerial(
                forward_rt=True)
            wiring.connect(m, serialrx.o, midi_decode_trs.i)

            # USB MIDI host
            ulpi = platform.request(platform.default_usb_connection)
            m.submodules.usb = usb = USBMIDIHost(
                    bus=ulpi,
            )
            m.submodules.midi_decode_usb = midi_decode_usb = midi.MidiDecodeUSB(
                forward_rt=True)
            wiring.connect(m, usb.o_midi, midi_decode_usb.i)

            # Only enable VBUS if MIDI HOST is enabled.
            vbus_o = platform.request("usb_vbus_en").o
            with m.If(self.synth_periph.usb_midi_host):
                wiring.connect(m, midi_decode_usb.o, self.synth_periph.i_midi)
                m.d.comb += vbus_o.eq(1)
            with m.Else():
                wiring.connect(m, midi_decode_trs.o, self.synth_periph.i_midi)
                m.d.comb += vbus_o.eq(0)

            # MIDI realtime messages (clock etc.) are not used (Phase 5.3: out1 is
            # a CV output now); drain both RT streams.
            m.d.comb += [midi_decode_trs.o_rt.ready.eq(1), midi_decode_usb.o_rt.ready.eq(1)]

        else:
            # Simulation: same TRS MIDI path, serial line driven by the harness.
            class _Pin:
                def __init__(self, i):
                    self.i = i
            class _Pins:
                def __init__(self, rx):
                    self.rx = _Pin(rx)
            m.submodules.serialrx = serialrx = midi.SerialRx(
                    system_clk_hz=60e6, pins=_Pins(self.sim_midi_rx))
            m.submodules.midi_decode_trs = midi_decode_trs = midi.MidiDecodeSerial(
                forward_rt=True)
            wiring.connect(m, serialrx.o, midi_decode_trs.i)
            wiring.connect(m, midi_decode_trs.o, self.synth_periph.i_midi)
            m.d.comb += midi_decode_trs.o_rt.ready.eq(1)
            m.d.comb += [
                self.sim_audio_stb.eq(synth.o.valid & synth.o.ready),
                self.sim_audio.eq(synth.o.payload.as_value()),
            ]

        # synth audio + jack detection
        wiring.connect(m, pmod0.o_cal, synth.i)
        m.d.comb += synth.jack.eq(pmod0.jack)

        m.d.comb += [
            pmod0.i_cal.payload[0].eq(synth.o.payload[0]),
            # Channel 0 / 1: CV outputs (juno_cv.JunoCvOut)
            pmod0.i_cal.payload[1].eq(synth.o.payload[1]),
            # Channel 2/3 are stereo outputs
            pmod0.i_cal.payload[2].eq(synth.o.payload[2]),
            pmod0.i_cal.payload[3].eq(synth.o.payload[3]),
            pmod0.i_cal.valid.eq(synth.o.valid),
            synth.o.ready.eq(pmod0.i_cal.ready),
        ]

        return m


# Option storage: 8 KiB upstream system options (unchanged position) + 56 KiB
# presets (fw preset.rs, SYSTEM_SIZE), inside the slot's 128 KiB option area.
OPTION_STORAGE_SIZE = 0x10000


def archiver_callback(archiver):
    archiver.with_option_storage(size=OPTION_STORAGE_SIZE)


def with_fw_features(features):
    """Build the firmware with extra Cargo features (e.g. ``stack_watch``).

    Upstream ``TiliquaSoc.compile_firmware`` runs ``cargo build`` / ``cargo
    objcopy`` without features; this wraps its subprocess call at runtime and
    adds ``--features``. Use via the environment, e.g.::

        TQJIMBO_FW_FEATURES=stack_watch pdm run tq-jimbo build --hw r5 --name tq-jimbo-sw --fw-only
    """
    import tiliqua.tiliqua_soc as soc
    real_check_call = soc.subprocess.check_call

    def check_call(cmd, *args, **kwargs):
        if list(cmd[:2]) in (["cargo", "build"], ["cargo", "objcopy"]):
            cmd = list(cmd[:2]) + ["--features", features] + list(cmd[2:])
        return real_check_call(cmd, *args, **kwargs)

    soc.subprocess.check_call = check_call


def juno_sim_ports(fragment):
    """Upstream SoC simulation ports + the juno taps (MIDI in, audio out)."""
    ports = sim.soc_simulation_ports(fragment)
    ports.update({
        "midi_rx":   (fragment.sim_midi_rx,   None),
        "audio_stb": (fragment.sim_audio_stb, None),
        "audio_o":   (fragment.sim_audio,     None),
    })
    return ports


SIM_HARNESS = "src/top/tq_jimbo/sim_jimbo.cpp"


if __name__ == "__main__":
    this_path = os.path.dirname(os.path.realpath(__file__))
    if os.environ.get("TQJIMBO_FW_FEATURES"):
        with_fw_features(os.environ["TQJIMBO_FW_FEATURES"])
    top_level_cli(JunoSoc, path=this_path, archiver_callback=archiver_callback,
                  sim_ports=juno_sim_ports, sim_harness=SIM_HARNESS)
