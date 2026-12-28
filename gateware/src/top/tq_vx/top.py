# Copyright (c) 2024 Seb Holzapfel <me@sebholzapfel.com>
#
# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-VX: live vocal chain.

    .. code-block:: text

              Audio / CV
           ┌────┐
           │in0 │◄─ mic (via external preamp)
           │in1 │◄─ delay time: CV or clock (DELAY in1)
           │in2 │◄─ external carrier (CARRIER source in2)
           │in3 │◄─ CV (not used yet)
           └────┘
           ┌────┐
           │out0│─► carrier
           │out1│─► vocal envelope CV (0..5V)
           │out2│─► gate CV (5V while open)
           │out3│─► main mono audio out
           └────┘

mic -> gate -> comp -> dry + vocoder -> delay -> out
level -> limiter -> out3. MIDI (TRS): notes play the 6-voice carrier; the
FX octave (MIDI page) is reserved for performance keys. CC-MAP page: 8
slots CC number (0 = off) -> target, default CC 7 = out level.
Presets: 16 USER slots A1..B8 + 8 factory sounds F1..F8, holding PERFORM ..
DELAY (OUT, MIDI, CC-MAP, MISC are global). Program change loads them: bank select
(CC 0) 0 = USER (program 0-15), 1 = factory (program 0-7).

    .. code-block:: text

        Page     Parameters
        ────     ──────────
        PERFORM  effects on / off (one press): gate comp vocoder
                 delay body (bass + saturation); lists active FX keys
        PRESET   bank (A B user, F G factory) patch (1-8), status, write
                 (press twice), init
        GATE     threshold hold attack release range, chop (ms duty edge),
                 cv-ramp (out2 rise / fall, 0 = jump)
        COMP     threshold ratio attack release makeup
        CARRIER  transpose fine spread level auto-level (divide by the
                 sources' sum) even-level (same loudness in every
                 octave) saw pulse pw sub noise source
        OCTAVE   oct1 .. oct5: extra octaves of every played note (off,
                 -3 .. +3); 6 voices shared (1 on: 3 notes, 2: 2, 3+: 1)
        VOCODER  level attack release shift rotate freeze, freeze-bands
                 mute-bands (lows mids highs halves odd even ...)
        MIX      dry vocoder bass bass-follow saturate push lofi
        DELAY    time feedback (to 200%: runaway) level freeze, send
                 (always / throw: only while key C# acts),
                 in1 (menu/cv/clock/midi) cv-min cv-max ratio,
                 slap-time slap-level (short echo before the delay)
        OUT      level, limiter ceiling / release
        MIDI     channel fx-octave bend-range
        CC-MAP   cc1 to1 .. cc8 to8 (CC number, target option)
        MISC     cc-highlight serial-debug theme save-opts wipe-opts

Performance keys (MIDI page fx-octave, default C2..B2): hold = active
while held, tap = latch on (tap again = off). Shown at the bottom of every
page. 1/16 follows MIDI clock (else GATE chop-ms = 1/16):

    .. code-block:: text

        C   delay freeze          F#  vocoder freeze
        C#  delay throw (send)    G   whisper (noise carrier)
        D   delay runaway (110%)  G#  chord hold
        D#  delay time / 2        A   formant up (+3 bands)
        E   carrier octave up     A#  lo-fi voice
        F   carrier octave down   B   gate chop 1/16

"""

import os
import sys

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.fifo import SyncFIFOBuffered
from amaranth.lib.wiring import In, Out, connect, flipped
from amaranth_soc import csr


from tiliqua import midi
from tiliqua.build import sim
from tiliqua.build.cli import top_level_cli
from tiliqua.build.types import BitstreamHelp
from tiliqua.dsp import ASQ
from tiliqua.tiliqua_soc import TiliquaSoc

# Run as a script (`pdm run tq-vx`), the package name `top` would resolve to
# this file (its directory is first on sys.path): put `src/` in front.
_SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", ".."))
if sys.path[0] != _SRC:
    sys.path.insert(0, _SRC)

from top.tq_vx.core import VxCore


class VxPeripheral(wiring.Component):

    class Param(csr.Register, access="w"):
        """Parameter bus write: ``index`` (see ``core.VxCore.param_table`` /
        Rust ``P_*`` constants) and ``value`` (sign-extended to 24 bits)."""
        value: csr.Field(csr.action.W, unsigned(24))
        index: csr.Field(csr.action.W, unsigned(8))

    class MidiWrite(csr.Register, access="w"):
        msg: csr.Field(csr.action.W, unsigned(32))

    class MidiRead(csr.Register, access="r"):
        msg: csr.Field(csr.action.R, unsigned(32))

    class MidiChannelFilter(csr.Register, access="w"):
        """Channel filter. 0 = no filter, 1..16 = single MIDI channel."""
        value: csr.Field(csr.action.W, unsigned(5))

    class GateStatus(csr.Register, access="r"):
        """Gate meter: detector envelope (linear, 32767 = full scale), open flag;
        held performance-octave keys (bit = note % 12, before the PERFORM mask)."""
        env: csr.Field(csr.action.R, unsigned(16))
        is_open: csr.Field(csr.action.R, unsigned(1))
        fx_keys: csr.Field(csr.action.R, unsigned(12))

    class FxLatch(csr.Register, access="r"):
        """Latched performance-octave keys (bit = note % 12; also in ``fx_keys``)."""
        value: csr.Field(csr.action.R, unsigned(12))

    def __init__(self, core=None):
        self.core = core
        # 8-bit address space: room for the FX parameter registers to come
        regs = csr.Builder(addr_width=8, data_width=8)
        self._param         = regs.add("param",          self.Param(),             offset=0x00)
        self._midi_write    = regs.add("midi_write",     self.MidiWrite(),         offset=0x04)
        self._midi_read     = regs.add("midi_read",      self.MidiRead(),          offset=0x08)
        self._midi_ch_filt  = regs.add("midi_ch_filter", self.MidiChannelFilter(), offset=0x18)
        self._gate_status   = regs.add("gate_status",    self.GateStatus(),        offset=0x1C)
        self._fx_latch      = regs.add("fx_latch",       self.FxLatch(),           offset=0x20)
        self._bridge = csr.Bridge(regs.as_memory_map())
        super().__init__({
            "bus": In(csr.Signature(addr_width=regs.addr_width, data_width=regs.data_width)),
            "i_midi": In(stream.Signature(midi.MidiMessage)),
        })
        self.bus.memory_map = self._bridge.bus.memory_map

    def elaborate(self, platform):
        m = Module()
        m.submodules.bridge = self._bridge
        connect(m, flipped(self.bus), self._bridge.bus)

        # one-cycle parameter write into the core (always ready)
        m.d.comb += [
            self.core.param.valid.eq(self._param.f.value.w_stb),
            self.core.param.payload.value.eq(self._param.f.value.w_data),
            self.core.param.payload.index.eq(self._param.f.index.w_data),
        ]


        # gate meter (registered: no path from the audio core into the CPU bus)
        g_env = Signal(16)
        g_open = Signal()
        g_keys = Signal(12)
        m.d.sync += [g_env.eq(self.core.gate.env), g_open.eq(self.core.gate.is_open),
                     g_keys.eq(self.core.fx_keys)]
        g_latch = Signal(12)
        m.d.sync += g_latch.eq(self.core.midi.fx_latch)
        m.d.comb += self._fx_latch.f.value.r_data.eq(g_latch)
        m.d.comb += [self._gate_status.f.env.r_data.eq(g_env),
                     self._gate_status.f.is_open.r_data.eq(g_open),
                     self._gate_status.f.fx_keys.r_data.eq(g_keys)]

        m.submodules.midi_ch_filt = midi_ch_filt = midi.MidiChannelFilter()
        wiring.connect(m, wiring.flipped(self.i_midi), midi_ch_filt.i)
        with m.If(self._midi_ch_filt.f.value.w_stb):
            m.d.sync += midi_ch_filt.channel.eq(self._midi_ch_filt.f.value.w_data)

        # MIDI injection and arbiter between SoC MIDI and HW MIDI -> core MIDI.
        m.submodules.soc_midi_fifo = soc_midi_fifo = SyncFIFOBuffered(
            width=24, depth=8)
        m.d.comb += [
            soc_midi_fifo.w_data.eq(self._midi_write.f.msg.w_data),
            soc_midi_fifo.w_en.eq(self._midi_write.element.w_stb),
        ]
        wiring.connect(m, midi_ch_filt.o, self.core.i_midi)
        with m.If(soc_midi_fifo.r_stream.valid):
            wiring.connect(m, soc_midi_fifo.r_stream, self.core.i_midi)

        # Pipe filtered MIDI -> SoC read FIFO so the SoC can inspect external
        # MIDI traffic (CC map, serial debug).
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
    lines (``.. code-block:: text``) and the blank line after each."""
    out, skip_blank = [], False
    for line in doc.splitlines():
        if line.strip().startswith(".. code-block::"):
            skip_blank = True
            continue
        if skip_blank and not line.strip():
            skip_blank = False
            continue
        skip_blank = False
        out.append(line)
    return "\n".join(out)


class VxSoc(TiliquaSoc):

    # Used by `tiliqua_soc.py` to create a MODULE_DOCSTRING rust constant used by the 'help' page.
    module_docstring = help_text(sys.modules[__name__].__doc__)

    # Stored in manifest and used by bootloader for brief summary of each bitstream.
    bitstream_help = BitstreamHelp(
        brief="TQ-VX: live vocal chain (vocoder, delay)",
        io_left=['mic in', 'cv: delay time', 'ext carrier', 'cv', 'carrier', 'cv: vocal env', 'gate', 'out'],
        io_right=['navigate menu', '', 'video out', '', '', 'TRS MIDI in']
    )

    def __init__(self, **kwargs):

        # don't finalize the CSR bridge in TiliquaSoc, we're adding more peripherals.
        super().__init__(finalize_csr_bridge=False, **kwargs)

        # WARN: TiliquaSoc ends at 0x00000900
        self.vx_periph_base = 0x00001100

        self.core = VxCore()
        self.psram_periph.add_master(self.core.bus)       # delay buffer
        self.vx_periph = VxPeripheral()
        # parameter bus indices / defaults for the firmware (single source:
        # core.VxCore.param_table)
        for k, (name, port) in enumerate(self.core.param_table()):
            self.add_rust_constant(f"pub const P_{name.upper()}: u8 = {k};\n")
            self.add_rust_constant(f"pub const P_{name.upper()}_INIT: i32 = {port.init};\n")
        self.add_rust_constant(f"pub const N_PARAMS: usize = {len(self.core.param_table())};\n")
        self.csr_decoder.add(self.vx_periph.bus, addr=self.vx_periph_base, name="vx_periph")

        # Simulation only (`tq-vx sim`, harness sim_vx.cpp): TRS MIDI serial line
        # driven by the harness, and a tap of the core's 4-channel output stream
        # (the exact samples handed to the codec, before DAC calibration).
        self.sim_midi_rx    = Signal(init=1)
        self.sim_audio_stb  = Signal()
        self.sim_audio      = Signal(64)    # 4 x ASQ, channel 0 in the low bits
        # Simulation only: the core's input frame comes from the harness (WAV on
        # in0, CV on in1..in3), clocked by the codec's own ADC sample strobe.
        self.sim_audio_in   = Signal(64)    # 4 x ASQ, channel 0 in the low bits
        self.sim_adc_stb    = Signal()      # one input frame taken (harness: next frame)
        # Simulation only: codec frame event (audio domain, one cycle per frame:
        # the ADC FIFO write and DAC FIFO read happen here). The harness models
        # both FIFOs from it to count stalls (dropped / late samples).
        self.sim_codec_frm  = Signal()

        # now we can freeze the memory map
        self.finalize_csr_bridge()

    def make_core(self):
        return self.core

    def elaborate(self, platform):

        m = Module()

        m.submodules.core = core = self.make_core()
        self.vx_periph.core = core

        m.submodules.vx_periph = self.vx_periph

        m.submodules += super().elaborate(platform)

        pmod0 = self.pmod0_periph.pmod

        if sim.is_hw(platform):

            # TRS MIDI (serial)
            midi_pins = platform.request("midi")
            m.submodules.serialrx = serialrx = midi.SerialRx(
                    system_clk_hz=60e6, pins=midi_pins)
            m.submodules.midi_decode_trs = midi_decode_trs = midi.MidiDecodeSerial(
                forward_rt=True)
            wiring.connect(m, serialrx.o, midi_decode_trs.i)

            # No USB MIDI host (dropped 2026-12-05 for FPGA space, PLAN.md phase
            # 3): TRS MIDI only, VBUS off.
            m.d.comb += platform.request("usb_vbus_en").o.eq(0)
            wiring.connect(m, midi_decode_trs.o, self.vx_periph.i_midi)

            # MIDI realtime messages (clock): synced chop length / delay time
            wiring.connect(m, midi_decode_trs.o_rt, core.i_rt)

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
            wiring.connect(m, midi_decode_trs.o, self.vx_periph.i_midi)
            wiring.connect(m, midi_decode_trs.o_rt, core.i_rt)
            m.d.comb += [
                self.sim_audio_stb.eq(core.o.valid & core.o.ready),
                self.sim_audio.eq(core.o.payload.as_value()),
            ]

        # audio in / out
        if sim.is_hw(platform):
            wiring.connect(m, pmod0.o_cal, core.i)
        else:
            m.d.comb += [
                core.i.valid.eq(pmod0.o_cal.valid),
                pmod0.o_cal.ready.eq(core.i.ready),
                core.i.payload.as_value().eq(self.sim_audio_in),
                self.sim_adc_stb.eq(pmod0.o_cal.valid & core.i.ready),
                self.sim_codec_frm.eq(pmod0.i2stdm.strobe &
                                      (pmod0.i2stdm.channel == pmod0.i2stdm.N_CHANNELS - 1)),
            ]
        wiring.connect(m, core.o, pmod0.i_cal)

        return m


# Option storage: 8 KiB upstream system options + 56 KiB presets (fw preset.rs).
OPTION_STORAGE_SIZE = 0x10000


def archiver_callback(archiver):
    # inside the slot's 128 KiB option area; system part at the upstream
    # position (as TQ-106)
    archiver.with_option_storage(size=OPTION_STORAGE_SIZE)


def with_fw_features(features):
    """Build the firmware with extra Cargo features (e.g. ``stack_watch``).

    Upstream ``TiliquaSoc.compile_firmware`` runs ``cargo build`` / ``cargo
    objcopy`` without features; this wraps its subprocess call at runtime and
    adds ``--features``. Use via the environment, e.g.::

        TQVX_FW_FEATURES=stack_watch pdm run tq-vx build --hw r5 --name tq-vx-sw --fw-only
    """
    import tiliqua.tiliqua_soc as soc
    real_check_call = soc.subprocess.check_call

    def check_call(cmd, *args, **kwargs):
        if list(cmd[:2]) in (["cargo", "build"], ["cargo", "objcopy"]):
            cmd = list(cmd[:2]) + ["--features", features] + list(cmd[2:])
        return real_check_call(cmd, *args, **kwargs)

    soc.subprocess.check_call = check_call


def vx_sim_ports(fragment):
    """Upstream SoC simulation ports + the TQ-VX taps (MIDI in, audio out)."""
    ports = sim.soc_simulation_ports(fragment)
    ports.update({
        "midi_rx":   (fragment.sim_midi_rx,   None),
        "audio_stb": (fragment.sim_audio_stb, None),
        "audio_o":   (fragment.sim_audio,     None),
        "audio_in":  (fragment.sim_audio_in,  None),
        "adc_stb":   (fragment.sim_adc_stb,   None),
        "codec_frm": (fragment.sim_codec_frm, None),
    })
    return ports


SIM_HARNESS = "src/top/tq_vx/sim_vx.cpp"


if __name__ == "__main__":
    this_path = os.path.dirname(os.path.realpath(__file__))
    if os.environ.get("TQVX_FW_FEATURES"):
        with_fw_features(os.environ["TQVX_FW_FEATURES"])
    top_level_cli(VxSoc, path=this_path, archiver_callback=archiver_callback,
                  sim_ports=vx_sim_ports, sim_harness=SIM_HARNESS)
