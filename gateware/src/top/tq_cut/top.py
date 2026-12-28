# Copyright (c) 2024 Seb Holzapfel <me@sebholzapfel.com>
#
# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-CUT: stereo buffer effect (stutter, reverse, half / double speed).

    .. code-block:: text

              Audio / CV
           ┌────┐
           │in0 │◄─ left in
           │in1 │◄─ right in
           │in2 │◄─ (not used yet)
           │in3 │◄─ (not used yet)
           └────┘
           ┌────┐
           │out0│─► left out (copy of out2)
           │out1│─► right out (copy of out3)
           │out2│─► left out
           │out3│─► right out
           └────┘

Any stereo signal passes untouched until a performance key acts: then a
slice of the last moments loops instead (stereo ring buffer, ~11 s per
side). Slice lengths follow MIDI clock (TRS MIDI in), else CUT tempo.

    .. code-block:: text

        Page     Parameters
        ────     ──────────
        CUT      tempo (free-running, without MIDI clock), clock status
        MIDI     channel fx-octave
        CC-MAP   cc1 to1 .. cc8 to8 (CC number, target option)
        MISC     cc-highlight serial-debug theme save-opts wipe-opts

Performance keys, two octaves (MIDI page fx-octave = the lower one,
default C2..B3): hold = active while held, tap = latch on (tap again =
off). A rate key (lower octave) sets the slice, upper C / D / E change
how it plays; a modifier alone loops 1 beat. Freeze holds an 85 ms
grain; tape stop slows to a halt over 1 beat (or the rate key's length)
and spins back up on release; beat repeat plays random 1/16 slices (or
the rate key's) of the last bar; smear turns the last beat into a
cloud of 4 overlapping grains per channel (1/32 grains, or the rate
key's), slightly detuned, L and R apart.

    .. code-block:: text

        lower: rates              upper: play
        C   1 bar   C#  1/2T      C   reverse     F   freeze
        D   1/2     D#  1/4T      D   half speed  G   tape stop
        E   1/4                   E   double      A   beat repeat
        F   1/8     F#  1/8T                      B   smear
        G   1/16    G#  1/16T
        A   1/32    A#  1/32T
        B   1/64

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

# Run as a script (`pdm run tq-cut`), the package name `top` would resolve to
# this file (its directory is first on sys.path): put `src/` in front.
_SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", ".."))
if sys.path[0] != _SRC:
    sys.path.insert(0, _SRC)

from top.tq_cut.core import CutCore


class CutPeripheral(wiring.Component):

    class Param(csr.Register, access="w"):
        """Parameter bus write: ``index`` (see ``core.CutCore.param_table`` /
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

    class Status(csr.Register, access="r"):
        """Acting performance keys (held or latched, bit = note - 12 x
        fx-octave, 0 .. 23, before the mask), MIDI clock running, capture
        buffer ready."""
        fx_keys: csr.Field(csr.action.R, unsigned(24))
        clock: csr.Field(csr.action.R, unsigned(1))
        ready: csr.Field(csr.action.R, unsigned(1))

    class FxLatch(csr.Register, access="r"):
        """Latched performance keys (bits as ``fx_keys``; also in ``fx_keys``)."""
        value: csr.Field(csr.action.R, unsigned(24))

    class Beat(csr.Register, access="r"):
        """Samples per quarter note in use (MIDI clock or free tempo)."""
        value: csr.Field(csr.action.R, unsigned(20))

    class CoreTime(csr.Register, access="r"):
        """Longest core time since the last ``core_time_clear`` (60 MHz cycles,
        input frame take -> its output) and the frames over 1250 cycles (one
        48 kHz frame) since reset (saturating)."""
        max: csr.Field(csr.action.R, unsigned(16))
        over: csr.Field(csr.action.R, unsigned(16))

    class CoreLate(csr.Register, access="r"):
        """Input frames taken before the last one's output, since reset."""
        value: csr.Field(csr.action.R, unsigned(16))

    class CoreTimeClear(csr.Register, access="w"):
        """Any write clears ``core_time.max``."""
        value: csr.Field(csr.action.W, unsigned(1))

    def __init__(self, core=None):
        self.core = core
        # 8-bit address space: room for the FX parameter registers to come
        regs = csr.Builder(addr_width=8, data_width=8)
        self._param         = regs.add("param",          self.Param(),             offset=0x00)
        self._midi_write    = regs.add("midi_write",     self.MidiWrite(),         offset=0x04)
        self._midi_read     = regs.add("midi_read",      self.MidiRead(),          offset=0x08)
        self._midi_ch_filt  = regs.add("midi_ch_filter", self.MidiChannelFilter(), offset=0x18)
        self._status        = regs.add("status",         self.Status(),            offset=0x1C)
        self._fx_latch      = regs.add("fx_latch",       self.FxLatch(),           offset=0x20)
        self._beat          = regs.add("beat",           self.Beat(),              offset=0x24)
        self._core_time     = regs.add("core_time",      self.CoreTime(),          offset=0x28)
        self._core_late     = regs.add("core_late",      self.CoreLate(),          offset=0x2C)
        self._core_clear    = regs.add("core_time_clear", self.CoreTimeClear(),    offset=0x30)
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


        # status (registered: no path from the audio core into the CPU bus)
        st_keys = Signal(24)
        st_clock = Signal()
        st_ready = Signal()
        st_latch = Signal(24)
        st_beat = Signal(20)
        m.d.sync += [st_keys.eq(self.core.fx_keys), st_clock.eq(self.core.clock.valid),
                     st_ready.eq(self.core.capture.ready), st_latch.eq(self.core.midi.fx_latch),
                     st_beat.eq(self.core.beat)]
        m.d.comb += [self._status.f.fx_keys.r_data.eq(st_keys),
                     self._status.f.clock.r_data.eq(st_clock),
                     self._status.f.ready.r_data.eq(st_ready),
                     self._fx_latch.f.value.r_data.eq(st_latch),
                     self._beat.f.value.r_data.eq(st_beat)]
        st_tmax = Signal(16)
        st_tover = Signal(16)
        st_tlate = Signal(16)
        m.d.sync += [st_tmax.eq(self.core.time_max), st_tover.eq(self.core.time_over),
                     st_tlate.eq(self.core.time_late)]
        m.d.comb += [self._core_time.f.max.r_data.eq(st_tmax),
                     self._core_time.f.over.r_data.eq(st_tover),
                     self._core_late.f.value.r_data.eq(st_tlate),
                     self.core.time_clear.eq(self._core_clear.f.value.w_stb)]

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


class CutSoc(TiliquaSoc):

    # Used by `tiliqua_soc.py` to create a MODULE_DOCSTRING rust constant used by the 'help' page.
    module_docstring = help_text(sys.modules[__name__].__doc__)

    # Stored in manifest and used by bootloader for brief summary of each bitstream.
    bitstream_help = BitstreamHelp(
        brief="TQ-CUT: stereo stutter / reverse",
        io_left=['in L', 'in R', '', '', 'out L (copy)', 'out R (copy)', 'out L', 'out R'],
        io_right=['navigate menu', '', 'video out', '', '', 'TRS MIDI in']
    )

    def __init__(self, **kwargs):

        # don't finalize the CSR bridge in TiliquaSoc, we're adding more peripherals.
        super().__init__(finalize_csr_bridge=False, **kwargs)

        # WARN: TiliquaSoc ends at 0x00000900
        self.cut_periph_base = 0x00001100

        # TQCUT_SIM_HEADS=<n>[r|a]: PSRAM bandwidth experiment in the twin (phase 3),
        # n extra read heads per channel, ``r`` = random delays, ``a`` = first
        # head on the write pointer's cache line; TQCUT_SIM_CACHE=<words>: delay
        # line cache size (capture.Capture)
        heads = os.environ.get("TQCUT_SIM_HEADS", "")
        cache = os.environ.get("TQCUT_SIM_CACHE", "")
        cap_kw = {}
        if heads:
            cap_kw.update(extra_heads=int(heads.rstrip("ra")), extra_rand=heads.endswith("r"),
                          extra_aligned=heads.endswith("a"))
        if cache:
            cap_kw.update(cache_words=int(cache))
        if cap_kw:
            print(f"tq_cut: PSRAM experiment, {cap_kw}")
        self.core = CutCore(capture_kwargs=cap_kw)
        self.psram_periph.add_master(self.core.bus)       # capture buffers
        self.cut_periph = CutPeripheral()
        # parameter bus indices / defaults for the firmware (single source:
        # core.CutCore.param_table)
        for k, (name, port) in enumerate(self.core.param_table()):
            self.add_rust_constant(f"pub const P_{name.upper()}: u8 = {k};\n")
            self.add_rust_constant(f"pub const P_{name.upper()}_INIT: i32 = {port.init};\n")
        self.add_rust_constant(f"pub const N_PARAMS: usize = {len(self.core.param_table())};\n")
        self.csr_decoder.add(self.cut_periph.bus, addr=self.cut_periph_base, name="cut_periph")

        # Simulation only (`tq-cut sim`, harness sim_cut.cpp): TRS MIDI serial line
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
        # Simulation only: PSRAM bus taps (bandwidth, phase 3): the capture's
        # bus (cyc, stb, ack, we) and the PSRAM's shared bus after the SoC
        # arbiter (cyc, stb, ack, we; CPU + framebuffer + capture)
        self.sim_bus_cut    = Signal(4)
        self.sim_bus_all    = Signal(4)

        # now we can freeze the memory map
        self.finalize_csr_bridge()

    def make_core(self):
        return self.core

    def elaborate(self, platform):

        m = Module()

        m.submodules.core = core = self.make_core()
        self.cut_periph.core = core

        m.submodules.cut_periph = self.cut_periph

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
            wiring.connect(m, midi_decode_trs.o, self.cut_periph.i_midi)

            # MIDI realtime messages (clock): synced slice lengths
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
            wiring.connect(m, midi_decode_trs.o, self.cut_periph.i_midi)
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
                self.sim_bus_cut.eq(Cat(core.bus.cyc, core.bus.stb, core.bus.ack, core.bus.we)),
                self.sim_bus_all.eq(Cat(self.psram_periph.shared_bus.cyc, self.psram_periph.shared_bus.stb,
                                        self.psram_periph.shared_bus.ack, self.psram_periph.shared_bus.we)),
                self.sim_codec_frm.eq(pmod0.i2stdm.strobe &
                                      (pmod0.i2stdm.channel == pmod0.i2stdm.N_CHANNELS - 1)),
            ]
        wiring.connect(m, core.o, pmod0.i_cal)

        return m


# Option storage: upstream system options (no presets yet); same window as TQ-VX.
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

        TQCUT_FW_FEATURES=stack_watch pdm run tq-cut build --hw r5 --name tq-cut-sw --fw-only
    """
    import tiliqua.tiliqua_soc as soc
    real_check_call = soc.subprocess.check_call

    def check_call(cmd, *args, **kwargs):
        if list(cmd[:2]) in (["cargo", "build"], ["cargo", "objcopy"]):
            cmd = list(cmd[:2]) + ["--features", features] + list(cmd[2:])
        return real_check_call(cmd, *args, **kwargs)

    soc.subprocess.check_call = check_call


def cut_sim_ports(fragment):
    """Upstream SoC simulation ports + the TQ-CUT taps (MIDI in, audio out)."""
    ports = sim.soc_simulation_ports(fragment)
    ports.update({
        "midi_rx":   (fragment.sim_midi_rx,   None),
        "audio_stb": (fragment.sim_audio_stb, None),
        "audio_o":   (fragment.sim_audio,     None),
        "audio_in":  (fragment.sim_audio_in,  None),
        "adc_stb":   (fragment.sim_adc_stb,   None),
        "codec_frm": (fragment.sim_codec_frm, None),
        "bus_cut":   (fragment.sim_bus_cut,   None),
        "bus_all":   (fragment.sim_bus_all,   None),
    })
    return ports


SIM_HARNESS = "src/top/tq_cut/sim_cut.cpp"


if __name__ == "__main__":
    this_path = os.path.dirname(os.path.realpath(__file__))
    if os.environ.get("TQCUT_FW_FEATURES"):
        with_fw_features(os.environ["TQCUT_FW_FEATURES"])
    top_level_cli(CutSoc, path=this_path, archiver_callback=archiver_callback,
                  sim_ports=cut_sim_ports, sim_harness=SIM_HARNESS)
