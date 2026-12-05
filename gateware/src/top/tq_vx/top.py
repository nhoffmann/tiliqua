# Copyright (c) 2024 Seb Holzapfel <me@sebholzapfel.com>
#
# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-VX: live vocal chain (skeleton).

    .. code-block:: text

              Audio / CV
           ┌────┐
           │in0 │◄─ mic (via external preamp)
           │in1 │◄─ delay time CV (not used yet)
           │in2 │◄─ CV (not used yet)
           │in3 │◄─ CV (not used yet)
           └────┘
           ┌────┐
           │out0│─► spare (silent)
           │out1│─► vocal envelope CV (silent for now)
           │out2│─► gate CV (silent for now)
           │out3│─► main mono audio out
           └────┘

Skeleton build (phase 0): the mic input in0 goes through the output level
(smoothed in gateware) to out3. No noise gate, carrier, vocoder or effects yet.
MIDI (TRS or USB host, MISC page) is decoded and shown on the serial port with
`serial-debug`; CC 7 sets the level.

    .. code-block:: text

        Page    Parameter     CC  Description
        ────    ─────────     ──  ───────────
        HELP    scroll         -  scroll help text up/down

        OUT     level          7  main output level (0 .. 1.0, unity at 1.0)

        MISC    cc-highlight   -  highlight changed on CC input
        MISC    midi-ch        -  filter MIDI to specific channel (default: all)
        MISC    usb-host       -  enable USB host MIDI (disables TRS)
        MISC    serial-debug   -  dump MIDI data out serial port
        MISC    save-opts      -  save the options to flash
        MISC    wipe-opts      -  reset all options to defaults

"""

import os
import sys

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.fifo import SyncFIFOBuffered
from amaranth.lib.wiring import In, Out, connect, flipped
from amaranth_soc import csr

from guh.engines.midi import USBMIDIHost

from tiliqua import midi
from tiliqua.build import sim
from tiliqua.build.cli import top_level_cli
from tiliqua.build.types import BitstreamHelp
from tiliqua.dsp import ASQ
from tiliqua.tiliqua_soc import TiliquaSoc


class VxCore(wiring.Component):
    """Audio core. Skeleton: out3 = in0 x level, out0..out2 silent.

    ``level`` is the CPU-written target (0..32768 = 0..1.0); the applied gain
    follows it with a one-pole slew per sample (~1.3 ms at 48 kHz), so CPU / MIDI
    / CV updates never step the gain (no zipper noise).

    ``i_midi`` is accepted and dropped for now (carrier and performance octave
    attach here later).
    """

    LEVEL_BITS  = 15        # level: 1 << 15 = 1.0
    SLEW_SHIFT  = 6         # one-pole slew: 64 samples time constant

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    i_midi: In(stream.Signature(midi.MidiMessage))

    level: In(unsigned(16), init=1 << 15)

    def elaborate(self, platform):
        m = Module()

        w = ASQ.as_shape().width
        lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1

        m.d.comb += [
            self.i.ready.eq(1),
            self.i_midi.ready.eq(1),
        ]

        # Gain slew, stepped once per sample. Extra fraction bits keep small
        # steps from stalling.
        frac = self.SLEW_SHIFT
        gain = Signal(unsigned(16 + frac), init=(1 << self.LEVEL_BITS) << frac)
        target = Signal(signed(18 + frac))
        m.d.comb += target.eq((self.level << frac) - gain)

        mic = Signal(signed(w))
        m.d.comb += mic.eq(self.i.payload.as_value()[0:w])

        prod = Signal(signed(w + 17))
        m.d.comb += prod.eq(mic * (gain >> frac))
        scaled = Signal(signed(w + 2))
        m.d.comb += scaled.eq(prod >> self.LEVEL_BITS)
        out3 = Signal(signed(w))
        with m.If(scaled > hi):
            m.d.comb += out3.eq(hi)
        with m.Elif(scaled < lo):
            m.d.comb += out3.eq(lo)
        with m.Else():
            m.d.comb += out3.eq(scaled)

        with m.If(self.o.valid & self.o.ready):
            m.d.sync += self.o.valid.eq(0)
        # Round the step away from zero so the gain reaches the target exactly.
        step = Signal.like(target)
        m.d.comb += step.eq(Mux(target > 0,
                                (target + ((1 << self.SLEW_SHIFT) - 1)) >> self.SLEW_SHIFT,
                                target >> self.SLEW_SHIFT))

        with m.If(self.i.valid):
            m.d.sync += [
                gain.eq(gain + step),
                self.o.payload.as_value().eq(Cat(C(0, 3 * w), out3)),
                self.o.valid.eq(1),
            ]

        return m


class VxPeripheral(wiring.Component):

    class Level(csr.Register, access="w"):
        value: csr.Field(csr.action.W, unsigned(16))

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

    def __init__(self, core=None):
        self.core = core
        # 8-bit address space: room for the FX parameter registers to come
        regs = csr.Builder(addr_width=8, data_width=8)
        self._level         = regs.add("level",          self.Level(),             offset=0x00)
        self._midi_write    = regs.add("midi_write",     self.MidiWrite(),         offset=0x04)
        self._midi_read     = regs.add("midi_read",      self.MidiRead(),          offset=0x08)
        self._midi_host     = regs.add("usb_midi_host",  self.UsbMidiHost(),       offset=0x0C)
        self._midi_cfg      = regs.add("usb_midi_cfg",   self.UsbMidiCfg(),        offset=0x10)
        self._midi_endp     = regs.add("usb_midi_endp",  self.UsbMidiCfg(),        offset=0x14)
        self._midi_ch_filt  = regs.add("midi_ch_filter", self.MidiChannelFilter(), offset=0x18)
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

        with m.If(self._level.f.value.w_stb):
            m.d.sync += self.core.level.eq(self._level.f.value.w_data)

        # USB MIDI flags
        with m.If(self._midi_host.f.host.w_stb):
            m.d.sync += self.usb_midi_host.eq(self._midi_host.f.host.w_data)
        with m.If(self._midi_cfg.f.value.w_stb):
            m.d.sync += self.usb_midi_cfg_id.eq(self._midi_cfg.f.value.w_data)
        with m.If(self._midi_endp.f.value.w_stb):
            m.d.sync += self.usb_midi_endpt_id.eq(self._midi_endp.f.value.w_data)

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
        brief="TQ-VX: live vocal chain (skeleton)",
        io_left=['mic in', 'cv: delay time', 'cv', 'cv', '', 'cv: vocal env', 'gate', 'out'],
        io_right=['navigate menu', 'MIDI host', 'video out', '', '', 'TRS MIDI in']
    )

    def __init__(self, **kwargs):

        # don't finalize the CSR bridge in TiliquaSoc, we're adding more peripherals.
        super().__init__(finalize_csr_bridge=False, **kwargs)

        # WARN: TiliquaSoc ends at 0x00000900
        self.vx_periph_base = 0x00001100

        self.vx_periph = VxPeripheral()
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

        # now we can freeze the memory map
        self.finalize_csr_bridge()

    def make_core(self):
        return VxCore()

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
            with m.If(self.vx_periph.usb_midi_host):
                wiring.connect(m, midi_decode_usb.o, self.vx_periph.i_midi)
                m.d.comb += vbus_o.eq(1)
            with m.Else():
                wiring.connect(m, midi_decode_trs.o, self.vx_periph.i_midi)
                m.d.comb += vbus_o.eq(0)

            # MIDI realtime messages (clock): not used yet (later: clock-synced
            # stutter / delay); drain both RT streams.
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
            wiring.connect(m, midi_decode_trs.o, self.vx_periph.i_midi)
            m.d.comb += midi_decode_trs.o_rt.ready.eq(1)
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
            ]
        wiring.connect(m, core.o, pmod0.i_cal)

        return m


def archiver_callback(archiver):
    # Upstream default option storage (system options). Presets (phase 4) may
    # need a bigger window, as in TQ-106.
    archiver.with_option_storage()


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
    })
    return ports


SIM_HARNESS = "src/top/tq_vx/sim_vx.cpp"


if __name__ == "__main__":
    this_path = os.path.dirname(os.path.realpath(__file__))
    if os.environ.get("TQVX_FW_FEATURES"):
        with_fw_features(os.environ["TQVX_FW_FEATURES"])
    soc_cls = VxSoc
    if os.environ.get("TQVX_PROBE"):
        # phase 3 resource probe (all blocks in one build), see resprobe.py.
        # Run as a script, `top` would resolve to this file: put src/ first.
        sys.path.insert(0, os.path.abspath(os.path.join(this_path, "..", "..")))
        from top.tq_vx.resprobe import ProbeSoc as soc_cls
    top_level_cli(soc_cls, path=this_path, archiver_callback=archiver_callback,
                  sim_ports=vx_sim_ports, sim_harness=SIM_HARNESS)
