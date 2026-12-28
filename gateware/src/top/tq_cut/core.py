# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-CUT audio core (PLAN.md phase 1).

    in0 / in1 (stereo) -> capture (stereo PSRAM ring buffers) -> out2 / out3
    out0 / out1 = a copy of out2 / out3 (jacks 0 / 1 not decided yet)

Main out on out2 / out3 as in the other projects (lab: module out2 / out3 ->
M4 in 3 / 4; user, 2026-12-26).

The dry signal passes untouched until a performance key acts; then the
capture block crossfades to the slice (insert effect, wet only while acting).
MIDI: the performance octave (``midi_in.py``) -> acting keys -> capture
controls (``perf.py``), slice lengths from the MIDI clock (24 ticks per
quarter), else the menu's free tempo.

Parameters: one parameter bus (``param``: 8-bit index + 24-bit value),
registers initialised to the defaults. ``param_table()`` lists them in index
order; ``top.py`` turns it into Rust constants (``P_<NAME>`` index,
``P_<NAME>_INIT`` default) for the firmware.
"""

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out
from amaranth_soc import wishbone

from tiliqua import midi
from tiliqua.midi.types import Status
from tiliqua.dsp import ASQ

from top.tq_cut.capture import BUF, Capture, CaptureModel
from top.tq_cut.midi_in import CutMidi
from top.tq_cut.perf import LEN_BITS, CutKeys, CutKeysModel, PerfClock

CAPTURE_BASE = 0x800000         # PSRAM byte offset (upper 8 MiB): 2 x 1 MiB
# Silent frames sent once when the capture is ready, ahead of the stream: they
# stay queued in the codec's DAC FIFO (depth 4), so every output has 2 more
# frames (42 us) of slack against runs of slow frames (PSRAM waits behind the
# framebuffer; twin, PLAN.md phase 3). Latency + 2 samples.
PRIME_FRAMES = 2
# Core time: cycles from an input frame's take to its capture output (60 MHz).
# A frame over FRAME_CYCLES (48 kHz) eats into the DAC FIFO slack.
CORE_TIME_BITS = 16
FRAME_CYCLES = 1250
FREE_BEAT = 24000               # 120 BPM
PARAM_BITS = 24


class ParamWrite(data.Struct):
    value: unsigned(PARAM_BITS)
    index: unsigned(8)


class CutCore(wiring.Component):

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))
    i_midi: In(stream.Signature(midi.MidiMessage))
    i_rt: In(stream.Signature(Status.RT))                 # MIDI realtime (clock)
    param: In(stream.Signature(ParamWrite))
    bus: Out(wishbone.Signature(addr_width=22, data_width=32, granularity=8, features={"bte", "cti"}))

    def __init__(self, overrides=None, buf=BUF, midi_kwargs=None, capture_kwargs=None):
        """``overrides``: {param name: initial value} instead of the default
        (renders / tests; the firmware writes every parameter at boot).
        ``buf``: ring buffer length per channel (tests: shorter)."""
        self.overrides = dict(overrides or {})
        self.capture = Capture(buf=buf, base=CAPTURE_BASE, channels=2, **(capture_kwargs or {}))
        self.midi = CutMidi(**(midi_kwargs or {}))
        self.keys = CutKeys()
        self.clock = PerfClock()
        self.free_beat = Signal(LEN_BITS, init=FREE_BEAT, name="free_beat")
        # performance keys allowed to act (bit = note - 12 * fx_octave, 0 .. 23)
        self.perf_mask = Signal(24, init=0xFFFFFF, name="perf_mask")
        # status for the firmware
        self.fx_keys = Signal(24, name="fx_keys")
        self.beat = Signal(LEN_BITS, name="beat")
        # core time (the twin's figure, on the module): window max (cleared by
        # time_clear), frames over FRAME_CYCLES and input frames taken before
        # the last one's output (both saturating, since reset)
        self.time_max = Signal(CORE_TIME_BITS, name="time_max")
        self.time_over = Signal(16, name="time_over")
        self.time_late = Signal(16, name="time_late")
        self.time_clear = Signal(name="time_clear")
        super().__init__()

    def param_table(self):
        """[(name, signal)] in parameter-bus index order."""
        t = [("midi_fx_octave", self.midi.fx_octave),
             ("cut_free_beat", self.free_beat),
             ("perf_mask", self.perf_mask)]
        assert len(t) <= 256
        return t

    def elaborate(self, platform):
        m = Module()
        m.submodules.capture = cap = self.capture
        m.submodules.midi = self.midi
        m.submodules.keys = keys = self.keys
        m.submodules.clock = clk = self.clock

        # parameter registers
        m.d.comb += self.param.ready.eq(1)
        table = self.param_table()
        unknown = set(self.overrides) - {n for n, _ in table}
        assert not unknown, f"unknown parameters: {unknown}"
        regs = {}
        for k, (name, port) in enumerate(table):
            reg = Signal(port.shape(), init=self.overrides.get(name, port.init), name=f"p_{name}")
            with m.If(self.param.valid & (self.param.payload.index == k)):
                m.d.sync += reg.eq(self.param.payload.value[:len(port)])
            regs[name] = reg
        m.d.comb += [self.midi.fx_octave.eq(regs["midi_fx_octave"])]

        # MIDI: performance octave, clock
        wiring.connect(m, wiring.flipped(self.i_midi), self.midi.i)
        wiring.connect(m, wiring.flipped(self.i_rt), clk.rt)
        tick = Signal()
        m.d.comb += [tick.eq(self.i.valid & self.i.ready), clk.tick.eq(tick)]

        # beat (samples per quarter): MIDI clock (24-tick sum, 24 x the last
        # tick during the first quarter), else the free tempo
        # (registered: clock follower -> capture length is not one path)
        p24 = Signal(LEN_BITS + 6)
        m.d.comb += p24.eq((clk.period << 4) + (clk.period << 3))
        lmax = (1 << LEN_BITS) - 1
        with m.If(clk.beat_valid):
            m.d.sync += self.beat.eq(clk.beat)
        with m.Elif(clk.valid):
            m.d.sync += self.beat.eq(Mux(p24 > lmax, lmax, p24))
        with m.Else():
            m.d.sync += self.beat.eq(regs["cut_free_beat"])

        # keys -> capture controls, once per frame (before the capture takes it)
        m.d.comb += [
            self.fx_keys.eq(self.midi.fx_keys),
            keys.tick.eq(tick),
            keys.keys.eq(self.midi.fx_keys & regs["perf_mask"]),
            keys.beat.eq(self.beat),
            cap.active.eq(keys.active),
            cap.retrig.eq(keys.retrig),
            cap.mode.eq(keys.mode),
            cap.repeat.eq(keys.repeat),
            cap.smear.eq(keys.smear),
            cap.length.eq(keys.length),
            cap.span.eq(keys.span),
            cap.speed.eq(keys.speed),
        ]

        # audio: input frame -> capture; keys update on the same handshake, the
        # capture reads its controls a cycle later
        wiring.connect(m, wiring.flipped(self.i), cap.i)
        # DAC FIFO prime (PRIME_FRAMES): once the capture is ready, before its
        # next output (between frames: the capture holds o.valid low)
        prime = Signal(range(PRIME_FRAMES + 1), init=PRIME_FRAMES)
        priming = Signal()
        m.d.comb += priming.eq(cap.ready & (prime != 0) & ~cap.o.valid)
        with m.If(priming):
            m.d.comb += self.o.valid.eq(1)
            with m.If(self.o.ready):
                m.d.sync += prime.eq(prime - 1)
        with m.Else():
            m.d.comb += [
                self.o.valid.eq(cap.o.valid),
                cap.o.ready.eq(self.o.ready),
                self.o.payload.as_value().eq(Cat(cap.o.payload[0].as_value(),
                                                 cap.o.payload[1].as_value(),
                                                 cap.o.payload[0].as_value(),
                                                 cap.o.payload[1].as_value())),
            ]

        # core time: count from the take to the capture output (a take while
        # still busy is a late frame; the count goes on from the first take)
        t_cnt = Signal(CORE_TIME_BITS)
        t_busy = Signal()
        t_done = Signal()
        m.d.comb += t_done.eq(cap.o.valid & cap.o.ready)
        tmax = (1 << CORE_TIME_BITS) - 1
        with m.If(t_busy & (t_cnt != tmax)):
            m.d.sync += t_cnt.eq(t_cnt + 1)
        with m.If(tick & cap.ready):
            with m.If(t_busy & ~t_done):
                with m.If(self.time_late != 0xFFFF):
                    m.d.sync += self.time_late.eq(self.time_late + 1)
            with m.Else():
                m.d.sync += [t_busy.eq(1), t_cnt.eq(0)]
        with m.Elif(t_done):
            m.d.sync += t_busy.eq(0)
        with m.If(t_done & t_busy):
            with m.If((t_cnt > FRAME_CYCLES) & (self.time_over != 0xFFFF)):
                m.d.sync += self.time_over.eq(self.time_over + 1)
        with m.If(self.time_clear):
            m.d.sync += self.time_max.eq(0)
        with m.Elif(t_done & t_busy & (t_cnt > self.time_max)):
            m.d.sync += self.time_max.eq(t_cnt)

        # PSRAM: both capture lines (arbitrated inside the capture block)
        wiring.connect(m, cap.bus, wiring.flipped(self.bus))
        return m


class CutModel:
    """Bit-exact reference for out2 / out3 (= out0 / out1) of ``CutCore`` from the acting keys
    per frame (MIDI decoding / latch not modelled: pass ``keys``) and the beat
    (``beat`` per frame: from the clock or the free tempo). Starts when the
    PSRAM is cleared (the core passes dry before)."""

    def __init__(self, buf=BUF):
        self.cap = CaptureModel(buf, channels=2)
        self.keys = CutKeysModel()

    def step(self, frame, keys, beat):
        ctl = self.keys.step(keys, beat)
        ys, _ = self.cap.step([int(frame[0]), int(frame[1])], **ctl)
        return ys
