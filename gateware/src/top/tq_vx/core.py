# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-VX audio core (phase 4, step 1): the phase 2 blocks as one chain.

    in0 (mic) -> gate -> compressor -> vocoder (voice; out0 = vocoder + dry mix)
    carrier (internal, or in2 with car_src) -> vocoder (carrier)
        -> lo-fi (``lofi.py``) -> slapback (block RAM, ``slap.py``) -> delay -> body (bass channel + saturation, ``body.py``)
        -> limiter (makeup = master level) -> out3

    out0 = carrier, out1 = vocal envelope CV (0 .. 5 V), out2 = gate CV (5 V
    while the gate is open).

Blocks are connected by streams; each holds one sample, so the chain is
pipelined (throughput = the slowest block, the vocoder at ~880 of 1250 clocks).
Compressor and limiter are the two channels of one ``DynamicsBank``. The delay
owns the PSRAM port (``bus``) at ``DELAY_BASE``. The stutter / reverse capture
buffer (``capture.py``) was removed from the chain for FPGA space (2026-12-07,
PLAN.md); the block and its tests stay. The drive (``drive.py``) was removed
the same way on 2026-12-19 (user: focus on delay / reverb).

Parameters: every block parameter is a register written over one parameter
bus (``param``: 8-bit index + 24-bit value, sign-extended where signed),
initialised to the block's default. ``param_table()`` lists them in index
order; ``top.py`` turns it into Rust constants (``P_<NAME>`` index,
``P_<NAME>_INIT`` default) for the firmware, so the table is the single source.
"""

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out
from amaranth_soc import wishbone

from tiliqua import midi
from tiliqua.midi.types import Status
from tiliqua.dsp import ASQ

from top.tq_vx.body import Body
from top.tq_vx.carrier import N_VOICES, Carrier
from top.tq_vx.delay import DigitalDelay
from top.tq_vx.dtime import DelayTimeCtl
from top.tq_vx.dynamics import COMP_DEFAULTS, LIMIT_DEFAULTS, PARAMS as DYN_PARAMS, DynamicsBank
from top.tq_vx.gate import NoiseGate
from top.tq_vx.midi_in import VxMidi
from top.tq_vx.perf import (KEY_HOLD, KEY_TIME_HALF, PerfClock, apply_overrides, overridden_params,
                            sync_lengths)
from top.tq_vx.lofi import Lofi
from top.tq_vx.slap import Slapback
from top.tq_vx.vocoder import Vocoder

DELAY_BASE = 0x800000           # PSRAM byte offsets (upper 8 MiB, as the stock sampler)
DELAY_LEN = 1 << 20             # 21.8 s

GATE_HIGH = 20000               # 5 V (4000 per volt)
# Gate CV (out2) ramps by ``gate_cv_step`` per sample instead of jumping: a 5 V
# step on a patched cable clicked (user, rack module, 2026-12-18). Default 2 ms.
GATE_CV_STEP = -(-GATE_HIGH // 96)


def gate_cv_next(cv, is_open, step):
    """Next out2 value (model of the core's ramp)."""
    return min(cv + step, GATE_HIGH) if is_open else max(cv - step, 0)
PARAM_BITS = 24


class ParamWrite(data.Struct):
    value: unsigned(PARAM_BITS)
    index: unsigned(8)


class VxCore(wiring.Component):

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))
    i_midi: In(stream.Signature(midi.MidiMessage))
    i_rt: In(stream.Signature(Status.RT))                 # MIDI realtime (clock)
    param: In(stream.Signature(ParamWrite))
    bus: Out(wishbone.Signature(addr_width=22, data_width=32, granularity=8, features={"bte", "cti"}))

    TAPS = ("gate", "comp", "voc", "lofi", "slap", "dly", "body", "gr0", "gr1")

    def __init__(self, overrides=None, debug_taps=None):
        """``overrides``: {param name: initial value} instead of the block
        default (renders / tests; the firmware writes every parameter at boot)."""
        self.overrides = dict(overrides or {})
        # tests only: up to 3 stage outputs (``TAPS``) on out0..out2 instead of
        # carrier / CV, each latched when that stage hands its sample on
        self.debug_taps = list(debug_taps or [])
        assert len(self.debug_taps) <= 3 and all(t in self.TAPS for t in self.debug_taps)
        self.gate = NoiseGate()
        self.dyn = DynamicsBank([COMP_DEFAULTS, LIMIT_DEFAULTS])   # ch 0 compressor, ch 1 limiter
        self.carrier = Carrier()
        self.vocoder = Vocoder()
        self.lofi = Lofi()
        self.slap = Slapback()
        self.delay = DigitalDelay(max_delay=DELAY_LEN, base=DELAY_BASE)
        self.body = Body()
        self.car_src = Signal(init=0, name="car_src")             # 0 internal carrier, 1 in2
        self.midi = VxMidi()
        self.dtime = DelayTimeCtl()                                # in1 -> delay time
        # performance keys allowed to act (bit = note % 12): the firmware masks
        # the keys of effects that are switched off (PERFORM page)
        self.perf_mask = Signal(12, init=0xFFF, name="perf_mask")
        self.gate_cv_step = Signal(16, init=GATE_CV_STEP, name="gate_cv_step")
        # held performance-octave keys (bit = note % 12), for the momentary actions
        self.fx_keys = self.midi.fx_keys
        super().__init__()

    def param_table(self):
        """[(name, signal)] in parameter-bus index order."""
        t = []

        def block(prefix, blk, names=None, rename=None):
            for pname, member in blk.signature.members.items():
                if not member.is_port or member.flow != In:
                    continue
                if names is not None and pname not in names:
                    continue
                nm = (rename or {}).get(pname, pname)
                t.append((f"{prefix}_{nm}", getattr(blk, pname)))

        block("midi", self.midi)
        block("gate", self.gate)
        block("comp", self.dyn, [f"{k}_0" for k in DYN_PARAMS], {f"{k}_0": k for k in DYN_PARAMS})
        block("car", self.carrier)
        t.append(("car_src", self.car_src))
        block("voc", self.vocoder)
        block("lofi", self.lofi)
        block("slap", self.slap)
        block("dly", self.delay)
        block("dtime", self.dtime)
        block("body", self.body)
        block("lim", self.dyn, [f"{k}_1" for k in DYN_PARAMS], {f"{k}_1": k for k in DYN_PARAMS})
        t.append(("perf_mask", self.perf_mask))
        t.append(("gate_cv_step", self.gate_cv_step))
        assert len(t) <= 256
        return t

    def elaborate(self, platform):
        m = Module()
        for name in ("midi", "dtime", "gate", "dyn", "carrier", "vocoder", "lofi", "slap", "delay", "body"):
            m.submodules[name] = getattr(self, name)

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

        # performance octave: held FX keys override menu values (perf.py);
        # synced lengths from the MIDI clock (fallback: menu chop period = 1/16)
        m.submodules.perf_clock = pclk = PerfClock()
        wiring.connect(m, wiring.flipped(self.i_rt), pclk.rt)
        m.d.comb += pclk.tick.eq(self.i.valid & self.i.ready)
        lengths = sync_lengths(m, pclk.period, pclk.valid, regs["gate_chop_period"])
        keys = Signal(12, name="perf_keys")
        m.d.comb += keys.eq(self.fx_keys & self.perf_mask)
        eff = apply_overrides(m, keys, {p: regs[p] for p in overridden_params()}, lengths)
        # G#: chord hold
        m.d.comb += self.midi.hold.eq(keys[KEY_HOLD])

        # delay time from in1 (CV / gate clock / MIDI clock), else the menu time
        dt = self.dtime
        m.d.comb += [
            dt.tick.eq(self.i.valid & self.i.ready),
            dt.cv.eq(self.i.payload[1].as_value().as_signed()),
            dt.midi_period.eq(pclk.period),
            dt.midi_valid.eq(pclk.valid),
            dt.midi_stb.eq(pclk.stb),
        ]
        dly_t = Signal.like(regs["dly_time"], name="eff_dly_time")
        # registered (timing: MIDI clock follower -> dtime -> delay address was a critical path)
        # D#: half the time (after the in1 time)
        t_in = Signal.like(regs["dly_time"], name="dly_t_in")
        m.d.comb += t_in.eq(Mux(dt.valid, dt.time, regs["dly_time"]))
        m.d.sync += dly_t.eq(Mux(keys[KEY_TIME_HALF], t_in >> 1, t_in))
        eff["dly_time"] = dly_t
        for name, port in table:
            m.d.comb += port.eq(eff.get(name, regs[name]))

        # PSRAM: the delay
        wiring.connect(m, self.delay.bus, wiring.flipped(self.bus))

        g, dyn, car, v = self.gate, self.dyn, self.carrier, self.vocoder
        dl, bd, sl, lf = self.delay, self.body, self.slap, self.lofi

        # input frame: forks to the gate (in0) and the carrier tick; in2 kept
        # for the external carrier
        in2 = Signal(signed(16))
        m.d.comb += [
            g.i.payload.eq(self.i.payload[0]),
            g.i.valid.eq(self.i.valid & car.tick.ready),
            car.tick.valid.eq(self.i.valid & g.i.ready),
            car.tick.payload.eq(1),
            self.i.ready.eq(g.i.ready & car.tick.ready),
        ]
        with m.If(self.i.valid & self.i.ready):
            m.d.sync += in2.eq(self.i.payload[2].as_value().as_signed())
        wiring.connect(m, g.o, dyn.i_0)
        # compressed voice, held for the body's envelope (bass channel)
        voice_s = Signal(signed(16))
        with m.If(dyn.o_0.valid & dyn.o_0.ready):
            m.d.sync += voice_s.eq(dyn.o_0.payload.as_value().as_signed())

        # compressed voice + carrier join into the vocoder; the carrier sample is
        # held for out0
        carrier_s = Signal(signed(16))
        car_sel = Signal(signed(16))
        m.d.comb += car_sel.eq(Mux(self.car_src, in2, car.o.payload.as_value().as_signed()))
        m.d.comb += [
            v.i.valid.eq(dyn.o_0.valid & car.o.valid),
            dyn.o_0.ready.eq(v.i.ready & car.o.valid),
            car.o.ready.eq(v.i.ready & dyn.o_0.valid),
            v.i.payload[0].eq(dyn.o_0.payload),
            v.i.payload[1].as_value().eq(car_sel),
        ]
        with m.If(v.i.valid & v.i.ready):
            m.d.sync += carrier_s.eq(car_sel)

        # the vocoder's out0 is already the dry + vocoder mix (voc_dry_level)
        wiring.connect(m, v.o, lf.i)
        wiring.connect(m, lf.o, sl.i)
        wiring.connect(m, sl.o, dl.i)
        # body: delay output + held carrier / voice -> bass channel + saturation
        m.d.comb += [
            bd.i.valid.eq(dl.o.valid),
            dl.o.ready.eq(bd.i.ready),
            bd.i.payload[0].eq(dl.o.payload[0]),
            bd.i.payload[1].as_value().eq(carrier_s),
            bd.i.payload[2].as_value().eq(voice_s),
        ]
        # the limiter's (slewed) makeup is the master level
        m.d.comb += [
            dyn.i_1.valid.eq(bd.o.valid),
            bd.o.ready.eq(dyn.i_1.ready),
            dyn.i_1.payload.eq(bd.o.payload[0]),
        ]

        # debug taps
        taps = {}
        for name, strm, lane in (("gate", g.o, None), ("comp", dyn.o_0, None),
                                 ("voc", v.o, 0), ("lofi", lf.o, 0), ("slap", sl.o, 0), ("dly", dl.o, 0), ("body", bd.o, 0)):
            if name in self.debug_taps:
                r = Signal(signed(16), name=f"tap_{name}")
                val = strm.payload.as_value() if lane is None else strm.payload[lane].as_value()
                with m.If(strm.valid & strm.ready):
                    m.d.sync += r.eq(val)
                taps[name] = r
        for name, sig in (("gr0", dyn.gr_0), ("gr1", dyn.gr_1)):
            if name in self.debug_taps:
                taps[name] = sig

        # output frame
        env_cv = Signal(signed(16))
        m.d.comb += env_cv.eq((g.env >> 1) + (g.env >> 3))               # 0 .. ~5 V
        m.d.comb += [
            self.o.valid.eq(dyn.o_1.valid),
            dyn.o_1.ready.eq(self.o.ready),
        ]
        # gate CV: linear ramp toward 5 V / 0 V, one step per output frame
        gate_cv = Signal(unsigned(15))
        up = Signal(unsigned(17))
        down = Signal(signed(17))
        m.d.comb += [up.eq(gate_cv + regs["gate_cv_step"]), down.eq(gate_cv - regs["gate_cv_step"])]
        with m.If(self.o.valid & self.o.ready):
            with m.If(g.is_open):
                m.d.sync += gate_cv.eq(Mux(up >= GATE_HIGH, GATE_HIGH, up))
            with m.Else():
                m.d.sync += gate_cv.eq(Mux(down <= 0, 0, down))
        lanes = [carrier_s, env_cv, gate_cv]
        for k, t in enumerate(self.debug_taps):
            lanes[k] = taps[t]
        # every lane exactly 16 bits (a narrower expression would shift the
        # lanes above it: the 15-bit gate constant once halved out3)
        lane_sigs = []
        for k, v in enumerate(lanes + [dyn.o_1.payload.as_value()]):
            ls = Signal(signed(16), name=f"lane{k}")
            m.d.comb += ls.eq(v)
            lane_sigs.append(ls)
        m.d.comb += self.o.payload.as_value().eq(Cat(*lane_sigs))

        # MIDI: FX octave split, voice tracker -> carrier voices, pitch bend
        wiring.connect(m, wiring.flipped(self.i_midi), self.midi.i)
        for v in range(N_VOICES):
            m.d.comb += [car.notes[v].eq(self.midi.notes[v]), car.gates[v].eq(self.midi.gates[v])]
        m.d.comb += car.bend.eq(self.midi.bend)
        return m


class ChainModel:
    """Bit-exact reference for out3 (and out0, out2) of ``VxCore``: the block models
    composed in chain order. ``params``: {param name: value} as on the
    parameter bus (applied from the first sample). The delay is
    modelled from the moment its PSRAM is cleared (the gateware passes dry
    before); with ``dly_level`` = 0 it is an exact pass-through either way. The internal carrier is not modelled: use
    ``car_src`` = 1 (carrier from in2)."""

    def __init__(self, params=None):
        from top.tq_vx import body, delay, dynamics, gate, lofi, slap, vocoder
        self.p = dict(params or {})
        assert self.p.get("car_src", 0) == 1, "ChainModel needs the external carrier (car_src = 1)"

        def sub(prefix):
            n = len(prefix) + 1
            return {k[n:]: v for k, v in self.p.items() if k.startswith(prefix + "_")}

        self.gate = gate.GateModel(**sub("gate"))
        self.comp = dynamics.DynamicsModel(dynamics.COMP_DEFAULTS, **sub("comp"))
        self.voc = vocoder.VocoderModel()
        self.voc.p.update(sub("voc"))
        self.lofi = lofi.LofiModel(**sub("lofi"))
        self.slap = slap.SlapModel(**sub("slap"))
        self.dly = delay.DelayModel(DELAY_LEN, **sub("dly"))
        self.body = body.BodyModel(**sub("body"))
        self.lim = dynamics.DynamicsModel(dynamics.LIMIT_DEFAULTS, **sub("lim"))
        self.gate_cv = 0

    def step(self, frame):
        x, in2 = int(frame[0]), int(frame[2])
        y, _, _ = self.gate.step(x)
        y, _ = self.comp.step(y)
        voice, carrier = y, in2         # held in the core when the stage hands them on
        y, _, _ = self.voc.step(y, in2)
        y, _ = self.lofi.step(y)
        y, _ = self.slap.step(y)
        y, _ = self.dly.step(y)
        y, _, _ = self.body.step(y, carrier, voice)
        y, _ = self.lim.step(y)
        cv = self.gate_cv
        self.gate_cv = gate_cv_next(cv, self.gate.is_open, self.p.get("gate_cv_step", GATE_CV_STEP))
        return y, in2, cv
