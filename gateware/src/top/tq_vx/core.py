# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
TQ-VX audio core (phase 4, step 1): the phase 2 blocks as one chain.

    in0 (mic) -> gate -> compressor -> drive -+-> dry ---------------+
                                              +-> vocoder (voice)    +-> mix -> capture -> delay
    carrier (internal, or in2 with car_src) -> vocoder (carrier) ----+       -> limiter (makeup = master level) -> out3

    out0 = carrier, out1 = vocal envelope CV (0 .. 5 V), out2 = gate CV (5 V
    while the gate is open).

Blocks are connected by streams; each holds one sample, so the chain is
pipelined (throughput = the slowest block, the vocoder at ~880 of 1250 clocks).
Compressor and limiter are the two channels of one ``DynamicsBank``. Delay and
capture share one PSRAM port (``bus``, wishbone arbiter): delay at
``DELAY_BASE``, capture at ``CAPTURE_BASE``.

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

from top.tq_vx.capture import Capture
from top.tq_vx.carrier import N_VOICES, Carrier
from top.tq_vx.delay import DigitalDelay
from top.tq_vx.drive import Drive
from top.tq_vx.dtime import DelayTimeCtl
from top.tq_vx.dynamics import COMP_DEFAULTS, LIMIT_DEFAULTS, PARAMS as DYN_PARAMS, DynamicsBank
from top.tq_vx.gate import NoiseGate
from top.tq_vx.midi_in import VxMidi
from top.tq_vx.mix import ONE, Mix
from top.tq_vx.perf import PerfClock, apply_overrides, overridden_params, sync_lengths
from top.tq_vx.vocoder import Vocoder

DELAY_BASE = 0x800000           # PSRAM byte offsets (upper 8 MiB, as the stock sampler)
CAPTURE_BASE = 0xA00000
DELAY_LEN = 1 << 20             # 21.8 s
CAPTURE_LEN = 1 << 18           # 5.5 s

GATE_HIGH = 20000               # 5 V (4000 per volt)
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

    TAPS = ("gate", "comp", "drive", "voc", "mix", "cap", "dly", "gr0", "gr1")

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
        self.drive = Drive()
        self.carrier = Carrier()
        self.vocoder = Vocoder()
        self.mix = Mix(2, [ONE, ONE])                              # dry, vocoder
        self.capture = Capture(buf=CAPTURE_LEN, base=CAPTURE_BASE)
        self.delay = DigitalDelay(max_delay=DELAY_LEN, base=DELAY_BASE)
        self.car_src = Signal(init=0, name="car_src")             # 0 internal carrier, 1 in2
        self.midi = VxMidi()
        self.dtime = DelayTimeCtl()                                # in1 -> delay time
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
        block("drive", self.drive)
        block("car", self.carrier)
        t.append(("car_src", self.car_src))
        block("voc", self.vocoder)
        block("mix", self.mix, rename={"level0": "dry", "level1": "voc"})
        block("cap", self.capture)
        block("dly", self.delay)
        block("dtime", self.dtime)
        block("lim", self.dyn, [f"{k}_1" for k in DYN_PARAMS], {f"{k}_1": k for k in DYN_PARAMS})
        assert len(t) <= 256
        return t

    def elaborate(self, platform):
        m = Module()
        for name in ("midi", "dtime", "gate", "dyn", "drive", "carrier", "vocoder", "mix", "capture",
                     "delay"):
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
        eff = apply_overrides(m, self.fx_keys, {p: regs[p] for p in overridden_params()}, lengths)

        # delay time from in1 (CV / gate clock / MIDI clock), else the menu time
        dt = self.dtime
        m.d.comb += [
            dt.tick.eq(self.i.valid & self.i.ready),
            dt.cv.eq(self.i.payload[1].as_value().as_signed()),
            dt.midi_period.eq(pclk.period),
            dt.midi_valid.eq(pclk.valid),
        ]
        dly_t = Signal.like(regs["dly_time"], name="eff_dly_time")
        m.d.comb += dly_t.eq(Mux(dt.valid, dt.time, regs["dly_time"]))
        eff["dly_time"] = dly_t
        for name, port in table:
            m.d.comb += port.eq(eff.get(name, regs[name]))

        # PSRAM: delay + capture on one port
        m.submodules.arbiter = arb = wishbone.Arbiter(addr_width=22, data_width=32, granularity=8,
                                                      features={"bte", "cti"})
        arb.add(self.delay.bus)
        arb.add(self.capture.bus)
        wiring.connect(m, arb.bus, wiring.flipped(self.bus))

        g, dyn, d, car, v = self.gate, self.dyn, self.drive, self.carrier, self.vocoder
        mx, cap, dl = self.mix, self.capture, self.delay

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
        wiring.connect(m, dyn.o_0, d.i)

        # drive output + carrier join into the vocoder; the dry sample and the
        # carrier sample are held for the mix / out0
        carrier_s = Signal(signed(16))
        car_sel = Signal(signed(16))
        m.d.comb += car_sel.eq(Mux(self.car_src, in2, car.o.payload.as_value().as_signed()))
        dry = Signal(signed(16))
        m.d.comb += [
            v.i.valid.eq(d.o.valid & car.o.valid),
            d.o.ready.eq(v.i.ready & car.o.valid),
            car.o.ready.eq(v.i.ready & d.o.valid),
            v.i.payload[0].eq(d.o.payload),
            v.i.payload[1].as_value().eq(car_sel),
        ]
        with m.If(v.i.valid & v.i.ready):
            m.d.sync += [dry.eq(d.o.payload.as_value().as_signed()), carrier_s.eq(car_sel)]

        # dry + vocoder
        m.d.comb += [
            mx.i.valid.eq(v.o.valid),
            v.o.ready.eq(mx.i.ready),
            mx.i.payload[0].as_value().eq(dry),
            mx.i.payload[1].eq(v.o.payload[0]),
        ]
        wiring.connect(m, mx.o, cap.i)
        wiring.connect(m, cap.o, dl.i)
        # the limiter's (slewed) makeup is the master level
        m.d.comb += [
            dyn.i_1.valid.eq(dl.o.valid),
            dl.o.ready.eq(dyn.i_1.ready),
            dyn.i_1.payload.eq(dl.o.payload[0]),
        ]

        # debug taps
        taps = {}
        for name, strm, lane in (("gate", g.o, None), ("comp", dyn.o_0, None), ("drive", d.o, None),
                                 ("voc", v.o, 0), ("mix", mx.o, 0), ("cap", cap.o, 0),
                                 ("dly", dl.o, 0)):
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
        lanes = [carrier_s, env_cv, Mux(g.is_open, GATE_HIGH, 0)[:16]]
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
    """Bit-exact reference for out3 (and out0) of ``VxCore``: the block models
    composed in chain order. ``params``: {param name: value} as on the
    parameter bus (applied from the first sample). Delay and capture are
    modelled from the moment their PSRAM is cleared (the gateware passes dry
    before); with ``dly_level`` = 0 and ``cap_active`` = 0 both are exact
    pass-throughs either way. The internal carrier is not modelled: use
    ``car_src`` = 1 (carrier from in2)."""

    def __init__(self, params=None):
        from top.tq_vx import capture, delay, drive, dynamics, gate, mix, vocoder
        self.p = dict(params or {})
        assert self.p.get("car_src", 0) == 1, "ChainModel needs the external carrier (car_src = 1)"

        def sub(prefix):
            n = len(prefix) + 1
            return {k[n:]: v for k, v in self.p.items() if k.startswith(prefix + "_")}

        self.gate = gate.GateModel(**sub("gate"))
        self.comp = dynamics.DynamicsModel(dynamics.COMP_DEFAULTS, **sub("comp"))
        self.drive = drive.DriveModel(**sub("drive"))
        self.voc = vocoder.VocoderModel()
        self.voc.p.update(sub("voc"))
        mp = sub("mix")
        self.mix = mix.MixModel(2, [ONE, ONE], **{f"level{i}": mp[k] for i, k in enumerate(("dry", "voc"))
                                                   if k in mp})
        self.cap = capture.CaptureModel(CAPTURE_LEN)
        self.cap.p.update(sub("cap"))
        self.dly = delay.DelayModel(DELAY_LEN, **sub("dly"))
        self.lim = dynamics.DynamicsModel(dynamics.LIMIT_DEFAULTS, **sub("lim"))

    def step(self, frame):
        x, in2 = int(frame[0]), int(frame[2])
        y, _, _ = self.gate.step(x)
        y, _ = self.comp.step(y)
        y = self.drive.step(y)
        v, _, _ = self.voc.step(y, in2)
        y = self.mix.step([y, v])
        y, _ = self.cap.step(y)
        y, _ = self.dly.step(y)
        y, _ = self.lim.step(y)
        return y, in2
