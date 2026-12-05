# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Phase 3 resource probe: every phase 2 block in one SoC build, wired as the
planned chain (not the final integration: no voice tracker, no CSR map, no mix).

    in0 -> gate -> compressor -> drive -> vocoder (carrier on in1) -> capture
        -> delay -> limiter -> out3

All block parameters (and the carrier's notes / gates) come from one long shift
register that shifts in the ``level`` CSR every sample, so synthesis cannot
constant-fold any of them; its flip-flops stand in for the CSR storage the real
integration needs. Delay (2^20 samples) and capture (2^18) are PSRAM masters.

Build (from ``gateware/``)::

    TQVX_PROBE=1 pdm run tq-vx build --hw r5 --name tq-vx-probe

Then read ``build/tq-vx-probe-r5/top.tim``. Not for flashing.
"""

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua import midi
from tiliqua.dsp import ASQ

from top.tq_vx.capture import Capture
from top.tq_vx.carrier import Carrier, N_VOICES
from top.tq_vx.delay import DigitalDelay
from top.tq_vx.drive import Drive
from top.tq_vx.dynamics import COMP_DEFAULTS, LIMIT_DEFAULTS, DynamicsBank
from top.tq_vx.gate import NoiseGate
from top.tq_vx.top import VxSoc
from top.tq_vx.vocoder import Vocoder

DELAY_BASE = 0x800000           # PSRAM byte offsets (as the stock sampler: upper 8 MiB)
CAPTURE_BASE = 0xA00000


class ProbeCore(wiring.Component):

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))
    i_midi: In(stream.Signature(midi.MidiMessage))
    level: In(unsigned(16), init=1 << 15)

    def __init__(self):
        self.gate = NoiseGate()
        self.dyn = DynamicsBank([COMP_DEFAULTS, LIMIT_DEFAULTS])   # ch 0 compressor, ch 1 limiter
        self.drive = Drive()
        self.carrier = Carrier()
        self.vocoder = Vocoder()
        self.capture = Capture(buf=1 << 18, base=CAPTURE_BASE)
        self.delay = DigitalDelay(max_delay=1 << 20, base=DELAY_BASE)
        super().__init__()

    def blocks(self):
        return dict(gate=self.gate, dyn=self.dyn, drive=self.drive, carrier=self.carrier,
                    vocoder=self.vocoder, capture=self.capture, delay=self.delay)

    def param_ports(self):
        ports = []
        for name, blk in self.blocks().items():
            for pname, member in blk.signature.members.items():
                if not member.is_port or member.flow != In:
                    continue
                ports.append(getattr(blk, pname))
        ports += self.carrier.notes + self.carrier.gates
        return ports

    def elaborate(self, platform):
        m = Module()
        for name, blk in self.blocks().items():
            m.submodules[name] = blk

        # parameter shift register, fed from the level CSR once per sample
        ports = self.param_ports()
        total = sum(len(p) for p in ports)
        sr = Signal(total)
        stb = Signal()
        m.d.comb += stb.eq(self.i.valid & self.i.ready)
        with m.If(stb):
            m.d.sync += sr.eq(Cat(self.level, sr[:-16]))
        off = 0
        for p in ports:
            m.d.comb += p.eq(sr[off:off + len(p)])
            off += len(p)

        g, d, car, v = self.gate, self.drive, self.carrier, self.vocoder
        cap, dl = self.capture, self.delay
        c_i, c_o, lim_i, lim_o = self.dyn.i_0, self.dyn.o_0, self.dyn.i_1, self.dyn.o_1

        # input frame forks to the gate (in0) and the carrier tick
        m.d.comb += [
            g.i.payload.eq(self.i.payload[0]),
            g.i.valid.eq(self.i.valid & car.tick.ready),
            car.tick.valid.eq(self.i.valid & g.i.ready),
            car.tick.payload.eq(1),
            self.i.ready.eq(g.i.ready & car.tick.ready),
            self.i_midi.ready.eq(1),
        ]
        wiring.connect(m, g.o, c_i)
        wiring.connect(m, c_o, d.i)

        # drive output + carrier join into the vocoder
        m.d.comb += [
            v.i.valid.eq(d.o.valid & car.o.valid),
            d.o.ready.eq(v.i.ready & car.o.valid),
            car.o.ready.eq(v.i.ready & d.o.valid),
            v.i.payload[0].eq(d.o.payload),
            v.i.payload[1].eq(car.o.payload),
        ]
        wiring.connect(m, v.o, cap.i)
        wiring.connect(m, cap.o, dl.i)
        m.d.comb += [
            lim_i.valid.eq(dl.o.valid),
            dl.o.ready.eq(lim_i.ready),
            lim_i.payload.eq(dl.o.payload[0]),
            self.o.valid.eq(lim_o.valid),
            lim_o.ready.eq(self.o.ready),
            self.o.payload[3].eq(lim_o.payload),
            self.o.payload[0].eq(dl.o.payload[1]),
        ]
        return m


class ProbeSoc(VxSoc):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.probe = ProbeCore()
        self.psram_periph.add_master(self.probe.delay.bus)
        self.psram_periph.add_master(self.probe.capture.bus)

    def make_core(self):
        return self.probe
