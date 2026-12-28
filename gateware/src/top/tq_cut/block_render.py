# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Block-level WAV render: stream a WAV through one audio block with Verilator.

Any component with the usual 4-lane ASQ streams works (``i`` / ``o``:
``stream.Signature(data.ArrayLayout(ASQ, 4))``): ``CutCore``, the stock cores in
``top/dsp/top.py`` (Mirror, Vocoder, Pitch, SRAM delays / diffuser, ...), REZO,
our own blocks. Fixed parameters (scalar ``In`` ports) are tied off with
``--param`` at build time; every parameter set is its own cached build in
``build/cut_block/<hash>/`` (hash of Verilog + harness + Verilator version).

Input frame k goes in at the start of audio frame k (``--period`` clocks per
frame, 1250 = 48 kHz at 60 MHz); every output transfer is recorded with the
frame it happened in. Output WAV: one row per input frame (4 channels, last
output of that frame; 0 if none), so ``out[k]`` lines up with ``in[k]`` and
the added delay of a block is the onset offset (``--latency``, click input).

Usage (from ``gateware/``)::

    pdm run python -m top.tq_cut.block_render --core top.dsp.top:Mirror \\
        --in ../../corpus/synth/impulse.wav --out build/cut_block/mirror.wav --latency
    pdm run python -m top.tq_cut.block_render --core top.tq_cut.core:CutCore \\
        --param level=16384 --in ../../corpus/vocal/spoken_m2_tenor.wav --out build/cut_block/half.wav

Input WAV: 48 kHz 16-bit; channel c -> in<c> (mono = in0 only). ``--cv in1=2.5``
sets a constant (volts) on a lane the WAV doesn't cover. Requires ``verilator``.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from amaranth import Const, Elaboratable, Module, Signal, unsigned
from amaranth.back import verilog
from amaranth.lib import wiring
from amaranth.lib.memory import Memory
from amaranth.lib.wiring import In
from amaranth_soc import wishbone

from top.tq_cut import wavio

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "block_harness.cpp")
BUILD_ROOT = os.path.join("build", "cut_block")
PERIOD = 1250       # clocks per audio frame: 60 MHz / 48 kHz


class SimPSRAM(wiring.Component):
    """Functional PSRAM model for block renders (after ``tiliqua.test.psram.FakePSRAM``):
    classic + burst Wishbone with a fixed access latency, ``storage_words`` of
    storage, addresses wrap. Not timing-accurate: no refresh, no sharing with
    CPU / video (that is the full-SoC twin's job)."""

    def __init__(self, *, addr_width=22, data_width=32, storage_words=1 << 20, latency_cycles=8):
        self.latency_cycles = latency_cycles
        self.storage_words = storage_words
        super().__init__({"bus": In(wishbone.Signature(
            addr_width=addr_width, data_width=data_width, granularity=8,
            features={"cti", "bte"}))})

    def elaborate(self, platform):
        m = Module()
        bus = self.bus
        aw = (self.storage_words - 1).bit_length()
        m.submodules.memory = memory = Memory(shape=unsigned(len(bus.dat_w)),
                                              depth=self.storage_words, init=[])
        wr = memory.write_port(granularity=8)
        rd = memory.read_port()
        latency = Signal(range(self.latency_cycles + 1))
        in_burst = Signal()
        m.d.comb += [
            rd.addr.eq(bus.adr[:aw]),
            wr.addr.eq(bus.adr[:aw]),
            wr.data.eq(bus.dat_w),
            bus.dat_r.eq(rd.data),
        ]
        m.d.sync += wr.en.eq(0)
        with m.FSM():
            with m.State("IDLE"):
                m.d.sync += [bus.ack.eq(0), latency.eq(0), in_burst.eq(0)]
                with m.If(bus.cyc & bus.stb):
                    m.d.sync += in_burst.eq(bus.cti != wishbone.CycleType.CLASSIC)
                    m.next = "LATENCY"
            with m.State("LATENCY"):
                m.d.sync += latency.eq(latency + 1)
                with m.If(latency == self.latency_cycles - 1):
                    m.next = "RESPOND"
            with m.State("RESPOND"):
                m.d.sync += bus.ack.eq(1)
                with m.If(bus.we):
                    m.d.sync += wr.en.eq(bus.sel)
                with m.If(bus.ack):
                    m.d.comb += rd.addr.eq(bus.adr[:aw] + 1)
                with m.If(in_burst):
                    with m.If(bus.cti == wishbone.CycleType.END_OF_BURST):
                        m.d.sync += bus.ack.eq(0)
                        m.next = "IDLE"
                with m.Else():
                    m.next = "IDLE"
        return m


def resolve(block, name):
    """``"levels[3]"`` / ``"drive"`` -> the Value it names (port or attribute)."""
    attr, _, idx = name.partition("[")
    target = getattr(block, attr)
    if idx:
        target = target[int(idx.rstrip("]"))]
    v = target.as_value() if hasattr(target, "as_value") else target
    if not isinstance(v, Signal) and not hasattr(v, "eq"):
        raise ValueError(f"{type(block).__name__}.{name} is not a signal")
    return v


class BlockWrapper(Elaboratable):
    """Flat 64-bit stream ports around ``block``. ``params``: raw values for
    scalar ``In`` ports or plain signal attributes (``"levels[3]"``); other
    input ports stay at 0, attributes at their init. A block with a PSRAM
    ``bus`` gets a ``SimPSRAM``."""

    def __init__(self, block, params=None):
        self.block = block
        self.params = dict(params or {})
        self.i_payload = Signal(64)
        self.i_valid = Signal()
        self.i_ready = Signal()
        self.o_payload = Signal(64)
        self.o_valid = Signal()
        self.o_ready = Signal()
        for name in self.params:
            resolve(block, name)    # fail early on typos

    def ports(self):
        return [self.i_payload, self.i_valid, self.i_ready,
                self.o_payload, self.o_valid, self.o_ready]

    def elaborate(self, platform):
        m = Module()
        m.submodules.block = b = self.block
        w_i = len(b.i.payload.as_value())
        w_o = len(b.o.payload.as_value())
        m.d.comb += [
            b.i.payload.as_value().eq(self.i_payload[:w_i]),
            b.i.valid.eq(self.i_valid),
            self.i_ready.eq(b.i.ready),
            self.o_payload.eq(b.o.payload.as_value()),
            self.o_valid.eq(b.o.valid),
            b.o.ready.eq(self.o_ready),
        ]
        # keep clk / rst ports even for purely combinational blocks (Mirror)
        alive = Signal()
        m.d.sync += alive.eq(~alive)
        for name, value in self.params.items():
            v = resolve(b, name)
            m.d.comb += v.eq(Const(value, len(v)))
        if "bus" in b.signature.members:
            m.submodules.psram = psram = SimPSRAM()
            wiring.connect(m, b.bus, psram.bus)
        return m


def load_core(spec, kwargs=None):
    """``"module.path:Class"`` or ``"path/to/file.py:Class"`` -> instance
    (kwargs passed to the constructor). A file is imported with its own
    directory on ``sys.path`` (reference clones, e.g. REZO)."""
    mod, _, cls = spec.rpartition(":")
    if mod.endswith(".py"):
        path = os.path.abspath(mod)
        sys.path.insert(0, os.path.dirname(path))
        name = "cutref_" + hashlib.sha1(path.encode()).hexdigest()[:8]
        module_spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
    else:
        # some top.py files import their sibling modules directly
        sys.path.insert(0, os.path.dirname(importlib.util.find_spec(mod).origin))
        module = importlib.import_module(mod)
    return getattr(module, cls)(**(kwargs or {}))


def build(core, kwargs=None, params=None, verbose=False):
    """Generate Verilog + build the harness (cached). Returns the binary path."""
    wrapper = BlockWrapper(load_core(core, kwargs), params)
    v = verilog.convert(wrapper, name="block", ports=wrapper.ports(), emit_src=False)
    harness = open(HARNESS).read()
    version = subprocess.run(["verilator", "--version"], capture_output=True,
                             text=True, check=True).stdout
    key = hashlib.sha256((v + harness + version).encode()).hexdigest()[:12]
    out_dir = os.path.abspath(os.path.join(BUILD_ROOT, key))
    binary = os.path.join(out_dir, "obj_dir", "Vblock")
    if os.path.exists(binary):
        return binary
    # build privately, then rename into place (parallel pytest workers)
    os.makedirs(BUILD_ROOT, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=f"{key}-", dir=os.path.abspath(BUILD_ROOT))
    with open(os.path.join(tmp_dir, "block.v"), "w") as f:
        f.write(v)
    with open(os.path.join(tmp_dir, "block.json"), "w") as f:
        json.dump({"core": core, "kwargs": kwargs or {}, "params": params or {}}, f)
    shutil.copy(HARNESS, os.path.join(tmp_dir, "block_harness.cpp"))
    cmd = ["verilator", "--cc", "--exe", "--build", "-j", "0", "-O3",
           "--x-assign", "0", "--x-initial", "0",
           "-Wno-fatal", "-Wno-lint", "-Wno-style",
           "--top-module", "block", "-CFLAGS", "-O2",
           "block.v", "block_harness.cpp"]
    result = subprocess.run(cmd, cwd=tmp_dir, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(os.path.join(tmp_dir, "obj_dir", "Vblock")):
        raise RuntimeError("verilator build failed:\n" + result.stdout[-4000:] + result.stderr[-4000:])
    try:
        os.rename(tmp_dir, out_dir)
    except OSError:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if verbose:
        print(f"block_render: built {binary}")
    return binary


def render(core, x, kwargs=None, params=None, period=PERIOD, tail=0, verbose=False):
    """Stream ``x`` (int16, (n, 4)) through ``core``.

    Returns ``(frames, records)``: ``frames`` int16 (n + tail, 4), the frame the codec
    took out of the DAC FIFO in each input frame (0 where it was empty); ``records`` the raw
    output transfers, a structured array with ``lanes`` (4 x int16) and ``stamp``.
    """
    binary = build(core, kwargs, params, verbose)
    x = np.ascontiguousarray(np.asarray(x, dtype="<i2").reshape(-1, 4))
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = os.path.join(tmp, "in.raw"), os.path.join(tmp, "out.raw")
        x.tofile(inp)
        res = subprocess.run([binary, inp, out, str(period), str(tail)],
                             capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"block harness failed:\n{res.stdout}{res.stderr}")
        if verbose or "WARNING" in res.stderr:
            print((res.stdout + res.stderr).strip())
        rec = np.fromfile(out, dtype=np.dtype([("lanes", "<i2", (4,)), ("stamp", "<i4")]))
    frames = np.zeros((len(x) + tail, 4), dtype=np.int16)
    frames[rec["stamp"]] = rec["lanes"]
    return frames, rec


def parse_kv(items, conv):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = conv(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--core", required=True, help="module:Class or file.py:Class, e.g. top.dsp.top:Vocoder")
    ap.add_argument("--kwargs", default="{}", help="constructor kwargs (JSON)")
    ap.add_argument("--param", action="append", help="name=raw value (In port or signal attribute, e.g. levels[0]=32)")
    ap.add_argument("--cv", action="append", help="inN=volts (constant on a lane)")
    ap.add_argument("--in", dest="inp", required=True, help="48 kHz 16-bit WAV")
    ap.add_argument("--out", required=True, help="output WAV (4 channels)")
    ap.add_argument("--tail", type=float, default=0.0, help="seconds of silence after the input")
    ap.add_argument("--period", type=int, default=PERIOD)
    ap.add_argument("--latency", action="store_true", help="print in0 -> outN onset delay (samples)")
    args = ap.parse_args()

    x = wavio.read_wav(args.inp)
    with __import__("wave").open(args.inp) as w:
        n_file_ch = w.getnchannels()
    for lane, v in parse_kv(args.cv, float).items():
        n = int(lane.removeprefix("in"))
        if n < n_file_ch:
            ap.error(f"{lane} is already driven by the WAV")
        x[:, n] = wavio.volts(v)
    frames, rec = render(args.core, x, json.loads(args.kwargs), parse_kv(args.param, int),
                         args.period, int(args.tail * wavio.FS), verbose=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    wavio.write_wav(args.out, frames)
    print(f"block_render: {args.out} ({len(frames)} frames, {len(rec)} output transfers)")
    if args.latency:
        for ch in range(4):
            lat = wavio.latency_samples(x[:, 0], frames[:, ch])
            if lat is not None:
                print(f"latency in0 -> out{ch}: {lat} samples ({lat / wavio.FS * 1e3:.3f} ms)")


if __name__ == "__main__":
    main()
