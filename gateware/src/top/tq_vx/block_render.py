# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Block-level WAV render: stream a WAV through one audio block with Verilator.

Any component with the usual 4-lane ASQ streams works (``i`` / ``o``:
``stream.Signature(data.ArrayLayout(ASQ, 4))``): ``VxCore``, the stock cores in
``top/dsp/top.py`` (Mirror, Vocoder, Pitch, SRAM delays / diffuser, ...), REZO,
our own blocks. Fixed parameters (scalar ``In`` ports) are tied off with
``--param`` at build time; every parameter set is its own cached build in
``build/vx_block/<hash>/`` (hash of Verilog + harness + Verilator version).

Input frame k goes in at the start of audio frame k (``--period`` clocks per
frame, 1250 = 48 kHz at 60 MHz); every output transfer is recorded with the
frame it happened in. Output WAV: one row per input frame (4 channels, last
output of that frame; 0 if none), so ``out[k]`` lines up with ``in[k]`` and
the added delay of a block is the onset offset (``--latency``, click input).

Usage (from ``gateware/``)::

    pdm run python -m top.tq_vx.block_render --core top.dsp.top:Mirror \\
        --in ../../corpus/synth/impulse.wav --out build/vx_block/mirror.wav --latency
    pdm run python -m top.tq_vx.block_render --core top.tq_vx.top:VxCore \\
        --param level=16384 --in ../../corpus/vocal/spoken_m2_tenor.wav --out build/vx_block/half.wav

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

from amaranth import Const, Elaboratable, Module, Signal
from amaranth.back import verilog

from top.tq_vx import wavio

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "block_harness.cpp")
BUILD_ROOT = os.path.join("build", "vx_block")
PERIOD = 1250       # clocks per audio frame: 60 MHz / 48 kHz


class BlockWrapper(Elaboratable):
    """Flat 64-bit stream ports around ``block``; scalar ``In`` ports tied to
    ``params`` (raw values), every other input port left at 0."""

    def __init__(self, block, params=None):
        self.block = block
        self.params = dict(params or {})
        self.i_payload = Signal(64)
        self.i_valid = Signal()
        self.i_ready = Signal()
        self.o_payload = Signal(64)
        self.o_valid = Signal()
        self.o_ready = Signal()
        members = self.block.signature.members
        for name in self.params:
            if name not in members or not members[name].is_port:
                raise ValueError(f"{type(block).__name__} has no port {name!r}")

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
            port = getattr(b, name)
            v = port.as_value() if hasattr(port, "as_value") else port
            m.d.comb += v.eq(Const(value, len(v)))
        return m


def load_core(spec, kwargs=None):
    """``"module.path:Class"`` -> instance (kwargs passed to the constructor)."""
    mod, _, cls = spec.partition(":")
    # some top.py files import their sibling modules directly
    sys.path.insert(0, os.path.dirname(importlib.util.find_spec(mod).origin))
    return getattr(importlib.import_module(mod), cls)(**(kwargs or {}))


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

    Returns ``(frames, records)``: ``frames`` int16 (n + tail, 4), the last output
    of each input frame (0 where the block produced nothing); ``records`` the raw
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
    ap.add_argument("--core", required=True, help="module:Class, e.g. top.dsp.top:Vocoder")
    ap.add_argument("--kwargs", default="{}", help="constructor kwargs (JSON)")
    ap.add_argument("--param", action="append", help="name=raw value (scalar In port)")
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
