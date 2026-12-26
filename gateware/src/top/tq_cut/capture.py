# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Stereo capture buffer for stutter / reverse / half / double speed (TQ-CUT
PLAN.md, phase 1). Copied from ``top/tq_vx/capture.py`` (mono, 2026-12-05)
and made N-channel: every channel has its own PSRAM ring buffer, all channels
share one control state (slice position, ramps, fades), so they stay
sample-locked.

Each input channel is recorded continuously into its ring buffer (stock
``DelayLine``, ``BUF`` = 2**19 samples = 10.9 s per channel). While
``active``, a slice of the last ``length`` samples before the engage point
plays instead of the live input:

- ``mode`` 0 stutter: the slice loops forward; 1 reverse: it loops backwards.
- ``speed`` (Q8: 256 = 1x, 1 .. 2047 = 1/256x .. 8x): playback rate, linear
  interpolation between neighbouring samples; live (sweepable).
- ``retrig`` rising edge while active: grab a fresh slice ending now.
- ``mode`` and ``length`` (clamped to ``MIN_LEN`` .. ``BUF / 2``) are latched on
  engage and on retrigger.

Per sample frame ``x[c]``, in this order (the state is shared, steps 3 and 4
run per channel):

1. Edges: ``active`` rising, or ``retrig`` rising while active, is an engage.
   With the loop silent (``mix == 0``) it resets at once (``e = 0``, ``pos = 0``,
   latch mode / length). With the loop sounding (retrigger, or a re-press
   during the release fade) it is *pending*: the running slice fades out over
   ``R`` samples (``fade`` R -> 0), then the reset happens and the fresh slice
   fades in through its window - no jump.
2. Engage ramp: ``mix`` moves 1 per sample toward ``R`` (active) or 0
   (released): 64 samples (1.3 ms) live <-> loop crossfade.
3. Slice read (while ``mix > 0``): position in the slice ``P`` (Q8, samples
   back from the engage point): stutter ``(length << 8) - pos``, reverse
   ``pos + 256``. With ``e`` samples since the engage point the samples
   ``d = e + (P >> 8)`` (>= 1) and ``d + 1`` back from the write pointer are read
   and interpolated: ``v = a + (((b - a) * (P & 255)) >> 8)`` (``b`` older).
   Slice window: ``w = min(R, pos >> 8, length - (pos >> 8), fade)`` ->
   ``wet = (v * w) >> 6`` (fade in / out at the loop seam, 64 samples).
4. Output ``y = x + (((wet - x) * mix) >> 6)``.
5. Advance (while ``mix > 0``): ``pos += speed`` (wrap at ``length << 8``),
   ``e += 1``; when the slice would leave the buffer (``e + length + 2 >= BUF``)
   a fresh slice is grabbed (``e``, ``pos`` = 0). Released and fully faded: ``e``,
   ``pos`` = 0.
6. Write ``x[c]`` to each buffer (always).

Until the PSRAM is cleared at boot the block passes ``x`` (``ready`` = 0).

``CaptureModel`` is the bit-exact reference, ``Capture`` the block (4 lanes:
in<c> -> out<c> = output of channel c, c < ``channels``; with 2 channels out2 /
out3 = the windowed loop signal of channel 0 / 1).
"""

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out
from amaranth_soc import wishbone

from tiliqua.dsp import ASQ
from tiliqua.dsp.delay_line import DelayLine

W = 16
LO, HI = -(1 << 15), (1 << 15) - 1
BUF = 1 << 19                 # 10.9 s at 48 kHz, 1 MiB of PSRAM per channel
R_BITS = 6
R = 1 << R_BITS               # engage ramp and slice window: 64 samples
MIN_LEN = 2 * R
STUTTER, REVERSE = 0, 1

DEFAULTS = dict(active=0, retrig=0, mode=STUTTER, length=6000, speed=256)


def _clamp(v):
    return min(max(v, LO), HI)


class CaptureModel:
    """Bit-exact reference; ``step(xs, **params)`` per frame (after ready),
    ``xs`` one sample per channel. Returns (ys, wets)."""

    def __init__(self, buf=BUF, channels=2):
        self.size = buf
        self.channels = channels
        self.buf = [[0] * buf for _ in range(channels)]
        self.wr = 0
        self.p = dict(DEFAULTS)
        self.was_active = 0
        self.was_retrig = 0
        self.e = 0
        self.pos = 0
        self.mix = 0
        self.pend = False
        self.fade = R
        self.mode = STUTTER
        self.length = self.clamp_len(DEFAULTS["length"])

    def clamp_len(self, n):
        return min(max(n, MIN_LEN), self.size // 2)

    def _reset(self, p):
        self.e, self.pos = 0, 0
        self.mode = p["mode"] & 1
        self.length = self.clamp_len(p["length"])

    def read(self, c, d):
        return self.buf[c][(self.wr - d) % self.size]

    def step(self, xs, **params):
        p = self.p
        p.update(params)
        act, rt = int(bool(p["active"])), int(bool(p["retrig"]))
        engage = (act and not self.was_active) or (act and rt and not self.was_retrig)
        self.was_active, self.was_retrig = act, rt
        if engage:
            if self.mix == 0:
                self._reset(p)
            else:
                self.pend = True
        if self.pend:
            self.fade -= 1
            if self.fade == 0:
                self._reset(p)
                self.pend, self.fade = False, R
        self.mix = min(self.mix + 1, R) if act else max(self.mix - 1, 0)

        ys, wets = list(xs), [0] * self.channels
        if self.mix:
            L = self.length
            P = (L << 8) - self.pos if self.mode == STUTTER else self.pos + 256
            d = self.e + (P >> 8)
            oi = self.pos >> 8
            w = min(R, oi, L - oi, self.fade)
            for c, x in enumerate(xs):
                a, b = self.read(c, d), self.read(c, d + 1)
                v = a + (((b - a) * (P & 255)) >> 8)
                wets[c] = (v * w) >> R_BITS
                ys[c] = _clamp(x + (((wets[c] - x) * self.mix) >> R_BITS))
            self.pos += max(p["speed"], 1)
            if self.pos >= (L << 8):
                self.pos -= L << 8
            self.e += 1
            if self.e + L + 2 >= self.size:
                self.e, self.pos = 0, 0
        else:
            self.e, self.pos = 0, 0

        for c, x in enumerate(xs):
            self.buf[c][self.wr] = x
        self.wr = (self.wr + 1) % self.size
        return ys, wets


def capture_model(x, sched=None, buf=BUF, **params):
    """``x``: (n, channels) array (or 1-D for one channel); ``sched``: {frame
    index: params} changes; ``params`` from frame 0. Returns (n, 2 *
    channels): outputs, then the windowed loop signals."""
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    m = CaptureModel(buf, channels=x.shape[1])
    m.p.update(params)
    out = np.zeros((len(x), 2 * x.shape[1]), dtype=np.int64)
    for k, s in enumerate(x):
        ys, wets = m.step([int(v) for v in s], **(sched or {}).get(k, {}))
        out[k] = ys + wets
    return out


class Capture(wiring.Component):
    """Capture buffer block; see module docstring."""

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))
    bus: Out(wishbone.Signature(addr_width=22, data_width=32, granularity=8, features={"bte", "cti"}))

    active: In(1, init=DEFAULTS["active"])
    retrig: In(1, init=DEFAULTS["retrig"])
    mode: In(1, init=DEFAULTS["mode"])
    length: In(unsigned(20), init=DEFAULTS["length"])
    speed: In(unsigned(11), init=DEFAULTS["speed"])
    ready: Out(1)

    def __init__(self, buf=BUF, base=0x000000, channels=2):
        """``base``: PSRAM byte offset of channel 0's ring buffer (``buf`` * 2
        bytes); channel c follows at ``base + c * buf * 2``."""
        assert 1 <= channels <= 2
        self.size = buf
        self.channels = channels
        self.lines = [DelayLine(max_delay=buf, psram_backed=True, write_triggers_read=False,
                                addr_width_o=22, base=base + c * buf * 2)
                      for c in range(channels)]
        self.taps = [(dl.add_tap(), dl.add_tap()) for dl in self.lines]
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        for c, dl in enumerate(self.lines):
            m.submodules[f"delayln{c}"] = dl
        if self.channels == 1:
            wiring.connect(m, wiring.flipped(self.bus), self.lines[0].bus)
        else:
            m.submodules.arbiter = arb = wishbone.Arbiter(
                addr_width=22, data_width=32, granularity=8, features={"bte", "cti"})
            for dl in self.lines:
                arb.add(dl.bus)
            wiring.connect(m, wiring.flipped(self.bus), arb.bus)
        aw = self.lines[0].address_width
        size = self.size
        nch = self.channels

        was_active = Signal()
        was_retrig = Signal()
        e = Signal(range(size))
        pos = Signal(unsigned(aw + 8))
        mix = Signal(range(R + 1))
        pend = Signal()
        fade = Signal(range(R + 1), init=R)
        mode = Signal()
        init_len = min(max(DEFAULTS["length"], MIN_LEN), size // 2)
        length = Signal(range(size // 2 + 1), init=init_len)

        len_c = Signal.like(length)
        m.d.comb += len_c.eq(Mux(self.length < MIN_LEN, MIN_LEN,
                                 Mux(self.length > size // 2, size // 2, self.length)))
        speed_c = Signal(unsigned(11))
        m.d.comb += speed_c.eq(Mux(self.speed == 0, 1, self.speed))

        x = [Signal(signed(W), name=f"x{c}") for c in range(nch)]
        y = [Signal(signed(W), name=f"y{c}") for c in range(nch)]
        wet = [Signal(signed(W + 1), name=f"wet{c}") for c in range(nch)]
        a = Signal(signed(W))
        b = Signal(signed(W))

        P = Signal(unsigned(aw + 9))
        m.d.comb += P.eq(Mux(mode == STUTTER, (length << 8) - pos, pos + 256))
        d = Signal(unsigned(aw + 1))
        m.d.comb += d.eq(e + (P >> 8))
        frac = Signal(unsigned(8))
        m.d.comb += frac.eq(P[:8])

        oi = Signal(range(size // 2 + 1))
        m.d.comb += oi.eq(pos >> 8)
        rem = Signal(range(size // 2 + 1))
        m.d.comb += rem.eq(length - oi)
        w = Signal(range(R + 1))
        w0 = Signal(range(R + 1))
        m.d.comb += w0.eq(Mux(oi < R, Mux(rem < oi, rem, oi), Mux(rem < R, rem, R)))
        m.d.comb += w.eq(Mux(fade < w0, fade, w0))

        # one shared multiplier (registered operands and product): interpolation,
        # slice window, live / loop mix in turn, per channel
        ma = Signal(signed(18))
        mb = Signal(signed(18))
        pr = Signal(signed(36))

        pos_n = Signal(unsigned(aw + 9))
        m.d.comb += pos_n.eq(pos + speed_c)

        ready = Signal()
        m.d.comb += ready.eq(Cat(dl._mem_zeroed for dl in self.lines).all())
        m.d.comb += self.ready.eq(ready)
        lines_ready = Signal()
        m.d.comb += lines_ready.eq(Cat(dl.i.ready for dl in self.lines).all())
        out = Signal(data.ArrayLayout(ASQ, 4))

        def lanes(vals, name):
            # every lane exactly 16 bits
            sigs = []
            for k, v in enumerate(vals + [Const(0, 16)] * (4 - len(vals))):
                s = Signal(signed(16), name=f"{name}{k}")
                m.d.comb += s.eq(v)
                sigs.append(s)
            return Cat(*sigs)

        pass_frame = lanes(list(x), "pass_lane")
        out_frame = lanes(list(y) + ([wet[k][:W] for k in range(nch)] if nch == 2 else []), "out_lane")

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += [x[c].eq(self.i.payload[c].as_value().as_signed()) for c in range(nch)]
                    m.next = "EDGE"
            with m.State("EDGE"):
                with m.If(~ready):
                    m.d.sync += out.as_value().eq(pass_frame)
                    m.next = "SEND"
                with m.Else():
                    engage = Signal()
                    m.d.comb += engage.eq((self.active & ~was_active) |
                                          (self.active & self.retrig & ~was_retrig))
                    reset = [e.eq(0), pos.eq(0), mode.eq(self.mode), length.eq(len_c)]
                    pend_now = Signal()
                    m.d.comb += pend_now.eq(pend | (engage & (mix != 0)))
                    with m.If(engage & (mix == 0)):
                        m.d.sync += reset
                    with m.If(pend_now):
                        with m.If(fade == 1):
                            m.d.sync += reset + [pend.eq(0), fade.eq(R)]
                        with m.Else():
                            m.d.sync += [pend.eq(1), fade.eq(fade - 1)]
                    m.d.sync += [was_active.eq(self.active), was_retrig.eq(self.retrig)]
                    with m.If(self.active):
                        m.d.sync += mix.eq(Mux(mix == R, R, mix + 1))
                    with m.Else():
                        m.d.sync += mix.eq(Mux(mix == 0, 0, mix - 1))
                    m.next = "SYNC"
            with m.State("SYNC"):
                # taps address relative to the write pointer: previous writes done
                with m.If(lines_ready):
                    with m.If(mix != 0):
                        m.next = "REQ_A0"
                    with m.Else():
                        m.d.sync += [e.eq(0), pos.eq(0)]
                        m.d.sync += [wet[c].eq(0) for c in range(nch)]
                        m.d.sync += [y[c].eq(x[c]) for c in range(nch)]
                        m.next = "WRITE0"
            for c in range(nch):
                tap_a, tap_b = self.taps[c]
                nxt = f"REQ_A{c + 1}" if c + 1 < nch else "ADVANCE"
                with m.State(f"REQ_A{c}"):
                    m.d.comb += [tap_a.i.valid.eq(1), tap_a.i.payload.eq(d)]
                    with m.If(tap_a.i.ready):
                        m.next = f"GET_A{c}"
                with m.State(f"GET_A{c}"):
                    m.d.comb += tap_a.o.ready.eq(1)
                    with m.If(tap_a.o.valid):
                        m.d.sync += a.eq(tap_a.o.payload.as_value().as_signed())
                        m.next = f"REQ_B{c}"
                with m.State(f"REQ_B{c}"):
                    m.d.comb += [tap_b.i.valid.eq(1), tap_b.i.payload.eq(d + 1)]
                    with m.If(tap_b.i.ready):
                        m.next = f"GET_B{c}"
                with m.State(f"GET_B{c}"):
                    m.d.comb += tap_b.o.ready.eq(1)
                    with m.If(tap_b.o.valid):
                        m.d.sync += b.eq(tap_b.o.payload.as_value().as_signed())
                        m.next = f"INT_OP{c}"
                with m.State(f"INT_OP{c}"):
                    m.d.sync += [ma.eq(b - a), mb.eq(frac)]
                    m.next = f"INT_MUL{c}"
                with m.State(f"INT_MUL{c}"):
                    m.d.sync += pr.eq(ma * mb)
                    m.next = f"WIN_OP{c}"
                with m.State(f"WIN_OP{c}"):
                    m.d.sync += [ma.eq(a + (pr >> 8)), mb.eq(w)]
                    m.next = f"WIN_MUL{c}"
                with m.State(f"WIN_MUL{c}"):
                    m.d.sync += pr.eq(ma * mb)
                    m.next = f"WET{c}"
                with m.State(f"WET{c}"):
                    wet_c = Signal(signed(W + 1), name=f"wet_c{c}")
                    m.d.comb += wet_c.eq(pr >> R_BITS)
                    m.d.sync += [wet[c].eq(wet_c), ma.eq(wet_c - x[c]), mb.eq(mix)]
                    m.next = f"MIX_MUL{c}"
                with m.State(f"MIX_MUL{c}"):
                    m.d.sync += pr.eq(ma * mb)
                    m.next = f"MIX{c}"
                with m.State(f"MIX{c}"):
                    y_raw = Signal(signed(W + 3), name=f"y_raw{c}")
                    m.d.comb += y_raw.eq(x[c] + (pr >> R_BITS))
                    m.d.sync += y[c].eq(Mux(y_raw > HI, HI, Mux(y_raw < LO, LO, y_raw)))
                    m.next = nxt
            with m.State("ADVANCE"):
                with m.If(pos_n >= (length << 8)):
                    m.d.sync += pos.eq(pos_n - (length << 8))
                with m.Else():
                    m.d.sync += pos.eq(pos_n)
                with m.If(e + 1 + length + 2 >= size):
                    m.d.sync += [e.eq(0), pos.eq(0)]
                with m.Else():
                    m.d.sync += e.eq(e + 1)
                m.next = "WRITE0"
            for c, dl in enumerate(self.lines):
                with m.State(f"WRITE{c}"):
                    m.d.comb += [dl.i.valid.eq(1), dl.i.payload.as_value().eq(x[c])]
                    with m.If(dl.i.ready):
                        if c + 1 < nch:
                            m.next = f"WRITE{c + 1}"
                        else:
                            m.d.sync += out.as_value().eq(out_frame)
                            m.next = "SEND"
            with m.State("SEND"):
                m.d.comb += [self.o.valid.eq(1), self.o.payload.eq(out)]
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m
