# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Capture buffer for stutter / reverse / retrigger (PLAN.md "Performance
octave", phase 2). A performance block: engaged while a key is held, hard
repeats, sweepable speed, never an accidental click.

The input is recorded continuously into a PSRAM ring buffer (stock
``DelayLine``, ``BUF`` = 2**18 samples = 5.5 s). While ``active``, a slice of
the last ``length`` samples before the engage point plays instead of the live
input:

- ``mode`` 0 stutter: the slice loops forward; 1 reverse: it loops backwards.
- ``speed`` (Q8: 256 = 1x, 1 .. 2047 = 1/256x .. 8x): playback rate, linear
  interpolation between neighbouring samples; live (sweepable).
- ``retrig`` rising edge while active: grab a fresh slice ending now.
- ``mode`` and ``length`` (clamped to ``MIN_LEN`` .. ``BUF / 2``) are latched on
  engage and on retrigger.

Per sample ``x``, in this order:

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
6. Write ``x`` to the buffer (always).

Until the PSRAM is cleared at boot the block passes ``x`` (out3 = ready).

``CaptureModel`` is the bit-exact reference, ``Capture`` the block (4 lanes:
in0 -> out0 = output, out1 = windowed loop signal, out3 = ready).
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
BUF = 1 << 18                 # 5.46 s at 48 kHz, 512 KiB of PSRAM
R_BITS = 6
R = 1 << R_BITS               # engage ramp and slice window: 64 samples
MIN_LEN = 2 * R
STUTTER, REVERSE = 0, 1

DEFAULTS = dict(active=0, retrig=0, mode=STUTTER, length=6000, speed=256)


def _clamp(v):
    return min(max(v, LO), HI)


class CaptureModel:
    """Bit-exact reference; ``step(x, **params)`` per sample (after ready)."""

    def __init__(self, buf=BUF):
        self.size = buf
        self.buf = [0] * buf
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

    def read(self, d):
        return self.buf[(self.wr - d) % self.size]

    def step(self, x, **params):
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

        wet = 0
        y = x
        if self.mix:
            L = self.length
            P = (L << 8) - self.pos if self.mode == STUTTER else self.pos + 256
            d = self.e + (P >> 8)
            a, b = self.read(d), self.read(d + 1)
            v = a + (((b - a) * (P & 255)) >> 8)
            oi = self.pos >> 8
            w = min(R, oi, L - oi, self.fade)
            wet = (v * w) >> R_BITS
            y = _clamp(x + (((wet - x) * self.mix) >> R_BITS))
            self.pos += max(p["speed"], 1)
            if self.pos >= (L << 8):
                self.pos -= L << 8
            self.e += 1
            if self.e + L + 2 >= self.size:
                self.e, self.pos = 0, 0
        else:
            self.e, self.pos = 0, 0

        self.buf[self.wr] = x
        self.wr = (self.wr + 1) % self.size
        return y, wet


def capture_model(x, sched=None, buf=BUF, **params):
    """``sched``: {sample index: params} changes; ``params`` from sample 0."""
    m = CaptureModel(buf)
    m.p.update(params)
    out = np.zeros((len(x), 2), dtype=np.int64)
    for k, s in enumerate(x):
        out[k] = m.step(int(s), **(sched or {}).get(k, {}))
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

    def __init__(self, buf=BUF, base=0x000000):
        """``base``: PSRAM byte offset of the ring buffer (``buf`` * 2 bytes)."""
        self.size = buf
        self.delayln = DelayLine(max_delay=buf, psram_backed=True, write_triggers_read=False,
                                 addr_width_o=22, base=base)
        self.tap_a = self.delayln.add_tap()
        self.tap_b = self.delayln.add_tap()
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        m.submodules.delayln = dl = self.delayln
        wiring.connect(m, wiring.flipped(self.bus), dl.bus)
        aw = dl.address_width
        size = self.size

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

        x = Signal(signed(W))
        a = Signal(signed(W))
        b = Signal(signed(W))
        wet = Signal(signed(W + 1))
        y = Signal(signed(W))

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
        # slice window, live / loop mix in turn
        ma = Signal(signed(18))
        mb = Signal(signed(18))
        pr = Signal(signed(36))
        y_raw = Signal(signed(W + 3))
        m.d.comb += y_raw.eq(x + (pr >> R_BITS))
        y_c = Signal(signed(W))
        m.d.comb += y_c.eq(Mux(y_raw > HI, HI, Mux(y_raw < LO, LO, y_raw)))

        pos_n = Signal(unsigned(aw + 9))
        m.d.comb += pos_n.eq(pos + speed_c)

        ready = Signal()
        m.d.comb += ready.eq(dl._mem_zeroed)
        out = Signal(data.ArrayLayout(ASQ, 4))

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += x.eq(self.i.payload[0].as_value().as_signed())
                    m.next = "EDGE"
            with m.State("EDGE"):
                with m.If(~ready):
                    m.d.sync += out.as_value().eq(Cat(x, Const(0, 48)))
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
                # taps address relative to the write pointer: previous write done
                with m.If(dl.i.ready):
                    with m.If(mix != 0):
                        m.next = "REQ_A"
                    with m.Else():
                        m.d.sync += [e.eq(0), pos.eq(0), wet.eq(0), y.eq(x)]
                        m.next = "WRITE"
            with m.State("REQ_A"):
                m.d.comb += [self.tap_a.i.valid.eq(1), self.tap_a.i.payload.eq(d)]
                with m.If(self.tap_a.i.ready):
                    m.next = "GET_A"
            with m.State("GET_A"):
                m.d.comb += self.tap_a.o.ready.eq(1)
                with m.If(self.tap_a.o.valid):
                    m.d.sync += a.eq(self.tap_a.o.payload.as_value().as_signed())
                    m.next = "REQ_B"
            with m.State("REQ_B"):
                m.d.comb += [self.tap_b.i.valid.eq(1), self.tap_b.i.payload.eq(d + 1)]
                with m.If(self.tap_b.i.ready):
                    m.next = "GET_B"
            with m.State("GET_B"):
                m.d.comb += self.tap_b.o.ready.eq(1)
                with m.If(self.tap_b.o.valid):
                    m.d.sync += b.eq(self.tap_b.o.payload.as_value().as_signed())
                    m.next = "INT_OP"
            with m.State("INT_OP"):
                m.d.sync += [ma.eq(b - a), mb.eq(frac)]
                m.next = "INT_MUL"
            with m.State("INT_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "WIN_OP"
            with m.State("WIN_OP"):
                m.d.sync += [ma.eq(a + (pr >> 8)), mb.eq(w)]
                m.next = "WIN_MUL"
            with m.State("WIN_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "WET"
            with m.State("WET"):
                wet_c = Signal(signed(W + 1))
                m.d.comb += wet_c.eq(pr >> R_BITS)
                m.d.sync += [wet.eq(wet_c), ma.eq(wet_c - x), mb.eq(mix)]
                m.next = "MIX_MUL"
            with m.State("MIX_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "MIX"
            with m.State("MIX"):
                m.d.sync += y.eq(y_c)
                # advance
                with m.If(pos_n >= (length << 8)):
                    m.d.sync += pos.eq(pos_n - (length << 8))
                with m.Else():
                    m.d.sync += pos.eq(pos_n)
                with m.If(e + 1 + length + 2 >= size):
                    m.d.sync += [e.eq(0), pos.eq(0)]
                with m.Else():
                    m.d.sync += e.eq(e + 1)
                m.next = "WRITE"
            with m.State("WRITE"):
                m.d.comb += [dl.i.valid.eq(1), dl.i.payload.as_value().eq(x)]
                with m.If(dl.i.ready):
                    m.d.sync += out.as_value().eq(Cat(y, wet[:W], Const(0, 16), Const(HI, 16)))
                    m.next = "SEND"
            with m.State("SEND"):
                m.d.comb += [self.o.valid.eq(1), self.o.payload.eq(out)]
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m
