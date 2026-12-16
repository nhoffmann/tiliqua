# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Simple digital delay (PLAN.md "FX set" 6, phase 2): mono, time, feedback,
wet level, freeze; time changes crossfade between two read taps ("Jump" mode,
no pitch artifacts). The tape-style extras are deferred nice-to-haves.

Built on the stock PSRAM-backed ``tiliqua.dsp.delay_line.DelayLine`` (circular
buffer, ``max_delay`` samples, write cache) with two taps A / B.

Per sample ``x`` (raw signed 16-bit), in this order:

1. Parameter slew (one-pole, ``2**SLEW_SHIFT`` = 64 samples, steps rounded away
   from zero, as in ``drive.py``): ``fb`` toward ``feedback`` (or 1.0 while
   ``freeze``), ``feed`` toward 1.0 (or 0 while ``freeze`` or with ``send`` = 0:
   delay switched off, the echoes in the loop ring out), ``lvl`` toward
   ``level``.
2. Read tap A at delay ``da`` (and tap B at ``db`` while crossfading); the
   delay counts samples back from the one being written now (1 = previous).
3. ``wet = a + (((b - a) * t) >> XF_BITS)`` while crossfading (``t`` = 0 ..
   ``XF`` - 1), else ``wet = a``.
4. Write ``w = clamp((x * feed + wet * fb) >> 15)`` (freeze: ``w = wet``
   exactly, the loop recirculates unchanged).
5. Output ``y = clamp(x + ((wet * lvl) >> 15))`` (dry always at unity).
6. Crossfade bookkeeping: while fading ``t += 1``; at ``XF`` tap A takes B's
   delay. When idle and ``clamp(time, 1, max_delay - 1) != da``, a fade to the
   new time starts on the next sample (``db`` = new time, ``t`` = 0).

Until the PSRAM is zeroed (``DelayLine`` clears it at boot) the block passes
``x`` through and does nothing else; ``ready`` (out3 = 32767) reports when the
delay runs.

Units: ``time`` samples, ``feedback`` / ``level`` Q15 (32768 = 1.0).
``feedback`` is not capped (up to ~2.0): above 1.0 the loop runs away until the
write clamp saturates it, on purpose.

``DelayModel`` is the bit-exact reference, ``DigitalDelay`` the block (4 lanes:
in0 -> out0 = output, out1 = wet, out3 = ready); PSRAM via ``bus``.
"""

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth_soc import wishbone
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ
from tiliqua.dsp.delay_line import DelayLine

from top.tq_vx.slew import SharedSlew

W = 16
LO, HI = -(1 << 15), (1 << 15) - 1
ONE = 1 << 15
MAX_DELAY = 1 << 20           # 21.8 s at 48 kHz, 2 MiB of PSRAM
XF_BITS = 10
XF = 1 << XF_BITS             # crossfade 1024 samples (21 ms)
SLEW_SHIFT = 6
SLEW_FRAC = 6

DEFAULTS = dict(time=24000, feedback=13107, level=16384, freeze=0, send=1)   # 500 ms, 0.4, 0.5


def _clamp(v):
    return min(max(v, LO), HI)


def _slew(acc, target):
    diff = (target << SLEW_FRAC) - acc
    if diff > 0:
        return acc + ((diff + (1 << SLEW_SHIFT) - 1) >> SLEW_SHIFT)
    return acc + (diff >> SLEW_SHIFT)


class DelayModel:
    """Bit-exact reference: ``step(x)`` per sample (after the PSRAM is ready)."""

    def __init__(self, max_delay=MAX_DELAY, **params):
        self.max_delay = max_delay
        self.buf = [0] * max_delay
        self.wr = 0
        self.p = dict(DEFAULTS, **params)
        self.fb = 0
        self.feed = ONE << SLEW_FRAC
        self.lvl = DEFAULTS["level"] << SLEW_FRAC
        self.fb = DEFAULTS["feedback"] << SLEW_FRAC
        self.da = self.clamp_time(DEFAULTS["time"])
        self.db = self.da
        self.fading = False
        self.t = 0

    def clamp_time(self, t):
        return min(max(t, 1), self.max_delay - 1)

    def step(self, x, **params):
        p = self.p
        p.update(params)
        frz = bool(p["freeze"])
        self.fb = _slew(self.fb, ONE if frz else p["feedback"])
        self.feed = _slew(self.feed, 0 if frz or not p["send"] else ONE)
        self.lvl = _slew(self.lvl, min(p["level"], ONE))
        fb, feed, lvl = self.fb >> SLEW_FRAC, self.feed >> SLEW_FRAC, self.lvl >> SLEW_FRAC
        a = self.buf[(self.wr - self.da) % self.max_delay]
        if self.fading:
            b = self.buf[(self.wr - self.db) % self.max_delay]
            wet = a + (((b - a) * self.t) >> XF_BITS)
        else:
            wet = a
        w = _clamp((x * feed + wet * fb) >> 15)
        self.buf[self.wr] = w
        self.wr = (self.wr + 1) % self.max_delay
        y = _clamp(x + ((wet * lvl) >> 15))
        if self.fading:
            self.t += 1
            if self.t == XF:
                self.da = self.db
                self.fading = False
        else:
            target = self.clamp_time(p["time"])
            if target != self.da:
                self.db = target
                self.fading = True
                self.t = 0
        return y, wet


def delay_model(x, max_delay=MAX_DELAY, **params):
    m = DelayModel(max_delay)
    m.p.update(params)
    out = np.zeros((len(x), 2), dtype=np.int64)
    for k, s in enumerate(x):
        out[k] = m.step(int(s))
    return out


class DigitalDelay(wiring.Component):
    """Simple digital delay; see module docstring."""

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))
    bus: Out(wishbone.Signature(addr_width=22, data_width=32, granularity=8, features={"bte", "cti"}))

    time: In(unsigned(21), init=DEFAULTS["time"])
    feedback: In(unsigned(16), init=DEFAULTS["feedback"])
    level: In(unsigned(16), init=DEFAULTS["level"])
    freeze: In(1, init=DEFAULTS["freeze"])
    send: In(1, init=DEFAULTS["send"])          # 0: no new input into the loop

    def __init__(self, max_delay=MAX_DELAY, base=0x000000):
        """``base``: PSRAM byte offset of the buffer (``max_delay`` * 2 bytes);
        the integration places it clear of the framebuffer / CPU regions."""
        self.max_delay = max_delay
        self.delayln = DelayLine(max_delay=max_delay, psram_backed=True, write_triggers_read=False,
                                 addr_width_o=22, base=base)
        self.tap_a = self.delayln.add_tap()
        self.tap_b = self.delayln.add_tap()
        super().__init__()

    def elaborate(self, platform):
        m = Module()
        m.submodules.delayln = dl = self.delayln
        wiring.connect(m, wiring.flipped(self.bus), dl.bus)

        fb_t = Signal(unsigned(16))
        m.d.comb += fb_t.eq(Mux(self.freeze, ONE, self.feedback))
        lvl_t = Signal(unsigned(16))
        m.d.comb += lvl_t.eq(Mux(self.level > ONE, ONE, self.level))
        slew = SharedSlew(m, SLEW_FRAC, SLEW_SHIFT)
        fb_acc = slew.add("fb", fb_t, DEFAULTS["feedback"], unsigned(17 + SLEW_FRAC))
        feed_acc = slew.add("feed", Mux(self.freeze | ~self.send, 0, ONE), ONE, unsigned(17 + SLEW_FRAC))
        lvl_acc = slew.add("lvl", lvl_t, DEFAULTS["level"], unsigned(17 + SLEW_FRAC))

        aw = exact = self.delayln.address_width
        def clamp_time(t):
            s = Signal(unsigned(aw), name="time_c")
            m.d.comb += s.eq(Mux(t < 1, 1, Mux(t > self.max_delay - 1, self.max_delay - 1, t)))
            return s

        init_t = min(max(DEFAULTS["time"], 1), self.max_delay - 1)
        da = Signal(unsigned(aw), init=init_t)
        db = Signal(unsigned(aw), init=init_t)
        fading = Signal()
        t = Signal(range(XF + 1))
        target = clamp_time(self.time)

        x = Signal(signed(W))
        a = Signal(signed(W))
        b = Signal(signed(W))
        wet = Signal(signed(W + 1))
        diff = Signal(signed(W + 1))
        m.d.comb += diff.eq(b - a)

        # one shared multiplier (registered operands and product), used in turn
        # for the crossfade, the feed / feedback sum and the wet level
        ma = Signal(signed(18))
        mb = Signal(signed(18))
        pr = Signal(signed(36))
        acc = Signal(signed(36))
        wet_c = Signal(signed(W + 1))
        m.d.comb += wet_c.eq(Mux(fading, a + (pr >> XF_BITS), a))

        fb = Signal(unsigned(17))
        feed = Signal(unsigned(17))
        lvl = Signal(unsigned(17))
        m.d.comb += [fb.eq(fb_acc >> SLEW_FRAC), feed.eq(feed_acc >> SLEW_FRAC),
                     lvl.eq(lvl_acc >> SLEW_FRAC)]

        def clamp16(expr, name):
            s = Signal(signed(W), name=name)
            with m.If(expr > HI):
                m.d.comb += s.eq(HI)
            with m.Elif(expr < LO):
                m.d.comb += s.eq(LO)
            with m.Else():
                m.d.comb += s.eq(expr)
            return s

        # one clamp, its input chosen by the FSM state
        cl_in = Signal(signed(40))
        cl = clamp16(cl_in, "cl")
        w = Signal(signed(W))
        y = Signal(signed(W))
        ready = Signal()
        m.d.comb += ready.eq(dl._mem_zeroed)

        out = Signal(data.ArrayLayout(ASQ, 4))

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += x.eq(self.i.payload[0].as_value().as_signed())
                    with m.If(ready):
                        m.next = "SLEW0"
                    with m.Else():
                        m.next = "BYPASS"
            with m.State("BYPASS"):
                m.d.sync += out.as_value().eq(Cat(x, Const(0, 48)))
                m.next = "SEND"
            slew.emit("SLEW", "SYNC")
            with m.State("SYNC"):
                # The taps address relative to the write pointer: wait until the
                # previous sample's write has completed (writer idle again), or a
                # read issued right after it would land one sample too far back
                # (back-to-back samples, e.g. after a PSRAM stall).
                with m.If(dl.i.ready):
                    m.next = "REQ_A"
            with m.State("REQ_A"):
                m.d.comb += [self.tap_a.i.valid.eq(1), self.tap_a.i.payload.eq(da)]
                with m.If(self.tap_a.i.ready):
                    m.next = "GET_A"
            with m.State("GET_A"):
                m.d.comb += self.tap_a.o.ready.eq(1)
                with m.If(self.tap_a.o.valid):
                    m.d.sync += [a.eq(self.tap_a.o.payload.as_value().as_signed()),
                                 b.eq(self.tap_a.o.payload.as_value().as_signed())]
                    with m.If(fading):
                        m.next = "REQ_B"
                    with m.Else():
                        m.next = "XF_OP"
            with m.State("REQ_B"):
                m.d.comb += [self.tap_b.i.valid.eq(1), self.tap_b.i.payload.eq(db)]
                with m.If(self.tap_b.i.ready):
                    m.next = "GET_B"
            with m.State("GET_B"):
                m.d.comb += self.tap_b.o.ready.eq(1)
                with m.If(self.tap_b.o.valid):
                    m.d.sync += b.eq(self.tap_b.o.payload.as_value().as_signed())
                    m.next = "XF_OP"
            with m.State("XF_OP"):
                m.d.sync += [ma.eq(diff), mb.eq(t)]
                m.next = "XF_MUL"
            with m.State("XF_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "WET"
            with m.State("WET"):
                m.d.sync += [wet.eq(wet_c), ma.eq(x), mb.eq(feed)]
                m.next = "FEED_MUL"
            with m.State("FEED_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "FB_OP"
            with m.State("FB_OP"):
                m.d.sync += [acc.eq(pr), ma.eq(wet), mb.eq(fb)]
                m.next = "FB_MUL"
            with m.State("FB_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "W"
            with m.State("W"):
                m.d.comb += cl_in.eq((acc + pr) >> 15)
                m.d.sync += [w.eq(cl), ma.eq(wet), mb.eq(lvl)]
                m.next = "LVL_MUL"
            with m.State("LVL_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "Y"
            with m.State("Y"):
                m.d.comb += cl_in.eq(x + (pr >> 15))
                m.d.sync += y.eq(cl)
                m.next = "WRITE"
            with m.State("WRITE"):
                m.d.comb += [dl.i.valid.eq(1), dl.i.payload.as_value().eq(w)]
                with m.If(dl.i.ready):
                    m.d.sync += out.as_value().eq(Cat(y, wet[:W], Const(0, 16), Const(HI, 16)))
                    # crossfade bookkeeping
                    with m.If(fading):
                        with m.If(t == XF - 1):
                            m.d.sync += [da.eq(db), fading.eq(0), t.eq(0)]
                        with m.Else():
                            m.d.sync += t.eq(t + 1)
                    with m.Elif(target != da):
                        m.d.sync += [db.eq(target), fading.eq(1), t.eq(0)]
                    m.next = "SEND"
            with m.State("SEND"):
                m.d.comb += [self.o.valid.eq(1), self.o.payload.eq(out)]
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m
