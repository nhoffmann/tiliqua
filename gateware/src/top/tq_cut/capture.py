# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Stereo capture buffer for stutter / reverse / half / double speed (TQ-CUT
PLAN.md, phase 1) and freeze / tape stop / beat repeat (phase 2). Copied
from ``top/tq_vx/capture.py`` (mono, 2026-12-05) and made N-channel: every
channel has its own PSRAM ring buffer, all channels share one control state
(slice position, ramps, fades), so they stay sample-locked.

Each input channel is recorded continuously into its ring buffer (stock
``DelayLine``, ``BUF`` = 2**19 samples = 10.9 s per channel). While
``active``, the buffer plays instead of the live input, after ``mode``:

- 0 stutter: a slice of the last ``length`` samples before the engage point
  loops forward; 1 reverse: it loops backwards. ``speed`` (Q8: 256 = 1x,
  1 .. 2047) sets the playback rate, linear interpolation between
  neighbouring samples; live (sweepable). With ``repeat`` (beat repeat) every
  loop after the first starts at a random point of the last ``span`` samples
  before the engage point (``span`` = one bar).
- 2 freeze: a ``GRAIN`` (4096 samples, 85 ms) slice before the engage point
  plays at 1x from two heads half a grain apart, each with a triangle window
  (the windows sum to a constant): a steady held sound. The two taps that
  interpolate in the other modes are the two heads here: no extra PSRAM
  reads. ``length`` and ``speed`` are ignored.
- 3 tape stop: playback starts at the live signal and its speed ramps from
  1x to 0 over ``length`` samples (step ``2**24 // length`` on a Q24 speed);
  the level fades out below 1/4x. On release the speed ramps back up 4x as
  fast, and the live crossfade starts when it reaches 1x. ``speed`` is
  ignored.

- ``retrig`` rising edge while active: grab a fresh slice ending now.
- ``mode``, ``repeat``, ``length`` and ``span`` (clamped to ``MIN_LEN`` ..
  ``BUF / 2``) are latched on engage and on retrigger.

Per sample frame ``x[c]``, in this order (the state is shared, steps 3 and 4
run per channel):

1. Edges: ``active`` rising, or ``retrig`` rising while active, is an engage.
   With the loop silent (``mix == 0``) it resets at once (``e = 0``, ``pos = 0``,
   ``off = 0``, tape speed 1x, latch the controls). With the loop sounding
   (retrigger, or a re-press during the release fade) it is *pending*: the
   running slice fades out over ``R`` samples (``fade`` R -> 0), then the reset
   happens and the fresh slice fades in through its window - no jump. The
   noise source (16-bit Galois LFSR, taps 0xB400) steps once per frame.
2. Engage ramp: ``mix`` moves 1 per sample toward ``R`` (active) or 0
   (released; held while a tape stop spins back up): 64 samples (1.3 ms)
   live <-> loop crossfade.
3. Slice read (while ``mix > 0``), ``e`` samples since the engage point:

   - stutter / reverse: position ``P`` (Q8, samples back from the engage
     point): stutter ``(length << 8) - pos``, reverse ``pos + 256``. The
     samples ``d = e + (P >> 8) + off`` and ``d + 1`` back from the write
     pointer are read and interpolated: ``v = a + (((b - a) * (P & 255)) >> 8)``
     (``b`` older). Window ``w = min(R, pos >> 8, length - (pos >> 8), fade)``.
   - freeze: heads ``g1 = pos >> 8``, ``g2 = (g1 + GRAIN / 2) % GRAIN`` read
     ``a`` at ``e + GRAIN - g1``, ``b`` at ``e + GRAIN - g2``; ``v = (a * t(g1) +
     b * t(g2)) >> 6`` with ``t(g) = min(g, GRAIN - g) >> 5`` (0 .. 64);
     ``w = min(R, e, fade)``.
   - tape stop: ``P = ((e + 1) << 8) - pos``, ``d = P >> 8``, interpolated as
     stutter; ``w = min(R, e, s, fade)`` with ``s = speed_q24 >> 16`` (Q8).

   ``wet = (v * w) >> 6``.
4. Output ``y = x + (((wet - x) * mix) >> 6)``.
5. Advance (while ``mix > 0``): stutter / reverse ``pos += speed`` (wrap at
   ``length << 8``; with ``repeat`` a wrap sets ``off = (((span - length) >> 3)
   * lfsr) >> 13``); freeze ``pos += 256`` (wrap at ``GRAIN << 8``); tape
   ``pos += s``, then the Q24 speed ramps down by ``step`` while active, up by
   ``4 * step`` (to 1x) while released. ``e += 1``. When the slice would leave
   the buffer (``e + len + off + 2 + R >= BUF``, ``len`` = ``GRAIN`` for freeze
   else ``length``) it fades out and a fresh one is grabbed, as a pending
   engage; a repeat offset that would not fit is not taken (pending instead). Released and fully faded: ``e``, ``pos`` = 0.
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
STUTTER, REVERSE, FREEZE, TAPE = 0, 1, 2, 3
GRAIN_BITS = 12
GRAIN = 1 << GRAIN_BITS       # freeze grain: 4096 samples (85 ms)
TAPE_ONE = 1 << 24            # tape speed 1x (Q24)
LFSR_INIT, LFSR_TAPS = 0xACE1, 0xB400
LFSR2_INIT = 0x1D2B           # channel 1's grain starts (smear)
SMEAR_MIN, SMEAR_MAX = 512, 8192   # smear grain length (samples)
N_HEADS = 4                   # smear grains per channel, a quarter grain apart
PH_BITS = 24                  # smear grain phase (Q24 of a grain)
SLOT = (20, 49, 78, 107)      # smear head k: start delay = SLOT[k] mod 128

DEFAULTS = dict(active=0, retrig=0, mode=STUTTER, repeat=0, smear=0, length=6000, span=24000,
                speed=256)


def smear_base(length):
    """Smear grain starts at least this far back: one grain, plus the detuned
    double-speed drift over it (``length >> 6``), plus room for ``d + 1``."""
    return length + (length >> 6) + 8


def smear_start(base, k):
    """Head ``k``'s start delay at or past ``base``, at ``SLOT[k]`` mod 128:
    the delay lines' cache is direct-mapped over 128 samples, so the heads
    never share a cache line with the write pointer or with each other."""
    return (base | 127) + 1 + SLOT[k]


def smear_win(ph):
    """Grain window, triangle 0 .. 32 .. 0 over the Q24 phase: 4 heads a
    quarter grain apart sum to 64."""
    full = 1 << PH_BITS
    return min(ph, full - ph) >> (PH_BITS - 1 - (R_BITS - 1))


DETUNE = (-1, 0, 1, 0)        # Q8 speed steps, from 2 random bits
# Smear gain x 1.5 (+3.5 dB): grains from uncorrelated points add in power,
# and 4 overlapping triangle windows lose 4.8 dB that way (renders: wet 5 dB
# under dry). A steady tone (grains in phase) comes out at most 3.5 dB hotter;
# the output saturates.


def lfsr_next(v):
    return (v >> 1) ^ (LFSR_TAPS if v & 1 else 0)


def tri(g, grain_bits=GRAIN_BITS):
    """Freeze head window: 0 .. 64 .. 0 over the grain (``grain_bits`` >= 7)."""
    return min(g, (1 << grain_bits) - g) >> (grain_bits - 1 - R_BITS)


def _clamp(v):
    return min(max(v, LO), HI)


class CaptureModel:
    """Bit-exact reference; ``step(xs, **params)`` per frame (after ready),
    ``xs`` one sample per channel. Returns (ys, wets)."""

    def __init__(self, buf=BUF, channels=2, grain_bits=GRAIN_BITS,
                 smear_min=SMEAR_MIN, smear_max=SMEAR_MAX):
        self.smin, self.smax = smear_min, smear_max
        self.size = buf
        self.channels = channels
        self.gb = grain_bits
        self.grain = 1 << grain_bits
        self.buf = [[0] * buf for _ in range(channels)]
        self.wr = 0
        self.p = dict(DEFAULTS)
        self.was_active = 0
        self.was_retrig = 0
        self.e = 0
        self.pos = 0
        self.off = 0
        self.mix = 0
        self.pend = False
        self.fade = R
        self.mode = STUTTER
        self.repeat = 0
        self.length = self.clamp_len(DEFAULTS["length"])
        self.span = self.clamp_len(DEFAULTS["span"])
        self.sp = TAPE_ONE
        self.tstep = (1 << 24) // self.length
        self.lfsr = LFSR_INIT
        self.lfsr2 = LFSR2_INIT
        self.smear = 0
        self.ph = 0
        self.hd = [[0] * N_HEADS for _ in range(channels)]     # Q8 delays
        self.dt = [[0] * N_HEADS for _ in range(channels)]

    def clamp_len(self, n):
        return min(max(n, MIN_LEN), self.size // 2)

    def _reset(self, p):
        self.e, self.pos, self.off = 0, 0, 0
        self.mode = p["mode"] & 3
        self.repeat = p["repeat"] & 1
        self.smear = p["smear"] & 1
        self.length = self.clamp_len(p["length"])
        if self.smear:
            self.length = min(max(self.length, self.smin), self.smax)
            base = smear_base(self.length)
            self.ph = 0
            for c in range(self.channels):
                self.hd[c] = [smear_start(base, k) << 8 for k in range(N_HEADS)]
                self.dt[c] = [0] * N_HEADS
        self.span = self.clamp_len(p["span"])
        self.sp = TAPE_ONE
        self.tstep = (1 << 24) // self.length

    def read(self, c, d):
        return self.buf[c][(self.wr - d) % self.size]

    def step(self, xs, **params):
        p = self.p
        p.update(params)
        act, rt = int(bool(p["active"])), int(bool(p["retrig"]))
        self.lfsr = lfsr_next(self.lfsr)
        self.lfsr2 = lfsr_next(self.lfsr2)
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
        spin = not act and self.mode == TAPE and self.sp < TAPE_ONE
        if act:
            self.mix = min(self.mix + 1, R)
        elif not spin:
            self.mix = max(self.mix - 1, 0)

        ys, wets = list(xs), [0] * self.channels
        if self.mix:
            L, mode = self.length, self.mode
            s = self.sp >> 16
            for c, x in enumerate(xs):
                if self.smear:
                    acc = 0
                    for k in range(N_HEADS):
                        q = self.hd[c][k]
                        a, b = self.read(c, q >> 8), self.read(c, (q >> 8) + 1)
                        vk = a + (((b - a) * (q & 255)) >> 8)
                        acc += vk * smear_win((self.ph + (k << (PH_BITS - 2))) % (1 << PH_BITS))
                    v = (acc * 3) >> (R_BITS + 1)       # x 1.5: see SMEAR_GAIN
                    w = min(R, self.e, self.fade)
                elif mode == FREEZE:
                    G = self.grain
                    g1 = self.pos >> 8
                    g2 = (g1 + G // 2) & (G - 1)
                    a, b = self.read(c, self.e + G - g1), self.read(c, self.e + G - g2)
                    v = (a * tri(g1, self.gb) + b * tri(g2, self.gb)) >> R_BITS
                    w = min(R, self.e, self.fade)
                else:
                    if mode == TAPE:
                        P = ((self.e + 1) << 8) - self.pos
                        d = P >> 8
                        w = min(R, self.e, s, self.fade)
                    else:
                        P = (L << 8) - self.pos if mode == STUTTER else self.pos + 256
                        d = self.e + (P >> 8) + self.off
                        oi = self.pos >> 8
                        w = min(R, oi, L - oi, self.fade)
                    a, b = self.read(c, d), self.read(c, d + 1)
                    v = a + (((b - a) * (P & 255)) >> 8)
                wets[c] = (v * w) >> R_BITS
                ys[c] = _clamp(x + (((wets[c] - x) * self.mix) >> R_BITS))
            if self.smear:
                self._smear_advance(max(p["speed"], 1))
                return self._write(xs, ys, wets)
            wrap = False
            if mode == FREEZE:
                self.pos += 256
                if self.pos >= self.grain << 8:
                    self.pos -= self.grain << 8
            elif mode == TAPE:
                self.pos += s
                if act:
                    self.sp = max(self.sp - self.tstep, 0)
                else:
                    self.sp = min(self.sp + (self.tstep << 2), TAPE_ONE)
            else:
                self.pos += max(p["speed"], 1)
                if self.pos >= (L << 8):
                    self.pos -= L << 8
                    wrap = True
            self.e += 1
            n = self.grain if mode == FREEZE else L
            if wrap and self.repeat:
                oc = (((self.span - L) >> 3) * self.lfsr) >> 13 if self.span > L else 0
                if self.e + n + oc + 2 + R < self.size:
                    self.off = oc
                else:
                    self.pend = True
            if self.e + n + self.off + 2 + R >= self.size:
                self.pend = True
        else:
            self.e, self.pos = 0, 0
        return self._write(xs, ys, wets)

    def _write(self, xs, ys, wets):
        for c, x in enumerate(xs):
            self.buf[c][self.wr] = x
        self.wr = (self.wr + 1) % self.size
        return ys, wets

    def _smear_advance(self, speed):
        """Smear: heads move on (delay step ``256 -/+ head speed``, Q8), the
        phase on by ``tstep``; a head whose window wraps starts a new grain
        at a random point up to a beat (``span / 4``) back, per channel."""
        self.e = min(self.e + 1, R)
        rev = self.mode == REVERSE
        for c in range(self.channels):
            for k in range(N_HEADS):
                sk = speed + self.dt[c][k]
                self.hd[c][k] += 256 + sk if rev else 256 - sk
        full = 1 << PH_BITS
        self.ph = (self.ph + self.tstep) % full
        for k in range(N_HEADS):
            if (self.ph + (k << (PH_BITS - 2))) % full < self.tstep:
                base = smear_base(self.length)
                for c in range(self.channels):
                    r = self.lfsr if c == 0 else self.lfsr2
                    d0 = smear_start(base + (((self.span >> 2) * r) >> 16), k)
                    self.hd[c][k] = d0 << 8
                    self.dt[c][k] = DETUNE[r & 3]
                break


def capture_model(x, sched=None, buf=BUF, grain_bits=GRAIN_BITS, smear_min=SMEAR_MIN,
                  smear_max=SMEAR_MAX, **params):
    """``x``: (n, channels) array (or 1-D for one channel); ``sched``: {frame
    index: params} changes; ``params`` from frame 0. Returns (n, 2 *
    channels): outputs, then the windowed loop signals."""
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    m = CaptureModel(buf, channels=x.shape[1], grain_bits=grain_bits, smear_min=smear_min,
                     smear_max=smear_max)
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
    mode: In(2, init=DEFAULTS["mode"])
    repeat: In(1, init=DEFAULTS["repeat"])
    smear: In(1, init=DEFAULTS["smear"])
    length: In(unsigned(20), init=DEFAULTS["length"])
    span: In(unsigned(20), init=DEFAULTS["span"])
    speed: In(unsigned(11), init=DEFAULTS["speed"])
    ready: Out(1)

    def __init__(self, buf=BUF, base=0x000000, channels=2, grain_bits=GRAIN_BITS,
                 smear_min=SMEAR_MIN, smear_max=SMEAR_MAX,
                 extra_heads=0, extra_rand=False, extra_aligned=False, cache_words=None):
        """``base``: PSRAM byte offset of channel 0's ring buffer (``buf`` * 2
        bytes); channel c follows at ``base + c * buf * 2``. ``grain_bits``:
        freeze grain (tests: shorter). ``smear_min`` / ``smear_max``: smear
        grain length clamp (tests: shorter).

        ``extra_heads`` / ``extra_rand``: PSRAM bandwidth experiment only (twin,
        phase 3): every frame, ``extra_heads`` more reads per channel whose
        results are thrown away. Fixed delays (each head reads on at 1x, as a
        grain head would), or with ``extra_rand`` a fresh random delay every
        frame (every read misses the cache: the worst case). ``extra_aligned``:
        the first fixed head at a delay of 4096, on the write pointer's cache
        line (direct-mapped, 128 samples: a conflict every frame).
        ``cache_words``: the delay lines' cache size (32-bit words; stock 64)."""
        assert 1 <= channels <= 2
        assert R_BITS + 1 <= grain_bits
        self.gb = grain_bits
        self.smin, self.smax = smear_min, smear_max
        self.size = buf
        self.channels = channels
        ck = dict(cachesize_words=cache_words) if cache_words else None
        self.lines = [DelayLine(max_delay=buf, psram_backed=True, write_triggers_read=False,
                                addr_width_o=22, base=base + c * buf * 2, cache_kwargs=ck)
                      for c in range(channels)]
        self.taps = [(dl.add_tap(), dl.add_tap()) for dl in self.lines]
        self.extra_heads = extra_heads
        self.extra_rand = extra_rand
        self.extra_aligned = extra_aligned
        self.xtaps = [[dl.add_tap() for _ in range(extra_heads)] for dl in self.lines]
        super().__init__()

    def _smear_advance(self, m, hd, dt, nch, ph, tstep, speed_c, mode, e, kw):
        """ADVANCE in smear mode (``CaptureModel._smear_advance``): heads move,
        the phase moves on, ``kw`` = the head whose window wrapped (at most one
        per frame: ``tstep`` < a quarter of the phase)."""
        m.d.sync += e.eq(Mux(e >= R, R, e + 1))
        rev = mode == REVERSE
        for c in range(nch):
            for k in range(N_HEADS):
                sk = Signal(signed(13), name=f"sk{c}_{k}")
                st = Signal(signed(14), name=f"st{c}_{k}")
                m.d.comb += [sk.eq(speed_c + dt[c][k]), st.eq(Mux(rev, 256 + sk, 256 - sk))]
                m.d.sync += hd[c][k].eq(hd[c][k] + st)
        ph_n = Signal(PH_BITS)
        m.d.comb += ph_n.eq(ph + tstep)
        m.d.sync += ph.eq(ph_n)
        self._wrapped = Signal(name="sm_wrapped")
        wr_k = [Signal(name=f"sm_wrap{k}") for k in range(N_HEADS)]
        for k in range(N_HEADS):
            pk = Signal(PH_BITS, name=f"sm_ph{k}")
            m.d.comb += [pk.eq(ph_n + (k << (PH_BITS - 2))), wr_k[k].eq(pk < tstep)]
        m.d.comb += self._wrapped.eq(Cat(*wr_k).any())
        for k in reversed(range(N_HEADS)):     # the lowest wins (only one can wrap)
            with m.If(wr_k[k]):
                m.d.sync += kw.eq(k)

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
        half = size // 2
        gb = self.gb
        grain = 1 << gb

        was_active = Signal()
        was_retrig = Signal()
        act = Signal()                  # active, as seen at this frame's EDGE
        e = Signal(range(size))
        pos = Signal(unsigned(aw + 8))
        off = Signal(range(half + 1))
        mix = Signal(range(R + 1))
        pend = Signal()
        fade = Signal(range(R + 1), init=R)
        mode = Signal(2)
        repeat = Signal()
        init_len = min(max(DEFAULTS["length"], MIN_LEN), half)
        length = Signal(range(half + 1), init=init_len)
        span = Signal(range(half + 1), init=min(max(DEFAULTS["span"], MIN_LEN), half))
        sp = Signal(range(TAPE_ONE + 1), init=TAPE_ONE)        # tape speed, Q24
        tstep = Signal(18, init=(1 << 24) // init_len)
        lfsr = Signal(16, init=LFSR_INIT)
        lfsr2 = Signal(16, init=LFSR2_INIT)
        # smear: latched flag, grain phase, per channel / head Q8 delay + detune
        sm = Signal()
        ph = Signal(PH_BITS)
        hw = aw + 8
        hd = [[Signal(hw, name=f"hd{c}_{k}") for k in range(N_HEADS)] for c in range(nch)]
        dt = [[Signal(signed(2), name=f"dt{c}_{k}") for k in range(N_HEADS)] for c in range(nch)]
        hc = Signal(range(max(nch, 2)))     # head loop: channel, head
        hk = Signal(range(N_HEADS))
        last = Signal()
        kw = Signal(range(N_HEADS))         # head whose grain wrapped this frame
        acc_s = Signal(signed(36))
        wrap = Signal()
        en = Signal(range(size + half + GRAIN + 2 * R + 4))      # e + len + 2 + R

        def clamp_len(v):
            c = Signal(range(half + 1))
            m.d.comb += c.eq(Mux(v < MIN_LEN, MIN_LEN, Mux(v > half, half, v)))
            return c

        len_c, span_c = clamp_len(self.length), clamp_len(self.span)
        # smear: grain length clamp (latched as ``length``) and grain starts
        len_r = Signal(range(half + 1))
        m.d.comb += len_r.eq(Mux(self.smear,
                                 Mux(len_c < self.smin, self.smin, Mux(len_c > self.smax, self.smax, len_c)),
                                 len_c))

        def base_of(n):
            v = Signal(range(half + (half >> 6) + 9), name="sm_base")
            m.d.comb += v.eq(n + (n >> 6) + 8)
            return v

        def start_of(v, k):
            # smear_start: (v | 127) + 1 + SLOT[k]
            return ((v | 127) + 1 + k) << 8

        base_in = base_of(len_r)
        speed_c = Signal(unsigned(11))
        m.d.comb += speed_c.eq(Mux(self.speed == 0, 1, self.speed))

        # tape step = 2**24 // length: restoring division, 25 cycles after a reset
        div_start = Signal()
        div_busy = Signal()
        div_i = Signal(range(25))
        div_r = Signal(20)
        div_q = Signal(18)
        div_d = Signal(range(half + 1))
        div_r2 = Signal(21)
        m.d.comb += div_r2.eq(Cat(div_i == 24, div_r))
        with m.If(div_start):
            m.d.sync += [div_busy.eq(1), div_i.eq(24), div_r.eq(0), div_q.eq(0), div_d.eq(len_r)]
        with m.Elif(div_busy):
            with m.If(div_r2 >= div_d):
                m.d.sync += [div_r.eq(div_r2 - div_d), div_q.eq(Cat(1, div_q))]
            with m.Else():
                m.d.sync += [div_r.eq(div_r2), div_q.eq(Cat(0, div_q))]
            m.d.sync += div_i.eq(div_i - 1)
            with m.If(div_i == 0):
                m.d.sync += div_busy.eq(0)
        with m.If(div_busy & (div_i == 0)):
            m.d.sync += tstep.eq(Mux(div_r2 >= div_d, Cat(1, div_q), Cat(0, div_q)))

        x = [Signal(signed(W), name=f"x{c}") for c in range(nch)]
        y = [Signal(signed(W), name=f"y{c}") for c in range(nch)]
        wet = [Signal(signed(W + 1), name=f"wet{c}") for c in range(nch)]
        a = Signal(signed(W))
        b = Signal(signed(W))

        is_f, is_t = Signal(), Signal()
        m.d.comb += [is_f.eq(mode == FREEZE), is_t.eq(mode == TAPE)]
        s_t = Signal(range(257))                                   # tape speed, Q8
        m.d.comb += s_t.eq(sp >> 16)

        # stutter / reverse / tape: interpolated read position
        P = Signal(unsigned(aw + 10))
        with m.If(is_t):
            m.d.comb += P.eq(((e + 1) << 8) - pos)
        with m.Elif(mode == STUTTER):
            m.d.comb += P.eq((length << 8) - pos)
        with m.Else():
            m.d.comb += P.eq(pos + 256)
        d = Signal(unsigned(aw + 2))
        m.d.comb += d.eq(Mux(is_t, P >> 8, e + (P >> 8) + off))
        # smear: the head being read (hc, hk), its window
        hd_sel = Signal(hw)
        m.d.comb += hd_sel.eq(Array(Array(hd[c]) for c in range(nch))[hc][hk])
        frac = Signal(unsigned(8))
        m.d.comb += frac.eq(Mux(sm, hd_sel[:8], P[:8]))
        phk = Signal(PH_BITS)
        m.d.comb += phk.eq(ph + (hk << (PH_BITS - 2)))
        phr = Signal(PH_BITS + 1)
        m.d.comb += phr.eq((1 << PH_BITS) - phk)
        win = Signal(range(R // 2 + 1))
        m.d.comb += win.eq(Mux(phk < phr, phk, phr) >> (PH_BITS - R_BITS))

        # freeze: two heads half a grain apart, triangle windows
        g1 = Signal(gb)
        g2 = Signal(gb)
        m.d.comb += [g1.eq(pos[8:8 + gb]), g2.eq(g1 + grain // 2)]

        def tri_w(g):
            t = Signal(range(R + 1))
            r = Signal(range(grain + 1))
            m.d.comb += [r.eq(grain - g), t.eq(Mux(g < r, g, r) >> (gb - 1 - R_BITS))]
            return t

        t1, t2 = tri_w(g1), tri_w(g2)
        # tap addresses, registered: e / pos / off / mode only change in EDGE,
        # ADVANCE and REP_*, at least a cycle (SYNC) before the reads
        addr_a = Signal(unsigned(aw + 2))
        addr_b = Signal(unsigned(aw + 2))
        m.d.sync += [addr_a.eq(Mux(sm, hd_sel >> 8, Mux(is_f, e + grain - g1, d))),
                     addr_b.eq(Mux(sm, (hd_sel >> 8) + 1, Mux(is_f, e + grain - g2, d + 1)))]

        oi = Signal(range(half + 1))
        m.d.comb += oi.eq(pos >> 8)
        rem = Signal(range(half + 1))
        m.d.comb += rem.eq(length - oi)
        w0 = Signal(range(R + 1))
        m.d.comb += w0.eq(Mux(oi < R, Mux(rem < oi, rem, oi), Mux(rem < R, rem, R)))
        # freeze / tape: fade in from the reset (``e``), tape: out below 1/4x
        we = Signal(range(R + 1))
        m.d.comb += we.eq(Mux(e < R, e, R))
        wt = Signal(range(R + 1))
        m.d.comb += wt.eq(Mux(is_t & (s_t < we), s_t, we))
        wft = Signal(range(R + 1))
        m.d.comb += wft.eq(Mux(fade < wt, fade, wt))
        w = Signal(range(R + 1))
        m.d.comb += w.eq(Mux(is_f | is_t | sm, wft, Mux(fade < w0, fade, w0)))

        # one shared multiplier (registered operands and product): interpolation
        # (freeze: the two heads), slice window, live / loop mix in turn, per
        # channel; the repeat offset once per frame
        ma = Signal(signed(18))
        mb = Signal(signed(18))
        pr = Signal(signed(36))
        acc = Signal(signed(36))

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

        first_write = "XH_REQ0" if self.extra_heads else "WRITE0"
        base_r = base_of(length)
        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += [x[c].eq(self.i.payload[c].as_value().as_signed()) for c in range(nch)]
                    m.next = "EDGE"
            with m.State("EDGE"):
                m.d.sync += [hc.eq(0), hk.eq(0)]
                with m.If(~ready):
                    m.d.sync += out.as_value().eq(pass_frame)
                    m.next = "SEND"
                with m.Else():
                    m.d.sync += [lfsr.eq((lfsr >> 1) ^ Mux(lfsr[0], LFSR_TAPS, 0)),
                                 lfsr2.eq((lfsr2 >> 1) ^ Mux(lfsr2[0], LFSR_TAPS, 0)),
                                 act.eq(self.active)]
                    engage = Signal()
                    m.d.comb += engage.eq((self.active & ~was_active) |
                                          (self.active & self.retrig & ~was_retrig))
                    reset = [e.eq(0), pos.eq(0), off.eq(0), mode.eq(self.mode), repeat.eq(self.repeat),
                             length.eq(len_r), span.eq(span_c), sp.eq(TAPE_ONE),
                             sm.eq(self.smear), ph.eq(0)]
                    reset += [hd[c][k].eq(start_of(base_in, SLOT[k])) for c in range(nch)
                              for k in range(N_HEADS)]
                    reset += [dt[c][k].eq(0) for c in range(nch) for k in range(N_HEADS)]
                    pend_now = Signal()
                    m.d.comb += pend_now.eq(pend | (engage & (mix != 0)))
                    with m.If(engage & (mix == 0)):
                        m.d.sync += reset
                        m.d.comb += div_start.eq(1)
                    with m.If(pend_now):
                        with m.If(fade == 1):
                            m.d.sync += reset + [pend.eq(0), fade.eq(R)]
                            m.d.comb += div_start.eq(1)
                        with m.Else():
                            m.d.sync += [pend.eq(1), fade.eq(fade - 1)]
                    m.d.sync += [was_active.eq(self.active), was_retrig.eq(self.retrig)]
                    spin = Signal()
                    m.d.comb += spin.eq(~self.active & is_t & (sp < TAPE_ONE))
                    with m.If(self.active):
                        m.d.sync += mix.eq(Mux(mix == R, R, mix + 1))
                    with m.Elif(~spin):
                        m.d.sync += mix.eq(Mux(mix == 0, 0, mix - 1))
                    m.next = "SYNC"
            with m.State("SYNC"):
                # taps address relative to the write pointer: previous writes done
                with m.If(lines_ready):
                    m.d.sync += [acc_s.eq(0), hc.eq(0), hk.eq(0)]
                    with m.If(mix != 0):
                        m.next = "REQ_A0"
                    with m.Else():
                        m.d.sync += [e.eq(0), pos.eq(0)]
                        m.d.sync += [wet[c].eq(0) for c in range(nch)]
                        m.d.sync += [y[c].eq(x[c]) for c in range(nch)]
                        m.next = first_write
            for c in range(nch):
                tap_a, tap_b = self.taps[c]
                nxt = f"REQ_A{c + 1}" if c + 1 < nch else "ADVANCE"
                with m.State(f"REQ_A{c}"):
                    m.d.comb += [tap_a.i.valid.eq(1), tap_a.i.payload.eq(addr_a)]
                    with m.If(tap_a.i.ready):
                        m.next = f"GET_A{c}"
                with m.State(f"GET_A{c}"):
                    m.d.comb += tap_a.o.ready.eq(1)
                    with m.If(tap_a.o.valid):
                        m.d.sync += a.eq(tap_a.o.payload.as_value().as_signed())
                        m.next = f"REQ_B{c}"
                with m.State(f"REQ_B{c}"):
                    m.d.comb += [tap_b.i.valid.eq(1), tap_b.i.payload.eq(addr_b)]
                    with m.If(tap_b.i.ready):
                        m.next = f"GET_B{c}"
                with m.State(f"GET_B{c}"):
                    m.d.comb += tap_b.o.ready.eq(1)
                    with m.If(tap_b.o.valid):
                        m.d.sync += b.eq(tap_b.o.payload.as_value().as_signed())
                        m.next = f"INT_OP{c}"
                with m.State(f"INT_OP{c}"):
                    m.d.sync += [ma.eq(Mux(is_f, a, b - a)), mb.eq(Mux(is_f, t1, frac))]
                    m.next = f"INT_MUL{c}"
                with m.State(f"INT_MUL{c}"):
                    m.d.sync += pr.eq(ma * mb)
                    m.next = f"INT2_OP{c}"
                    with m.If(sm):
                        m.next = f"SM_OP{c}"
                # smear: head (c, hk) interpolated, windowed, summed; 4 heads
                with m.State(f"SM_OP{c}"):
                    m.d.sync += [ma.eq(a + (pr >> 8)), mb.eq(win)]
                    m.next = f"SM_MUL{c}"
                with m.State(f"SM_MUL{c}"):
                    # next head's address is registered during SM_ACC
                    m.d.sync += [pr.eq(ma * mb), hk.eq(hk + 1), last.eq(hk == N_HEADS - 1)]
                    m.next = f"SM_ACC{c}"
                with m.State(f"SM_ACC{c}"):
                    m.d.sync += acc_s.eq(acc_s + pr)
                    m.next = f"REQ_A{c}"
                    with m.If(last):
                        m.next = f"WIN_OP{c}"
                with m.State(f"INT2_OP{c}"):
                    m.d.sync += [acc.eq(pr), ma.eq(Mux(is_f, b, 0)), mb.eq(Mux(is_f, t2, 0))]
                    m.next = f"INT2_MUL{c}"
                with m.State(f"INT2_MUL{c}"):
                    m.d.sync += pr.eq(ma * mb)
                    m.next = f"WIN_OP{c}"
                with m.State(f"WIN_OP{c}"):
                    v = Signal(signed(W + 2), name=f"v{c}")
                    m.d.comb += v.eq(Mux(sm, (acc_s + (acc_s << 1)) >> (R_BITS + 1),
                                         Mux(is_f, (acc + pr) >> R_BITS, a + (acc >> 8))))
                    m.d.sync += [ma.eq(v), mb.eq(w), acc_s.eq(0)]
                    if c + 1 < nch:
                        m.d.sync += hc.eq(c + 1)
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
                # the tape step must be ready (division after a reset)
                with m.If(sm):
                    with m.If(~div_busy):
                        self._smear_advance(m, hd, dt, nch, ph, tstep, speed_c, mode, e, kw)
                        m.d.sync += [ma.eq(span >> 2), mb.eq(lfsr)]
                        m.next = first_write
                        with m.If(self._wrapped):
                            m.next = "SMW_MUL0"
                with m.Elif(~(is_t & div_busy)):
                    m.d.sync += [e.eq(e + 1), wrap.eq(0),
                                 ma.eq(Mux(span > length, (span - length) >> 3, 0)), mb.eq(lfsr)]
                    with m.If(is_f):
                        with m.If(pos + 256 >= (grain << 8)):
                            m.d.sync += pos.eq(pos + 256 - (grain << 8))
                        with m.Else():
                            m.d.sync += pos.eq(pos + 256)
                    with m.Elif(is_t):
                        m.d.sync += pos.eq(pos + s_t)
                        with m.If(act):
                            m.d.sync += sp.eq(Mux(sp > tstep, sp - tstep, 0))
                        with m.Else():
                            up = Signal(range(TAPE_ONE + (1 << 20) + 1))
                            m.d.comb += up.eq(sp + (tstep << 2))
                            m.d.sync += sp.eq(Mux(up > TAPE_ONE, TAPE_ONE, up))
                    with m.Else():
                        with m.If(pos_n >= (length << 8)):
                            m.d.sync += [pos.eq(pos_n - (length << 8)), wrap.eq(1)]
                        with m.Else():
                            m.d.sync += pos.eq(pos_n)
                    m.next = "REP_MUL"
            # smear: a new grain for head ``kw``, per channel (random start, detune)
            for c in range(nch):
                rnd = lfsr if c == 0 else lfsr2
                with m.State(f"SMW_MUL{c}"):
                    m.d.sync += pr.eq(ma * mb)
                    m.next = f"SMW_SET{c}"
                with m.State(f"SMW_SET{c}"):
                    v = Signal(range(half + (half >> 6) + 9 + (1 << 16)), name=f"smw_v{c}")
                    m.d.comb += v.eq(base_r + (pr >> 16))
                    sl = Signal(7, name=f"smw_slot{c}")
                    m.d.comb += sl.eq(Array(Const(k, 7) for k in SLOT)[kw])
                    m.d.sync += [Array(hd[c])[kw].eq(start_of(v, sl)),
                                 Array(dt[c])[kw].eq(Array(Const(t, signed(2)) for t in DETUNE)[rnd[:2]])]
                    if c + 1 < nch:
                        m.d.sync += [ma.eq(span >> 2), mb.eq(lfsr2)]
                        m.next = f"SMW_MUL{c + 1}"
                    else:
                        m.next = first_write
            with m.State("REP_MUL"):
                m.d.sync += [pr.eq(ma * mb), en.eq(e + Mux(is_f, grain, length) + 2 + R)]
                m.next = "REP_CHK"
            with m.State("REP_CHK"):
                # repeat: a new random slice start at a wrap, if it fits
                oc = Signal(range(half + 1))
                m.d.comb += oc.eq(pr >> 13)
                take = Signal()
                m.d.comb += take.eq(wrap & repeat & (en + oc < size))
                with m.If(take):
                    m.d.sync += off.eq(oc)
                with m.If(wrap & repeat & ~take):
                    m.d.sync += pend.eq(1)
                m.next = "REP_END"
            with m.State("REP_END"):
                # slice about to leave the buffer: fade out, grab a fresh one
                with m.If(en + off >= size):
                    m.d.sync += pend.eq(1)
                m.next = first_write
            # bandwidth experiment: extra reads, results unused
            xh = [(c, k) for c in range(nch) for k in range(self.extra_heads)]
            for j, (c, k) in enumerate(xh):
                tap = self.xtaps[c][k]
                nxt = f"XH_REQ{j + 1}" if j + 1 < len(xh) else "WRITE0"
                if self.extra_rand:
                    xd = Signal(unsigned(aw), name=f"xh_d{j}")
                    m.d.comb += xd.eq(((lfsr ^ ((0x9E37 * (j + 1)) & 0xFFFF)) << 2) + 4096 + 64 * j)
                else:
                    xd = Const((4096 if self.extra_aligned else 4136) + 3001 * j, aw)
                with m.State(f"XH_REQ{j}"):
                    m.d.comb += [tap.i.valid.eq(1), tap.i.payload.eq(xd)]
                    with m.If(tap.i.ready):
                        m.next = f"XH_GET{j}"
                with m.State(f"XH_GET{j}"):
                    m.d.comb += tap.o.ready.eq(1)
                    with m.If(tap.o.valid):
                        m.next = nxt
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
