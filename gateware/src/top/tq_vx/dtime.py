# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Delay time control from in1 (phase 4, step 5; PLAN.md "Delay time CV (in1)").

Per audio sample (``tick``), with ``cv`` = raw in1 (4000 per volt):

- ``mode`` 0 (menu): ``valid`` = 0, the delay uses the menu time.
- ``mode`` 1 (CV): 0 .. 8.19 V (negative = 0) maps linearly to ``t_min`` ..
  ``t_max`` samples: ``t = t_min + ((t_max - t_min) * (v >> 3)) >> 12``
  (12-bit bit-serial multiply, no DSP). The output follows only when it moves by more than
  ``HYST`` samples (1 ms), so a noisy CV does not keep the delay crossfading.
- ``mode`` 2 (clock): rising edges on in1 (Schmitt: on above 2 V, off below
  1 V) measure the clock period; ``t = period x ratio``, with the period
  averaged over the edges (one-pole, ``K_CLK``: ~4 edges). Valid after two
  edges, until no edge for ``2**20`` samples.
- ``mode`` 3 (MIDI clock): ``t = quarter note x ratio`` (24 MIDI clock ticks,
  tick period from ``PerfClock``, averaged over the ticks: one-pole, ``K_MIDI``,
  ~32 ticks, because one tick's jitter counts 24 times in a quarter); valid while
  MIDI clock runs.
- Modes 2 and 3 follow the averaged time only when it moves by more than
  ``time >> SYNC_HYST_SHIFT`` (1/256, ~0.4 %): every change starts a 21 ms delay
  crossfade to another read point, so a steady clock whose measured period
  wobbles by a sample (or a jittery MIDI clock) kept restarting the echoes
  (user, 2026-12-26). A real tempo change still moves the time.

Averages (integer, Q``K``): first measurement ``a = x << K``, then
``a += ((x << K) - a) >> K`` (floor shift); restarted when the clock is lost,
and restarted at ``x`` when ``|(x << K) - a| > a >> SNAP`` (a tempo change: one
jump instead of a dozen small crossfades while the average converges; ``SNAP_CLK``
1/16, ``SNAP_MIDI`` 1/8 since single MIDI ticks jitter more).
Clock base ``(a + 2) >> 2``; MIDI quarter ``(24 a + 16) >> 5``.

``ratio`` (0 .. 7): 1/4, 1/2, 3/4, 1, 3/2, 2, 3, 4. Output clamped to
1 .. ``2**20 - 1`` samples. While ``valid`` = 0 the core uses the menu time.
"""

from amaranth import *
from amaranth.lib import wiring
from amaranth.lib.wiring import In, Out

T_BITS = 20
T_MAX = (1 << T_BITS) - 1
HYST = 48
K_CLK = 2                               # in1 clock: one-pole over ~4 edges
K_MIDI = 5                              # MIDI clock: one-pole over ~32 ticks
SYNC_HYST_SHIFT = 8                     # clock modes: follow changes > time / 256
SNAP_CLK = 4                            # restart the clock average beyond 1/16
SNAP_MIDI = 3                           # ... the MIDI tick average beyond 1/8
CLK_ON, CLK_OFF = 8000, 4000            # 2 V / 1 V
RATIOS = [(1, -2), (1, -1), (3, -2), (1, 0), (3, -1), (1, 1), (3, 0), (1, 2)]   # (num, shift)


def apply_ratio(p, ratio):
    num, sh = RATIOS[ratio]
    v = p * num
    v = v << sh if sh >= 0 else v >> -sh
    return min(max(v, 1), T_MAX)


class DelayTimeModel:
    """Bit-exact reference: ``step(cv, midi_period, midi_valid, midi_stb, **params)``
    -> (time, valid). ``midi_stb``: a new MIDI clock tick period this sample."""

    def __init__(self, **params):
        self.p = dict(mode=0, t_min=480, t_max=48000, ratio=3)
        self.p.update(params)
        self.time = 0
        self.have = False
        self.hi = False
        self.count = 0
        self.edges = 0
        self.period = 0
        self.avg_c = None               # averaged clock period, Q K_CLK
        self.avg_m = None               # averaged MIDI tick period, Q K_MIDI
        self.have_s = False

    @staticmethod
    def _avg(a, x, k, snap):
        if a is None:
            return x << k
        d = (x << k) - a
        return x << k if abs(d) > (a >> snap) else a + (d >> k)

    def step(self, cv, midi_period=0, midi_valid=0, midi_stb=0, **params):
        p = self.p
        p.update(params)
        mode = p["mode"]
        # clock measurement runs in every mode
        rising = False
        if not self.hi and cv > CLK_ON:
            self.hi, rising = True, True
        elif self.hi and cv < CLK_OFF:
            self.hi = False
        if rising:
            if self.edges:
                self.period = self.count
                self.avg_c = self._avg(self.avg_c, self.count, K_CLK, SNAP_CLK)
            self.count = 1                     # the edge sample counts
            self.edges = min(self.edges + 1, 2)
        elif self.count < T_MAX:
            self.count += 1
            if self.count == T_MAX:
                self.edges = 0
        if self.edges == 0:
            self.avg_c = None
        # MIDI tick average (the period is new on midi_stb)
        if not midi_valid:
            self.avg_m = None
        elif midi_stb:
            self.avg_m = self._avg(self.avg_m, midi_period, K_MIDI, SNAP_MIDI)
        if mode == 1:
            v = min(max(cv, 0), 32767) >> 3
            lo, hi = p["t_min"], p["t_max"]
            t = lo + (((hi - lo) * v) >> 12)
            t = min(max(t, 1), T_MAX)
            if not self.have or abs(t - self.time) > HYST:
                self.time, self.have = t, True
            self.have_s = False
            return self.time, 1
        self.have = False
        if mode in (2, 3):
            if mode == 2:
                ok = self.edges == 2 and self.avg_c is not None
                base = (self.avg_c + 2) >> 2 if ok else 0
            else:
                ok = bool(midi_valid) and self.avg_m is not None
                base = (24 * self.avg_m + 16) >> 5 if ok else 0
            if ok:
                t = apply_ratio(min(base, T_MAX), p["ratio"])
                if not self.have_s or abs(t - self.time) > (self.time >> SYNC_HYST_SHIFT):
                    self.time, self.have_s = t, True
            else:
                self.have_s = False
            return self.time, int(ok)
        self.have_s = False
        return self.time, 0


class DelayTimeCtl(wiring.Component):

    mode: In(unsigned(2), init=0)
    t_min: In(unsigned(T_BITS), init=480)
    t_max: In(unsigned(T_BITS), init=48000)
    ratio: In(unsigned(3), init=3)

    def __init__(self):
        self.cv = Signal(signed(16), name="dt_cv")
        self.tick = Signal(name="dt_tick")
        self.midi_period = Signal(unsigned(16), name="dt_midi_period")
        self.midi_valid = Signal(name="dt_midi_valid")
        self.midi_stb = Signal(name="dt_midi_stb")     # new tick period (PerfClock.stb)
        self.time = Signal(unsigned(T_BITS), name="dt_time")
        self.valid = Signal(name="dt_valid")
        super().__init__()

    def elaborate(self, platform):
        m = Module()

        def ratio_of(p):
            """p x RATIOS[ratio], clamped (shift-add only)."""
            p3 = Signal(unsigned(T_BITS + 4), name=f"{p.name}_x3")
            m.d.comb += p3.eq(p + (p << 1))
            out = Signal(unsigned(T_BITS + 6), name=f"{p.name}_r")
            with m.Switch(self.ratio):
                for k, (num, sh) in enumerate(RATIOS):
                    src = p3 if num == 3 else p
                    with m.Case(k):
                        m.d.comb += out.eq(src << sh if sh >= 0 else src >> -sh)
            c = Signal(unsigned(T_BITS), name=f"{p.name}_c")
            m.d.comb += c.eq(Mux(out > T_MAX, T_MAX, Mux(out < 1, 1, out)))
            return c

        # gate clock on in1
        hi = Signal()
        count = Signal(unsigned(T_BITS))
        edges = Signal(range(3))
        period = Signal(unsigned(T_BITS), name="clk_period")
        rising = Signal()
        m.d.comb += rising.eq(self.tick & ~hi & (self.cv > CLK_ON))
        with m.If(self.tick):
            with m.If(~hi & (self.cv > CLK_ON)):
                m.d.sync += hi.eq(1)
            with m.Elif(hi & (self.cv < CLK_OFF)):
                m.d.sync += hi.eq(0)
            with m.If(rising):
                with m.If(edges != 0):
                    m.d.sync += period.eq(count)
                m.d.sync += [count.eq(1), edges.eq(Mux(edges == 2, 2, edges + 1))]
            with m.Elif(count != T_MAX):
                m.d.sync += count.eq(count + 1)
                with m.If(count == T_MAX - 1):
                    m.d.sync += edges.eq(0)

        # The sync path runs once per audio sample at most, so it is pipelined
        # (a few clocks of latency, invisible at 48 kHz; the model is per sample):
        # the comb chain average -> quarter -> clamp -> ratio -> compare missed
        # 60 MHz (48.5 MHz, build 2026-12-26).

        def one_pole(a, primed, ev, x, k, snap, restart):
            """Average ``a`` (Q k) of the samples ``x`` taken on ``ev``: 3-stage
            pipeline (take x, difference + snap limit, update). ``restart``
            unprimes it (clock lost)."""
            xr = Signal(len(x), name=f"{a.name}_x")
            d = Signal(signed(len(a) + 2), name=f"{a.name}_d")
            lim = Signal(unsigned(len(a)), name=f"{a.name}_lim")
            s1, s2 = Signal(name=f"{a.name}_s1"), Signal(name=f"{a.name}_s2")
            m.d.sync += [s1.eq(ev), s2.eq(s1)]
            with m.If(ev):
                m.d.sync += xr.eq(x)
            with m.If(s1):
                m.d.sync += [d.eq((xr << k) - a), lim.eq(a >> snap)]
            far = (d > lim) | (d < -lim)
            with m.If(restart):
                m.d.sync += primed.eq(0)
            with m.Elif(s2):
                m.d.sync += [a.eq(Mux(primed & ~far, a + (d >> k), xr << k)), primed.eq(1)]

        # averaged in1 clock period (Q K_CLK), restarted when the clock is lost
        avg_c = Signal(unsigned(T_BITS + K_CLK), name="clk_avg")
        primed_c = Signal(name="clk_avg_primed")
        one_pole(avg_c, primed_c, rising & (edges != 0), count, K_CLK, SNAP_CLK, edges == 0)

        # averaged MIDI tick period (Q K_MIDI)
        avg_m = Signal(unsigned(16 + K_MIDI), name="midi_avg")
        primed_m = Signal(name="midi_avg_primed")
        one_pole(avg_m, primed_m, self.midi_valid & self.midi_stb, self.midi_period,
                 K_MIDI, SNAP_MIDI, ~self.midi_valid)

        # stage 1: base period (registered); stage 2: x ratio (registered)
        base_c = Signal(unsigned(T_BITS + 1), name="clk_base")
        m.d.comb += base_c.eq((avg_c + 2) >> K_CLK)
        midi_q = Signal(unsigned(16 + K_MIDI + 5), name="midi_quarter")
        m.d.comb += midi_q.eq(((avg_m << 4) + (avg_m << 3) + 16) >> K_MIDI)
        raw = Signal(unsigned(16 + K_MIDI + 5), name="sync_raw")
        m.d.comb += raw.eq(Mux(self.mode == 3, midi_q, base_c))
        base = Signal(unsigned(T_BITS), name="sync_base")
        m.d.sync += base.eq(Mux(raw > T_MAX, T_MAX, raw))
        sync_t = Signal(unsigned(T_BITS), name="sync_t")
        m.d.sync += sync_t.eq(ratio_of(base))
        # ok follows the values through the same two stages (no stale time taken)
        ok_c = Signal(name="sync_ok_c")
        m.d.comb += ok_c.eq(Mux(self.mode == 3, self.midi_valid & primed_m,
                                (edges == 2) & primed_c))
        ok1, ok_s = Signal(name="sync_ok1"), Signal(name="sync_ok")
        m.d.sync += [ok1.eq(ok_c), ok_s.eq(ok1 & ok_c)]
        have_s = Signal(name="sync_have")
        # stage 3: compare with the current time (registered), then update
        sdiff = Signal(signed(T_BITS + 2), name="sync_diff")
        m.d.comb += sdiff.eq(sync_t - self.time)
        thr = Signal(unsigned(T_BITS), name="sync_thr")
        m.d.comb += thr.eq(self.time >> SYNC_HYST_SHIFT)
        big = Signal(name="sync_big")
        m.d.sync += big.eq((sdiff > thr) | (sdiff < -thr))

        # CV mode: bit-serial (t_max - t_min) * v, one bit per clock (15 clocks
        # per sample, started by tick)
        v = Signal(unsigned(12))
        span = Signal(signed(T_BITS + 1))
        acc = Signal(signed(T_BITS + 14))
        bit = Signal(range(12))
        busy = Signal()
        have = Signal()
        m.d.comb += span.eq(self.t_max - self.t_min)
        cvt = Signal(signed(T_BITS + 3))
        m.d.comb += cvt.eq(self.t_min + (acc >> 12))
        cvc = Signal(unsigned(T_BITS))
        m.d.comb += cvc.eq(Mux(cvt > T_MAX, T_MAX, Mux(cvt < 1, 1, cvt)))
        diff = Signal(signed(T_BITS + 2))
        m.d.comb += diff.eq(cvc - self.time)

        with m.If(self.tick & (self.mode == 1)):
            m.d.sync += [v.eq(Mux(self.cv < 0, 0, self.cv[3:15])), acc.eq(0), bit.eq(11), busy.eq(1)]
        with m.Elif(busy):
            m.d.sync += acc.eq((acc << 1) + Mux(v.bit_select(bit, 1), span, 0))
            with m.If(bit == 0):
                m.d.sync += busy.eq(0)
            with m.Else():
                m.d.sync += bit.eq(bit - 1)

        done = Signal()
        m.d.sync += done.eq(busy & (bit == 0))
        with m.Switch(self.mode):
            with m.Case(1):
                with m.If(done & (~have | (diff > HYST) | (diff < -HYST))):
                    m.d.sync += [self.time.eq(cvc), have.eq(1)]
                m.d.sync += have_s.eq(0)
                m.d.comb += self.valid.eq(have)
            with m.Case(2, 3):
                with m.If(ok_s):
                    with m.If(~have_s | big):
                        m.d.sync += [self.time.eq(sync_t), have_s.eq(1)]
                with m.Else():
                    m.d.sync += have_s.eq(0)
                m.d.sync += have.eq(0)
                m.d.comb += self.valid.eq(ok_s)
            with m.Default():
                m.d.sync += [have.eq(0), have_s.eq(0)]
        return m
