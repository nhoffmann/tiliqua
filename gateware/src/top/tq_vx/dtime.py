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
  1 V) measure the clock period; ``t = period x ratio``. Valid after two
  edges, until no edge for ``2**20`` samples.
- ``mode`` 3 (MIDI clock): ``t = quarter note x ratio`` (24 MIDI clock ticks,
  period from ``PerfClock``); valid while MIDI clock runs.

``ratio`` (0 .. 7): 1/4, 1/2, 3/4, 1, 3/2, 2, 3, 4. Output clamped to
1 .. ``2**20 - 1`` samples. While ``valid`` = 0 the core uses the menu time.
"""

from amaranth import *
from amaranth.lib import wiring
from amaranth.lib.wiring import In, Out

T_BITS = 20
T_MAX = (1 << T_BITS) - 1
HYST = 48
CLK_ON, CLK_OFF = 8000, 4000            # 2 V / 1 V
RATIOS = [(1, -2), (1, -1), (3, -2), (1, 0), (3, -1), (1, 1), (3, 0), (1, 2)]   # (num, shift)


def apply_ratio(p, ratio):
    num, sh = RATIOS[ratio]
    v = p * num
    v = v << sh if sh >= 0 else v >> -sh
    return min(max(v, 1), T_MAX)


class DelayTimeModel:
    """Bit-exact reference: ``step(cv, midi_period, midi_valid, **params)`` ->
    (time, valid)."""

    def __init__(self, **params):
        self.p = dict(mode=0, t_min=480, t_max=48000, ratio=3)
        self.p.update(params)
        self.time = 0
        self.have = False
        self.hi = False
        self.count = 0
        self.edges = 0
        self.period = 0

    def step(self, cv, midi_period=0, midi_valid=0, **params):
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
            self.count = 1                     # the edge sample counts
            self.edges = min(self.edges + 1, 2)
        elif self.count < T_MAX:
            self.count += 1
            if self.count == T_MAX:
                self.edges = 0
        if mode == 1:
            v = min(max(cv, 0), 32767) >> 3
            lo, hi = p["t_min"], p["t_max"]
            t = lo + (((hi - lo) * v) >> 12)
            t = min(max(t, 1), T_MAX)
            if not self.have or abs(t - self.time) > HYST:
                self.time, self.have = t, True
            return self.time, 1
        self.have = False
        if mode == 2:
            ok = self.edges == 2
            if ok:
                self.time = apply_ratio(self.period, p["ratio"])
            return self.time, int(ok)
        if mode == 3:
            if midi_valid:
                self.time = apply_ratio(24 * midi_period, p["ratio"])
            return self.time, int(bool(midi_valid))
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
        midi_q = Signal(unsigned(T_BITS + 5), name="midi_quarter")
        m.d.comb += midi_q.eq((self.midi_period << 4) + (self.midi_period << 3))
        base = Signal(unsigned(T_BITS), name="sync_base")
        m.d.comb += base.eq(Mux(self.mode == 3, Mux(midi_q > T_MAX, T_MAX, midi_q), period))
        sync_t = ratio_of(base)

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
                m.d.comb += self.valid.eq(have)
            with m.Case(2):
                with m.If(edges == 2):
                    m.d.sync += self.time.eq(sync_t)
                m.d.sync += have.eq(0)
                m.d.comb += self.valid.eq(edges == 2)
            with m.Case(3):
                with m.If(self.midi_valid):
                    m.d.sync += self.time.eq(sync_t)
                m.d.sync += have.eq(0)
                m.d.comb += self.valid.eq(self.midi_valid)
            with m.Default():
                m.d.sync += have.eq(0)
        return m
