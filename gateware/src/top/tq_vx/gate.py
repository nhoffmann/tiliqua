# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Noise gate (PLAN.md "Noise gate", phase 2): no lookahead, 0 samples added.

Per sample ``x`` (raw signed 16-bit, ASQ), in this order:

1. Envelope: peak follower on ``|x|``, instant attack, exponential release
   (time constant ``2**ENV_RELEASE`` samples, ~5 ms), ``ENV_FRAC`` extra
   fraction bits.
2. Gate state with hysteresis and hold: the gate opens (and the hold counter
   reloads to ``hold``) while the envelope is >= ``threshold``. Below it the
   hold counter runs down; once it is 0 and the envelope is below the close
   threshold (``threshold >> HYST_SHIFT``, -6 dB) the gate closes. Between the
   two thresholds the state is kept. ``threshold = 0`` keeps the gate open.
3. Gain: one-pole toward 1.0 (open) or ``floor`` (closed); time constant
   ``2**attack`` samples rising, ``2**release`` falling. Steps are rounded away
   from zero so the gain reaches its target exactly (unity = bit-exact
   passthrough, floor 0 = silence). This ramp also smooths every parameter
   change (threshold / floor jumps never click).
   Chopper (performance key, ``chop`` = 1): the gain target is forced to 0
   outside the first ``(chop_period * chop_duty) >> 8`` samples of every
   ``chop_period`` (rhythmic gate chop; period from MIDI clock in the
   integration). The phase restarts on a rising ``chop`` or ``chop_sync``.
   While chopping both ramps use the shift ``chop_edge`` (0 = hardest edge,
   still stepped by the one-pole: no click; larger = swells).
4. Output: ``y = clamp((x * gain + 2**15) >> 16)`` (rounded, so a fading
   gain ends in 0, not -1) with the gain updated from this same sample.
5. Chopper phase advance: ``phase + 1``, wrapping at ``chop_period``.

Units: ``threshold`` linear magnitude in raw sample units (32767 = full
scale), ``floor`` and the gain 16-bit fraction (``1 << 16`` = 1.0), ``hold`` in
samples, ``attack`` / ``release`` as shifts.

``gate_model`` is the bit-exact Python reference; ``NoiseGate`` the Amaranth
block (single ASQ stream); ``NoiseGate4`` wraps it for 4-lane renders:
out0 = gated in0, out1 = gain (32767 = 1.0), out2 = envelope, out3 = dry in0.
"""

import numpy as np

from amaranth import *
from amaranth.lib import data, stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.dsp import ASQ

W = 16
LO, HI = -(1 << (W - 1)), (1 << (W - 1)) - 1

GAIN_BITS = 16          # gain: 1 << 16 = 1.0
GAIN_FRAC = 8           # extra fraction bits in the gain one-pole
ENV_FRAC = 8            # extra fraction bits in the envelope
ENV_RELEASE = 8         # envelope release: 256 samples (5.3 ms at 48 kHz)
HYST_SHIFT = 1          # close threshold = threshold >> 1 (-6 dB)

# Defaults (firmware will own them later): -45 dBFS, 50 ms hold, attack
# 16 samples (0.3 ms), release 2048 samples (43 ms), full mute.
DEFAULTS = dict(threshold=184, hold=2400, attack=4, release=11, floor=0,
                chop=0, chop_sync=0, chop_period=6000, chop_duty=128, chop_edge=3)


def _step(diff, shift):
    """diff >> shift, rounded away from zero (Python ints, floor shifts)."""
    if diff > 0:
        return (diff + (1 << shift) - 1) >> shift
    return diff >> shift


class GateModel:
    """Bit-exact reference with state: ``step(x, **params)`` per sample ->
    ``(y, gain, env)``."""

    def __init__(self, **params):
        self.p = dict(DEFAULTS, **params)
        self.env = 0
        self.is_open = False
        self.holdc = 0
        self.acc = (1 << GAIN_BITS) << GAIN_FRAC      # start open at unity (no fade-in click)
        self.phase = 0
        self.was_chop = 0
        self.was_sync = 0

    def step(self, s, **params):
        p = self.p
        p.update(params)
        ax = min(abs(s), HI)
        if (ax << ENV_FRAC) > self.env:
            self.env = ax << ENV_FRAC
        else:
            self.env -= self.env >> ENV_RELEASE
        e = self.env >> ENV_FRAC
        if e >= p["threshold"]:
            self.is_open = True
            self.holdc = p["hold"]
        elif self.holdc:
            self.holdc -= 1
        elif e < (p["threshold"] >> HYST_SHIFT):
            self.is_open = False
        chop, sync = int(bool(p["chop"])), int(bool(p["chop_sync"]))
        if (chop and not self.was_chop) or (sync and not self.was_sync):
            self.phase = 0
        self.was_chop, self.was_sync = chop, sync
        target = (1 << GAIN_BITS) if self.is_open else p["floor"]
        up, down = p["attack"], p["release"]
        if chop:
            if self.phase >= (p["chop_period"] * p["chop_duty"]) >> 8:
                target = 0
            up = down = p["chop_edge"]
        diff = (target << GAIN_FRAC) - self.acc
        self.acc += _step(diff, up if diff > 0 else down)
        gain = self.acc >> GAIN_FRAC
        y = min(max((s * gain + (1 << (GAIN_BITS - 1))) >> GAIN_BITS, LO), HI)
        if chop:
            self.phase = 0 if self.phase + 1 >= max(p["chop_period"], 1) else self.phase + 1
        else:
            self.phase = 0
        return y, gain, e


def gate_model(x, sched=None, **params):
    """``x``: int sequence (raw samples); ``params`` from sample 0, ``sched``
    {index: params} changes. Returns int arrays ``(y, gain, env)``."""
    m = GateModel(**params)
    out = np.array([m.step(int(v), **(sched or {}).get(k, {})) for k, v in enumerate(x)],
                   dtype=np.int64).reshape(-1, 3)
    return out[:, 0], out[:, 1], out[:, 2]


class NoiseGate(wiring.Component):
    """Noise gate on one ASQ stream; see module docstring. A few clocks per
    sample (sequential), output in the same sample period."""

    i: In(stream.Signature(ASQ))
    o: Out(stream.Signature(ASQ))

    threshold: In(unsigned(16), init=DEFAULTS["threshold"])
    hold: In(unsigned(16), init=DEFAULTS["hold"])
    attack: In(unsigned(4), init=DEFAULTS["attack"])
    release: In(unsigned(5), init=DEFAULTS["release"])
    floor: In(unsigned(17), init=DEFAULTS["floor"])
    chop: In(1, init=DEFAULTS["chop"])
    chop_sync: In(1, init=DEFAULTS["chop_sync"])
    chop_period: In(unsigned(17), init=DEFAULTS["chop_period"])
    chop_duty: In(unsigned(8), init=DEFAULTS["chop_duty"])
    chop_edge: In(unsigned(4), init=DEFAULTS["chop_edge"])

    # telemetry (menu meters, renders)
    gain: Out(unsigned(17))
    env: Out(unsigned(16))
    is_open: Out(1)       # gate state (gate CV out)

    def elaborate(self, platform):
        m = Module()

        x = Signal(signed(W))
        env = Signal(unsigned(15 + ENV_FRAC))
        is_open = self.is_open
        holdc = Signal(unsigned(16))
        acc = Signal(unsigned(GAIN_BITS + 1 + GAIN_FRAC), init=(1 << GAIN_BITS) << GAIN_FRAC)

        e = Signal(unsigned(15))
        m.d.comb += [
            e.eq(env >> ENV_FRAC),
            self.env.eq(e),
            self.gain.eq(acc >> GAIN_FRAC),
        ]

        # 1. |x| saturated to 15 bits
        ax = Signal(unsigned(15))
        with m.If(x == LO):
            m.d.comb += ax.eq(HI)
        with m.Elif(x < 0):
            m.d.comb += ax.eq(-x)
        with m.Else():
            m.d.comb += ax.eq(x)

        # chopper
        phase = Signal(unsigned(17))
        was_chop = Signal()
        was_sync = Signal()
        # one shared multiplier (registered operands and product): chop length,
        # then output gain
        ma = Signal(signed(18))
        mb = Signal(signed(18))
        pr = Signal(signed(36))
        on_len = Signal(unsigned(17))
        chop_off = Signal()
        m.d.comb += chop_off.eq(self.chop & (phase >= on_len))
        sh_up = Signal(unsigned(5))
        sh_dn = Signal(unsigned(5))
        m.d.comb += [sh_up.eq(Mux(self.chop, self.chop_edge, self.attack)),
                     sh_dn.eq(Mux(self.chop, self.chop_edge, self.release))]

        # 3. gain step toward target, rounded away from zero
        target = Signal(unsigned(GAIN_BITS + 1 + GAIN_FRAC))
        m.d.comb += target.eq(Mux(chop_off, 0,
                                  Mux(is_open, (1 << GAIN_BITS) << GAIN_FRAC, self.floor << GAIN_FRAC)))
        diff = Signal(signed(GAIN_BITS + 3 + GAIN_FRAC))
        m.d.comb += diff.eq(target - acc)
        # one shifter: rising steps round up (away from zero), falling floor
        # (registered in stages for timing: diff / shift, then the step)
        rising = Signal()
        diff_r = Signal.like(diff)
        sh_g = Signal(unsigned(5))
        step = Signal(signed(diff.shape().width + 1))

        # 4. output
        scaled = Signal(signed(W + 2))
        m.d.comb += scaled.eq((pr + (1 << (GAIN_BITS - 1))) >> GAIN_BITS)
        y = Signal(signed(W))
        with m.If(scaled > HI):
            m.d.comb += y.eq(HI)
        with m.Elif(scaled < LO):
            m.d.comb += y.eq(LO)
        with m.Else():
            m.d.comb += y.eq(scaled)

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.i.ready.eq(1)
                with m.If(self.i.valid):
                    m.d.sync += x.eq(self.i.payload.as_value())
                    m.next = "ENV"
            with m.State("ENV"):
                with m.If((ax << ENV_FRAC) > env):
                    m.d.sync += env.eq(ax << ENV_FRAC)
                with m.Else():
                    m.d.sync += env.eq(env - (env >> ENV_RELEASE))
                m.d.sync += [ma.eq(self.chop_period), mb.eq(self.chop_duty)]
                m.next = "CHOP_MUL"
            with m.State("CHOP_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "GATE"
            with m.State("GATE"):
                with m.If(e >= self.threshold):
                    m.d.sync += [is_open.eq(1), holdc.eq(self.hold)]
                with m.Elif(holdc != 0):
                    m.d.sync += holdc.eq(holdc - 1)
                with m.Elif(e < (self.threshold >> HYST_SHIFT)):
                    m.d.sync += is_open.eq(0)
                with m.If((self.chop & ~was_chop) | (self.chop_sync & ~was_sync)):
                    m.d.sync += phase.eq(0)
                m.d.sync += [was_chop.eq(self.chop), was_sync.eq(self.chop_sync)]
                m.d.sync += on_len.eq(pr >> 8)
                m.next = "GAIN_D"
            with m.State("GAIN_D"):
                m.d.sync += [diff_r.eq(diff), rising.eq(diff > 0),
                             sh_g.eq(Mux(diff > 0, sh_up, sh_dn))]
                m.next = "GAIN_S"
            with m.State("GAIN_S"):
                m.d.sync += step.eq((diff_r + Mux(rising, (Const(1, unsigned(32)) << sh_g) - 1, 0))
                                    >> sh_g)
                m.next = "GAIN"
            with m.State("GAIN"):
                acc_n = Signal.like(acc)
                m.d.comb += acc_n.eq(acc + step)
                m.d.sync += [acc.eq(acc_n), ma.eq(x), mb.eq(acc_n >> GAIN_FRAC)]
                m.next = "OUT_MUL"
            with m.State("OUT_MUL"):
                m.d.sync += pr.eq(ma * mb)
                m.next = "OUT"
            with m.State("OUT"):
                m.d.sync += self.o.payload.as_value().eq(y)
                with m.If(self.chop):
                    with m.If(phase + 1 >= Mux(self.chop_period == 0, 1, self.chop_period)):
                        m.d.sync += phase.eq(0)
                    with m.Else():
                        m.d.sync += phase.eq(phase + 1)
                with m.Else():
                    m.d.sync += phase.eq(0)
                m.next = "SEND"
            with m.State("SEND"):
                m.d.comb += self.o.valid.eq(1)
                with m.If(self.o.ready):
                    m.next = "IDLE"

        return m


class NoiseGate4(wiring.Component):
    """4-lane wrapper for renders: out0 = gated in0, out1 = gain (32767 = 1.0),
    out2 = envelope, out3 = dry in0. Parameters as on ``NoiseGate``."""

    i: In(stream.Signature(data.ArrayLayout(ASQ, 4)))
    o: Out(stream.Signature(data.ArrayLayout(ASQ, 4)))

    threshold: In(unsigned(16), init=DEFAULTS["threshold"])
    hold: In(unsigned(16), init=DEFAULTS["hold"])
    attack: In(unsigned(4), init=DEFAULTS["attack"])
    release: In(unsigned(5), init=DEFAULTS["release"])
    floor: In(unsigned(17), init=DEFAULTS["floor"])
    chop: In(1, init=DEFAULTS["chop"])
    chop_sync: In(1, init=DEFAULTS["chop_sync"])
    chop_period: In(unsigned(17), init=DEFAULTS["chop_period"])
    chop_duty: In(unsigned(8), init=DEFAULTS["chop_duty"])
    chop_edge: In(unsigned(4), init=DEFAULTS["chop_edge"])

    def elaborate(self, platform):
        m = Module()
        m.submodules.gate = gate = NoiseGate()
        for p in DEFAULTS:
            m.d.comb += getattr(gate, p).eq(getattr(self, p))

        dry = Signal(signed(W))
        m.d.comb += [
            gate.i.valid.eq(self.i.valid),
            gate.i.payload.as_value().eq(self.i.payload.as_value()[0:W]),
            self.i.ready.eq(gate.i.ready),
        ]
        with m.If(self.i.valid & self.i.ready):
            m.d.sync += dry.eq(self.i.payload.as_value()[0:W])

        g = Signal(unsigned(16))
        m.d.comb += g.eq(Mux(gate.gain >= (1 << GAIN_BITS), HI, gate.gain >> 1))
        m.d.comb += [
            self.o.valid.eq(gate.o.valid),
            gate.o.ready.eq(self.o.ready),
            self.o.payload.as_value().eq(Cat(gate.o.payload.as_value(), g, gate.env, dry)),
        ]
        return m
