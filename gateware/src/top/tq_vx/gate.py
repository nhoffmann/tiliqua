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
4. Output: ``y = clamp((x * gain + 2**15) >> 16)`` (rounded, so a fading
   gain ends in 0, not -1) with the gain updated from this same sample.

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
DEFAULTS = dict(threshold=184, hold=2400, attack=4, release=11, floor=0)


def _step(diff, shift):
    """diff >> shift, rounded away from zero (Python ints, floor shifts)."""
    if diff > 0:
        return (diff + (1 << shift) - 1) >> shift
    return diff >> shift


def gate_model(x, threshold=DEFAULTS["threshold"], hold=DEFAULTS["hold"],
               attack=DEFAULTS["attack"], release=DEFAULTS["release"], floor=DEFAULTS["floor"]):
    """Bit-exact reference. ``x``: int sequence (raw samples). Returns int arrays
    ``(y, gain, env)`` per sample (gain in 1 << 16 units, env raw magnitude)."""
    n = len(x)
    y = np.zeros(n, dtype=np.int64)
    g_out = np.zeros(n, dtype=np.int64)
    e_out = np.zeros(n, dtype=np.int64)
    env = 0
    is_open = False
    holdc = 0
    acc = (1 << GAIN_BITS) << GAIN_FRAC      # start open at unity (no fade-in click)
    thr_close = threshold >> HYST_SHIFT
    for k in range(n):
        s = int(x[k])
        ax = min(abs(s), HI)
        if (ax << ENV_FRAC) > env:
            env = ax << ENV_FRAC
        else:
            env -= env >> ENV_RELEASE
        e = env >> ENV_FRAC
        if e >= threshold:
            is_open = True
            holdc = hold
        elif holdc:
            holdc -= 1
        elif e < thr_close:
            is_open = False
        target = ((1 << GAIN_BITS) if is_open else floor) << GAIN_FRAC
        diff = target - acc
        acc += _step(diff, attack if diff > 0 else release)
        gain = acc >> GAIN_FRAC
        y[k] = min(max((s * gain + (1 << (GAIN_BITS - 1))) >> GAIN_BITS, LO), HI)
        g_out[k] = gain
        e_out[k] = e
    return y, g_out, e_out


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

        # 3. gain step toward target, rounded away from zero
        target = Signal(unsigned(GAIN_BITS + 1 + GAIN_FRAC))
        m.d.comb += target.eq(Mux(is_open, (1 << GAIN_BITS) << GAIN_FRAC, self.floor << GAIN_FRAC))
        diff = Signal(signed(GAIN_BITS + 3 + GAIN_FRAC))
        m.d.comb += diff.eq(target - acc)
        up = Signal(signed(diff.shape().width + 1))
        down = Signal.like(up)
        m.d.comb += [
            up.eq((diff + ((Const(1, unsigned(16)) << self.attack) - 1)) >> self.attack),
            down.eq(diff >> self.release),
        ]

        # 4. output
        prod = Signal(signed(W + GAIN_BITS + 3))
        m.d.comb += prod.eq(x * (acc >> GAIN_FRAC))
        scaled = Signal(signed(W + 2))
        m.d.comb += scaled.eq((prod + (1 << (GAIN_BITS - 1))) >> GAIN_BITS)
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
                m.next = "GATE"
            with m.State("GATE"):
                with m.If(e >= self.threshold):
                    m.d.sync += [is_open.eq(1), holdc.eq(self.hold)]
                with m.Elif(holdc != 0):
                    m.d.sync += holdc.eq(holdc - 1)
                with m.Elif(e < (self.threshold >> HYST_SHIFT)):
                    m.d.sync += is_open.eq(0)
                m.next = "GAIN"
            with m.State("GAIN"):
                m.d.sync += acc.eq(acc + Mux(diff > 0, up, down))
                m.next = "OUT"
            with m.State("OUT"):
                m.d.sync += self.o.payload.as_value().eq(y)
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

    def elaborate(self, platform):
        m = Module()
        m.submodules.gate = gate = NoiseGate()
        for p in ("threshold", "hold", "attack", "release", "floor"):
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
