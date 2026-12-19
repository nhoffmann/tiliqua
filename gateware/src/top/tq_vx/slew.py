# SPDX-License-Identifier: CERN-OHL-S-2.0
"""Shared parameter slew: several one-pole slews (``acc += round_away((target
<< frac) - acc) >> shift``, steps rounded away from zero so the target is
reached exactly) on one adder, one parameter per FSM state.

Same arithmetic as a slew per parameter updated in one state; it only costs
one clock per parameter (blocks have ~1250 clocks per sample)."""

from amaranth import *


class SharedSlew:

    def __init__(self, m, frac, shift, width=18):
        self.m, self.frac, self.shift = m, frac, shift
        self.items = []
        self.cur = Signal(signed(width + frac), name="slew_cur")
        self.tgt = Signal(signed(width), name="slew_tgt")
        self.diff = Signal(signed(width + frac + 2), name="slew_diff")
        self.nxt = Signal(signed(width + frac + 1), name="slew_nxt")
        m.d.comb += [
            self.diff.eq((self.tgt << frac) - self.cur),
            # ceil for diff > 0: floor + 1 when any shifted-out bit is set
            # (one adder with a carry-in instead of a rounding adder)
            self.nxt.eq(self.cur + (self.diff >> shift)
                        + ((self.diff > 0) & (self.diff[:shift] != 0))),
        ]

    def add(self, name, target, init, shape):
        """A slewed parameter: returns its accumulator (``target << frac`` scale)."""
        acc = Signal(shape, init=init << self.frac, name=f"{name}_acc")
        self.items.append((acc, target))
        return acc

    def emit(self, prefix, after, hooks=None):
        """FSM states ``{prefix}0`` .. : each updates one accumulator. ``hooks[k]``
        (optional) is called inside state ``k`` with the new value."""
        m = self.m
        for k, (acc, target) in enumerate(self.items):
            with m.State(f"{prefix}{k}"):
                m.d.comb += [self.cur.eq(acc), self.tgt.eq(target)]
                m.d.sync += acc.eq(self.nxt)
                if hooks and k in hooks:
                    hooks[k](self.nxt)
                m.next = f"{prefix}{k + 1}" if k + 1 < len(self.items) else after
