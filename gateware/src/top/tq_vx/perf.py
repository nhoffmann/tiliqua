# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Performance octave (phase 4, step 4): momentary actions while FX keys are
held (PLAN.md "Performance octave"), and the MIDI clock follower for synced
lengths.

Key -> action (draft layout; the per-key assignment / depth editor comes
later). Held keys override the menu value of the parameters listed; release
returns to the menu value. Several keys stack; for the same parameter the
higher key wins. Click-free switching comes from the blocks themselves (vocoder level slews, delay freeze fades, vocoder freeze holds, gate chop edges).

    key  action                     overrides
    C    delay freeze               dly_freeze = 1
    C#   delay throw                dly_send = 1 (DELAY send "throw": the voice
                                    goes into the delay only while the key acts)
    D    delay runaway              dly_feedback = max(menu, 110 %)
    D#   delay time / 2             dly_time >> 1 (core.py, after the in1 time)
    E    + octave above             one more stack slot at +1 octave (core.py,
    F    + octave below             ``stack_keys``; -1 octave for F; cut at 5 slots)
    F#   vocoder band freeze        voc_freeze = 1
    G    vocoder full wet           voc_dry_level = 0
    G#   chord hold                 tracker ``hold`` (a second sustain pedal)
    A    carrier octave down        car_transpose - 12
    A#   (free: filter sweep, not built)
    B    gate chop 1/16             gate_chop = 1, gate_chop_period = 1/16
Fixed layout (user, 2026-12-19: muscle memory). Every key also latches on a tap
(midi_in.py). Removed earlier: stutter / reverse (C# D D#, 2026-12-07),
distortion boost / bitcrush (E F, 2026-12-19).
Synced lengths: ``PerfClock`` counts samples between MIDI clock ticks (24 per
quarter note); 1/16 = 6 ticks. Without clock for over a second (or before the
first two ticks) the lengths fall back to the menu's ``gate_chop_period`` (1/16) and half
that.
"""

from amaranth import *
from amaranth.lib import stream, wiring
from amaranth.lib.wiring import In, Out

from tiliqua.midi.types import Status

CLOCK_TIMEOUT = 48000          # samples without a clock tick -> free running
PERIOD_BITS = 16               # samples per clock tick (>= 1.3 BPM ... fine)


class PerfClock(wiring.Component):
    """MIDI clock follower. ``tick`` strobes once per audio sample; ``rt`` the
    MIDI realtime messages. ``period`` = samples between the last two clock
    ticks, ``valid`` while clock is running. ``stb`` pulses for one cycle when
    ``period`` holds a new measurement (the cycle after the tick)."""

    rt: In(stream.Signature(Status.RT))
    tick: In(1)
    period: Out(unsigned(PERIOD_BITS))
    valid: Out(1)
    stb: Out(1)

    def elaborate(self, platform):
        m = Module()
        count = Signal(range(CLOCK_TIMEOUT + 1))
        seen = Signal(range(3))
        m.d.comb += [self.rt.ready.eq(1), self.valid.eq((seen == 2) & (count < CLOCK_TIMEOUT))]
        m.d.sync += self.stb.eq(0)
        with m.If(self.rt.valid & (self.rt.payload == Status.RT.CLOCK)):
            with m.If(seen != 0):
                m.d.sync += [self.period.eq(count), self.stb.eq(1)]
            m.d.sync += [count.eq(0), seen.eq(Mux(seen == 2, 2, seen + 1))]
        with m.Elif(self.tick & (count != CLOCK_TIMEOUT)):
            m.d.sync += count.eq(count + 1)
        with m.If(self.tick & (count == CLOCK_TIMEOUT - 1)):
            m.d.sync += seen.eq(0)
        return m


S16_MAX = (1 << 17) - 1         # gate_chop_period width


def sync_lengths(m, period, valid, menu16):
    """{"s32", "s16"} in samples: from the clock (1/16 = 6 ticks), else
    from the menu 1/16 (``gate_chop_period``)."""
    p16 = Signal(unsigned(20), name="sync_p16")
    m.d.comb += p16.eq(Mux(valid, (period << 2) + (period << 1), menu16))
    s16 = Signal(unsigned(17), name="sync_s16")
    m.d.comb += s16.eq(Mux(p16 > S16_MAX, S16_MAX, p16))
    return {"s32": s16 >> 1, "s16": s16}


def sync_lengths_model(period, valid, menu16):
    p16 = 6 * period if valid else menu16
    s16 = min(p16, S16_MAX)
    return {"s32": s16 >> 1, "s16": s16}


RUNAWAY = 36045                 # delay feedback 1.1 (Q15): echoes build up
KEY_TIME_HALF = 3               # D#: core.py
KEY_OCT_UP, KEY_OCT_DOWN = 4, 5 # E, F: stack_keys
KEY_HOLD = 8                    # G#: tracker hold

# key index (note % 12) -> list of (param name, value); value: a constant, a
# sync length name ("s16" / "s32"), or a function of the menu value
ACTIONS = {
    0: [("dly_freeze", 1)],
    1: [("dly_send", 1)],
    2: [("dly_feedback", lambda v: _at_least(v, RUNAWAY))],
    6: [("voc_freeze", 1)],
    7: [("voc_dry_level", 0)],
    9: [("car_transpose", lambda v: v - 12)],
    11: [("gate_chop", 1), ("gate_chop_period", "s16")],
}


def _at_least(v, c):
    return max(v, c) if isinstance(v, int) else Mux(v > c, v, c)


def _value(val, base, lengths):
    if callable(val):
        return val(base)
    return lengths[val] if isinstance(val, str) else val


def overridden_params():
    return sorted({p for acts in ACTIONS.values() for p, _ in acts})


def apply_overrides(m, keys, base, lengths):
    """``base``: {param: menu value signal}; ``lengths``: {"s32", "s16"}.
    Returns {param: effective value} (comb). Higher keys win."""
    out = {}
    for p, sig in base.items():
        v = sig
        for k in sorted(ACTIONS):
            for name, val in ACTIONS[k]:
                if name == p:
                    v = Mux(keys[k], _value(val, sig, lengths), v)
        eff = Signal.like(sig, name=f"eff_{p}")
        m.d.comb += eff.eq(v)
        out[p] = eff
    return out


def perf_model(keys, base, lengths):
    """Reference for ``apply_overrides`` (Python ints)."""
    out = dict(base)
    for k in sorted(ACTIONS):
        if keys >> k & 1:
            for name, val in ACTIONS[k]:
                if name in out:
                    out[name] = _value(val, base[name], lengths)
    return out


def _add_slot(stack, octs, val, n_slots):
    """Model: one more stack slot at ``val`` octaves (if there is room)."""
    if stack < n_slots:
        octs = (octs & ~(7 << 3 * stack)) | ((val & 7) << 3 * stack)
        stack += 1
    return stack, octs


def stack_keys_model(up, down, stack, octs, n_slots=5):
    """E / F: the menu's stack (``midi_stack``, ``midi_octs``) plus +1 / -1 octave."""
    stack = min(stack, n_slots)
    if up:
        stack, octs = _add_slot(stack, octs, 1, n_slots)
    if down:
        stack, octs = _add_slot(stack, octs, -1, n_slots)
    return stack, octs


def stack_keys(m, up, down, stack, octs, n_slots=5):
    """Hardware of ``stack_keys_model``: returns (stack, octs) signals."""
    st = Signal.like(stack, name="sk_stack0")
    m.d.comb += st.eq(Mux(stack > n_slots, n_slots, stack))
    oc = octs
    for j, (en, val) in enumerate(((up, 1), (down, -1))):
        st2 = Signal.like(stack, name=f"sk_stack{j + 1}")
        oc2 = Signal.like(octs, name=f"sk_octs{j + 1}")
        m.d.comb += [st2.eq(st), oc2.eq(oc)]
        with m.If(en & (st < n_slots)):
            m.d.comb += st2.eq(st + 1)
            with m.Switch(st):
                for i in range(n_slots):
                    with m.Case(i):
                        m.d.comb += oc2[3 * i:3 * i + 3].eq(val & 7)
        st, oc = st2, oc2
    return st, oc
