# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Bit-exact model of ``jimbo_voice.MultiVca``: the TQ-106 ladder (``MultiLadder``) minus the
filter. Per voice and sample:

    dc_y' = x - dc_x + dc_y - (dc_y >> DC_SHIFT)       DC block (~15 Hz), as in the ladder
    dc_x' = x
    gate_env: ramps by GATE_STEP towards gate ? velocity / 2 : 0  (VCA Gate mode, ~0.7 ms)
    vca   = gate_mode ? gate_env : env >> 1                       (15 bit)
    out   = clamp18((sat18(dc_y) * vca) >> (15 + VOICE_SHIFT))

``x`` is the 18-bit oscillator mix (+-4.0, ``MultiJunoOsc.OUT_SAT``). Level: TQ-106's ladder,
open and without resonance, passes 1/4 in, sums 2 oversampled outputs = 1/2 (plus its tanh
compression at high mix levels). VOICE_SHIFT = 1 keeps that 1/2, so a TQ-106 patch with an
open filter keeps its level; the output stays 18 bit (no 16-bit clamp per voice).
"""

DC_SHIFT = 9
GATE_STEP = 1 << 10
VOICE_SHIFT = 1


def sat18(x):
    # gateware clamp_bits(m, x, 18): [-2**17, 2**17 - 1]
    return max(-(1 << 17), min((1 << 17) - 1, x))


class VcaModel:

    def __init__(self, n):
        self.n = n
        self.dc_x = [0] * n
        self.dc_y = [0] * n
        self.gate_env = [0] * n

    def step(self, v, x, env, gate, velocity, gate_mode):
        """One sample of voice ``v``. ``env``, ``velocity``: UQ(0,16) raw."""
        dc_y = x - self.dc_x[v] + self.dc_y[v] - (self.dc_y[v] >> DC_SHIFT)
        self.dc_x[v] = x
        self.dc_y[v] = dc_y
        target = (velocity >> 1) if gate else 0
        ge = self.gate_env[v]
        if ge + GATE_STEP <= target:
            ge += GATE_STEP
        elif ge >= target + GATE_STEP:
            ge -= GATE_STEP
        else:
            ge = target
        self.gate_env[v] = ge
        vca = ge if gate_mode else (env >> 1)
        return sat18((sat18(dc_y) * vca) >> (15 + VOICE_SHIFT))
