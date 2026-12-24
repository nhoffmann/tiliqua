# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Vocoder rewrite, step 2 (docs/VOCODER_REWRITE.md): microcode for the VSM
vocoder on one pipelined multiplier, and a cycle-level Python simulation of the
planned datapath that must equal ``VocoderModel`` bit for bit.

Datapath (per op, issue clock t; latency ``LAT`` = 6, no forwarding):

- t:     microcode word -> register-file (RF) read addresses r1 / r2 / r3
- t + 1: RF data (block RAM output) -> register
- t + 2: pre-op builds the multiplier operands A / B
- t + 3: ``P = A * B``
- t + 4: post-op (saturate / accumulate)
- t + 5: RF write (gated: envelope writes skip frozen bands); V/UV taps

A result written by an op issued at t is readable by an op issued at t + 6.

Op fields (``Op``):

- ``r1, r2, r3``: RF read addresses (``None`` = unused). ``r1`` of the carrier
  gain op is replaced at run time by ``env[b - shift]`` (``shifted``).
- ``a``: A operand: ``("imm", value)``, ``("par", name)`` (runtime parameter:
  ``env_k`` = attack if ``|r1| > r2`` else release, ``level``, ``dry_level``),
  ``("r3",)``, ``("r3>>10",)``, ``("noise",)``.
- ``b``: pre-op on r1 / r2: ``r1``, ``r1-r2``, ``abs-r2`` (``sat(|r1|) - r2``),
  ``r1<<1``, ``r1>>10``, ``esrc-r2`` (shifted env or 0, minus r2),
  ``uv-r2`` (U_ONE if unvoiced else 0, minus r2), ``voc`` (clamp18(acc >> VOC_SHIFT)),
  ``xdry`` (the raw voice sample).
- ``post``: ``add`` sat(C + P >> 16), ``sub`` sat(P >> 16 - C), ``dbl``
  sat(2 (P >> 16)), ``mov`` sat(P >> 16), ``acc`` (acc += P), ``ya`` / ``yd``
  (output products); ``c`` selects C: ``"r2"`` or ``"r3"``.
- ``w``: write address (or ``None``); ``freeze_band``: write gated by
  freeze / freeze_mask bit; ``tap``: ``"lo"`` (elo += value) / ``"hi"`` (ehi = value).

    pdm run python -m top.tq_vx.voc_micro          # schedule summary + self-check vs the model
"""

from dataclasses import dataclass, field

import numpy as np

from top.tq_vx import vocoder as V
from top.tq_vx.vocoder import (COEF_FRAC, GAIN_SLEW, IN_SHIFT, K_CAR_ENV, K_UV, LEVELS,
                               SLEW_FRAC, U_ONE, VCA_SHIFT, VOC_SHIFT, VSM_HI_BAND, VSM_LO_N,
                               L18, H18, LO, HI, _sat, _slew, lfsr_step)

LAT = 6            # issue -> readable by a dependent op
WRITE_AT = 5       # issue -> RF write clock

# ---- register-file map -------------------------------------------------------------

N = V.N_BANDS
V_STRIDE = 8       # voice band: lp1 bp1 lp2 bp2 lp3 bp3 env hp
C_STRIDE = 16      # carrier band: lp1 bp1 lp2 bp2 lp3 bp3 gain hp cc
C_BASE = N * V_STRIDE
S_BASE = C_BASE + N * C_STRIDE
XM, XC, XE, CE, U, HISS = range(S_BASE, S_BASE + 6)
RF_DEPTH = S_BASE + 6


def v_lp(b, k): return b * V_STRIDE + 2 * k
def v_bp(b, k): return b * V_STRIDE + 2 * k + 1
def v_env(b): return b * V_STRIDE + 6
def v_hp(b): return b * V_STRIDE + 7
def c_lp(b, k): return C_BASE + b * C_STRIDE + 2 * k
def c_bp(b, k): return C_BASE + b * C_STRIDE + 2 * k + 1
def c_gain(b): return C_BASE + b * C_STRIDE + 6
def c_hp(b): return C_BASE + b * C_STRIDE + 7
def c_cc(b): return C_BASE + b * C_STRIDE + 8


@dataclass
class Op:
    name: str
    a: tuple
    b: str
    post: str
    r1: int = None
    r2: int = None
    r3: int = None
    c: str = None
    w: int = None
    band: int = None
    freeze_band: bool = False
    shifted: bool = False
    tap: str = None
    deps: list = field(default_factory=list)     # extra (non-address) dependencies: op names


# ---- program (model order) -----------------------------------------------------------

def program():
    secs, kc, _ = V.vsm_coefs(N)
    ops = []

    def stages(side, b, x_addr):
        lp_, bp_, hp_ = (v_lp, v_bp, v_hp) if side == "v" else (c_lp, c_bp, c_hp)
        x = x_addr
        for k in range(3):
            f, q = secs[b][k]
            ops.append(Op(f"{side}{b}.s{k}.lp", ("imm", f), "r1", "add", r1=bp_(b, k), r2=lp_(b, k),
                          c="r2", w=lp_(b, k), band=b))
            ops.append(Op(f"{side}{b}.s{k}.hp", ("imm", q), "r1-r2", "sub", r1=x, r2=bp_(b, k),
                          r3=lp_(b, k), c="r3", w=hp_(b), band=b))
            ops.append(Op(f"{side}{b}.s{k}.bp", ("imm", f), "r1", "add", r1=hp_(b), r2=bp_(b, k),
                          c="r2", w=bp_(b, k), band=b))
            x = bp_(b, k)

    for b in range(N):
        stages("v", b, XM)
        tap = "lo" if b < VSM_LO_N else ("hi" if b == VSM_HI_BAND else None)
        ops.append(Op(f"v{b}.env", ("par", "env_k"), "abs-r2", "add", r1=v_bp(b, 2), r2=v_env(b),
                      c="r2", w=v_env(b), band=b, freeze_band=True, tap=tap))
    env_ops = [f"v{b}.env" for b in range(N)]
    uv_taps = [f"v{b}.env" for b in list(range(VSM_LO_N)) + [VSM_HI_BAND]]
    ops.append(Op("uv.ce", ("imm", K_CAR_ENV), "abs-r2", "add", r1=XC, r2=CE, c="r2", w=CE))
    ops.append(Op("uv.u", ("imm", K_UV), "uv-r2", "add", r2=U, c="r2", w=U, deps=uv_taps))
    ops.append(Op("uv.hiss", ("noise",), "r1<<1", "dbl", r1=CE, w=HISS))
    ops.append(Op("uv.xe", ("r3",), "r1-r2", "add", r1=HISS, r2=XC, r3=U, c="r2", w=XE))
    for b in range(N):
        stages("c", b, XE)
        ops.append(Op(f"c{b}.kc", ("imm", kc[b]), "r1", "mov", r1=c_bp(b, 2), w=c_cc(b), band=b))
        ops.append(Op(f"c{b}.g", ("imm", GAIN_SLEW), "esrc-r2", "add", r2=c_gain(b), c="r2",
                      w=c_gain(b), band=b, shifted=True, deps=env_ops))
        ops.append(Op(f"c{b}.acc", ("r3>>10",), "r1>>10", "acc", r1=c_cc(b), r3=c_gain(b), band=b))
    acc_ops = [f"c{b}.acc" for b in range(N)]
    ops.append(Op("out.level", ("par", "level"), "voc", "ya", deps=acc_ops))
    ops.append(Op("out.dry", ("par", "dry_level"), "xdry", "yd"))
    return ops


# ---- scheduling -------------------------------------------------------------------------

def dependencies(ops):
    """Per op: list of (pred name, min distance in clocks). RAW: LAT; WAR: 0
    (a later writer may issue with the reader at the earliest: it writes 4 clocks
    later); WAW: 1. Plus the explicit deps (LAT)."""
    by_name = {o.name: o for o in ops}
    last_w, readers = {}, {}
    deps = {o.name: [] for o in ops}
    for o in ops:
        reads = [r for r in (o.r1, o.r2, o.r3) if r is not None]
        for r in reads:
            if r in last_w:
                deps[o.name].append((last_w[r], LAT))
        for d in o.deps:
            deps[o.name].append((d, LAT))
        if o.w is not None:
            for rd in readers.get(o.w, []):
                if rd != o.name:
                    deps[o.name].append((rd, 0))
            if o.w in last_w:
                deps[o.name].append((last_w[o.w], 1))
            last_w[o.w] = o.name
            readers[o.w] = []
        for r in reads:
            readers.setdefault(r, []).append(o.name)
    assert all(d in by_name for ds in deps.values() for d, _ in ds)
    return deps


def schedule(ops):
    """List scheduling (critical path first), one issue per clock. Returns the
    microcode: a list with one ``Op`` or ``None`` (bubble) per clock."""
    deps = dependencies(ops)
    users = {o.name: [] for o in ops}
    for n, ds in deps.items():
        for d, dist in ds:
            users[d].append((n, dist))
    prio = {}

    def longest(n):
        if n not in prio:
            prio[n] = LAT + max((dist + longest(u) for u, dist in users[n]), default=0)
        return prio[n]
    for o in ops:
        longest(o.name)
    order = {o.name: i for i, o in enumerate(ops)}
    by_name = {o.name: o for o in ops}
    issued, code = {}, []
    t = 0
    while len(issued) < len(ops):
        ready = [n for n, ds in deps.items() if n not in issued
                 and all(d in issued and issued[d] + dist <= t for d, dist in ds)]
        if ready:
            n = max(ready, key=lambda r: (prio[r], -order[r]))
            issued[n] = t
            code.append(by_name[n])
        else:
            code.append(None)
        t += 1
    return code


# ---- cycle-level simulation of the datapath ----------------------------------------

class MicroVocoder:
    """The planned hardware, in Python: same interface as ``VocoderModel``."""

    def __init__(self, code=None):
        self.code = code or schedule(program())
        self.rf = [0] * RF_DEPTH
        self.lfsr = 1
        self.p = dict(V.DEFAULTS)
        self.lv = {k: V.DEFAULTS[k] << SLEW_FRAC for k in LEVELS}

    def step(self, x_mod, x_car, **params):
        p = self.p
        p.update(params)
        for k in LEVELS:
            self.lv[k] = _slew(self.lv[k], p[k])
        lv = {k: self.lv[k] >> SLEW_FRAC for k in LEVELS}
        self.lfsr = lfsr_step(self.lfsr)
        nz = (self.lfsr >> 16) & 0xFFFF
        nz = nz - (1 << 16) if nz >> 15 else nz
        rf = self.rf
        rf[XM] = int(x_mod) << IN_SHIFT
        rf[XC] = int(x_car) << IN_SHIFT
        elo, ehi = 0, 0
        acc, ya, yd = 0, 0, 0
        pending = []                                   # (clock, addr, value, tap)
        n = len(self.code)
        for t in range(n + WRITE_AT + 1):
            # writes due this clock (end of clock t: readable from t + 1)
            due = [w for w in pending if w[0] == t]
            pending = [w for w in pending if w[0] != t]
            op = self.code[t] if t < n else None
            res = None
            if op is not None:
                r1 = rf[op.r1] if op.r1 is not None else 0
                r2 = rf[op.r2] if op.r2 is not None else 0
                r3 = rf[op.r3] if op.r3 is not None else 0
                if op.shifted:
                    src = op.band - p["shift"]
                    if p["rotate"]:
                        src %= N
                    ok = 0 <= src < N and not ((p["mute_mask"] >> op.band) & 1)
                    r1 = rf[v_env(src % N)] if ok else 0
                # A operand
                kind = op.a[0]
                if kind == "imm":
                    a = op.a[1]
                elif kind == "par":
                    if op.a[1] == "env_k":
                        a = p["env_atk"] if int(_sat(abs(r1))) > r2 else p["env_rel"]
                    else:
                        a = lv[op.a[1]]
                elif kind == "r3":
                    a = r3
                elif kind == "r3>>10":
                    a = r3 >> VCA_SHIFT
                else:
                    a = nz
                # B operand
                if op.b == "r1":
                    b = r1
                elif op.b == "r1-r2":
                    b = r1 - r2
                elif op.b == "abs-r2":
                    b = int(_sat(abs(r1))) - r2
                elif op.b == "r1<<1":
                    b = r1 << 1
                elif op.b == "r1>>10":
                    b = r1 >> VCA_SHIFT
                elif op.b == "esrc-r2":
                    b = r1 - r2
                elif op.b == "uv-r2":
                    b = (U_ONE if ehi > (elo >> 2) + (elo >> 3) else 0) - r2
                elif op.b == "voc":
                    b = min(max(acc >> VOC_SHIFT, L18), H18)
                else:
                    b = int(x_mod)
                prod = a * b
                ps = prod >> COEF_FRAC
                c = {"r2": r2, "r3": r3, None: 0}[op.c]
                if op.post == "add":
                    res = int(_sat(c + ps))
                elif op.post == "sub":
                    res = int(_sat(ps - c))
                elif op.post == "dbl":
                    res = int(_sat(2 * ps))
                elif op.post == "mov":
                    res = int(_sat(ps))
                elif op.post == "acc":
                    acc += prod
                elif op.post == "ya":
                    ya = prod
                else:
                    yd = prod
                if op.w is not None:
                    frozen = op.freeze_band and (p["freeze"] or (p["freeze_mask"] >> op.band) & 1)
                    if not frozen:
                        pending.append((t + WRITE_AT, op.w, res, op.tap))
                    elif op.tap:
                        pending.append((t + WRITE_AT, None, rf[op.w], op.tap))   # taps see the held value
            for _, addr, val, tap in due:
                if addr is not None:
                    rf[addr] = val
                if tap == "lo":
                    elo += val
                elif tap == "hi":
                    ehi = val
        assert not pending
        clamp = lambda v: min(max(v >> 14, LO), HI)
        return clamp(ya + yd), 0, clamp(ya)


def micro_model(x_mod, x_car, code=None, **params):
    m = MicroVocoder(code)
    m.p.update(params)
    out = np.zeros((len(x_mod), 3), dtype=np.int64)
    for k in range(len(x_mod)):
        out[k] = m.step(int(x_mod[k]), int(x_car[k]))
    return out


def main():
    ops = program()
    code = schedule(ops)
    bubbles = sum(1 for c in code if c is None)
    print(f"{len(ops)} ops, {len(code)} issue slots ({bubbles} bubbles), "
          f"{len(code) + WRITE_AT + 1} clocks per sample + overhead; RF {RF_DEPTH} words")
    rng = np.random.default_rng(1)
    n = 600
    t = np.arange(n)
    xm = (8000 * np.sin(2 * np.pi * 700 * t / 48000) + rng.normal(0, 300, n)).astype(np.int64)
    xm[300:400] = rng.integers(-20000, 20000, 100)
    xc = (8000 * (((t * 130.81 / 48000) % 1.0) * 2 - 1)).astype(np.int64)
    for params in ({}, dict(shift=3, freeze_mask=0x0410, mute_mask=0x8001, env_atk=4000, env_rel=60,
                            dry_level=5000), dict(shift=-5, rotate=1, freeze=0), dict(freeze=1)):
        a = V.vocoder_model(xm, xc, **params)
        b = micro_model(xm, xc, code, **params)
        bad = np.flatnonzero((a != b).any(axis=1))
        print(f"{params}: {'bit-exact' if len(bad) == 0 else f'MISMATCH from sample {bad[0]}'}")


if __name__ == "__main__":
    main()
