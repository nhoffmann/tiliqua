# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Vocoder rewrite, step 1 (docs/VOCODER_REWRITE.md): how many clocks per sample
does the VSM vocoder need on one *pipelined* multiplier (one new multiply per
clock), given only the data dependencies of ``VocoderModel``?

Builds the operation graph of one sample (exactly the multiplies of
``vocoder.py``) and list-schedules it (critical path first). Latency ``L`` =
clocks from issuing a multiply until a dependent multiply may use its
(saturated, written-back) result.

    pdm run python -m top.tq_vx.voc_sched [--bands 16 20] [--lat 3 4 5]

Operation graph per sample (``v`` voice, ``c`` carrier, band ``b``, stage ``k``):

- stage k:  ``lp = sat(lp + f*bp)`` (old bp)      -> no input dependency
            ``hp = sat(q*(x - bp) - lp)``         -> needs x (previous stage's new bp) and the new lp
            ``bp = sat(bp + f*hp)``               -> needs hp
- voice tail: ``env = sat(env + k*(|bp3| - env))``
- V/UV (after env of bands 0..4 and 14): ce, u, hiss, x_e (4 multiplies, a chain)
- carrier stages: as above on x_e; ``c = sat(kc * bp3)``;
  gain ``g = sat(g + GAIN_SLEW*(env[src] - g))`` needs *every* env (band shift);
  ``acc += c * g`` (no saturation: order-free)
- output: ``level * voc``, ``dry * x`` (after the last acc).

The pre-subtracts (``x - bp``, ``|bp3| - env``, ...) and post-adds are assumed
to sit in the pipeline around the multiplier (they don't cost issue slots).
"""

import argparse
from collections import defaultdict


def build_graph(n_bands, hi_band=14, lo_n=5):
    ops = {}          # name -> list of deps

    def op(name, *deps):
        ops[name] = [d for d in deps if d is not None]
        return name

    def stages(side, b, x_in):
        prev_bp = x_in
        for k in range(3):
            lp = op(f"{side}{b}.s{k}.lp")                      # f*bp(old): free
            hp = op(f"{side}{b}.s{k}.hp", prev_bp, lp)         # q*(x - bp): x = prev stage bp
            # the multiply q*(x - bp) needs x; the post-subtract of lp needs lp:
            # modelled as a dependency on both (lp is ready early anyway)
            bp = op(f"{side}{b}.s{k}.bp", hp)
            prev_bp = bp
        return prev_bp

    envs = {}
    for b in range(n_bands):
        bp3 = stages("v", b, None)
        envs[b] = op(f"v{b}.env", bp3)
    uv_deps = [envs[b] for b in list(range(lo_n)) + [hi_band % n_bands]]
    ce = op("uv.ce")                                            # carrier envelope: input only
    u = op("uv.u", *uv_deps)
    hiss = op("uv.hiss", ce)
    xe = op("uv.xe", u, hiss)
    accs = []
    for b in range(n_bands):
        bp3 = stages("c", b, xe)
        kc = op(f"c{b}.kc", bp3)
        g = op(f"c{b}.g", *envs.values())                       # band shift: any env
        accs.append(op(f"c{b}.acc", kc, g))
    op("out.level", *accs)
    op("out.dry")
    return ops


def band_of(o):
    """('v' | 'c', band) for band ops, else None."""
    head = o.split(".")[0]
    if head[0] in "vc" and head[1:].isdigit():
        return head[0], int(head[1:])
    return None


def schedule(ops, lat, window=None):
    """List scheduling on one multiplier, one issue per clock. ``window``: at
    most this many bands per side (voice / carrier) open at once, in band
    order (band b may start once band b - window has issued all its ops).
    Returns the clock count (last issue + lat) and the issue clock per op."""
    users = defaultdict(list)
    for o, ds in ops.items():
        for d in ds:
            users[d].append(o)
    # priority: longest path to the end (in latency units)
    prio = {}

    def longest(o):
        if o not in prio:
            prio[o] = lat + max((longest(u) for u in users[o]), default=0)
        return prio[o]
    for o in ops:
        longest(o)
    ready_at = {o: 0 for o, ds in ops.items() if not ds}
    waiting = {o: len(ds) for o, ds in ops.items()}
    issued = {}
    t = 0
    pending = set(ready_at)
    left = defaultdict(int)
    for o in ops:
        if band_of(o):
            left[band_of(o)] += 1

    def open_ok(o):
        bo = band_of(o)
        if window is None or bo is None:
            return True
        side, b = bo
        return b < window or left[(side, b - window)] == 0

    while len(issued) < len(ops):
        cands = [o for o in pending if ready_at[o] <= t and open_ok(o)]
        if cands:
            o = max(cands, key=lambda c: (prio[c], -len(c)))
            pending.remove(o)
            issued[o] = t
            if band_of(o):
                left[band_of(o)] -= 1
            for u in users[o]:
                waiting[u] -= 1
                ready_at[u] = max(ready_at.get(u, 0), t + lat)
                if waiting[u] == 0:
                    pending.add(u)
        t += 1
    return max(issued.values()) + lat, issued


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bands", type=int, nargs="*", default=[16, 20])
    ap.add_argument("--lat", type=int, nargs="*", default=[3, 4, 5])
    ap.add_argument("--window", type=int, nargs="*", default=[0, 1, 2, 3, 4], help="0 = unlimited")
    a = ap.parse_args()
    for nb in a.bands:
        ops = build_graph(nb)
        for lat in a.lat:
            row = []
            for w in a.window:
                clocks, _ = schedule(ops, lat, w or None)
                row.append(f"{'free' if not w else f'w{w}'} {clocks:4d}")
            print(f"{nb} bands, {len(ops)} multiplies, latency {lat}: " + "  ".join(row))


if __name__ == "__main__":
    main()
