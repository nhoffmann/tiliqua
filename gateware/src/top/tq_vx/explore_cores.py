# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Phase 1 (PLAN.md): run the stock cores and the REZO filterbank on the test
corpus in simulation and measure their latency in samples.

For every core in ``CORES``:

- latency: a single-sample click (``synth/impulse.wav``) on the core's audio
  input; the first output sample above 10 % of the output peak gives the added
  delay (first arrival), the output peak its main arrival. Cores driven by a
  modulator (vocoder) get a white-noise onset on the modulator with the carrier
  running instead.
- renders of ``CLIPS`` (WAV, 4 channels as the core outputs them), RMS gain on
  the listened output.

Results: ``build/vx_phase1/results.json`` + ``results.md``, renders in
``build/vx_phase1/<core>/``. Everything runs through ``block_render``
(Verilator; PSRAM cores get the functional ``SimPSRAM`` model).

Usage (from ``gateware/``)::

    pdm run python -m top.tq_vx.explore_cores [--only vocoder,rezo] [--corpus ../../corpus]
"""

import argparse
import json
import os
import time

import numpy as np

from top.tq_vx import block_render, wavio

REZO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..",
                                    "naenyn-tiliqua", "gateware", "src", "top", "rezo",
                                    "rezo_variant.py"))

CLIPS = [
    ("vocal/spoken_m2_tenor.wav", 9.0),
    ("vocal/sung_f5_dona_vibrato.wav", 10.0),
    ("vocal/arp_m5_breathy.wav", 6.8),
]

V = wavio.volts


def lanes(n, **const):
    """(n, 4) int16 with constant raw values per lane (in0=..)."""
    x = np.zeros((n, 4), dtype=np.int16)
    for k, v in const.items():
        x[:, int(k[2:])] = v
    return x


# name: core spec, constructor kwargs, params, how the voice goes in, constant
# lanes, output lane to listen to, notes. `voice` = lane the clip / click goes to;
# `carrier` = lane that gets synth/carrier_chord.wav (vocoder).
CORES = {
    "mirror": dict(core="top.dsp.top:Mirror", voice=0, out=0,
                   note="baseline passthrough"),
    "svf_lp": dict(core="top.dsp.top:ResonantFilter", voice=0, out=0,
                   const=dict(in1=V(2.0), in2=V(1.0)),
                   note="SVF, cutoff CV 2 V, resonance CV 1 V; out0 = LP"),
    "svf_bp": dict(core="top.dsp.top:ResonantFilter", voice=0, out=2,
                   const=dict(in1=V(2.0), in2=V(3.0)),
                   note="SVF, cutoff CV 2 V, resonance CV 3 V; out2 = BP (vocoder band candidate)"),
    "waveshaper": dict(core="top.dsp.top:DualWaveshaper", voice=0, out=0,
                       const=dict(in2=V(4.0)),
                       note="tanh(3x) waveshaper, drive CV 4 V (~2x pre-gain)"),
    "sram_diffuser": dict(core="top.dsp.top:SRAMDiffuser", wet=True, voice=0, out=0,
                          note="4-line feedback diffuser, SRAM (2k-8k samples)"),
    "sram_pingpong": dict(core="top.dsp.top:SRAMPingPongDelay", wet=True, voice=0, out=0,
                          note="stereo ping-pong delay, SRAM 16k samples"),
    "psram_diffuser": dict(core="top.dsp.top:PSRAMDiffuser", wet=True, voice=0, out=0,
                           note="4-line feedback diffuser, PSRAM (64k samples per line)"),
    "pitch_0": dict(core="top.dsp.top:Pitch", voice=0, out=0, const=dict(in1=0),
                    note="granular pitch shifter (PSRAM, grain 16k samples), pitch CV 0 V"),
    "pitch_up": dict(core="top.dsp.top:Pitch", voice=0, out=0, const=dict(in1=V(1.0)),
                     note="granular pitch shifter, pitch CV +1 V"),
    "stft_mirror": dict(core="top.dsp.top:STFTMirror", voice=0, out=0,
                        note="STFT 256 analysis + resynthesis, no processing"),
    "vocoder": dict(core="top.dsp.top:Vocoder", voice=1, carrier=0, out=0,
                    note="stock STFT 256 cross-synthesis; carrier = saw chord on in0, voice on in1"),
    "rezo": dict(core=f"{REZO}:RezoCore", voice=0, out=0,
                 params={f"levels[{n}]": 0x2000 for n in range(10)},
                 note="REZO 10-band resonant filterbank, all band levels +32 (register 0x2000, firmware default), "
                      "drive / resonance defaults; out0 = G1+G2+G3 send"),
}


def onset(y, frac=0.1):
    a = np.abs(y.astype(np.float64))
    if a.max() == 0:
        return None
    return int(np.argmax(a >= frac * a.max()))


def rms(y):
    return float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))


def run_core(name, cfg, corpus, out_dir):
    spec = cfg["core"]
    params = cfg.get("params")
    const = cfg.get("const", {})
    vl, ol = cfg["voice"], cfg["out"]
    res = dict(name=name, core=spec.split("/")[-1], note=cfg["note"], params=params, const=const)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    block_render.build(spec, None, params)
    res["build_s"] = round(time.time() - t0, 1)

    carrier = None
    if "carrier" in cfg:
        carrier = wavio.read_wav(os.path.join(corpus, "synth/carrier_chord.wav"))[:, 0]

    def stimulus(sig):
        x = lanes(len(sig), **const)
        x[:, vl] = sig
        if carrier is not None:
            reps = int(np.ceil(len(sig) / len(carrier)))
            x[:, cfg["carrier"]] = np.tile(carrier, reps)[:len(sig)]
        return x

    # latency
    if carrier is None:
        click = wavio.read_wav(os.path.join(corpus, "synth/impulse.wav"))[:, 0]
        x = stimulus(click)
        t_in = onset(click, 0.5)
        kind = "click"
    else:
        rng = np.random.default_rng(1)
        n = wavio.FS
        noise = np.zeros(n, dtype=np.int16)
        t_in = n // 4
        noise[t_in:] = np.clip(rng.standard_normal(n - t_in) * 0.25 * 32768, -32768, 32767)
        x = stimulus(noise)
        kind = "noise onset on modulator"
    t0 = time.time()
    y, rec = block_render.render(spec, x, params=params, tail=wavio.FS // 2)
    res["render_rt"] = round((len(y) / wavio.FS) / max(time.time() - t0, 1e-3), 1)
    wavio.write_wav(os.path.join(out_dir, "latency.wav"), y)
    yo = y[:, ol]
    first, peak = onset(yo, 0.1), (int(np.argmax(np.abs(yo.astype(np.int32)))) if np.any(yo) else None)
    res["latency_kind"] = kind
    res["latency_first"] = None if first is None else first - t_in
    res["latency_peak"] = None if peak is None else peak - t_in
    res["outputs_per_frame"] = round(len(rec) / len(y), 3)
    # wet path of cores that also pass the dry signal (delays, diffusers): first
    # arrival > 10 % of the largest output at least 32 samples after the click
    if cfg.get("wet") and first is not None:
        late = np.abs(yo[t_in + 32:].astype(np.float64))
        res["wet_first"] = (int(np.argmax(late >= 0.1 * late.max())) + 32) if late.max() > 0 else None

    # clips
    res["clips"] = {}
    for clip, seconds in CLIPS:
        v = wavio.read_wav(os.path.join(corpus, clip))[: int(seconds * wavio.FS), 0]
        y, _ = block_render.render(spec, stimulus(v), params=params, tail=wavio.FS)
        base = os.path.splitext(os.path.basename(clip))[0]
        wavio.write_wav(os.path.join(out_dir, f"{base}.wav"), y)
        g = rms(y[: len(v), ol]) / max(rms(v), 1e-9)
        res["clips"][base] = dict(gain_db=round(20 * np.log10(max(g, 1e-9)), 1),
                                  clipped=int(np.sum(np.abs(y[:, ol].astype(np.int32)) >= 32767)))
    return res


def fmt_ms(s):
    return "—" if s is None else f"{s} ({s / wavio.FS * 1e3:.2f} ms)"


def write_md(results, path):
    with open(path, "w") as f:
        f.write("| Core | Latency: first arrival | Latency: peak | Later arrival (wet) | Stimulus | Voice gain (dB) | Notes |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in results:
            if "error" in r:
                f.write(f"| {r['name']} | error | | | | | {r['error'][:120]} |\n")
                continue
            gains = ", ".join(f"{c['gain_db']:+.1f}" + (f" ({c['clipped']} clipped)" if c["clipped"] else "")
                              for c in r["clips"].values())
            f.write(f"| {r['name']} | {fmt_ms(r['latency_first'])} | {fmt_ms(r['latency_peak'])} | "
                    f"{fmt_ms(r.get('wet_first'))} | {r['latency_kind']} | {gains} | {r['note']} |\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--only", help="comma-separated core names")
    ap.add_argument("--corpus", default=os.path.join("..", "..", "corpus"))
    ap.add_argument("--out", default=os.path.join("build", "vx_phase1"))
    args = ap.parse_args()
    names = args.only.split(",") if args.only else list(CORES)
    os.makedirs(args.out, exist_ok=True)
    results_path = os.path.join(args.out, "results.json")
    results = {}
    if os.path.exists(results_path):
        results = {r["name"]: r for r in json.load(open(results_path))}
    for name in names:
        print(f"== {name}", flush=True)
        try:
            r = run_core(name, CORES[name], os.path.abspath(args.corpus), os.path.join(args.out, name))
        except Exception as e:      # keep going: one broken core shouldn't stop the survey
            r = dict(name=name, error=f"{type(e).__name__}: {e}"[-2000:])
        print(json.dumps(r, indent=1)[:1500], flush=True)
        results[name] = r
        ordered = [results[n] for n in CORES if n in results]
        json.dump(ordered, open(results_path, "w"), indent=1)
        write_md(ordered, os.path.join(args.out, "results.md"))
    print(open(os.path.join(args.out, "results.md")).read())


if __name__ == "__main__":
    main()
