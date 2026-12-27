# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Full-SoC "digital twin" render: the TQ-CUT gateware + CPU + the normal firmware
in Verilator (harness ``sim_cut.cpp``), with

- a WAV on in0 (or in0..in3, one file channel per jack), fed into the core's
  input at the codec's frame rate (the codec ADC itself is bypassed),
- constant CV volts on the other jacks (``--cv in1=2.5``),
- MIDI bytes on the TRS MIDI input (``--midi``),

recording out0..out3 (the exact samples handed to the codec; out3 = main out)
to a 4-channel WAV. It runs everything the hardware runs: MIDI serial decode,
firmware parameter curves and CC map, the audio core. The same input on the
module must give the same output (up to the analog path).

Usage (from ``gateware/``)::

    pdm run python -m top.tq_cut.sim_twin --wav-in ../../corpus/synth/impulse.wav \\
        --out build/cut_twin/impulse.wav --latency [--reuse]
    pdm run python -m top.tq_cut.sim_twin --wav-in ../../corpus/vocal/spoken_m2_tenor.wav \\
        --midi events.txt --cv in1=2.5 --out build/cut_twin/out.wav --reuse

``events.txt``: one MIDI event per line, ``<ms> <byte> [<byte> ...]``. All times
(MIDI, WAV frame 0, recording) start at the start mark (firmware boot message +
300 ms, so the options are applied first). Without ``--duration`` the WAV length
plus ``--tail`` is simulated. Speed: roughly 60x slower than real time after a
~2 min Verilator build (``--reuse`` skips the build).

``--features sim_pages`` builds the firmware that redraws the menu all the time
(next page every 400 ms): with ``--modeline 1280x720p60`` (the real video mode)
this is the PSRAM-contention scene for the delay (phase 4 step 7, PSRAM
bandwidth under menu activity).

Stalls: the harness models the codec's ADC / DAC FIFOs (depth 4) and prints
the input frames dropped, the output underruns (sample repeated, as on the
module), the longest wait of an input frame and the smallest margin between an
output and the codec frame that takes it (a frame is 20.83 us). "no stalls"
with a healthy margin is the pass criterion.
"""

import argparse
import os
import subprocess
import time
import wave

GATEWARE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BINARY = os.path.join(GATEWARE, "build", "obj_dir", "Vtiliqua_soc")
MODELINE = "640x480p59.94"     # smallest standard mode: fewest DVI clock edges to simulate


def build(modeline=MODELINE, features=None):
    from top.tq_cut.sim_ui import build_sim
    return build_sim(modeline, features)


def write_events(path, events):
    """``events``: iterable of (ms, [bytes])."""
    with open(path, "w") as f:
        for ms, data in events:
            f.write(f"{ms:.3f} " + " ".join(str(b) for b in data) + "\n")


def wav_ms(path):
    with wave.open(path) as w:
        return 1000.0 * w.getnframes() / w.getframerate()


def run(out_wav, duration_ms, wav_in=None, midi=None, cv=None, binary=BINARY,
        log=None, quiet=True):
    """Run one scene. Returns the harness / firmware log text."""
    workdir = os.path.dirname(os.path.abspath(out_wav)) or "."
    os.makedirs(workdir, exist_ok=True)
    link = os.path.join(workdir, "build")       # harness loads build/bootinfo.bin
    if not os.path.exists(link):
        os.symlink(os.path.join(GATEWARE, "build"), link)
    env = dict(os.environ,
               CUT_AUDIO_OUT=os.path.abspath(out_wav),
               CUT_DURATION_MS=str(duration_ms),
               CUT_NO_VIDEO="1")
    if wav_in:
        env["CUT_AUDIO_IN"] = os.path.abspath(wav_in)
    if midi:
        env["CUT_MIDI"] = os.path.abspath(midi)
    if cv:
        env["CUT_CV"] = cv
    t0 = time.time()
    res = subprocess.run([binary], cwd=workdir, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace")
    if os.path.islink(link):
        os.remove(link)
    text = res.stdout
    if log:
        with open(log, "w") as f:
            f.write(text)
    if not quiet:
        print(text)
    if res.returncode != 0 or not os.path.exists(out_wav):
        raise RuntimeError(f"sim_twin: harness failed ({res.returncode}):\n" + text[-2000:])
    print(f"sim_twin: {out_wav} ({duration_ms:.0f} ms simulated in {time.time() - t0:.0f} s)")
    if quiet:
        # codec FIFO model: stall counters and margins (sim_cut.cpp)
        for line in text.splitlines():
            if line.startswith("sim_cut: ") and any(k in line for k in
                    ("codec frames", "core time", "late outputs", "WARNING", "no stalls", "PSRAM", "capture ")):
                print(line)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--wav-in", help="48 kHz 16-bit WAV -> in0 (.. in3)")
    ap.add_argument("--cv", action="append", help="inN=volts, constant (repeatable)")
    ap.add_argument("--midi", help="event file (<ms> <bytes...> per line)")
    ap.add_argument("--duration", type=float, help="ms after the start mark (default: WAV length + tail)")
    ap.add_argument("--tail", type=float, default=200, help="ms simulated after the WAV ends")
    ap.add_argument("--out", default="build/cut_twin/out.wav")
    ap.add_argument("--latency", action="store_true", help="print in0 -> outN onset delay (samples)")
    ap.add_argument("--reuse", action="store_true", help="reuse the built simulator")
    ap.add_argument("--log", action="store_true", help="print the firmware log")
    ap.add_argument("--modeline", default=MODELINE,
                    help=f"video mode simulated (default {MODELINE}; the module runs 1280x720p60)")
    ap.add_argument("--features", help="firmware features, e.g. sim_pages (menu redrawn all the time)")
    args = ap.parse_args()
    if args.duration is None:
        if not args.wav_in:
            ap.error("--duration is needed without --wav-in")
        args.duration = wav_ms(args.wav_in) + args.tail
    binary = (BINARY if (args.reuse and os.path.exists(BINARY))
              else build(args.modeline, args.features))
    run(args.out, args.duration, wav_in=args.wav_in, midi=args.midi,
        cv=",".join(args.cv) if args.cv else None, binary=binary, quiet=not args.log)
    if args.latency and args.wav_in:
        from top.tq_cut import wavio
        x, y = wavio.read_wav(args.wav_in), wavio.read_wav(args.out)
        for ch in range(4):
            lat = wavio.latency_samples(x[:, 0], y[:, ch])
            if lat is not None:
                print(f"latency in0 -> out{ch}: {lat} samples ({lat / wavio.FS * 1e3:.3f} ms)")


if __name__ == "__main__":
    main()
