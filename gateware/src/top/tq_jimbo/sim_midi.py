# SPDX-License-Identifier: CERN-OHL-S-2.0
"""
Full-SoC "digital twin" audio render: the juno gateware + CPU + the normal
firmware in Verilator, fed with MIDI bytes on the TRS MIDI input, recording the
synth's out2 / out3 stream to a WAV (harness ``sim_jimbo.cpp``).

Unlike ``sim_render`` (``JunoCore`` only, parameters set from Python), this runs
everything the hardware runs: MIDI serial decode, voice tracker, firmware knob
curves and CC map, output stage. The same MIDI sent to the module must give the
same audio (up to the analog path).

Usage (from ``gateware/``)::

    pdm run python -m top.tq_jimbo.sim_midi --midi events.txt --duration 2000 --out out.wav [--reuse]

``events.txt``: one event per line, ``<ms> <byte> [<byte> ...]``, times relative to
the start mark (firmware boot message + 300 ms). Speed: roughly 60x slower than
real time after a ~2 min Verilator build (``--reuse`` skips the build).
"""

import argparse
import os
import subprocess
import sys
import time

GATEWARE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BINARY = os.path.join(GATEWARE, "build", "obj_dir", "Vtiliqua_soc")
MODELINE = "640x480p59.94"     # smallest standard mode: fewest DVI clock edges to simulate


def build(modeline=MODELINE):
    from top.tq_jimbo.sim_ui import build_sim
    return build_sim(modeline, None)


def write_events(path, events):
    """``events``: iterable of (ms, [bytes])."""
    with open(path, "w") as f:
        for ms, data in events:
            f.write(f"{ms:.3f} " + " ".join(str(b) for b in data) + "\n")


def run(events_path, out_wav, duration_ms, binary=BINARY, log=None, quiet=True, cv_wav=None):
    """Run one scene. Returns the harness / firmware log text. ``cv_wav``: also
    record out0 / out1 (CV outputs, 4000 per volt)."""
    workdir = os.path.dirname(os.path.abspath(out_wav)) or "."
    os.makedirs(workdir, exist_ok=True)
    link = os.path.join(workdir, "build")       # harness loads build/bootinfo.bin
    if not os.path.exists(link):
        os.symlink(os.path.join(GATEWARE, "build"), link)
    env = dict(os.environ,
               JUNO_MIDI=os.path.abspath(events_path),
               JUNO_AUDIO_OUT=os.path.abspath(out_wav),
               JUNO_DURATION_MS=str(duration_ms),
               JUNO_NO_VIDEO="1")
    if cv_wav:
        env["JUNO_CV_OUT"] = os.path.abspath(cv_wav)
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
        raise RuntimeError(f"sim_midi: harness failed ({res.returncode}):\n" + text[-2000:])
    print(f"sim_midi: {out_wav} ({duration_ms} ms simulated in {time.time() - t0:.0f} s)")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--midi", required=True, help="event file (<ms> <bytes...> per line)")
    ap.add_argument("--duration", type=float, default=2000, help="ms after the start mark")
    ap.add_argument("--out", default="build/juno_twin/out.wav")
    ap.add_argument("--reuse", action="store_true", help="reuse the built simulator")
    ap.add_argument("--log", action="store_true", help="print the firmware log")
    ap.add_argument("--cv-out", help="also record out0 / out1 (CV outputs) to this WAV")
    args = ap.parse_args()
    binary = BINARY if (args.reuse and os.path.exists(BINARY)) else build()
    run(args.midi, args.out, args.duration, binary=binary, quiet=not args.log, cv_wav=args.cv_out)


if __name__ == "__main__":
    main()
