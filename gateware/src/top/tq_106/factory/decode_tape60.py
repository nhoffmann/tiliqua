#!/usr/bin/env python3
"""Decode Roland Juno-60 data cassette recordings (WAV). Used by `make_bank.py`;
run on its own it writes `juno60_factory.txt` for inspection (not committed).

    pdm run python decode_tape60.py "JUNO-60 Bank A.wav" "JUNO-60 Bank B.wav"

(needs numpy + scipy, e.g. the gateware pdm environment)

Source recordings: "JUNO-60 Factory Patches" (bank A and B) from
https://sunshine-jones.com/roland-factory-data-cassettes/ (not included in the
repo; see README.md).

Tape format, worked out from these recordings:

- FSK, 3 ms per bit: 1 = 7 cycles of ~2.33 kHz, 0 = 4 cycles of ~1.33 kHz. The
  leader is a run of 1s.
- Bytes as UART frames: start bit 0, 8 data bits LSB first, two stop bits.
- One bank: a `0x80` byte, then 64 records of 18 bytes (idle gap between
  records): record number (0..63), 16 data bytes, checksum (the 18 bytes sum
  to 0 mod 256).
- Records 0..55 = patches 11..78: 16 sliders, 8 bits each, in this order:
  VCF env, VCF LFO, VCF KYBD, VCA level, A, R, D, S, VCF freq, noise, sub,
  VCF res, PWM, LFO rate, DCO LFO, LFO delay.
- Records 56..62 = the switches, 2 bytes per patch (patch p at bytes 2p, 2p+1
  of their 112 data bytes), as a 16-bit word (low byte first):
    bit 0 VCF env inverted        bit 9  pulse on
    bit 1 PWM source MAN          bit 10 saw on
    bit 2 PWM source ENV          bit 11 sub on
          (neither: LFO)          bit 8 / 12 / 13 chorus I / II / off
    bit 3, 4 HPF (b3 b4: 10 = 0, 00 = 1, 01 = 2, 11 = 3)
    bit 5 VCA mode ENV (else GATE)
    bit 7 LFO trigger manual      bit 14, 15 range (active low:
    bit 6 unknown                       14 = 8', 15 = 4', both set = 16')
  The slider order and switch bits were identified by correlating with the
  Juno-60 manual's patch chart (bank A, KR-106's transcription, as a reference
  only); all 16 sliders correlate 0.85-1.00.
- Record 63: filler.

Patch names aren't on the tape: the factory patch lists of both banks (Juno-60
manual / patch sheets, as listed on https://www.synthmania.com/juno-60.htm,
with the typos that page notes fixed).
"""

import os
import re
import sys
import wave

import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "juno60_factory.txt")

NAMES_A = """
Strings 1|Strings 2|Strings 3|Organ 1|Organ 2|Organ 3|Brass|Phase Brass
Piano 1|Piano 2|Celesta|Mellow Piano|Harpsichord 1|Harpsichord 2|Guitar|Synthesizer Harp
Bass 1|Bass 2|Clavichord 1|Clavichord 2|Pizzicato Sound 1|Pizzicato Sound 2|Xylophone|Glockenspiel
Violin|Trumpet|Horn|Tuba|Flute|Clarinet|Oboe|English Horn
Funny Cat|Wah Brass|Phase Combination|Reed 1|Popcorn|Reed 2|Reed 3|PWM Chorus
Synthesizer Organ|Effect Sound 1|Effect Sound 2|Space Harp|Funk|Space Sound 1|Mysterious Invention|Space Sound 2
Percussive Sound 1|Percussive Sound 2|Whistle|Effect Sound 3|UFO|Space Sound 3|Surf|Synthesizer Drum
"""
NAMES_B = """
Low Strings|Mid Strings|High Strings|Staccato Strings|Fanfare Brass|Synthesizer Brass|Mellow Legato Brass|High Brass
Clav I|Clav II|Harpsichord|Honky Tonk|Chime Piano|Space Piano|Pluck I|Pluck II
B-3|C-3|B-3 #2|Drawbar Organ|Combo Organ I|Combo Organ II|Combo Organ III|Pipe Organ
Flute|Clarinet|Solo Trumpet|Oboe|Harmonica|Strum|Flamenco Guitar|Harp
Space Harp|Ethereal|Sweet Sweep|Mellow Sweep|Slow Sweep|Space Sweep|Chunky Chorus|Squonk
Synth Bass|Pedal Bass|String Bass|Funk Bass|Hammer Lead|Duke Lead|Neg Lead|Blip Lead
Wind|Space Chime|Space Swell|Chopper Chord|Lunar Landers|Martian Chord|Vulcan Turbos|The Surge
"""


def names(block):
    out = [n for line in block.strip().splitlines() for n in line.split("|")]
    assert len(out) == 56, len(out)
    return out


def tape_bits(path):
    with wave.open(path) as w:
        assert w.getsampwidth() == 1 and w.getnchannels() == 1, "8-bit mono expected"
        fs = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.uint8).astype(float) - 128
    x = sosfiltfilt(butter(4, [600, 4000], btype="band", fs=fs, output="sos"), x)
    s = np.signbit(x)
    zc = np.where(s[1:] != s[:-1])[0]
    pos = zc + x[zc] / (x[zc] - x[zc + 1])          # sub-sample zero crossings
    half = np.diff(pos) * 22050 / fs
    tones = "".join("H" if h < 6.4 else "L" for h in half)   # ~4.7 / ~8.3 samples
    bits = []
    for m in re.finditer("H+|L+", tones):
        run = m.group()
        n = round(len(run) / (14 if run[0] == "H" else 8))    # half periods per bit
        bits += [1 if run[0] == "H" else 0] * n
    return bits


def decode_bank(path):
    b = tape_bits(path)
    s = "".join(map(str, b))
    i = re.search("1{100,}", s).end()                # end of the leader
    data = []
    while i + 11 <= len(b) and len(data) < 1 + 64 * 18:
        if b[i]:
            i += 1
            continue
        assert b[i + 9] and b[i + 10], f"framing error at bit {i}"
        data.append(sum(v << k for k, v in enumerate(b[i + 1:i + 9])))
        i += 11
    assert data[0] == 0x80 and len(data) == 1 + 64 * 18, (hex(data[0]), len(data))
    recs = [data[1 + 18 * r:1 + 18 * r + 18] for r in range(64)]
    for n, r in enumerate(recs):
        assert r[0] == n, f"record {n}: number {r[0]}"
        assert sum(r) & 0xFF == 0, f"record {n}: checksum"
    switches = [v for r in recs[56:63] for v in r[1:17]]
    return [(recs[p][1:17], switches[2 * p] | (switches[2 * p + 1] << 8)) for p in range(56)]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    lines = [
        "# Roland Juno-60 factory patches, banks A and B (11..78), decoded from the",
        "# factory data cassette by decode_tape60.py (see README.md for the sources).",
        "# Per line: location, 16 slider bytes (0..255, tape order: VCF env, VCF LFO,",
        "# KYBD, VCA, A, R, D, S, VCF freq, noise, sub, res, PWM, LFO rate, DCO LFO,",
        "# LFO delay), switch word (hex, bits in decode_tape60.py), name.",
    ]
    for g, (path, nm) in enumerate(zip(sys.argv[1:], (names(NAMES_A), names(NAMES_B)))):
        for p, ((sliders, sw), n) in enumerate(zip(decode_bank(path), nm)):
            loc = f"{'AB'[g]}{p // 8 + 1}{p % 8 + 1}"
            lines.append(f"{loc} {' '.join(f'{v:02X}' for v in sliders)} {sw:04X} {n}")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}: 112 patches, checksums OK")


if __name__ == "__main__":
    main()
