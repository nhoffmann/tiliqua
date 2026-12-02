#!/usr/bin/env python3
"""Decode Roland Juno-106 data cassette recordings (WAV). Used by `make_bank.py`;
run on its own it writes `juno106_factory.txt` for inspection (not committed).

    python3 decode_tape.py "JUNO106 Bank A.wav" "JUNO106 Bank B.wav"

Source recordings: the factory data cassette, "JUNO-106 Factory Patches Bank A
and B" from https://sunshine-jones.com/roland-factory-data-cassettes/ (not
included in the repo; see README.md).

Tape format, worked out from these recordings:

- Square wave, one bit per half period: long half (~14.2 samples at 22.05 kHz,
  ~776 Hz cycle) = 1, short half (~3.55 samples, ~3.1 kHz) = 0. The pilot tone
  is a run of 1s.
- Bytes as UART frames: start bit 0, 8 data bits LSB first, one stop bit 1.
- One bank = 1029 bytes: header `4A 55`, 64 patches x 16 bytes, checksum
  (8-bit sum of all preceding bytes, header included), `AA AA`.
- Patch, 16 bytes: bits 0-6 = the 16 sliders in Juno-106 SysEx order; bit 7
  of bytes 0-6 = switch byte 1 bits 0-6, bit 7 of bytes 8-12 = switch byte 2
  bits 0-4 (same layout as the Juno-106 SysEx patch data).

Patch names aren't on the tape: they are the factory patch list (Juno-106
patch sheet, as listed on https://www.synthmania.com/juno-106.htm).
"""

import os
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "juno106_factory.txt")

NAMES_A = """
Brass|Brass Swell|Trumpet|Flutes|Moving Strings|Brass & Strings|Choir|Piano I
Organ I|Organ II|Combo Organ|Calliope|Donald Pluck|Celeste|Elect. Piano I|Elect. Piano II
Clock Chimes|Steel Drums|Xylophone|Brass III|Fanfare|Strings III|Pizzicato|High Strings
Bass Clarinet|English Horn|Brass Ensemble|Guitar|Koto|Dark Pluck|Funky I|Synth Bass I
Lead I|Lead II|Lead III|Funky II|Synth Bass II|Funky III|Thud Wah|Going Up
Piano II|Clav.|Frontier Organ|Snare Drum|Tom Toms|Timpani|Shaker|Synth Pad
Sweep I|Pluck Sweep|Repeater|Sweep II|Pluck Bell|Dark Synth Piano|Sustainer|Wah Release
Gong|Resonance Funk|Drum Booms|Dust Storm|Rocket Men|Hand Claps|FX Sweep|Caverns
"""
NAMES_B = """
Strings|Violin|Chorus Vibes|Organ I|Harpsichord I|Recorder|Perc. Pluck|Noise Sweep
Space Chimes|Nylon Guitar|Orchestral Pad|Bright Pluck|Organ Bell|Accordion|FX Rise 1|FX Rise 2
Brass|Helicopter|Lute|Chorus Funk|Tomita|FX Sweep 1|Sharp Reed|Bass Pluck
Resonant Rise|Harpsichord 2|Dark Ensemble|Contact Wah|Noise Sweep 2|Glassy Wah|Phase Ensemble|Chorused Bell
Clav|Organ 2|Bassoon|Auto Release Noise Sweep|Brass Ensemble|Ethereal|Chorus Bell 2|Blizzard
E. Piano with Tremolo|Clarinet|Thunder|Reedy Organ|Flute - Horn|Toy Rhodes|Surf's Up|OW Bass
Piccolo|Melodic Taps|Meow Bass|Violin (high)|High Bells|Rolling Wah|Ping Bell|Brassy Organ
Low Dark Strings|Piccolo Trumpet|Cello|High Strings|Rocket Men|Forbidden Planet|Froggy|Owgan
"""


def names(block):
    out = [n for line in block.strip().splitlines() for n in line.split("|")]
    assert len(out) == 64, len(out)
    return out


def read_wav(path):
    with wave.open(path) as w:
        assert w.getsampwidth() == 1 and w.getnchannels() == 1, "8-bit mono expected"
        raw = w.readframes(w.getnframes())
        return [b - 128 for b in raw], w.getframerate()


def half_periods(x, fs):
    """Edge-to-edge intervals of the (AC-coupled) square wave, in samples.
    Edges are steep jumps; the signal droops between them."""
    jump = 0.2 * max(abs(v) for v in x)
    edges = []
    for i in range(len(x) - 1):
        if abs(x[i + 1] - x[i]) > jump and (not edges or i - edges[-1] > 2):
            edges.append(i)
    return [b - a for a, b in zip(edges, edges[1:])]


def decode_bank(path):
    x, fs = read_wav(path)
    hp = half_periods(x, fs)
    split = 9.0 * fs / 22050          # between ~3.5 and ~14.2 samples at 22.05 kHz
    bits = [1 if h > split else 0 for h in hp]
    data, i = [], bits.index(0)
    while i + 10 <= len(bits) and len(data) < 1029:
        if bits[i]:
            i += 1
            continue
        # (the last byte's stop bit runs into the trailing tone: not checked)
        assert bits[i + 9] == 1 or len(data) == 1028, f"framing error at bit {i}"
        data.append(sum(b << k for k, b in enumerate(bits[i + 1:i + 9])))
        i += 10
    assert len(data) == 1029, len(data)
    assert data[:2] == [0x4A, 0x55] and data[1027:] == [0xAA, 0xAA], "header / trailer"
    assert sum(data[:1026]) & 0xFF == data[1026], "checksum"
    patches = []
    for p in range(64):
        rec = data[2 + 16 * p:2 + 16 * p + 16]
        sw1 = sum(((rec[k] >> 7) & 1) << k for k in range(7))
        sw2 = sum(((rec[8 + k] >> 7) & 1) << k for k in range(5))
        patches.append([b & 0x7F for b in rec] + [sw1, sw2])
    return patches


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    banks = [decode_bank(sys.argv[1]), decode_bank(sys.argv[2])]
    lines = [
        "# Roland Juno-106 factory patches A11..B88, decoded from the factory data",
        "# cassette by decode_tape.py (see README.md for the sources).",
        "# Per line: location, 18 hex bytes (Juno-106 SysEx patch data: 16 sliders,",
        "# switch byte 1, switch byte 2), name.",
    ]
    for g, (patches, nm) in enumerate(zip(banks, (names(NAMES_A), names(NAMES_B)))):
        for p, (d, n) in enumerate(zip(patches, nm)):
            loc = f"{'AB'[g]}{p // 8 + 1}{p % 8 + 1}"
            lines.append(f"{loc} {' '.join(f'{b:02X}' for b in d)} {n}")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}: 128 patches, checksums OK")


if __name__ == "__main__":
    main()
