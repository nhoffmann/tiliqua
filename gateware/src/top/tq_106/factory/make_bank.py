#!/usr/bin/env python3
"""Make the TQ-106 factory bank from Roland's factory data cassettes, and
optionally write it to the module's flash.

Run from ``tiliqua/gateware`` (pdm environment: numpy / scipy for the Juno-60
decoder, ``tiliqua.flash`` for writing):

    pdm run python src/top/tq_106/factory/make_bank.py \\
        --j106 "JUNO106 Bank A.wav" "JUNO106 Bank B.wav" \\
        --j60 "JUNO-60 Bank A.wav" "JUNO-60 Bank B.wav" \\
        [-o build/tq-106-bank.bin] [--flash]

    pdm run python src/top/tq_106/factory/make_bank.py --erase   # remove the bank

Either tape set may be left out (the firmware then shows only the other
factory groups). ``--flash`` writes the bank with ``openFPGALoader`` (the same
tool ``pdm flash`` uses) to flash offset 0xF00000, outside every bitstream
slot: reflashing a slot, even with ``--erase-option-storage``, keeps it, and
every slot running TQ-106 uses it. The firmware reads the bank at boot, so
select the slot again after writing.

Tape recordings and patch-name sources: see README.md. The bank format is
documented in ``fw/src/bank.rs``.
"""

import argparse
import os
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import decode_tape    # noqa: E402  (Juno-106 tapes)

FLASH_OFFSET = 0xF00000          # bank.rs FLASH_OFFSET
MAX_SIZE = 0x10000               # bank.rs MAX_SIZE
MAGIC = b"TQ106BNK"
VERSION = 1
DATA_LEN, NAME_LEN = 18, 30
RECORD_LEN = DATA_LEN + NAME_LEN


def convert_j60(s, w):
    """Juno-60 tape patch (16 sliders 0..255, switch word) -> 18 Juno-106 patch bytes.

    The Juno-60 data is converted to the Juno-106 layout so the firmware has one
    loader (`factory::apply_j106`):
    - sliders 0..255 -> 0..127 (PWM -> 0..105, the Juno-106 PW range). The tape
      holds the slider voltages; most are linear in the slider position, four
      are not (fits against the Juno-60 manual's patch chart, bank A, in
      KR-106's transcription, used as a reference only; slider
      position p and tape value t both on a 0..10 scale):
        A, D, R      t = 10 sqrt(p / 10)   -> p = t^2 / 10
        LFO rate     t = 0.46 p + 0.82     -> p = (t - 0.82) / 0.46
        LFO delay    t = 8.83 - 1.02 p     -> p = (8.83 - t) / 1.02
      Our knobs are slider positions (Juno-106 slider / 127), so these are
      converted back to positions;
    - sub level only when the sub switch is on (the Juno-106 has no sub switch);
    - HPF positions 0 / 1 / 2 / 3 (flat, ~120 / ~270 / ~570 Hz) -> our flat /
      240 Hz / 240 Hz / 720 Hz (Juno-106 HPF positions 1 / 2 / 2 / 3);
    - PWM source ENV -> MAN (no envelope-driven PWM in the port);
    - LFO mode manual -> switch byte 2 bit 5 (our extension; Juno-106 data has
      it 0): LFO `mode` manual, the mod wheel brings the LFO in;
    - the unknown bit 6 is dropped.
    """
    b7 = lambda v: (v * 127 + 127) // 255
    pos = lambda p: max(0, min(127, round(p * 12.7)))     # 0..10 -> 0..127
    t10 = lambda v: v * 10 / 255
    time = lambda v: pos(t10(v) ** 2 / 10)
    env, vlfo, kbd, vca, a, r, d, sus, freq, noise, sub, res, pwm, rate, dlfo, delay = s
    sub_on = (w >> 11) & 1
    sliders = [pos((t10(rate) - 0.82) / 0.46), pos((8.83 - t10(delay)) / 1.02),
               b7(dlfo), (pwm * 105 + 127) // 255, b7(noise),
               b7(freq), b7(res), b7(env), b7(vlfo), b7(kbd), b7(vca),
               time(a), time(d), b7(sus), time(r), b7(sub) if sub_on else 0]
    rng = (w >> 14) & 3                       # active low: 14 = 8', 15 = 4'
    octave = {0b10: 0x02, 0b01: 0x04}.get(rng, 0x01)
    chorus = 0x40 if w & 0x0100 else 0x00 if w & 0x1000 else 0x20
    sw1 = octave | ((w >> 9) & 1) << 3 | ((w >> 10) & 1) << 4 | chorus
    hpf60 = {(1, 0): 0, (0, 0): 1, (0, 1): 2, (1, 1): 3}[((w >> 3) & 1, (w >> 4) & 1)]
    hpf106 = (1, 2, 2, 3)[hpf60]
    sw2 = (1 if w & 0x06 else 0) | (w & 1) << 1 | (0 if w & 0x20 else 1) << 2 \
          | (3 - hpf106) << 3 | ((w >> 7) & 1) << 5
    return sliders + [sw1, sw2]


def j106_patches(bank_a, bank_b):
    """Juno-106 tapes -> [(name, 18 bytes)] for A11..B88."""
    out = []
    for path, names in ((bank_a, decode_tape.NAMES_A), (bank_b, decode_tape.NAMES_B)):
        out += list(zip(decode_tape.names(names), decode_tape.decode_bank(path)))
    assert len(out) == 128
    return out


def j60_patches(bank_a, bank_b):
    """Juno-60 tapes -> [(name, 18 bytes)] for A11..A78, B11..B78."""
    import decode_tape60    # numpy / scipy
    out = []
    for path, names in ((bank_a, decode_tape60.NAMES_A), (bank_b, decode_tape60.NAMES_B)):
        for name, (sliders, sw) in zip(decode_tape60.names(names), decode_tape60.decode_bank(path)):
            out.append((name, convert_j60(sliders, sw)))
    assert len(out) == 112
    return out


def record(name, data):
    raw = name.encode("ascii")
    assert len(data) == DATA_LEN and all(0 <= b < 128 for b in data), (name, data)
    assert 0 < len(raw) < NAME_LEN and all(0x20 <= c < 0x7F for c in raw), name
    return bytes(data) + raw.ljust(NAME_LEN, b"\0")


def make_bank(j106, j60):
    """Bank image (bank.rs format) from the two patch lists (either may be empty)."""
    assert len(j106) in (0, 128) and len(j60) in (0, 112) and (j106 or j60)
    records = b"".join(record(n, d) for n, d in j106 + j60)
    header = MAGIC + struct.pack("<BBBBI", VERSION, len(j106), len(j60), RECORD_LEN,
                                 zlib.crc32(records))
    bank = header + records
    assert len(bank) <= MAX_SIZE
    return bank


def flash(path, erase=False):
    from tiliqua.flash.openfpgaloader import OpenFPGALoaderCommandSequence, reset_fpga
    seq = OpenFPGALoaderCommandSequence()
    seq = seq.with_erase_cmd(FLASH_OFFSET, MAX_SIZE) if erase else \
        seq.with_flash_cmd(os.path.abspath(path), FLASH_OFFSET, "raw")
    for cmd in seq.commands:
        print(" ".join(cmd))
    seq.execute()
    reset_fpga()
    print("Done. Select the TQ-106 slot again; the boot log shows `bank: ...`.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--j106", nargs=2, metavar=("BANK_A", "BANK_B"), help="Juno-106 tape WAVs")
    ap.add_argument("--j60", nargs=2, metavar=("BANK_A", "BANK_B"), help="Juno-60 tape WAVs")
    ap.add_argument("-o", "--out", default="build/tq-106-bank.bin")
    ap.add_argument("--flash", action="store_true", help="write the bank to the module")
    ap.add_argument("--erase", action="store_true", help="remove the bank from the module")
    a = ap.parse_args()
    if a.erase:
        return flash(None, erase=True)
    if not (a.j106 or a.j60):
        ap.error("give --j106 and / or --j60 tape recordings")
    j106 = j106_patches(*a.j106) if a.j106 else []
    j60 = j60_patches(*a.j60) if a.j60 else []
    bank = make_bank(j106, j60)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(bank)
    print(f"wrote {a.out}: {len(j106)} Juno-106 + {len(j60)} Juno-60 patches, {len(bank)} bytes")
    if a.flash:
        flash(a.out)


if __name__ == "__main__":
    main()
