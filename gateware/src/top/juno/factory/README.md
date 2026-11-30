# Factory presets

Read-only preset groups built into the firmware (the USER group lives in flash).

| File | Content |
|---|---|
| `juno106_factory.txt` | The 128 Roland Juno-106 factory patches A11–B88: location, the 18 Juno-106 patch bytes (16 sliders, switch bytes 1 and 2, SysEx layout), name. |
| `decode_tape.py` | Decodes the factory data cassette recordings into `juno106_factory.txt` (tape format documented in the script). |
| `gen_factory.py` | Turns `juno106_factory.txt` into `../fw/src/factory_data.rs` (checked in, so the firmware build doesn't need Python for it). |

## Sources

- **Patch data:** Roland's Juno-106 factory data cassette, as WAV recordings
  ("JUNO-106 Factory Patches Bank A and B") from
  <https://sunshine-jones.com/roland-factory-data-cassettes/> (downloaded
  2026-11-30; the WAVs are not in the repo). Decoded with `decode_tape.py`; both
  banks pass the tape checksum.
- **Patch names:** the factory patch list (Juno-106 patch sheet), as listed on
  <https://www.synthmania.com/juno-106.htm>. The cassette holds no names.
- The patches are Roland's factory programming, included for compatibility with
  the original instrument. They are not covered by this project's licence.

No other emulator's preset files are used. A cross-check against another
widely shared factory set found the same data except A74 and A88, which differ
completely there; the cassette's version is used.

## Regenerate

    python3 decode_tape.py "JUNO106 Bank A.wav" "JUNO106 Bank B.wav"
    python3 gen_factory.py

The firmware converts the patch bytes into patch options at load time
(`fw/src/factory.rs`).
