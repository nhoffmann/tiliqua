# Factory presets

Read-only preset groups built into the firmware (the USER group lives in flash).

| File | Content |
|---|---|
| `juno106_factory.txt` | The 128 Roland Juno-106 factory patches A11–B88: location, the 18 Juno-106 patch bytes (16 sliders, switch bytes 1 and 2, SysEx layout), name. |
| `juno60_factory.txt` | The 112 Roland Juno-60 factory patches, banks A and B (11–78): location, 16 slider bytes (0–255, tape order), switch word, name. |
| `decode_tape.py` | Decodes the Juno-106 factory data cassette recordings into `juno106_factory.txt` (tape format documented in the script). |
| `decode_tape60.py` | Decodes the Juno-60 factory data cassette recordings into `juno60_factory.txt` (FSK tape format documented in the script; needs numpy / scipy). |
| `gen_factory.py` | Turns both files into `../fw/src/factory_data.rs` (checked in, so the firmware build doesn't need Python for it). Juno-60 patches are converted to the Juno-106 patch layout there (slider tapers, HPF / PWM-source approximations: see `read_j60`). |

## Sources

- **Patch data:** Roland's Juno-106 and Juno-60 factory data cassettes, as WAV
  recordings ("JUNO-106 Factory Patches Bank A and B", "JUNO-60 Factory
  Patches") from <https://sunshine-jones.com/roland-factory-data-cassettes/>
  (downloaded 2026-11-30; the WAVs are not in the repo). Decoded with
  `decode_tape.py` / `decode_tape60.py`; every bank / record passes the tape
  checksum.
- **Patch names:** the factory patch lists (Juno-106 patch sheet; Juno-60
  manual / patch sheets), as listed on <https://www.synthmania.com/juno-106.htm>
  and <https://www.synthmania.com/juno-60.htm>. The cassettes hold no names.
- The Juno-60 slider order, switch bits and slider tapers were identified by
  comparing the decoded data with the Juno-60 manual's patch chart (bank A), in
  the transcription that ships with KR-106 (GPL-3.0). It was used only as a
  reference for that comparison; none of its values are used as data.
- The patches are Roland's factory programming, included for compatibility with
  the original instrument. They are not covered by this project's licence.

No emulator's preset files are used as data. A cross-check of the Juno-106 set
against KR-106's factory file found the same data except A74 and A88, which
differ completely there; the cassette's version is used.

## Regenerate

    python3 decode_tape.py "JUNO106 Bank A.wav" "JUNO106 Bank B.wav"
    pdm run python decode_tape60.py "JUNO-60 Bank A.wav" "JUNO-60 Bank B.wav"
    python3 gen_factory.py

The firmware converts the patch bytes into patch options at load time
(`fw/src/factory.rs`).
