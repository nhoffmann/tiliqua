# Factory bank

> **User guide:** <https://github.com/nhoffmann/tq-106/blob/main/docs/factory-bank.md>
> (download, `make-bank.sh`, checksums, tape formats, conversion, bank format). This
> file is the developer note next to the code.

TQ-106 can play the Roland Juno-106 and Juno-60 factory patches (PRESET page
groups `60 A` / `60 B` / `106 A` / `106 B`, MIDI bank select 2 / 1). The firmware
contains **no Roland data**: you make the bank yourself from recordings of
Roland's factory data cassettes and write it to the module's flash. Without a
bank only the USER group is available.

## Make and load the bank

1. Download the factory tape recordings (WAV) from
   <https://sunshine-jones.com/roland-factory-data-cassettes/>:
   "JUNO-106 Factory Patches" (bank A and B) and / or "JUNO-60 Factory Patches"
   (bank A and B). Either set is enough on its own.
2. Connect the module as for flashing (`pdm flash`), then, in `tiliqua/gateware`:

       pdm run python src/top/tq_106/factory/make_bank.py \
           --j106 "JUNO106 Bank A.wav" "JUNO106 Bank B.wav" \
           --j60 "JUNO-60 Bank A.wav" "JUNO-60 Bank B.wav" --flash

   This decodes the tapes (every block passes the tape checksum, or the tool
   stops), writes `build/tq-106-bank.bin` and writes it to flash at `0xF00000`
   with `openFPGALoader`.
3. Select the TQ-106 slot again. The serial log shows
   `bank: 128 Juno-106 + 112 Juno-60 factory patches`.

The bank lives outside every bitstream slot: reflashing TQ-106 (also with
`--erase-option-storage`) keeps it, and every slot running TQ-106 uses the same
bank. Remove it with `make_bank.py --erase`. Without `--flash` the tool only
writes the bank file.

## Files

| File | Content |
|---|---|
| `make_bank.py` | Tapes → bank (`fw/src/bank.rs` format) → flash. Converts the Juno-60 patches to the Juno-106 patch layout (`convert_j60`: slider tapers, HPF / PWM-source approximations, LFO mode). |
| `decode_tape.py` | Juno-106 tape decoder (tape format documented in the script). Run on its own, it writes `juno106_factory.txt` for inspection (not committed). |
| `decode_tape60.py` | Juno-60 tape decoder (FSK; format documented in the script; needs numpy / scipy). On its own: `juno60_factory.txt` (not committed). |

The firmware converts the patch bytes into patch options when a patch is loaded
(`fw/src/factory.rs`).

## Sources

- **Patch data:** Roland's Juno-106 and Juno-60 factory data cassettes, as WAV
  recordings from <https://sunshine-jones.com/roland-factory-data-cassettes/>.
  The tape formats were worked out from these recordings; the decoders are our
  own code.
- **Patch names** (the tapes hold none): the factory patch lists (Juno-106 patch
  sheet; Juno-60 manual / patch sheets), as listed on
  <https://www.synthmania.com/juno-106.htm> and
  <https://www.synthmania.com/juno-60.htm>; kept as name lists in the decoders.
- The Juno-60 slider order, switch bits and slider tapers were identified by
  comparing the decoded data with the Juno-60 manual's patch chart (bank A), in
  the transcription that ships with KR-106 (GPL-3.0). It was used only as a
  reference for that comparison; none of its values are used as data.
- A cross-check of the Juno-106 set against KR-106's factory file found the same
  data except A74 and A88, which differ completely there; the cassette's version
  is used. No emulator's preset files are used as data.
- The patches are Roland's factory programming. They are not part of this
  project and not covered by its licence; the bank you generate is for your own
  use with the instrument.
