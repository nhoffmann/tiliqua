//! Tests for `fw/src/preset.rs`: record codec, flash store on a RAM NOR flash,
//! and the preset control state machine.

use embedded_storage::nor_flash::{
    ErrorType, MultiwriteNorFlash, NorFlash, NorFlashError, NorFlashErrorKind, ReadNorFlash,
};
use opts::{OptionPage, Options, OptionTrait};

use crate::options::*;
use crate::preset::*;


// --- RAM NOR flash ----------------------------------------------------------

const SECTOR: usize = 4096;

/// NOR semantics: erase sets 0xFF, writes can only clear bits.
struct RamFlash {
    mem: Vec<u8>,
    erases: usize,
}

impl RamFlash {
    fn new(sectors: usize) -> Self {
        Self { mem: vec![0xFF; sectors * SECTOR], erases: 0 }
    }
}

#[derive(Debug)]
struct FlashErr;

impl NorFlashError for FlashErr {
    fn kind(&self) -> NorFlashErrorKind {
        NorFlashErrorKind::OutOfBounds
    }
}

impl ErrorType for RamFlash {
    type Error = FlashErr;
}

impl ReadNorFlash for RamFlash {
    const READ_SIZE: usize = 1;
    fn read(&mut self, offset: u32, bytes: &mut [u8]) -> Result<(), FlashErr> {
        let o = offset as usize;
        bytes.copy_from_slice(self.mem.get(o..o + bytes.len()).ok_or(FlashErr)?);
        Ok(())
    }
    fn capacity(&self) -> usize {
        self.mem.len()
    }
}

impl NorFlash for RamFlash {
    const WRITE_SIZE: usize = 1;
    const ERASE_SIZE: usize = SECTOR;
    fn erase(&mut self, from: u32, to: u32) -> Result<(), FlashErr> {
        self.mem.get_mut(from as usize..to as usize).ok_or(FlashErr)?.fill(0xFF);
        self.erases += 1;
        Ok(())
    }
    fn write(&mut self, offset: u32, bytes: &[u8]) -> Result<(), FlashErr> {
        let o = offset as usize;
        let dst = self.mem.get_mut(o..o + bytes.len()).ok_or(FlashErr)?;
        for (d, s) in dst.iter_mut().zip(bytes) {
            *d &= *s;
        }
        Ok(())
    }
}

impl MultiwriteNorFlash for RamFlash {}
// --- helpers ----------------------------------------------------------------

fn record(o: &Opts) -> Vec<u8> {
    let mut buf = [0u8; BLOB_MAX];
    let n = encode(o, &mut buf).expect("record fits");
    buf[..n].to_vec()
}

/// A sound that differs from the defaults on every sound page.
fn edited(seed: usize) -> Opts {
    let mut o = Opts::default();
    for _ in 0..=seed % 5 {
        o.gate.threshold.tick_up();
    }
    o.comp.ratio.tick_up();
    for _ in 0..=seed % 7 {
        o.carrier.transpose.tick_up();
    }
    o.vocoder.shift.tick_down();
    o.mix.dry.tick_down();
    o.delay.freeze.tick_up();
    o.delay.time.tick_up();
    o
}

fn sound_pages_mut(o: &mut Opts) -> impl Iterator<Item = &mut dyn OptionTrait> {
    [o.perform.options_mut(), o.gate.options_mut(), o.comp.options_mut(),
     o.carrier.options_mut(), o.octave.options_mut(), o.vocoder.options_mut(), o.mix.options_mut(),
     o.delay.options_mut()]
        .into_iter().flatten()
}

fn values(o: &Opts) -> Vec<String> {
    sound_options(o).map(|x| x.value().as_str().to_string()).collect()
}

// --- codec ------------------------------------------------------------------

fn record_keys(r: &[u8]) -> Vec<u32> {
    let mut keys = vec![];
    let mut pos = 2;
    for _ in 0..r[1] {
        keys.push(u32::from_le_bytes(r[pos..pos + 4].try_into().unwrap()));
        pos += 5 + r[pos + 4] as usize;
    }
    assert_eq!(pos, r.len());
    keys
}

#[test]
fn record_covers_every_sound_option() {
    let o = Opts::default();
    let mut want: Vec<u32> = sound_options(&o).map(|x| x.key().value()).collect();
    let mut got = record_keys(&record(&o));
    want.sort();
    got.sort();
    assert_eq!(got, want, "sound_layout! must list every option of the sound pages");
    assert_eq!(got.len(), 63);
    // largest possible record (every value at its widest) still well inside BLOB_MAX
    assert!(record(&o).len() < BLOB_MAX * 2 / 3, "record {} B", record(&o).len());
}

#[test]
fn record_fits_with_extreme_values() {
    let mut o = Opts::default();
    for opt in sound_pages_mut(&mut o) {
        for _ in 0..3000 {
            opt.tick_up();
        }
    }
    let r = record(&o);
    assert!(r.len() < BLOB_MAX * 2 / 3, "record {} B", r.len());
}

#[test]
fn streamed_hash_equals_record_hash() {
    for seed in 0..6 {
        let o = edited(seed);
        assert_eq!(sound_hash(&o), hash(&record(&o)));
    }
    assert_ne!(sound_hash(&edited(0)), sound_hash(&Opts::default()));
}

#[test]
fn encode_refuses_a_short_buffer() {
    let o = edited(1);
    let n = record(&o).len();
    let mut buf = vec![0u8; n - 1];
    assert_eq!(encode(&o, &mut buf), None);
    let mut buf = vec![0u8; n];
    assert_eq!(encode(&o, &mut buf), Some(n));
}

#[test]
fn loaded_sound_encodes_like_the_original() {
    // upstream decode() moves `init` to the loaded value; the record must not care
    let src = edited(3);
    let mut a = Opts::default();
    decode(&mut a, &record(&src));
    assert_eq!(record(&a), record(&src));
    // and via the upstream per-option persistence path (boot from system save)
    let mut b = Opts::default();
    for (dst, s) in sound_pages_mut(&mut b).zip(sound_options(&src)) {
        let mut buf = [0u8; 16];
        if let Some(n) = s.encode(&mut buf) {
            dst.decode(&buf[..n]);
        }
    }
    assert_eq!(record(&b), record(&src));
}

#[test]
fn round_trip_restores_sound_options() {
    let src = edited(3);
    let mut dst = Opts::default();
    assert!(decode(&mut dst, &record(&src)));
    assert_eq!(values(&dst), values(&src));
    assert_eq!(sound_hash(&dst), sound_hash(&src));
}

#[test]
fn decode_resets_options_missing_from_the_record() {
    let mut dst = edited(1);
    assert!(decode(&mut dst, &record(&Opts::default())));
    assert_eq!(values(&dst), values(&Opts::default()));
}

#[test]
fn rig_pages_are_not_part_of_a_preset() {
    let mut src = Opts::default();
    src.out.level.tick_down();
    src.out.ceiling.tick_down();
    src.midi.channel.tick_up();
    src.midi.fx_octave.tick_up();
    src.misc.cc_highlight.tick_up();
    assert_eq!(record(&src), record(&Opts::default()));

    let mut dst = Opts::default();
    dst.out.level.tick_down();
    dst.midi.bend_range.tick_up();
    let (level, bend) = (dst.out.level.value(), dst.midi.bend_range.value());
    decode(&mut dst, &record(&edited(0)));
    assert_eq!(dst.out.level.value(), level, "load keeps the output level");
    assert_eq!(dst.midi.bend_range.value(), bend, "load keeps the MIDI settings");
}

#[test]
fn unknown_keys_are_skipped() {
    let src = edited(2);
    let mut r = record(&src);
    r[1] += 1;
    r.extend_from_slice(&0x1234_5678u32.to_le_bytes());
    r.extend_from_slice(&[3, 1, 2, 3]);
    let mut dst = Opts::default();
    assert!(decode(&mut dst, &r));
    assert_eq!(values(&dst), values(&src));
}

#[test]
fn bad_records_load_the_default_sound() {
    let good = record(&edited(4));
    let mut wrong_format = good.clone();
    wrong_format[0] = FORMAT + 1;
    for bad in [&good[..good.len() - 1], &wrong_format[..], &[][..]] {
        let mut dst = edited(0);
        assert!(!decode(&mut dst, bad));
        assert_eq!(values(&dst), values(&Opts::default()));
    }
}

#[test]
fn edit_buffer_round_trip() {
    let src = edited(5);
    let mut buf = [0u8; BLOB_MAX + 8];
    for active in [Some(A1), Some(B8), Some(F3), None] {
        let n = encode_edit(&src, active, 0xdead_beef, &mut buf).unwrap();
        let mut dst = Opts::default();
        assert_eq!(decode_edit(&mut dst, &buf[..n]), Some((active, 0xdead_beef)));
        assert_eq!(values(&dst), values(&src));
    }
    assert_eq!(decode_edit(&mut Opts::default(), &buf[..3]), None);
}

// --- locations --------------------------------------------------------------

const A1: Loc = 0;
const A3: Loc = 2;
const B5: Loc = 12;
const B8: Loc = 15;
const F1: Loc = 16;
const F3: Loc = 18;
const F8: Loc = 23;
const G1: Loc = 24;
const G8: Loc = 31;

#[test]
fn locations() {
    let mut o = Opts::default();
    assert_eq!(selected_slot(&o), A1);
    assert_eq!(N_LOCATIONS, 32);
    for loc in 0..N_LOCATIONS {
        assert!(is_valid(loc));
        set_location(&mut o, loc);
        assert_eq!(selected_slot(&o), loc);
        assert_eq!(is_user(loc), loc < 16);
        assert_eq!(factory_index(loc).is_some(), loc >= 16);
    }
    assert!(!is_valid(N_LOCATIONS));
    let names: Vec<String> = (0..N_LOCATIONS).map(|l| slot_name(l).to_string()).collect();
    assert_eq!(names[0], "A1");
    assert_eq!(names[7], "A8");
    assert_eq!(names[8], "B1");
    assert_eq!(names[15], "B8");
    assert_eq!(names[16], "F1");
    assert_eq!(names[23], "F8");
    assert_eq!(names[24], "G1");
    assert_eq!(names[31], "G8");
    set_location(&mut o, B5);
    assert_eq!((o.preset.bank.value(), o.preset.patch.value()),
               ("B".try_into().unwrap(), "5".try_into().unwrap()));
    assert_eq!(user_location(F3), A3);
    assert_eq!(user_location(B5), B5);
    assert_eq!(sound_name(F1), "vocoder");
    assert_eq!(sound_name(A1), "");
}

#[test]
fn program_change_locations() {
    assert_eq!(program_location(0, 0), Some(A1));
    assert_eq!(program_location(0, 15), Some(B8));
    assert_eq!(program_location(0, 16), None);
    assert_eq!(program_location(1, 0), Some(F1));
    assert_eq!(program_location(1, 7), Some(F8));
    assert_eq!(program_location(1, 8), Some(G1));
    assert_eq!(program_location(1, 15), Some(G8));
    assert_eq!(program_location(1, 16), None);
    assert_eq!(program_location(2, 0), None);
}

#[test]
fn preset_page_and_keys() {
    let o = Opts::default();
    o.validate_keys_panic_on_failure();
    assert_eq!(Opts::default().delay.time.key().value(), o.delay.time.key().value());
}

// --- factory sounds ---------------------------------------------------------

#[test]
fn factory_sounds_are_distinct_and_survive_a_round_trip() {
    let mut hashes = vec![sound_hash(&Opts::default())];
    for i in 0..crate::factory::N {
        let mut o = edited(i);
        o.out.level.tick_down();
        let level = o.out.level.value();
        crate::factory::apply(&mut o, i);
        assert_eq!(o.out.level.value(), level, "factory {i} keeps rig settings");
        let mut d = Opts::default();
        assert!(decode(&mut d, &record(&o)));
        assert_eq!(values(&d), values(&o));
        let h = sound_hash(&o);
        assert!(!hashes.contains(&h), "factory {i} duplicates another sound");
        hashes.push(h);
    }
}

#[test]
fn factory_f1_is_a_plain_vocoder_without_delay() {
    // the lab's plain-vocoder reference (vx_lab `vocoder_f1*`, user 2026-12-13)
    let mut o = Opts::default();
    crate::factory::apply(&mut o, 0);
    assert_eq!(o.delay.level.value, 0);
    assert_eq!(o.mix.dry.value, 0);
    // fuller (user, 2026-12-14): bass channel following the voice, light saturation, no dry
    assert_eq!(o.mix.bass.value, 50);
    assert_eq!(o.mix.bass_follow.value, 100);
    assert_eq!(o.mix.saturate.value, 10);
    assert_eq!(o.mix.push.value, 24);
}

#[test]
fn factory_values_are_reachable_from_the_menu() {
    // every value must be one the encoder can produce: ticking down to the
    // minimum and back up reaches it exactly (in range, on the step grid)
    for i in 0..crate::factory::N {
        let mut o = Opts::default();
        crate::factory::apply(&mut o, i);
        let want = values(&o);
        let n = sound_options(&o).count();
        for k in 0..n {
            let target = want[k].clone();
            if target.starts_with('<') {
                continue;       // PERFORM switch: toggled by a press
            }
            let mut p = Opts::default();
            crate::factory::apply(&mut p, i);
            let opt = sound_pages_mut(&mut p).nth(k).unwrap();
            for _ in 0..5000 {
                opt.tick_down();
            }
            let mut hit = opt.value().as_str() == target;
            for _ in 0..5000 {
                if hit {
                    break;
                }
                opt.tick_up();
                hit = opt.value().as_str() == target;
            }
            let name = sound_options(&o).nth(k).unwrap().name();
            assert!(hit, "factory {} ({}): {} = {} not reachable",
                    i, crate::factory::NAMES[i], name, target);
        }
    }
}

#[test]
fn factory_status_fits() {
    let c = PresetCtl::new(F1, Some(F1), 1, 1);
    for (i, name) in crate::factory::NAMES.iter().enumerate() {
        let loc = F1 + i as Loc;
        let mut c2 = PresetCtl::new(loc, Some(loc), 1, 1);
        let s = c2.status(loc, 2);
        assert_eq!(s.as_str(), format!("{} {}*", slot_name(loc), name));
        c2.loaded(Some(loc), 2);
    }
    assert_eq!(c.status(F1, 1).as_str(), "F1 vocoder");
}

// --- store ------------------------------------------------------------------

#[test]
fn store_all_slots_and_edit_buffer() {
    // the real preset window: 64 KiB option storage - 8 KiB system part
    let size = 14 * SECTOR as u32;
    let mut store = PresetStore::new(RamFlash::new(14), 0..size).unwrap();
    let mut out = [0u8; BLOB_MAX + 8];
    assert_eq!(store.load(3, &mut out), None, "empty slot");

    for slot in 0..USER_SLOTS as u32 {
        assert!(store.save(slot, &record(&edited(slot as usize))));
    }
    // rewrite a few slots and the edit buffer many times (forces garbage collection)
    for i in 0..400 {
        assert!(store.save(i % 4, &record(&edited(i as usize % 4))));
        let mut buf = [0u8; BLOB_MAX + 8];
        let n = encode_edit(&edited(i as usize), Some(5), i, &mut buf).unwrap();
        assert!(store.save(KEY_EDIT, &buf[..n]));
    }
    for slot in 0..USER_SLOTS as u32 {
        let n = store.load(slot, &mut out).expect("slot present");
        let mut o = Opts::default();
        assert!(decode(&mut o, &out[..n]));
        assert_eq!(values(&o), values(&edited(slot as usize)), "slot {slot}");
    }
    let n = store.load(KEY_EDIT, &mut out).unwrap();
    let mut o = Opts::default();
    assert_eq!(decode_edit(&mut o, &out[..n]), Some((Some(5), 399)));
}

#[test]
fn split_window_keeps_system_part_in_place() {
    assert_eq!(split_window(None), (None, None));
    assert_eq!(split_window(Some(0x1000..0x3000)), (Some(0x1000..0x3000), None));
    let (sys, pre) = split_window(Some(0xE0000..0xF0000));
    assert_eq!(sys, Some(0xE0000..0xE0000 + SYSTEM_SIZE));
    assert_eq!(pre, Some(0xE0000 + SYSTEM_SIZE..0xF0000));
}

// --- control ----------------------------------------------------------------

fn ctl() -> PresetCtl {
    PresetCtl::new(A1, Some(A1), 100, 100)
}

#[test]
fn selecting_a_location_loads_it() {
    let mut c = ctl();
    assert_eq!(c.step(0, A1, true, false, false, false), Action::None);
    assert_eq!(c.step(5, A3, true, false, false, false), Action::Load(A3));
    assert_eq!(c.step(10, A3, true, false, false, false), Action::None);
    // program change loads too (location already set by the ISR) ...
    assert_eq!(c.step(15, B5, false, false, false, true), Action::Load(B5));
    // ... also the active one again (back to the stored sound)
    assert_eq!(c.step(20, B5, false, false, false, true), Action::Load(B5));
}

#[test]
fn write_needs_two_presses_and_picks_the_target_in_between() {
    let mut c = ctl();
    assert_eq!(c.step(0, A1, true, true, false, false), Action::None);
    assert!(c.armed());
    assert_eq!(c.status(A1, 100).as_str(), "write A1?");
    assert_eq!(c.step(10, B5, true, false, false, false), Action::None);
    assert_eq!(c.status(B5, 100).as_str(), "write B5?");
    assert_eq!(c.step(20, B5, true, true, false, false), Action::Write(B5));
    assert!(!c.armed());
    c.loaded(Some(B5), 100);
    assert_eq!(c.step(30, B5, true, false, false, false), Action::None, "no reload after write");
    assert_eq!(c.status(B5, 100).as_str(), "B5");
}

#[test]
fn write_cancels_on_leaving_the_page_or_timeout() {
    for (now, on_page) in [(1000, false), (ARM_TIMEOUT_MS + 1, true)] {
        let mut c = ctl();
        c.step(0, A1, true, true, false, false);
        c.step(10, B5, true, false, false, false);
        assert_eq!(c.step(now, B5, on_page, false, false, false), Action::Show(A1));
        assert!(!c.armed());
        assert_eq!(c.step(now + 5, A1, on_page, false, false, false), Action::None);
    }
}

#[test]
fn program_change_cancels_an_armed_write() {
    let mut c = ctl();
    c.step(0, A1, true, true, false, false);
    assert_eq!(c.step(10, B5, true, false, false, true), Action::Load(B5));
    assert!(!c.armed());
}

#[test]
fn init_and_edited_marker() {
    let mut c = ctl();
    assert_eq!(c.status(A1, 100).as_str(), "A1");
    assert_eq!(c.status(A1, 101).as_str(), "A1*");
    assert_eq!(c.step(0, A1, true, false, true, false), Action::Init);
    c.loaded(None, 7);
    assert_eq!(c.status(A1, 7).as_str(), "init");
    assert_eq!(c.status(A1, 8).as_str(), "init*");
    c.loaded(Some(A3), 0);
    assert_eq!(c.status(A3, 0).as_str(), "A3");
    assert_eq!(c.status(A3, 1).as_str(), "A3*");
}

#[test]
fn autosave_after_the_last_edit() {
    let mut c = ctl();
    assert!(!c.autosave_due(0, 100), "nothing changed");
    assert!(!c.autosave_due(10, 101));
    assert!(!c.autosave_due(1000, 102), "still editing");
    assert!(!c.autosave_due(1000 + AUTOSAVE_MS - 1, 102));
    assert!(c.autosave_due(1000 + AUTOSAVE_MS, 102));
    c.autosaved(102);
    assert!(!c.autosave_due(10_000, 102));
    c.loaded(Some(A3), 102);
    assert!(c.autosave_due(20_000, 102));
}

#[test]
fn factory_locations_load_but_are_never_written() {
    let mut c = ctl();
    assert_eq!(c.step(0, F3, true, false, false, false), Action::Load(F3));
    c.loaded(Some(F3), 200);
    assert_eq!(c.status(F3, 200).as_str(), "F3 choir");
    assert_eq!(c.status(F3, 201).as_str(), "F3 choir*");
    // arming on a factory sound moves the target to USER A3 (same patch number)
    assert_eq!(c.step(10, F3, true, true, false, false), Action::Show(A3));
    assert!(c.armed());
    assert_eq!(c.step(20, A3, true, false, false, false), Action::None, "no load while armed");
    assert_eq!(c.status(A3, 201).as_str(), "write A3?");
    // picking the factory bank again while armed: write refused, stays armed
    assert_eq!(c.status(F8, 201).as_str(), "write: A/B?");
    assert_eq!(c.step(30, F8, true, true, false, false), Action::None);
    assert!(c.armed());
    assert_eq!(c.step(40, B5, true, true, false, false), Action::Write(B5));
    assert!(!c.armed());
}

#[test]
fn cancelled_write_returns_to_the_factory_sound() {
    let mut c = PresetCtl::new(F3, Some(F3), 100, 100);
    assert_eq!(c.step(0, F3, true, true, false, false), Action::Show(A3));
    assert_eq!(c.step(ARM_TIMEOUT_MS + 1, A3, true, false, false, false), Action::Show(F3));
    assert_eq!(c.step(ARM_TIMEOUT_MS + 5, F3, true, false, false, false), Action::None);
}

// --- firmware-only features (2026-12-12): carrier auto level, band masks, CC map

#[test]
fn carrier_auto_level() {
    use crate::options::{OnOff, OnOffDefaultOn};
    let mut o = Opts::default();
    let c = &mut o.carrier;
    assert_eq!(c.level_raw(), 8192, "saw alone: menu level unchanged");
    c.pulse.value = OnOff::On;
    assert_eq!(c.level_raw(), 4096, "saw + pulse: halved");
    c.sub.value = 16384;
    c.noise.value = 16384;
    assert_eq!(c.level_raw(), 8192 * 32768 / (3 * 32768), "saw + pulse + sub + noise");
    c.auto_level.value = OnOffDefaultOn::Off;
    assert_eq!(c.level_raw(), 8192, "auto off: menu level");
    c.auto_level.value = OnOffDefaultOn::On;
    c.saw.value = OnOffDefaultOn::Off;
    c.pulse.value = OnOff::Off;
    c.sub.value = 8192;
    c.noise.value = 0;
    assert_eq!(c.level_raw(), 8192, "never boosted");
    c.level.value = 32768;
    c.saw.value = OnOffDefaultOn::On;
    c.auto_level.value = OnOffDefaultOn::Off;
    assert_eq!(c.level_raw(), 32768);
}

#[test]
fn band_masks() {
    use crate::options::BandMask;
    use strum::IntoEnumIterator;
    assert_eq!(BandMask::Off.bits(), 0);
    for m in BandMask::iter() {
        assert!(m.bits() >= 0 && m.bits() <= 0xFFFF);
    }
    assert_eq!(BandMask::Lows.bits() | BandMask::Mids.bits() | BandMask::Highs.bits(), 0xFFFF);
    assert_eq!(BandMask::Lows.bits() & BandMask::Mids.bits(), 0);
    assert_eq!(BandMask::Odd.bits() ^ BandMask::Even.bits(), 0xFFFF);
    assert_eq!(BandMask::LowHalf.bits() ^ BandMask::HighHalf.bits(), 0xFFFF);
    assert_eq!(BandMask::NoLows.bits(), 0xFFFF & !BandMask::Lows.bits());
    assert_eq!(BandMask::NoHighs.bits(), 0xFFFF & !BandMask::Highs.bits());
    assert_eq!(BandMask::Third.bits().count_ones(), 6);   // bands 1, 4, 7, 10, 13, 16
}

#[test]
fn cc_map_targets() {
    use crate::options::CcTarget;
    use strum::IntoEnumIterator;
    let o = Opts::default();
    // every target but Off (and the drive's old slots, kept for the stored
    // index) is an existing option, and no two targets share one
    let mut keys = Vec::new();
    for t in CcTarget::iter() {
        match o.cc_target(t) {
            None => assert!(matches!(t, CcTarget::Off | CcTarget::Unused1 | CcTarget::Unused2
                                        | CcTarget::Unused3)),
            Some(opt) => {
                let k = opt.key().value();
                assert!(o.all().any(|x| x.key().value() == k));
                keys.push(k);
            }
        }
    }
    let n = keys.len();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), n);
    // default map: CC 7 -> out level, other slots off
    let s = o.cc_map.slots();
    assert!(s[0] == (7, CcTarget::OutLevel));
    assert!(s[1..].iter().all(|&(cc, _)| cc == 0));
}

#[test]
fn cc_map_not_in_presets() {
    // the CC map is a rig setting: not part of the preset record
    let o = Opts::default();
    let sound: Vec<u32> = sound_options(&o).map(|x| x.key().value()).collect();
    for opt in o.cc_map.options() {
        assert!(!sound.contains(&opt.key().value()));
    }
}

#[test]
fn octave_stack_registers() {
    use crate::options::OctSlot;
    let mut o = Opts::default();
    assert_eq!(o.octave.stack(), (0, 0));
    // off slots are skipped: the active ones are packed from bit 0, in slot order
    o.octave.oct2.value = OctSlot::M1;
    o.octave.oct4.value = OctSlot::P2;
    assert_eq!(o.octave.stack(), (2, (-1 & 7) | 2 << 3));
    o.octave.oct1.value = OctSlot::M3;
    o.octave.oct3.value = OctSlot::P3;
    o.octave.oct5.value = OctSlot::P1;
    let (n, p) = o.octave.stack();
    assert_eq!(n, 5);
    let field = |i: i32| { let f = (p >> (3 * i)) & 7; if f & 4 != 0 { f - 8 } else { f } };
    assert_eq!((0..5).map(field).collect::<Vec<_>>(), vec![-3, -1, 3, 2, 1]);
}
