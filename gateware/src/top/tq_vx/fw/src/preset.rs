//! Presets (PLAN.md phase 4 step 6): 16 USER slots A1..B8 plus 8 built-in
//! factory sounds F1..F8, holding the sound pages PERFORM, GATE, COMP, DRIVE, CARRIER,
//! VOCODER, MIX, DELAY. OUT, MIDI and MISC are rig settings and stay in
//! the upstream option save.
//!
//! Ported from TQ-106 (`tq_106/fw/src/preset.rs`), same record format and store:
//!
//! - **Record** (`encode` / `decode`): `FORMAT`, entry count, then per sound
//!   option `key u32 LE, len u8, postcard(value)`. Unknown keys are skipped and
//!   missing options load as defaults, so options can be added / removed
//!   without invalidating stored presets.
//! - **Store** (`PresetStore`): own `sequential_storage` map in the option
//!   storage window behind the upstream system part (`split_window`), so wiping
//!   the system settings keeps the presets. Keys: slot 0..15, `KEY_EDIT` = edit
//!   buffer.
//! - **Factory** (`factory.rs`): F1..F8, read-only, compiled into the firmware.
//! - **Edit buffer**: current sound + active location, saved automatically
//!   `AUTOSAVE_MS` after the last edit and restored at boot.
//! - **Control** (`PresetCtl`): load on bank / patch change, two-press write
//!   (USER only), init, edited marker. Pure logic; flash IO and option updates
//!   happen in `main.rs`.

use core::fmt::Write as _;
use opts::{OptionPage, OptionString, OptionTrait};
use strum::IntoEnumIterator;

use crate::options::{
    CarrierOpts, CompOpts, DelayOpts, DriveOpts, GateOpts, MixOpts, Opts, PatchNum, PerformOpts,
    PresetBank, VocoderOpts,
};

pub const FORMAT: u8 = 1;
/// Max record size (header + entries). Today's 63 sound options need ~390 B.
pub const BLOB_MAX: usize = 768;
const ENTRY_MAX: usize = 16;

/// Size of the upstream system-options part at the start of the window (the
/// upstream default window, so existing system settings stay where they are).
pub const SYSTEM_SIZE: u32 = 0x2000;

pub const KEY_EDIT: u32 = 0x100;
const STATE_LEN: usize = 6;
const NO_SLOT: u8 = 0xFF;

/// Write stays armed this long (or until leaving the PRESET page).
pub const ARM_TIMEOUT_MS: u32 = 15_000;
/// Edit buffer is saved this long after the last change.
pub const AUTOSAVE_MS: u32 = 2_000;

// --- sound options ----------------------------------------------------------

macro_rules! sound_pages {
    ($o:expr, $method:ident) => {
        [$o.perform.$method(), $o.gate.$method(), $o.comp.$method(), $o.drive.$method(), $o.carrier.$method(),
         $o.vocoder.$method(), $o.mix.$method(), $o.delay.$method()]
    };
}

// Every sound option, explicitly, per page: the record stores `value` directly.
// (The upstream `OptionTrait::encode` skips values equal to `init`, and `decode`
// moves `init` to the loaded value, so after a load it would drop options.)
// `test_preset.rs` checks that this list covers all options of the sound pages.
macro_rules! sound_layout {
    ($m:ident) => {
        $m!(perform: PerformOpts [gate, comp, drive, vocoder, delay, body]);
        $m!(gate: GateOpts [threshold, hold, attack, release, range, chop, chop_ms, chop_duty,
                            chop_edge, cv_ramp]);
        $m!(comp: CompOpts [threshold, ratio, attack, release, makeup]);
        $m!(drive: DriveOpts [mode, gain, bias, mix, trim, auto_trim, bits, decimate]);
        $m!(carrier: CarrierOpts [transpose, fine, spread, level, auto_level, even_level, saw, pulse,
                                  pw, sub, noise, source]);
        $m!(vocoder: VocoderOpts [level, attack, release, shift, rotate, freeze, freeze_bands,
                                  mute_bands]);
        $m!(mix: MixOpts [dry, vocoder, bass, bass_follow, saturate, push]);
        $m!(delay: DelayOpts [time, feedback, level, freeze, in1, cv_min, cv_max, ratio]);
    };
}

/// The options of the sound pages (for checks; the record uses `sound_layout`).
pub fn sound_options(o: &Opts) -> impl Iterator<Item = &dyn OptionTrait> {
    sound_pages!(o, options).into_iter().flatten()
}

/// Reset all sound options to their defaults (values only; uses the small
/// per-page defaults, no `Opts` temporary on the shared stack).
pub fn reset(o: &mut Opts) {
    macro_rules! page {
        ($p:ident: $t:ident [$($f:ident),*]) => {{
            let d = $t::default();
            $( o.$p.$f.value = d.$f.value; )*
        }};
    }
    sound_layout!(page);
}

/// Copy the sound option values of `src` into `dst` (other pages untouched).
pub fn copy_sound(dst: &mut Opts, src: &Opts) {
    macro_rules! page {
        ($p:ident: $t:ident [$($f:ident),*]) => { $( dst.$p.$f.value = src.$p.$f.value; )* };
    }
    sound_layout!(page);
}

/// Stream the record bytes of the sound options to `out` (all of them,
/// defaults included). `None` if a value does not encode.
fn emit(o: &Opts, mut out: impl FnMut(&[u8])) -> Option<()> {
    let mut n: u8 = 0;
    macro_rules! count {
        ($p:ident: $t:ident [$($f:ident),*]) => { $( let _ = &o.$p.$f; n += 1; )* };
    }
    sound_layout!(count);
    out(&[FORMAT, n]);
    macro_rules! put {
        ($opt:expr) => {{
            let mut e = [0u8; ENTRY_MAX];
            let len = postcard::to_slice(&$opt.value, &mut e).ok()?.len();
            out(&$opt.key().value().to_le_bytes());
            out(&[len as u8]);
            out(&e[..len]);
        }};
    }
    macro_rules! page {
        ($p:ident: $t:ident [$($f:ident),*]) => { $( put!(o.$p.$f); )* };
    }
    sound_layout!(page);
    Some(())
}

/// Encode the sound options into `buf`. Returns the record length, or `None`
/// if it does not fit.
pub fn encode(o: &Opts, buf: &mut [u8]) -> Option<usize> {
    let mut pos = 0;
    let mut fits = true;
    emit(o, |b| {
        if pos + b.len() <= buf.len() {
            buf[pos..pos + b.len()].copy_from_slice(b);
        } else {
            fits = false;
        }
        pos += b.len();
    })?;
    fits.then_some(pos)
}

/// Walk the entries of a record: `f(key, value bytes)`. False if the record is
/// malformed (unknown format, truncated).
fn entries(blob: &[u8], mut f: impl FnMut(u32, &[u8])) -> bool {
    if blob.len() < 2 || blob[0] != FORMAT {
        return false;
    }
    let mut pos = 2;
    for _ in 0..blob[1] {
        if pos + 5 > blob.len() {
            return false;
        }
        let key = u32::from_le_bytes([blob[pos], blob[pos + 1], blob[pos + 2], blob[pos + 3]]);
        let end = pos + 5 + blob[pos + 4] as usize;
        if end > blob.len() {
            return false;
        }
        f(key, &blob[pos + 5..end]);
        pos = end;
    }
    pos == blob.len()
}

/// Load a record into the sound options: defaults first, then every known
/// entry (unknown keys / undecodable values are skipped). A malformed record
/// loads the defaults and returns false.
pub fn decode(o: &mut Opts, blob: &[u8]) -> bool {
    reset(o);
    if !entries(blob, |_, _| ()) {
        return false;
    }
    entries(blob, |key, bytes| {
        macro_rules! get {
            ($opt:expr) => {
                if $opt.key().value() == key {
                    if let Ok(v) = postcard::from_bytes(bytes) {
                        $opt.value = v;
                    }
                    return;
                }
            };
        }
        macro_rules! page {
            ($p:ident: $t:ident [$($f:ident),*]) => { $( get!(o.$p.$f); )* };
        }
        sound_layout!(page);
    })
}

const FNV_START: u32 = 0x811c9dc5;

fn fnv(h: &mut u32, bytes: &[u8]) {
    for b in bytes {
        *h ^= *b as u32;
        *h = h.wrapping_mul(0x01000193);
    }
}

/// FNV-1a over a record: identifies a sound (edited marker, autosave).
pub fn hash(blob: &[u8]) -> u32 {
    let mut h = FNV_START;
    fnv(&mut h, blob);
    h
}

/// `hash` of the sound's record, streamed (no record buffer on the stack).
pub fn sound_hash(o: &Opts) -> u32 {
    let mut h = FNV_START;
    emit(o, |b| fnv(&mut h, b)).map(|_| h).unwrap_or(0)
}

// --- locations ------------------------------------------------------------
//
// A location is `bank * 8 + patch` (`Loc`):
//   0..15   USER A1..B8 (flash, store key = location)
//   16..23  factory F1..F8 (firmware, read-only)

pub type Loc = u8;

pub const BANK_SIZE: Loc = 8;
pub const USER_SLOTS: Loc = 2 * BANK_SIZE;
const FACTORY_START: Loc = USER_SLOTS;
pub const N_LOCATIONS: Loc = FACTORY_START + crate::factory::N as Loc;

pub fn is_valid(loc: Loc) -> bool {
    loc < N_LOCATIONS
}

/// USER locations are the writable ones (flash).
pub fn is_user(loc: Loc) -> bool {
    loc < USER_SLOTS
}

/// Factory sound index of `loc`, if it is one.
pub fn factory_index(loc: Loc) -> Option<usize> {
    (FACTORY_START..N_LOCATIONS).contains(&loc).then(|| (loc - FACTORY_START) as usize)
}

/// MIDI bank select (CC 0) + program change -> location: bank 0 = USER,
/// program 0-15 -> A1..B8; bank 1 = factory, program 0-7 -> F1..F8.
pub fn program_location(bank: u8, program: u8) -> Option<Loc> {
    match bank {
        0 if program < USER_SLOTS => Some(program),
        1 if program < N_LOCATIONS - FACTORY_START => Some(FACTORY_START + program),
        _ => None,
    }
}

/// Factory sound name of `loc` ("" for USER locations).
pub fn sound_name(loc: Loc) -> &'static str {
    factory_index(loc).map(|i| crate::factory::NAMES[i]).unwrap_or("")
}

pub fn selected_slot(o: &Opts) -> Loc {
    (o.preset.bank.value as Loc) * BANK_SIZE + o.preset.patch.value as Loc
}

pub fn set_location(o: &mut Opts, loc: Loc) {
    if !is_valid(loc) {
        return;
    }
    if let Some(b) = PresetBank::iter().nth((loc / BANK_SIZE) as usize) {
        o.preset.bank.value = b;
    }
    if let Some(p) = PatchNum::iter().nth((loc % BANK_SIZE) as usize) {
        o.preset.patch.value = p;
    }
}

/// The USER location with the same patch number as `loc` (bank A).
pub fn user_location(loc: Loc) -> Loc {
    if is_user(loc) { loc } else { loc % BANK_SIZE }
}

/// Display name: `A1`..`B8`, `F1`..`F8`.
pub fn slot_name(loc: Loc) -> heapless::String<4> {
    let mut s = heapless::String::new();
    let bank = match loc / BANK_SIZE {
        0 => 'A',
        1 => 'B',
        _ => 'F',
    };
    write!(&mut s, "{}{}", bank, loc % BANK_SIZE + 1).ok();
    s
}

// --- edit buffer record ---------------------------------------------------

/// Edit buffer record: `[1, active location (0xFF = none), loaded hash u32 LE]`
/// + sound record.
pub fn encode_edit(o: &Opts, active: Option<Loc>, snap: u32, buf: &mut [u8]) -> Option<usize> {
    if buf.len() < STATE_LEN {
        return None;
    }
    buf[0] = 1;
    buf[1] = active.unwrap_or(NO_SLOT);
    buf[2..STATE_LEN].copy_from_slice(&snap.to_le_bytes());
    encode(o, &mut buf[STATE_LEN..]).map(|n| STATE_LEN + n)
}

/// Restore the edit buffer into `o`. Returns `(active, loaded hash)`.
pub fn decode_edit(o: &mut Opts, rec: &[u8]) -> Option<(Option<Loc>, u32)> {
    if rec.len() < STATE_LEN || rec[0] != 1 {
        return None;
    }
    if !decode(o, &rec[STATE_LEN..]) {
        return None;
    }
    let active = is_valid(rec[1]).then_some(rec[1]);
    Some((active, u32::from_le_bytes([rec[2], rec[3], rec[4], rec[5]])))
}

// --- control --------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    None,
    /// Load this location (empty USER slot: default sound).
    Load(Loc),
    /// Store the current sound to this slot.
    Write(Loc),
    /// Load the default sound, no active location.
    Init,
    /// Select this location without loading it: a cancelled write shows the
    /// active location again; arming a write on a factory sound moves the
    /// target to the USER slot A with the same patch number.
    Show(Loc),
}

pub struct PresetCtl {
    /// Location of the loaded / written sound, `None` after init.
    pub active: Option<Loc>,
    /// The active slot was empty when loaded.
    pub empty: bool,
    /// Hash of the sound when loaded / written (edited marker).
    snap: u32,
    armed_at: Option<u32>,
    last_sel: Loc,
    // edit buffer autosave
    saved: (u32, Option<Loc>, u32),
    last_hash: u32,
    changed_at: u32,
}

impl PresetCtl {
    /// `sel`: the location shown at boot, `hash`: the restored sound.
    pub fn new(sel: Loc, active: Option<Loc>, snap: u32, hash: u32) -> Self {
        Self {
            active, empty: false, snap, armed_at: None, last_sel: sel,
            saved: (hash, active, snap), last_hash: hash, changed_at: 0,
        }
    }

    pub fn armed(&self) -> bool {
        self.armed_at.is_some()
    }

    /// One main-loop step. `sel`: selected location, `force`: program change
    /// (loads even while write is armed).
    pub fn step(&mut self, now: u32, sel: Loc, on_page: bool, write: bool, init: bool,
                force: bool) -> Action {
        if init {
            self.armed_at = None;
            self.last_sel = sel;
            return Action::Init;
        }
        if force {
            self.armed_at = None;
        }
        if write {
            if self.armed_at.is_some() {
                if !is_user(sel) {
                    self.armed_at = Some(now);  // factory sounds are read-only
                    return Action::None;
                }
                self.armed_at = None;
                self.last_sel = sel;
                return Action::Write(sel);
            }
            self.armed_at = Some(now);
            if !is_user(sel) {
                let target = user_location(sel);
                self.last_sel = target;
                return Action::Show(target);
            }
            return Action::None;
        }
        if let Some(t) = self.armed_at {
            if on_page && now.wrapping_sub(t) < ARM_TIMEOUT_MS {
                return Action::None;    // bank / patch pick the write target
            }
            self.armed_at = None;
            // cancelled: show the active location again
            if let Some(a) = self.active {
                if sel != a {
                    self.last_sel = a;
                    return Action::Show(a);
                }
            }
            self.last_sel = sel;
            return Action::None;
        }
        if sel != self.last_sel || force {
            self.last_sel = sel;
            return Action::Load(sel);
        }
        Action::None
    }

    /// A sound was loaded / written / initialised (`hash` = its sound hash).
    pub fn loaded(&mut self, active: Option<Loc>, hash: u32, empty: bool) {
        self.active = active;
        self.snap = hash;
        self.empty = empty;
    }

    pub fn edited(&self, hash: u32) -> bool {
        hash != self.snap
    }

    pub fn snap(&self) -> u32 {
        self.snap
    }

    pub fn status(&self, sel: Loc, hash: u32) -> OptionString {
        let mut s = OptionString::new();
        if self.armed() {
            if is_user(sel) {
                write!(&mut s, "write {}?", slot_name(sel)).ok();
            } else {
                write!(&mut s, "write: A/B?").ok();
            }
            return s;
        }
        match self.active {
            Some(a) => {
                write!(&mut s, "{}", slot_name(a)).ok();
                let name = sound_name(a);
                if !name.is_empty() {
                    write!(&mut s, " {}", name).ok();
                }
            }
            None => { write!(&mut s, "init").ok(); }
        }
        if self.edited(hash) {
            write!(&mut s, "*").ok();
        } else if self.empty {
            write!(&mut s, " empty").ok();
        }
        s
    }

    /// True when the edit buffer should be saved now (changed and idle for
    /// `AUTOSAVE_MS`).
    pub fn autosave_due(&mut self, now: u32, hash: u32) -> bool {
        if hash != self.last_hash {
            self.last_hash = hash;
            self.changed_at = now;
        }
        (hash, self.active, self.snap) != self.saved
            && now.wrapping_sub(self.changed_at) >= AUTOSAVE_MS
    }

    pub fn autosaved(&mut self, hash: u32) {
        self.saved = (hash, self.active, self.snap);
    }
}

// --- flash store ----------------------------------------------------------

pub use store::*;

mod store {
    use core::cell::RefCell;
    use embassy_embedded_hal::adapter::BlockingAsync;
    use embassy_embedded_hal::flash::partition::BlockingPartition;
    use embassy_futures::block_on;
    use embassy_sync::blocking_mutex::Mutex;
    use embassy_sync::blocking_mutex::raw::RawMutex;
    use embedded_storage::nor_flash::{MultiwriteNorFlash, NorFlash};
    use sequential_storage::cache::{Cache, Uncached};
    use sequential_storage::map::{MapConfig, MapStorage};

    use super::{BLOB_MAX, SYSTEM_SIZE};

    /// Split the option storage window into the upstream system part and the
    /// preset part. Windows not larger than `SYSTEM_SIZE` (older layout) keep
    /// everything for the system part: no presets.
    pub fn split_window(window: Option<core::ops::Range<u32>>)
        -> (Option<core::ops::Range<u32>>, Option<core::ops::Range<u32>>) {
        match window {
            Some(w) if w.end - w.start > SYSTEM_SIZE => {
                let mid = w.start + SYSTEM_SIZE;
                (Some(w.start..mid), Some(mid..w.end))
            }
            w => (w, None),
        }
    }

    pub struct PresetStore<F: NorFlash + MultiwriteNorFlash> {
        storage: MapStorage<u32, BlockingAsync<F>, Cache<Uncached, Uncached, Uncached, u32>>,
        buf: [u8; BLOB_MAX + 64],
    }

    impl<F: NorFlash + MultiwriteNorFlash> PresetStore<F> {
        pub fn new(flash: F, range: core::ops::Range<u32>) -> Option<Self> {
            let config = MapConfig::try_new(range).ok()?;
            Some(Self {
                storage: MapStorage::new(BlockingAsync::new(flash), config, Cache::new_uncached()),
                buf: [0u8; BLOB_MAX + 64],
            })
        }

        pub fn save(&mut self, key: u32, rec: &[u8]) -> bool {
            match block_on(self.storage.store_item(&mut self.buf, &key, &rec)) {
                Ok(()) => true,
                Err(e) => {
                    log::error!("preset: store {key:x} failed: {e:?}");
                    false
                }
            }
        }

        /// Copy the record for `key` into `out`, returns its length.
        pub fn load(&mut self, key: u32, out: &mut [u8]) -> Option<usize> {
            match block_on(self.storage.fetch_item::<&[u8]>(&mut self.buf, &key)) {
                Ok(Some(data)) => {
                    let n = data.len().min(out.len());
                    out[..n].copy_from_slice(&data[..n]);
                    Some(n)
                }
                Ok(None) => None,
                Err(e) => {
                    log::error!("preset: fetch {key:x} failed: {e:?}");
                    None
                }
            }
        }
    }

    impl<'a, M: RawMutex, F: NorFlash + MultiwriteNorFlash> PresetStore<BlockingPartition<'a, M, F>> {
        pub fn open_partition(flash: &'a Mutex<M, RefCell<F>>,
                              window: Option<core::ops::Range<u32>>) -> Option<Self> {
            let Some(w) = window else {
                log::warn!("preset: no preset storage region: presets disabled");
                return None;
            };
            let erase = F::ERASE_SIZE as u32;
            if !w.start.is_multiple_of(erase) || !w.end.is_multiple_of(erase) {
                log::warn!("preset: window {w:x?} not erase-aligned: presets disabled");
                return None;
            }
            let size = w.end - w.start;
            Self::new(BlockingPartition::new(flash, w.start, size), 0..size)
        }
    }
}
