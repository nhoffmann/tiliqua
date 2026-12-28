//! Presets (Phase 6, docs/PRESETS_PLAN.md): 64 USER slots A1..H8 holding the patch
//! options (VOICE, LFO, DCO, VCF, ENV, FX and, since 2026-12-28, CV IN pages;
//! PERF / CV OUT / MISC / HELP are system settings and stay in the upstream
//! option save).
//!
//! - **Record** (`encode` / `decode`): `FORMAT`, entry count, then per patch option
//!   `key u32 LE, len u8, postcard(value)`.
//!   Unknown keys are skipped and missing options load as defaults, so options
//!   can be added / removed without invalidating stored presets.
//! - **Store** (`PresetStore`): own `sequential_storage` map in the option storage
//!   window behind the upstream system part (`split_window`), so wiping the system
//!   settings keeps the presets. Keys: slot 0..63, `KEY_EDIT` = edit buffer.
//! - **LIB groups** (`libbank.rs`): presets designed off the device, installed into
//!   flash by `tools/jimbo_presets.py`, read-only; see the location layout below.
//! - **Edit buffer**: current patch + active location, saved automatically
//!   `AUTOSAVE_MS` after the last edit and restored at boot.
//! - **Control** (`PresetCtl`): load on group / bank / patch change, two-press
//!   write (USER only), init,
//!   edited marker. Pure logic; flash IO and option updates happen in `main.rs`.

use core::fmt::Write as _;
use heapless::String;
use opts::{OptionPage, OptionString, OptionTrait};
use strum::IntoEnumIterator;

use crate::fields::PatchField;
use crate::options::{AdsrOpts, Bank, CvInOpts, DcoOpts, EffectOpts, Group, LfoOpts, Opts, PatchNum, VcfOpts, VoiceOpts};

pub const FORMAT: u8 = 1;
/// Max record size (header + entries). Today's 32 patch options need ~230 B.
pub const BLOB_MAX: usize = 512;
const ENTRY_MAX: usize = 16;

/// Size of the upstream system-options part at the start of the window (the
/// former whole window, so existing system settings stay where they are).
pub const SYSTEM_SIZE: u32 = 0x2000;

pub const KEY_EDIT: u32 = 0x100;
const STATE_LEN: usize = 7;
const NO_SLOT: Loc = 0xFFFF;

/// Write stays armed this long (or until leaving the PRESET page).
pub const ARM_TIMEOUT_MS: u32 = 15_000;
/// Edit buffer is saved this long after the last change.
pub const AUTOSAVE_MS: u32 = 2_000;

// --- patch options --------------------------------------------------------

macro_rules! patch_pages {
    ($o:expr, $method:ident) => {
        [$o.voice.$method(), $o.lfo.$method(), $o.dco.$method(),
         $o.vcf.$method(), $o.adsr.$method(), $o.effect.$method(), $o.cv_in.$method()]
    };
}

// Every patch option, explicitly, per page: the record stores `value` directly.
// (The upstream `OptionTrait::encode` skips values equal to `init`, and `decode`
// moves `init` to the loaded value, so after a load it would drop options.)
// `test_preset.rs` checks that this list covers all options of the patch pages.
macro_rules! patch_layout {
    ($m:ident) => {
        $m!(voice: VoiceOpts [assign, porta, detune, variance, bend, bend_vcf, wheel, wheel_vcf]);
        $m!(lfo: LfoOpts [rate, delay, mode]);
        $m!(dco: DcoOpts [range, lfo, pw, pwm_mode, pulse, saw, sub, noise]);
        $m!(vcf: VcfOpts [hpf, cutoff, reso, env_pol, env_amt, lfo, kbd_track]);
        $m!(adsr: AdsrOpts [vca_mode, attack, decay, sustain, release]);
        $m!(effect: EffectOpts [chorus, level, drive]);
        $m!(cv_in: CvInOpts [in0, amt0, in1, amt1, in2, amt2, in3, amt3]);
    };
}

/// Number of patch fields (`fields.rs`).
pub const N_FIELDS: usize = 42;

/// Every patch option in field order (`fields.rs`): `f(index, page, option, field)`.
pub fn visit_fields(o: &Opts, mut f: impl FnMut(usize, &'static str, &dyn OptionTrait, &dyn PatchField)) {
    let mut i = 0;
    macro_rules! page {
        ($p:ident: $t:ident [$($fl:ident),*]) => {
            $( f(i, stringify!($p), &o.$p.$fl, &o.$p.$fl); i += 1; )*
        };
    }
    patch_layout!(page);
    let _ = i;
}

/// Mutable version of [`visit_fields`]: `f(index, field)`.
pub fn visit_fields_mut(o: &mut Opts, mut f: impl FnMut(usize, &mut dyn PatchField)) {
    let mut i = 0;
    macro_rules! page {
        ($p:ident: $t:ident [$($fl:ident),*]) => { $( f(i, &mut o.$p.$fl); i += 1; )* };
    }
    patch_layout!(page);
    let _ = i;
}

/// The options of the patch pages (for checks; the record uses `patch_layout`).
pub fn patch_options(o: &Opts) -> impl Iterator<Item = &dyn OptionTrait> {
    patch_pages!(o, options).into_iter().flatten()
}

/// Reset all patch options to their defaults (values only; uses the small
/// per-page defaults, no `Opts` temporary: data + stacks share 16 KiB).
pub fn reset(o: &mut Opts) {
    macro_rules! page {
        ($p:ident: $t:ident [$($f:ident),*]) => {{
            let d = $t::default();
            $( o.$p.$f.value = d.$f.value; )*
        }};
    }
    patch_layout!(page);
}

/// Copy the patch option values of `src` into `dst` (other pages untouched).
pub fn copy_patch(dst: &mut Opts, src: &Opts) {
    macro_rules! page {
        ($p:ident: $t:ident [$($f:ident),*]) => { $( dst.$p.$f.value = src.$p.$f.value; )* };
    }
    patch_layout!(page);
}

/// Encode the patch options into `buf` (all of them, defaults included).
/// Returns the record length, or `None` if it does not fit.
pub fn encode(o: &Opts, buf: &mut [u8]) -> Option<usize> {
    if buf.len() < 2 {
        return None;
    }
    buf[0] = FORMAT;
    let mut n: u8 = 0;
    let mut pos = 2;
    macro_rules! put {
        ($opt:expr) => {{
            let mut e = [0u8; ENTRY_MAX];
            let len = postcard::to_slice(&$opt.value, &mut e).ok()?.len();
            let end = pos + 5 + len;
            if end > buf.len() {
                return None;
            }
            buf[pos..pos + 4].copy_from_slice(&$opt.key().value().to_le_bytes());
            buf[pos + 4] = len as u8;
            buf[pos + 5..end].copy_from_slice(&e[..len]);
            pos = end;
            n += 1;
        }};
    }
    macro_rules! page {
        ($p:ident: $t:ident [$($f:ident),*]) => { $( put!(o.$p.$f); )* };
    }
    patch_layout!(page);
    buf[1] = n;
    Some(pos)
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

/// Load a record into the patch options: defaults first, then every known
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
        patch_layout!(page);
    })
}

/// FNV-1a over the record: identifies the current sound (edited marker,
/// autosave).
pub fn hash(blob: &[u8]) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for b in blob {
        h ^= *b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

pub fn patch_hash(o: &Opts) -> u32 {
    let mut buf = [0u8; BLOB_MAX];
    encode(o, &mut buf).map(|n| hash(&buf[..n])).unwrap_or(0)
}

// --- locations ------------------------------------------------------------
//
// A location is `group * 64 + bank * 8 + patch` (`Loc`):
//   0..63    USER A1..H8 (flash, store key = location)
//   64..127  LIB A, A11..A88 (LIB bank patches 0..63, read-only, libbank.rs)
//   128..191 LIB B, B11..B88 (LIB bank patches 64..127)
// LIB locations past the bank's patch count are invalid. `NO_SLOT` (0xFFFF) is
// never a valid location.

pub type Loc = u16;

pub const GROUP_SIZE: Loc = 64;
pub const USER_SLOTS: Loc = GROUP_SIZE;
pub const N_LOCATIONS: Loc = 3 * GROUP_SIZE;
const LIB_START: Loc = GROUP_SIZE;

/// The LIB patch at `loc` (`None` for USER / invalid locations, and for every
/// LIB location while no LIB bank is installed, `libbank.rs`).
pub fn lib(loc: Loc) -> Option<crate::libbank::Patch> {
    if !(LIB_START..N_LOCATIONS).contains(&loc) {
        return None;
    }
    crate::libbank::get()?.patch((loc - LIB_START) as usize)
}

pub fn is_valid(loc: Loc) -> bool {
    is_user(loc) || lib(loc).is_some()
}

/// USER locations are the writable ones (flash).
pub fn is_user(loc: Loc) -> bool {
    loc < USER_SLOTS
}

/// The nearest valid location: past the end of the LIB bank -> its last patch;
/// no LIB bank -> the USER slot with the same bank / patch.
pub fn valid_location(loc: Loc) -> Loc {
    if is_valid(loc) || loc >= N_LOCATIONS {
        return loc;
    }
    match crate::libbank::get() {
        Some(b) if b.count() > 0 => LIB_START + (b.count() as Loc - 1),
        _ => user_location(loc),
    }
}

/// MIDI bank select (CC 0) + program change -> location:
/// 0 = USER, program 0-63 -> A1..H8; 1 = LIB, 0-127 -> LIB A11..B88.
pub fn program_location(bank: u8, program: u8) -> Option<Loc> {
    let p = Loc::from(program);
    let loc = match bank {
        0 if p < USER_SLOTS => p,
        1 => LIB_START + p,
        _ => return None,
    };
    is_valid(loc).then_some(loc)
}

/// Patch name of `loc` ("" for USER locations).
pub fn patch_name(loc: Loc) -> &'static str {
    lib(loc).map(|p| p.name).unwrap_or("")
}

pub fn selected_slot(o: &Opts) -> Loc {
    (o.preset.group.value as Loc) * GROUP_SIZE
        + (o.preset.bank.value as Loc) * 8 + o.preset.patch.value as Loc
}

pub fn set_location(o: &mut Opts, loc: Loc) {
    if !is_valid(loc) {
        return;
    }
    if let Some(g) = Group::iter().nth((loc / GROUP_SIZE) as usize) {
        o.preset.group.value = g;
    }
    if let Some(b) = Bank::iter().nth((loc % GROUP_SIZE / 8) as usize) {
        o.preset.bank.value = b;
    }
    if let Some(p) = PatchNum::iter().nth((loc % 8) as usize) {
        o.preset.patch.value = p;
    }
}

/// The USER location with the same bank / patch as `loc`.
pub fn user_location(loc: Loc) -> Loc {
    loc % GROUP_SIZE
}

/// Display name: USER `A1`..`H8`, LIB `LIB A11`..`LIB B88`.
pub fn slot_name(loc: Loc) -> String<8> {
    let mut s = String::new();
    let (bank, patch) = (loc % GROUP_SIZE / 8, loc % 8 + 1);
    if is_user(loc) {
        write!(&mut s, "{}{}", (b'A' + bank as u8) as char, patch).ok();
    } else {
        let g = if loc / GROUP_SIZE == 1 { 'A' } else { 'B' };
        write!(&mut s, "LIB {}{}{}", g, bank + 1, patch).ok();
    }
    s
}

// --- edit buffer record ---------------------------------------------------

/// Edit buffer record: `[2, active location u16 LE (0xFFFF = none), loaded hash
/// u32 LE]` + patch record. Format 1 (u8 location, 0xFF = none) is still read.
pub fn encode_edit(o: &Opts, active: Option<Loc>, snap: u32, buf: &mut [u8]) -> Option<usize> {
    if buf.len() < STATE_LEN {
        return None;
    }
    buf[0] = 2;
    buf[1..3].copy_from_slice(&active.unwrap_or(NO_SLOT).to_le_bytes());
    buf[3..STATE_LEN].copy_from_slice(&snap.to_le_bytes());
    encode(o, &mut buf[STATE_LEN..]).map(|n| STATE_LEN + n)
}

/// Restore the edit buffer into `o`. Returns `(active, loaded hash)`.
pub fn decode_edit(o: &mut Opts, rec: &[u8]) -> Option<(Option<Loc>, u32)> {
    let (loc, state) = match rec.first() {
        Some(1) if rec.len() >= 6 => (if rec[1] == 0xFF { NO_SLOT } else { Loc::from(rec[1]) }, 6),
        Some(2) if rec.len() >= STATE_LEN => (Loc::from_le_bytes([rec[1], rec[2]]), STATE_LEN),
        _ => return None,
    };
    if !decode(o, &rec[state..]) {
        return None;
    }
    let active = if is_valid(loc) { Some(loc) } else { None };
    let h = &rec[state - 4..state];
    Some((active, u32::from_le_bytes([h[0], h[1], h[2], h[3]])))
}

// --- control --------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    None,
    /// Load this slot (empty slot: default sound).
    Load(Loc),
    /// Store the current sound to this slot.
    Write(Loc),
    /// Load the default sound, no active location.
    Init,
    /// Select this location without loading it: a cancelled write shows the
    /// active location again; arming a write on a LIB patch moves the
    /// target to the USER slot with the same bank / patch.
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
                    self.armed_at = Some(now);  // LIB patches are read-only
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
            // cancelled: show the active location again (the target may have
            // moved, also by arming on a LIB patch)
            if let Some(a) = self.active {
                if sel != a {
                    self.last_sel = a;
                    return Action::Show(a);
                }
            }
            self.last_sel = sel;
            return Action::None;
        }
        if sel != self.last_sel {
            self.last_sel = sel;
            return Action::Load(sel);
        }
        Action::None
    }

    /// A sound was loaded / written / initialised (`hash` = its patch hash).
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
                write!(&mut s, "write: USER?").ok();
            }
            return s;
        }
        match self.active {
            Some(a) => { write!(&mut s, "{}", slot_name(a)).ok(); }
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
