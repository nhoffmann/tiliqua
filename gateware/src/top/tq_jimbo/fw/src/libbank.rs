//! LIB bank (TQ-Jimbo, step 4b): presets designed off the device as TOML files
//! (`tq-jimbo/presets/` in the top-level repo), packed by `tools/jimbo_presets.py
//! install` and written to SPI flash at [`FLASH_OFFSET`], outside every bitstream
//! slot and the TQ-106 factory bank (0xF00000). Read in place through the
//! memory-mapped flash; shown read-only as the groups LIB A / LIB B (A1..H8 each,
//! up to 128 patches). Reinstalling replaces the whole bank; USER slots are
//! untouched.
//!
//! Format (version 1, little-endian):
//!
//! | Offset | Size | Field |
//! |---|---|---|
//! | 0  | 8 | magic `JIMBOBNK` |
//! | 8  | 1 | version (1) |
//! | 9  | 1 | patch count (1..128) |
//! | 10 | 1 | fields per record (`fields.rs` order; fewer / more than the firmware knows is fine) |
//! | 11 | 1 | record length = 24 + 2 x fields |
//! | 12 | 4 | CRC-32 (zlib) of all records |
//! | 16 | .. | records |
//!
//! Record: name, ASCII, NUL-padded (24 bytes, at least one NUL), then one `u16`
//! per field. Fields the firmware doesn't know are ignored, missing ones load as
//! defaults; out-of-range integers are clamped, unknown enum positions keep the
//! default.

use portable_atomic::{AtomicU8, AtomicUsize, Ordering};

use crate::options::Opts;
use crate::preset;

/// Flash offset (the TQ-106 factory bank sits at 0xF00000).
pub const FLASH_OFFSET: usize = 0xF1_0000;
/// Space reserved for the bank (one erase block).
pub const MAX_SIZE: usize = 0x1_0000;

pub const MAGIC: &[u8; 8] = b"JIMBOBNK";
pub const VERSION: u8 = 1;
pub const HEADER_LEN: usize = 16;
pub const NAME_LEN: usize = 24;
pub const MAX_PATCHES: usize = 128;
/// Record length must fit the header byte: (255 - 24) / 2.
pub const MAX_FIELDS: usize = 115;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// No bank (erased flash or other data): not an error for the user.
    Missing,
    Version(u8),
    Layout,
    Size,
    Crc,
    Record(usize),
}

/// A patch of the bank: name and raw field values (`u16` LE each).
#[derive(Clone, Copy)]
pub struct Patch {
    pub name: &'static str,
    values: &'static [u8],
}

impl Patch {
    pub fn n_fields(&self) -> usize {
        self.values.len() / 2
    }

    pub fn field(&self, i: usize) -> Option<u16> {
        let b = self.values.get(2 * i..2 * i + 2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }
}

/// A validated bank (a view into its bytes, no copy).
#[derive(Clone, Copy)]
pub struct Bank {
    bytes: &'static [u8],
    count: u8,
    fields: u8,
}

/// CRC-32 (IEEE, as zlib / Python `zlib.crc32`), bitwise: no table in RAM.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn name_of(rec: &[u8]) -> Option<&str> {
    let raw = &rec[..NAME_LEN];
    let len = raw.iter().position(|&c| c == 0)?;          // at least one NUL
    let name = &raw[..len];
    let ok = !name.is_empty() && name.iter().all(|&c| (0x20..0x7F).contains(&c))
             && raw[len..].iter().all(|&c| c == 0);
    if ok { core::str::from_utf8(name).ok() } else { None }
}

impl Bank {
    /// Validate a bank image (magic, version, layout, CRC, every name).
    pub fn parse(bytes: &'static [u8]) -> Result<Bank, Error> {
        if bytes.len() < HEADER_LEN || &bytes[..8] != MAGIC {
            return Err(Error::Missing);
        }
        if bytes[8] != VERSION {
            return Err(Error::Version(bytes[8]));
        }
        let (count, fields, rec_len) = (bytes[9], bytes[10], usize::from(bytes[11]));
        if count == 0 || usize::from(count) > MAX_PATCHES || usize::from(fields) > MAX_FIELDS
            || rec_len != NAME_LEN + 2 * usize::from(fields) {
            return Err(Error::Layout);
        }
        let end = HEADER_LEN + usize::from(count) * rec_len;
        if end > bytes.len() || end > MAX_SIZE {
            return Err(Error::Size);
        }
        let crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if crc32(&bytes[HEADER_LEN..end]) != crc {
            return Err(Error::Crc);
        }
        for (i, rec) in bytes[HEADER_LEN..end].chunks_exact(rec_len).enumerate() {
            if name_of(rec).is_none() {
                return Err(Error::Record(i));
            }
        }
        Ok(Bank { bytes: &bytes[..end], count, fields })
    }

    pub fn count(&self) -> usize {
        usize::from(self.count)
    }

    pub fn fields(&self) -> usize {
        usize::from(self.fields)
    }

    /// Patch `i` (0..count).
    pub fn patch(&self, i: usize) -> Option<Patch> {
        if i >= self.count() {
            return None;
        }
        let rec_len = NAME_LEN + 2 * self.fields();
        let rec: &'static [u8] = &self.bytes[HEADER_LEN + i * rec_len..][..rec_len];
        Some(Patch { name: name_of(rec).unwrap_or(""), values: &rec[NAME_LEN..] })
    }
}

/// Load a LIB patch into the patch options of `o`: defaults, then every field
/// the record has and the firmware knows.
pub fn apply(o: &mut Opts, p: &Patch) {
    preset::reset(o);
    preset::visit_fields_mut(o, |i, f| {
        if let Some(v) = p.field(i) {
            f.set_raw(v);
        }
    });
}

// The installed bank. Set once at boot (or by tests); read from the main loop.
static BASE: AtomicUsize = AtomicUsize::new(0);
static LEN: AtomicUsize = AtomicUsize::new(0);
static COUNT: AtomicU8 = AtomicU8::new(0);
static FIELDS: AtomicU8 = AtomicU8::new(0);

/// Validate `bytes` and make it the active bank. On error, no bank is active.
pub fn install(bytes: &'static [u8]) -> Result<Bank, Error> {
    let r = Bank::parse(bytes);
    let (base, len, count, fields) = match &r {
        Ok(b) => (b.bytes.as_ptr() as usize, b.bytes.len(), b.count, b.fields),
        Err(_) => (0, 0, 0, 0),
    };
    BASE.store(base, Ordering::SeqCst);
    LEN.store(len, Ordering::SeqCst);
    COUNT.store(count, Ordering::SeqCst);
    FIELDS.store(fields, Ordering::SeqCst);
    r
}

/// Remove the active bank (tests).
pub fn uninstall() {
    BASE.store(0, Ordering::SeqCst);
    LEN.store(0, Ordering::SeqCst);
    COUNT.store(0, Ordering::SeqCst);
    FIELDS.store(0, Ordering::SeqCst);
}

/// The active bank, if any.
pub fn get() -> Option<Bank> {
    let base = BASE.load(Ordering::SeqCst);
    if base == 0 {
        return None;
    }
    let len = LEN.load(Ordering::SeqCst);
    // SAFETY: set by `install` from a validated `&'static [u8]` of this length.
    let bytes: &'static [u8] = unsafe { core::slice::from_raw_parts(base as *const u8, len) };
    Some(Bank { bytes, count: COUNT.load(Ordering::SeqCst), fields: FIELDS.load(Ordering::SeqCst) })
}

/// Length of the `pull` line: `pull: NN` + ` xxxx` per field.
pub const PULL_LINE: usize = 16 + 5 * preset::N_FIELDS;

/// The current sound as one log line for `pull`: `pull: <fields> <hex u16 LE ...>`
/// (written to `buf`; the main loop logs it after a WRITE).
pub fn pull_line(o: &Opts, buf: &mut heapless::String<PULL_LINE>) {
    use core::fmt::Write;
    buf.clear();
    let _ = write!(buf, "pull: {}", preset::N_FIELDS);
    preset::visit_fields(o, |_, _, _, f| {
        let _ = write!(buf, " {:04x}", f.raw());
    });
}
