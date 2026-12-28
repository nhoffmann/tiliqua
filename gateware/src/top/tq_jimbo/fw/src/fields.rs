//! Patch fields by index (TQ-Jimbo presets designed off the device, step 4b).
//!
//! Every patch option (`preset::patch_layout`, page by page) gets a fixed field
//! index; its value is exchanged as a raw `u16`: the integer value for knobs
//! (0..32768 etc.), the position in the enum for switches. Used by
//! - the LIB bank (`libbank.rs`): records are `u16` per field in this order;
//! - `pull`: the firmware logs the current sound in this order on WRITE;
//! - `fw_test/lib_layout.json`: generated from here by a host test, read by
//!   `tools/jimbo_presets.py`, so the host tool and the firmware can't drift.
//!
//! **The order is append-only**: a new patch option goes to the end of
//! `patch_layout` (or a bank written earlier would load wrong values). The host
//! test pins the layout file.

use opts::{EnumOption, IntOption, IntOptionParams};
use strum::IntoEnumIterator;

/// Raw access to one patch option.
pub trait PatchField {
    /// Raw value (integer value, or enum position).
    fn raw(&self) -> u16;
    /// Set from a raw value; out-of-range values are clamped (integers) or
    /// ignored (enums). Returns false if ignored.
    fn set_raw(&mut self, v: u16) -> bool;
    /// `None` for integers; enum value names in order.
    fn enum_name(&self, i: usize) -> Option<&'static str>;
    /// Integer range and step (`(0, n - 1, 1)` for enums).
    fn range(&self) -> (u16, u16, u16);
    /// Raw 0..max stands for -1..1 (raw = value - min; CV IN amounts).
    fn bipolar(&self) -> bool {
        false
    }
}

/// Integer option values a patch field can hold.
pub trait RawInt: Copy {
    fn to_i32(self) -> i32;
    fn from_i32(v: i32) -> Self;
}
impl RawInt for u16 {
    fn to_i32(self) -> i32 { i32::from(self) }
    fn from_i32(v: i32) -> Self { v as u16 }
}
impl RawInt for i16 {
    fn to_i32(self) -> i32 { i32::from(self) }
    fn from_i32(v: i32) -> Self { v as i16 }
}

fn offset<P: IntOptionParams>() -> i32 where P::Value: RawInt {
    P::MIN.to_i32().min(0)
}

/// Integers: raw = value for unsigned ranges; a signed range (CV IN amounts,
/// -16384..16384) is shifted to start at 0 (raw = value - min).
impl<P: IntOptionParams> PatchField for IntOption<P> where P::Value: RawInt {
    fn raw(&self) -> u16 {
        (self.value.to_i32() - offset::<P>()) as u16
    }
    fn set_raw(&mut self, v: u16) -> bool {
        let v = i32::from(v) + offset::<P>();
        self.value = P::Value::from_i32(v.clamp(P::MIN.to_i32(), P::MAX.to_i32()));
        true
    }
    fn enum_name(&self, _i: usize) -> Option<&'static str> {
        None
    }
    fn range(&self) -> (u16, u16, u16) {
        let o = offset::<P>();
        ((P::MIN.to_i32() - o) as u16, (P::MAX.to_i32() - o) as u16, P::STEP.to_i32() as u16)
    }
    fn bipolar(&self) -> bool {
        P::MIN.to_i32() < 0
    }
}

impl<E> PatchField for EnumOption<E>
where E: Copy + IntoEnumIterator + Default + PartialEq + Into<&'static str> {
    fn raw(&self) -> u16 {
        E::iter().position(|e| e == self.value).unwrap_or(0) as u16
    }
    fn set_raw(&mut self, v: u16) -> bool {
        match E::iter().nth(usize::from(v)) {
            Some(e) => { self.value = e; true }
            None => false,
        }
    }
    fn enum_name(&self, i: usize) -> Option<&'static str> {
        E::iter().nth(i).map(|e| e.into())
    }
    fn range(&self) -> (u16, u16, u16) {
        (0, (E::iter().count() as u16).saturating_sub(1), 1)
    }
}

/// Menu section name of a `patch_layout` page (TOML table names).
pub fn section(page: &str) -> &'static str {
    match page {
        "voice" => "voice",
        "lfo" => "lfo",
        "dco" => "dco",
        "vcf" => "vcf",
        "adsr" => "env",
        "effect" => "fx",
        "cv_in" => "cv_in",
        _ => "?",
    }
}

/// MIDI CC per field (`None`: no CC), in field order: the CC map (`main.rs`
/// `build_cc_mapper`), `docs` and `tools/jimbo_presets.py send` all use this.
pub const FIELD_CC: [Option<u8>; crate::preset::N_FIELDS] = [
    // voice: assign, porta, detune, variance, bend, bend-vcf, wheel, wheel-vcf
    Some(14), Some(5), Some(94), Some(9), Some(42), Some(43), Some(44), Some(45),
    // lfo: rate, delay, mode
    Some(24), Some(25), Some(46),
    // dco: range, lfo, pw, pwm-mode, pulse, saw, sub, noise
    Some(15), Some(22), Some(19), Some(16), Some(18), Some(17), Some(20), Some(21),
    // vcf: hpf, cutoff, reso, env-pol, env-amt, lfo, kbd-track
    Some(36), Some(26), Some(23), Some(28), Some(27), Some(34), Some(29),
    // env: vca-mode, attack, decay, sustain, release
    Some(35), Some(30), Some(31), Some(32), Some(33),
    // fx: chorus, level, drive
    Some(41), Some(7), Some(40),
    // cv in: in0, amt0 .. in3, amt3 (routing: no CC)
    None, None, None, None, None, None, None, None,
];
