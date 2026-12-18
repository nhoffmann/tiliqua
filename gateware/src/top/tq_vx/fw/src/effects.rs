//! PERFORM page: effects switched on / off without touching their settings.
//! [`Effects`] turns the options into the values `params.rs` writes; pure
//! logic, host-tested (`fw_test/test_effects.rs`). Also the gate meter.
//!
//! Off means: gate always open, no chop; compressor 1:1 without makeup; drive
//! dry at unity; vocoder muted with the voice passed on dry, no bass channel
//! (it plays the carrier's notes); delay takes no new input and its echoes ring
//! out; body (bass + saturation) transparent. The limiter is always on.

use crate::options::*;

/// Vocoder level register for 100 % with a carrier of constant amplitude (in2,
/// or `even-level` off) and with the per-note level table, which cuts 5.7 dB on
/// average over C3 .. B4 (`carrier.EVEN_DB`).
const VOC_BASE: i32 = 22000;
const VOC_BASE_EVEN: i32 = 42400;
const VOC_MAX: i32 = (1 << 17) - 1;
const BODY_MAX: i32 = (1 << 17) - 1;
/// Dry level while the vocoder is off and the sound has none (%).
pub const DRY_FALLBACK: u16 = 100;
/// Feedback limit while the delay is off, so every echo dies out (%).
pub const RING_OUT_MAX: u16 = 90;

/// Performance-octave keys (bit = note % 12) per effect, see `perf.py`.
const KEYS_DRIVE: i32 = 1 << 4 | 1 << 5;
const KEYS_VOCODER: i32 = 1 << 6 | 1 << 7;
const KEYS_DELAY: i32 = 1;

/// Effect a PERFORM switch stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fx { Gate, Comp, Drive, Vocoder, Delay, Body }

/// Performance-octave key (note % 12) -> what it does while held, and the
/// effect it belongs to (`perf.py`, top.py help). Free keys: `None`.
pub fn key_action(k: usize) -> Option<(&'static str, Fx)> {
    match k {
        0 => Some(("delay freeze", Fx::Delay)),
        4 => Some(("drive boost", Fx::Drive)),
        5 => Some(("bitcrush", Fx::Drive)),
        6 => Some(("vocoder freeze", Fx::Vocoder)),
        7 => Some(("vocoder only", Fx::Vocoder)),
        11 => Some(("gate chop", Fx::Gate)),
        _ => None,
    }
}

const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

/// Name of key `k` of the performance octave: `C2`, `F#2` (octave numbers as
/// on the MIDI page, `c2` = notes 36..47).
pub fn key_name(k: usize, o: &Opts) -> heapless::String<6> {
    let mut s = heapless::String::new();
    let oct: &str = o.midi.fx_octave.value.into();
    s.push_str(NOTE_NAMES[k % 12]).ok();
    s.push_str(oct.trim_start_matches('c')).ok();
    s
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Effects {
    pub gate: bool,
    pub comp: bool,
    pub drive: bool,
    pub vocoder: bool,
    pub delay: bool,
    pub body: bool,
    /// per-note level table in use (internal carrier only)
    even: bool,
}

impl Effects {
    pub fn of(o: &Opts) -> Self {
        let p = &o.perform;
        Self {
            gate: p.gate.value, comp: p.comp.value, drive: p.drive.value,
            vocoder: p.vocoder.value, delay: p.delay.value, body: p.body.value,
            even: o.carrier.even_level.value == OnOffDefaultOn::On
                && o.carrier.source.value == CarrierSource::Internal,
        }
    }

    /// Raw vocoder level (Q14): VOCODER level x MIX vocoder.
    pub fn voc_level(&self, o: &Opts) -> i32 {
        if !self.vocoder {
            return 0;
        }
        let base = if self.even { VOC_BASE_EVEN } else { VOC_BASE };
        let (a, b) = (o.vocoder.level.value as i32, o.mix.vocoder.value as i32);
        (base * a / 100 * b / 100).min(VOC_MAX)
    }

    /// Dry voice level (%).
    pub fn dry(&self, o: &Opts) -> u16 {
        match o.mix.dry.value {
            0 if !self.vocoder => DRY_FALLBACK,
            v => v,
        }
    }

    /// Raw bass channel level (Q15). The level table cuts the notes the bass is
    /// made of less than the rest; the vocoder's makeup applies here too, so the
    /// balance of the two stays.
    pub fn bass(&self, o: &Opts) -> i32 {
        if !self.body || !self.vocoder {
            return 0;
        }
        let v = o.mix.bass.value as i32 * 32768 / 100;
        let v = if self.even { v / 100 * (VOC_BASE_EVEN / (VOC_BASE / 100)) } else { v };
        v.min(BODY_MAX)
    }

    /// Delay feedback (%).
    pub fn feedback(&self, o: &Opts) -> u16 {
        let v = o.delay.feedback.value;
        if self.delay { v } else { v.min(RING_OUT_MAX) }
    }

    pub fn on(&self, fx: Fx) -> bool {
        match fx {
            Fx::Gate => self.gate, Fx::Comp => self.comp, Fx::Drive => self.drive,
            Fx::Vocoder => self.vocoder, Fx::Delay => self.delay, Fx::Body => self.body,
        }
    }

    /// Performance keys that may act: not those of effects that are off.
    pub fn key_mask(&self) -> i32 {
        let off = |on: bool, keys: i32| if on { 0 } else { keys };
        0xFFF & !(off(self.drive, KEYS_DRIVE) | off(self.vocoder, KEYS_VOCODER)
                  | off(self.delay, KEYS_DELAY))
    }
}

// --- gate meter -------------------------------------------------------------

pub const METER_MIN_DB: i32 = -90;
/// Quietest input that counts as playing (keeps the menu on screen), whatever
/// the gate threshold: a gate set to "always open" must not keep it on forever.
pub const PLAYING_MIN_DB: i32 = -60;

/// The voice is sounding: input level at or above the gate threshold (dB).
pub fn voice_present(env: u16, threshold_db: i8) -> bool {
    level_db(env) >= (threshold_db as i32).max(PLAYING_MIN_DB)
}
const PEAK_HOLD_MS: u32 = 1000;

/// Level in dBFS of a linear envelope (32768 = full scale), within 0.6 dB;
/// integer only (called from the tick).
pub fn level_db(env: u16) -> i32 {
    if env == 0 {
        return METER_MIN_DB;
    }
    let p = 15 - env.leading_zeros() as i32;
    // log2 in Q8, linear between the octaves
    let lg = (p - 15) * 256 + ((((env as i32) << 8) >> p) - 256);
    ((lg * 602 - 12800) / 25600).clamp(METER_MIN_DB, 0)
}

/// What the GATE page shows: level with peak hold, gate state.
#[derive(Clone, Copy, Default)]
pub struct Meter {
    pub level: u16,
    pub peak: u16,
    pub open: bool,
    /// held performance-octave keys (bit = note % 12), PERFORM page
    pub keys: u16,
    pub age: u32,
}

impl Meter {
    /// One reading, `dt` ms after the last one.
    pub fn update(&mut self, env: u16, open: bool, dt: u32) {
        // falls by 1/16 per reading: slower than the detector, readable
        self.level = env.max(self.level - self.level.div_ceil(16));
        self.open = open;
        self.age = self.age.saturating_add(dt);
        if env >= self.peak || self.age >= PEAK_HOLD_MS {
            self.peak = self.level;
            self.age = 0;
        }
    }
}
