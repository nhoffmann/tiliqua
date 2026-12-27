//! Performance keys, two octaves (user, 2026-12-27): what each key does
//! (gateware `perf.py`, top.py help), the key strip at the bottom of every
//! page and the CUT page key table. Key bit = note - 12 * fx-octave, 0..23:
//! 0..11 the lower octave (rates), 12..23 the upper (modifiers, effects).
//! Pure logic, host-tested (`fw_test/test_keys.rs`).

use crate::options::*;

pub const N_KEYS: usize = 24;

/// Label of each key in the CUT page table, also for the keys still to come
/// (in brackets); "" = free.
const LABEL: [&str; N_KEYS] = [
    "1 bar", "1/2T", "1/2", "1/4T", "1/4", "1/8", "1/8T", "1/16", "1/16T", "1/32", "1/32T", "1/64",
    "reverse", "", "half", "", "double", "freeze", "", "tape stop", "", "repeat", "", "(granular)",
];

/// Performance key (0..23) -> short name; `None` = not built yet / free.
pub fn key_action(k: usize) -> Option<&'static str> {
    match k {
        0..=11 | 12 | 14 | 16 | 17 | 19 | 21 => Some(LABEL[k]),
        _ => None,
    }
}

/// Label of a key in the CUT page table.
pub fn key_label(k: usize) -> &'static str {
    LABEL[k % N_KEYS]
}

/// The key strip: acting keys, latched ones in brackets, e.g. `1/16  [reverse]`;
/// cut with ` ..` so that the whole strip stays within `max` characters.
/// Empty when no key acts.
pub fn key_strip(keys: u32, latched: u32, max: usize) -> heapless::String<48> {
    let mut s: heapless::String<48> = heapless::String::new();
    for k in 0..N_KEYS {
        if keys >> k & 1 == 0 {
            continue;
        }
        let Some(name) = key_action(k) else { continue };
        let l = latched >> k & 1 != 0;
        let need = name.len() + if l { 2 } else { 0 } + if s.is_empty() { 0 } else { 2 };
        if s.len() + need > max.min(46) - 3 {      // room for " .."
            s.push_str(" ..").ok();
            break;
        }
        if !s.is_empty() {
            s.push_str("  ").ok();
        }
        if l { s.push('[').ok(); }
        s.push_str(name).ok();
        if l { s.push(']').ok(); }
    }
    s
}

pub const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

/// MIDI octave number of the lower performance octave as shown on the MIDI
/// page (`c2` -> 2, `c-1` -> -1); `None` when the keys are off.
pub fn fx_octave_number(o: &Opts) -> Option<i32> {
    let oct: &str = o.midi.fx_octave.value.into();
    oct.strip_prefix('c')?.parse().ok()
}

/// Name of performance key `k` (0..23): `C2`, `F#3` (octave numbers as on the
/// MIDI page, `c2` = notes 36..59); just the note name when the keys are off.
pub fn key_name(k: usize, o: &Opts) -> heapless::String<6> {
    use core::fmt::Write;
    let mut s = heapless::String::new();
    s.push_str(NOTE_NAMES[k % 12]).ok();
    if let Some(n) = fx_octave_number(o) {
        write!(s, "{}", n + (k / 12) as i32).ok();
    }
    s
}

/// Tempo from the beat length in samples (48 kHz), in tenths of a BPM.
pub fn bpm_x10(beat: u32) -> u32 {
    // 48000 x 600 / beat, rounded
    if beat == 0 { 0 } else { (48000 * 600 + beat / 2) / beat }
}

/// Free tempo (BPM) -> samples per quarter note.
pub fn beat_of_bpm(bpm: u16) -> i32 {
    let bpm = (bpm as i32).max(1);
    (48000 * 60 + bpm / 2) / bpm
}

/// CUT page status line: clock source and tempo in use.
pub fn status_text(clock: bool, ready: bool, beat: u32) -> heapless::String<24> {
    use core::fmt::Write;
    let mut s = heapless::String::new();
    if !ready {
        s.push_str("starting").ok();
        return s;
    }
    let t = bpm_x10(beat);
    write!(s, "{} {}.{} bpm", if clock { "midi" } else { "free" }, t / 10, t % 10).ok();
    s
}

/// What the panel shows besides the options: acting / latched keys.
#[derive(Clone, Copy, Default)]
pub struct Status {
    /// acting performance keys, held or latched (bit 0..23, see top of file)
    pub keys: u32,
    /// the latched ones among them
    pub latched: u32,
}
