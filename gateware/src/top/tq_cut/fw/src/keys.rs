//! Performance octave: what each key does (gateware `perf.py`, top.py help),
//! the key strip at the bottom of every page and the CUT page key table.
//! Pure logic, host-tested (`fw_test/test_keys.rs`).

use crate::options::*;

/// Performance-octave key (note % 12) -> short name; `None` = not built yet.
/// Fixed layout (user, 2026-12-26).
pub fn key_action(k: usize) -> Option<&'static str> {
    match k {
        0 => Some("1/4"),
        1 => Some("1/8"),
        2 => Some("1/16"),
        3 => Some("1/32"),
        4 => Some("reverse"),
        5 => Some("half"),
        7 => Some("double"),
        _ => None,
    }
}

/// Label of a key in the CUT page table, also for the keys still to come.
pub fn key_label(k: usize) -> &'static str {
    const LABEL: [&str; 12] = ["1/4", "1/8", "1/16", "1/32", "reverse", "half",
                               "(freeze)", "double", "(tape stop)", "(repeat)", "(granular)", ""];
    LABEL[k % 12]
}

/// The key strip: acting keys, latched ones in brackets, e.g. `1/16  [reverse]`;
/// cut with `..` beyond `max` characters. Empty when no key acts.
pub fn key_strip(keys: u16, latched: u16, max: usize) -> heapless::String<48> {
    let mut s: heapless::String<48> = heapless::String::new();
    for k in 0..12 {
        if keys >> k & 1 == 0 {
            continue;
        }
        let Some(name) = key_action(k) else { continue };
        let l = latched >> k & 1 != 0;
        let need = name.len() + if l { 2 } else { 0 } + if s.is_empty() { 0 } else { 2 };
        if s.len() + need > max.min(46) {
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

/// Name of key `k` of the performance octave: `C2`, `F#2` (octave numbers as
/// on the MIDI page, `c2` = notes 36..47).
pub fn key_name(k: usize, o: &Opts) -> heapless::String<6> {
    let mut s = heapless::String::new();
    let oct: &str = o.midi.fx_octave.value.into();
    s.push_str(NOTE_NAMES[k % 12]).ok();
    s.push_str(oct.trim_start_matches('c')).ok();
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
    /// acting performance-octave keys, held or latched (bit = note % 12)
    pub keys: u16,
    /// the latched ones among them
    pub latched: u16,
}
