//! Performance keys (two octaves): names, key strip, tempo conversions.

use crate::keys::*;
use crate::options::Opts;

#[test]
fn built_keys_match_the_gateware_layout() {
    // perf.py: lower octave rates, upper C reverse, D half, E double, F freeze,
    // G tape stop, A beat repeat, B smear; the black keys free
    let built: Vec<usize> = (0..N_KEYS).filter(|&k| key_action(k).is_some()).collect();
    let mut want: Vec<usize> = (0..12).collect();
    want.extend([12, 14, 16, 17, 19, 21, 23]);
    assert_eq!(built, want);
    assert_eq!(key_action(4), Some("1/4"));
    assert_eq!(key_action(1), Some("1/2T"));
    assert_eq!(key_action(14), Some("half"));
    assert_eq!(key_label(17), "freeze");
    assert_eq!(key_label(23), "smear");
    assert_eq!(key_action(23), Some("smear"));
    assert_eq!(key_action(22), None);
}

#[test]
fn strip_lists_acting_keys_latched_in_brackets() {
    // G (1/16), upper C (reverse, latched), upper A# (free: skipped), upper B (smear)
    let s = key_strip(1 << 7 | 1 << 12 | 1 << 22 | 1 << 23, 1 << 12, 44);
    assert_eq!(s.as_str(), "1/16  [reverse]  smear");
    assert_eq!(key_strip(0, 0, 44).as_str(), "");
    let s = key_strip(0xFF_FFFF, 0, 12);
    assert!(s.ends_with(" .."), "{s}");
}

#[test]
fn tempo_round_trip() {
    assert_eq!(beat_of_bpm(120), 24000);
    assert_eq!(beat_of_bpm(90), 32000);
    assert_eq!(bpm_x10(24000), 1200);
    assert_eq!(bpm_x10(beat_of_bpm(133) as u32), 1330);
    assert_eq!(status_text(true, true, 24000).as_str(), "midi 120.0 bpm");
    assert_eq!(status_text(false, true, 32000).as_str(), "free 90.0 bpm");
    assert_eq!(status_text(false, false, 0).as_str(), "starting");
}

#[test]
fn key_names_span_two_octaves() {
    let o = Opts::default();                    // fx-octave c2
    assert_eq!(key_name(0, &o).as_str(), "C2");
    assert_eq!(key_name(13, &o).as_str(), "C#3");
    assert_eq!(key_name(23, &o).as_str(), "B3");
}
