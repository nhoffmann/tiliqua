//! Performance-octave names, key strip, tempo conversions.

use crate::keys::*;

#[test]
fn built_keys_match_the_gateware_layout() {
    // perf.py: C .. D# rates, E reverse, F half, G double; the rest not built
    let built: Vec<usize> = (0..12).filter(|&k| key_action(k).is_some()).collect();
    assert_eq!(built, vec![0, 1, 2, 3, 4, 5, 7]);
}

#[test]
fn strip_lists_acting_keys_latched_in_brackets() {
    let s = key_strip(1 << 2 | 1 << 4 | 1 << 6, 1 << 4, 44);
    assert_eq!(s.as_str(), "1/16  [reverse]");
    assert_eq!(key_strip(0, 0, 44).as_str(), "");
    let s = key_strip(0xFFF, 0, 12);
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
