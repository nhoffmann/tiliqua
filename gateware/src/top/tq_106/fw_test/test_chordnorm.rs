//! Chord normalisation (fw chordnorm.rs): voice envelope model + gain curve.

use crate::chordnorm::{gain, n_eff, scale_pre, ChordNorm, EnvKnobs, N};

const TICK: f32 = 0.005;
const DEFAULT: u16 = 20480; // 0.625 (TQ-Jimbo's default; TQ-106 defaults to 0)
const FULL: u16 = 32768;

// fast attack, mid decay, full sustain, short release (organ-like)
const ORGAN: EnvKnobs = (0, 8192, 4096, 32768, false);
// slow attack pad
const PAD: EnvKnobs = (20480, 16384, 16384, 24576, false);

fn db(g: f32) -> f32 {
    20.0 * g.log10()
}

fn gates(n: usize) -> [bool; N] {
    let mut g = [false; N];
    for v in g.iter_mut().take(n) {
        *v = true;
    }
    g
}

fn run(cn: &mut ChordNorm, g: [bool; N], knobs: EnvKnobs, amount: u16, seconds: f32) -> f32 {
    let mut out = 1.0;
    for _ in 0..(seconds / TICK) as usize {
        out = cn.tick(g, knobs, false, amount);
    }
    out
}

#[test]
fn single_note_is_unchanged() {
    let mut cn = ChordNorm::new(TICK);
    assert_eq!(run(&mut cn, gates(1), ORGAN, FULL, 1.0), 1.0);
    // and in its release
    assert_eq!(run(&mut cn, gates(0), ORGAN, FULL, 1.0), 1.0);
}

#[test]
fn off_is_juno_behaviour() {
    let mut cn = ChordNorm::new(TICK);
    assert_eq!(run(&mut cn, gates(6), ORGAN, 0, 1.0), 1.0);
}

#[test]
fn six_note_chord_levels() {
    // 6 equal voices add +7.8 dB in power; default leaves ~ +3 dB, full ~ 0 dB
    let raw = 10.0 * 6.0f32.log10();
    let mut cn = ChordNorm::new(TICK);
    let g = run(&mut cn, gates(6), ORGAN, DEFAULT, 1.0);
    let net = raw + db(g);
    assert!((net - 2.9).abs() < 0.3, "default: chord {net:.2} dB over one note");
    let mut cn = ChordNorm::new(TICK);
    let g = run(&mut cn, gates(6), ORGAN, FULL, 1.0);
    assert!((raw + db(g)).abs() < 0.3, "full: {:.2} dB", raw + db(g));
}

#[test]
fn unison_is_one_note() {
    let mut cn = ChordNorm::new(TICK);
    let mut g = 0.0;
    for _ in 0..100 {
        g = cn.tick(gates(6), ORGAN, true, FULL);
    }
    assert_eq!(g, 1.0);
}

#[test]
fn chord_gain_drops_with_the_attack() {
    // fast attack: the gain is down within one tick of the chord
    let mut cn = ChordNorm::new(TICK);
    let g = run(&mut cn, gates(3), ORGAN, FULL, TICK);
    assert!(db(g) < -4.0, "{:.2} dB", db(g));
}

#[test]
fn slow_attack_note_fades_the_gain_in() {
    // one pad note held, a second joins: the gain follows the new note's attack
    let mut cn = ChordNorm::new(TICK);
    run(&mut cn, gates(1), PAD, FULL, 3.0);
    let mut prev = 1.0;
    let mut steps = Vec::new();
    for _ in 0..200 {
        let g = cn.tick(gates(2), PAD, false, FULL);
        steps.push(db(prev) - db(g));
        prev = g;
    }
    let worst = steps.iter().cloned().fold(0.0f32, f32::max);
    assert!(worst < 0.5, "largest gain step {worst:.2} dB per tick");
    assert!(db(prev) < -1.0, "two notes end up normalised: {:.2} dB", db(prev));
}

#[test]
fn released_chord_does_not_swell() {
    // chord released: tails decay together, the gain stays put (no swell)
    let mut cn = ChordNorm::new(TICK);
    let held = run(&mut cn, gates(4), ORGAN, FULL, 1.0);
    let mut worst = 0.0f32;
    for _ in 0..400 {
        let g = cn.tick(gates(0), ORGAN, false, FULL);
        worst = worst.max(db(g) - db(held));
    }
    assert!(worst < 0.2, "gain rose {worst:.2} dB during the release");
}

#[test]
fn next_single_note_after_a_chord_is_unchanged() {
    let mut cn = ChordNorm::new(TICK);
    run(&mut cn, gates(6), ORGAN, FULL, 1.0);
    run(&mut cn, gates(0), ORGAN, FULL, 2.0);   // chord rang out
    let mut g = [false; N];
    g[3] = true;
    let after = run(&mut cn, g, ORGAN, FULL, 0.05);
    assert!(db(after) > -0.1, "{:.2} dB", db(after));
}

#[test]
fn stolen_voice_attacks_from_its_level() {
    let mut cn = ChordNorm::new(TICK);
    run(&mut cn, gates(6), ORGAN, FULL, 1.0);
    // voice 0 retriggered (stolen): one tick off, then on again
    let mut g = gates(6);
    g[0] = false;
    cn.tick(g, ORGAN, false, FULL);
    let after = cn.tick(gates(6), ORGAN, false, FULL);
    let raw = 10.0 * 6.0f32.log10();
    assert!((raw + db(after)).abs() < 0.5);
}

#[test]
fn gain_curve() {
    assert_eq!(gain(1.0, FULL), 1.0);
    assert!((gain(4.0, FULL) - 0.5).abs() < 0.01);
    assert!((n_eff(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]) - 2.0).abs() < 1e-6);
    assert_eq!(n_eff(&[0.0; N]), 1.0);
    assert_eq!(scale_pre(6636, 1.0), 6636);
    assert_eq!(scale_pre(6636, 0.5), 3318);
}

#[test]
fn tq_106_default_is_the_juno_voice_sum() {
    // TQ-106 keeps the Juno behaviour unless MISC chord norm is turned up
    let opts = crate::options::Opts::default();
    assert_eq!(opts.misc.chord_norm.value, 0);
}
