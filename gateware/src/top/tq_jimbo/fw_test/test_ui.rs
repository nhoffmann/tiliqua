//! Step 4 UI logic: encoder gestures / acceleration, PERF slot targets, units.

use opts::{OptionPage, Options, OptionTrait};
use strum::IntoEnumIterator;

use crate::gesture::{accelerate, Gestures, LONG_MS};
use crate::options::{Opts, Page};
use crate::perf::{self, PerfParam};
use crate::units::{label, long_name, value_text};

const T: u32 = 5; // UI tick, ms

// --- gestures -----------------------------------------------------------------

#[test]
fn click_is_press_and_release_without_turning() {
    let mut g = Gestures::new();
    assert!(!g.step(0, true, T).click);
    for _ in 0..10 {
        assert!(!g.step(0, true, T).click);
    }
    let ev = g.step(0, false, T);
    assert!(ev.click && !ev.long);
}

#[test]
fn long_press_fires_once_while_held_and_suppresses_the_click() {
    let mut g = Gestures::new();
    let mut longs = 0;
    for _ in 0..(LONG_MS / T + 50) {
        if g.step(0, true, T).long {
            longs += 1;
        }
    }
    assert_eq!(longs, 1);
    let ev = g.step(0, false, T);
    assert!(!ev.click, "release after a long press is not a click");
}

#[test]
fn short_of_long_is_still_a_click() {
    let mut g = Gestures::new();
    for _ in 0..(LONG_MS / T - 2) {
        assert!(!g.step(0, true, T).long);
    }
    assert!(g.step(0, false, T).click);
}

#[test]
fn hold_and_turn_is_a_page_jump_not_a_click() {
    let mut g = Gestures::new();
    g.step(0, true, T);
    let ev = g.step(2, true, T);
    assert_eq!((ev.page_ticks, ev.ticks), (2, 0));
    // held long after the turn: no long press either
    for _ in 0..(LONG_MS / T + 10) {
        assert!(!g.step(0, true, T).long);
    }
    let ev = g.step(0, false, T);
    assert!(!ev.click);
}

#[test]
fn plain_turn_passes_detents() {
    let mut g = Gestures::new();
    let ev = g.step(-1, false, T);
    assert_eq!((ev.ticks, ev.page_ticks, ev.accel), (-1, 0, 1));
}

/// Acceleration factor after turning at `per_s` detents per second for 300 ms.
fn accel_at(per_s: u32) -> i8 {
    let mut g = Gestures::new();
    let every = (1000 / per_s / T).max(1);
    let mut last = 1;
    for k in 0..(300 / T) {
        let d = if k % every == 0 { 1 } else { 0 };
        let ev = g.step(d, false, T);
        if d != 0 {
            last = ev.accel;
        }
    }
    last
}

#[test]
fn acceleration_grows_with_turn_speed() {
    assert_eq!(accel_at(5), 1, "slow turn: single steps");
    assert_eq!(accel_at(10), 1);
    assert_eq!(accel_at(20), 2);
    assert_eq!(accel_at(50), 4);
}

#[test]
fn acceleration_decays_when_turning_stops() {
    let mut g = Gestures::new();
    for _ in 0..40 {
        g.step(1, false, T);
    }
    for _ in 0..100 {
        g.step(0, false, T);
    }
    assert_eq!(g.step(1, false, T).accel, 1);
}

#[test]
fn accelerate_saturates() {
    assert_eq!(accelerate(3, 4), 12);
    assert_eq!(accelerate(-3, 2), -6);
    assert_eq!(accelerate(100, 4), 127);
    assert_eq!(accelerate(-100, 4), -127);
}

// --- PERF slots ---------------------------------------------------------------

#[test]
fn every_perf_param_has_a_target_on_its_page() {
    let o = Opts::default();
    for p in PerfParam::iter() {
        let Some(t) = perf::target(&o, p) else {
            assert_eq!(p, PerfParam::Off);
            continue;
        };
        // the target is one of the options of the page perf::page names
        let page = perf::page(p);
        let mut o2 = o.clone();
        o2.tracker.page.value = page;
        let key = t.key().value();
        assert!(o2.view().options().iter().any(|x| x.key().value() == key),
                "{p:?}: target not on page {}", <&str>::from(page));
    }
}

#[test]
fn perf_target_mut_edits_the_patch_option() {
    let mut o = Opts::default();
    let before = o.vcf.cutoff.value;
    perf::target_mut(&mut o, PerfParam::Cutoff).unwrap().tick_up();
    assert!(o.vcf.cutoff.value > before);
    perf::target_mut(&mut o, PerfParam::Chorus).unwrap().tick_up();
    assert_eq!(o.effect.chorus.value as u8, 1);
}

#[test]
fn perf_page_defaults_and_not_in_presets() {
    let o = Opts::default();
    assert_eq!(perf::slots(&o), [PerfParam::Cutoff, PerfParam::EnvAmt, PerfParam::EnvDecay,
                                 PerfParam::EnvRelease, PerfParam::LfoRate, PerfParam::Chorus]);
    // slot assignments are system options: not among the patch options
    let perf_keys: Vec<u32> = o.perf.options().iter().map(|x| x.key().value()).collect();
    assert!(crate::preset::patch_options(&o).all(|x| !perf_keys.contains(&x.key().value())));
}

// --- labels and units ---------------------------------------------------------

fn all_pages() -> Vec<Page> {
    Page::iter().collect()
}

#[test]
fn every_option_has_a_label_and_long_name() {
    let mut o = Opts::default();
    for page in all_pages() {
        o.tracker.page.value = page;
        for opt in o.view().options() {
            let n = opt.name();
            if page != Page::Help {
                assert!(long_name(page, n).chars().all(|c| !c.is_ascii_lowercase()),
                        "{}/{n}: no long name", <&str>::from(page));
            }
            if crate::panel_pages().contains(&page) {
                assert!(label(page, n).len() <= 8, "{}/{n}: label too long", <&str>::from(page));
            }
        }
    }
}

#[test]
fn values_fit_the_value_line() {
    // every option at min / max formats without truncation (32 chars)
    let mut o = Opts::default();
    for page in all_pages() {
        o.tracker.page.value = page;
        let n = o.view().options().len();
        for i in 0..n {
            // min / max via the CC path (tick_down below 0 wraps unsigned options,
            // which the upstream code tolerates only without overflow checks)
            o.view_mut().options_mut()[i].set_from_cc(0);
            let lo = value_text(page, o.view().options()[i]);
            o.view_mut().options_mut()[i].set_from_cc(127);
            let hi = value_text(page, o.view().options()[i]);
            assert!(lo.len() < 30 && hi.len() < 30, "{lo} / {hi}");
        }
    }
}

fn val(page: Page, f: impl Fn(&mut Opts) -> &mut dyn OptionTrait, raw_ticks: i32) -> String {
    let mut o = Opts::default();
    let opt = f(&mut o);
    for _ in 0..raw_ticks.unsigned_abs() {
        if raw_ticks > 0 { opt.tick_up() } else { opt.tick_down() }
    }
    value_text(page, f(&mut o)).as_str().to_string()
}

#[test]
fn units_match_the_curves() {
    // defaults
    // cutoff: Juno-106 slider curve (vcf.rs); default 0.35 = slider 44.5
    assert_eq!(val(Page::Vcf, |o| &mut o.vcf.cutoff, 0), "178 Hz");
    assert_eq!(val(Page::Vcf, |o| &mut o.vcf.cutoff, 64), "20.5 kHz");    // clamped at 10 octaves
    assert_eq!(val(Page::Vcf, |o| &mut o.vcf.cutoff, -22), "20 Hz");      // slider < 16: clamped
    assert_eq!(val(Page::Vcf, |o| &mut o.vcf.env_amt, 0), "8.4 oct");     // 0.6 x 14.07 (KR-106 range)
    assert_eq!(val(Page::Vcf, |o| &mut o.vcf.reso, 0), "50 %");
    assert_eq!(val(Page::Vcf, |o| &mut o.vcf.hpf, 0), "FLAT");
    assert_eq!(val(Page::Vcf, |o| &mut o.vcf.kbd_track, 0), "50 %");
    assert_eq!(val(Page::Voice, |o| &mut o.voice.porta, 0), "off");
    assert_eq!(val(Page::Voice, |o| &mut o.voice.bend, 0), "2 st");
    assert_eq!(val(Page::Lfo, |o| &mut o.lfo.delay, 0), "off");
    // LFO rate default 21299 = 0.65 -> slider 82.6 -> between 6.56 and 8.44 Hz
    let r = val(Page::Lfo, |o| &mut o.lfo.rate, 0);
    assert!(r.ends_with(" Hz") && r.starts_with('6'), "{r}");
    // ADSR: attack 0 = 1.6 ms, decay 8192 = slider 31.75 -> ~0.77 s
    assert_eq!(val(Page::Env, |o| &mut o.adsr.attack, 0), "2 ms");
    assert_eq!(val(Page::Env, |o| &mut o.adsr.decay, 0), "771 ms");
    assert_eq!(val(Page::Env, |o| &mut o.adsr.sustain, 0), "50 %");
    assert_eq!(val(Page::Env, |o| &mut o.adsr.decay, 24), "75.0 s");
    assert_eq!(val(Page::Dco, |o| &mut o.dco.pw, 0), "50 % duty");
    assert_eq!(val(Page::Fx, |o| &mut o.effect.level, 0), "-1.8 dB");
    assert_eq!(val(Page::Fx, |o| &mut o.effect.drive, 0), "off");
    assert_eq!(val(Page::Fx, |o| &mut o.effect.drive, 16), "+18.1 dB");
    assert_eq!(val(Page::CvIn, |o| &mut o.cv_in.amt0, 0), "+100 %");
    assert_eq!(val(Page::CvIn, |o| &mut o.cv_in.amt0, -32), "0 %");
    assert_eq!(val(Page::CvIn, |o| &mut o.cv_in.amt0, -64), "-100 %");
    // enums: plain value, upper case
    assert_eq!(val(Page::Dco, |o| &mut o.dco.range, 0), "8'");
    assert_eq!(val(Page::Misc, |o| &mut o.misc.menu, 0), "4 S");
}


#[test]
fn cv_amount_text_avoids_the_percent_overflow() {
    // amounts span -16384..16384: shown from the value, never via percent()
    let mut o = Opts::default();
    o.cv_in.amt1.value = -8192;
    assert_eq!(value_text(Page::CvIn, &o.cv_in.amt1).as_str(), "-50 %");
    assert_eq!(crate::units::scaled_value(&o.cv_in.amt1), -0.5);
}
