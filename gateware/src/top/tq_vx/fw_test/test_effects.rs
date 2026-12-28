//! PERFORM switches, parameter values, gate meter (effects.rs).

use opts::{Options, OptionsEncoderInterface, OptionTrait};

use crate::effects::*;
use crate::options::*;
use crate::preset;

fn f1() -> Opts {
    let mut o = Opts::default();
    crate::factory::apply(&mut o, 0);
    o
}

#[test]
fn everything_is_on_by_default_and_in_the_factory_sounds() {
    for i in 0..crate::factory::N {
        let mut o = Opts::default();
        crate::factory::apply(&mut o, i);
        let e = Effects::of(&o);
        assert!(e.gate && e.comp && e.vocoder && e.delay && e.body, "factory {i}");
        assert_eq!(e.key_mask(), 0xFFF);
        assert_eq!(e.dry(&o), o.mix.dry.value);
        assert_eq!(e.feedback(&o), o.delay.feedback.value);
    }
}

#[test]
fn one_press_toggles_a_switch() {
    let mut o = Opts::default();
    o.tracker.page.value = Page::Perform;
    o.tracker.selected = Some(2);
    o.toggle_modify();
    assert!(!o.perform.vocoder.value);
    assert!(!o.modify(), "no edit mode to leave");
    o.toggle_modify();
    assert!(o.perform.vocoder.value);
}

#[test]
fn vocoder_off_leaves_the_voice() {
    let mut o = f1();
    let on = Effects::of(&o);
    assert_eq!(on.dry(&o), 0);
    assert!(on.voc_level(&o) > 0 && on.bass(&o) > 0);
    o.perform.vocoder.value = false;
    let e = Effects::of(&o);
    assert_eq!(e.voc_level(&o), 0);
    assert_eq!(e.bass(&o), 0, "the bass plays the carrier's notes");
    assert_eq!(e.dry(&o), DRY_FALLBACK);
    assert_eq!(e.key_mask() & 0x7F0, 0, "the vocoder keys E .. A# do nothing");
    o.mix.dry.value = 40;
    assert_eq!(e.dry(&o), 40, "a dry level of the sound's own stays");
}

#[test]
fn delay_off_always_rings_out() {
    let mut o = Opts::default();
    o.delay.feedback.value = 200;
    assert_eq!(Effects::of(&o).feedback(&o), 200);
    o.perform.delay.value = false;
    assert!(Effects::of(&o).feedback(&o) < 100);
    assert_eq!(Effects::of(&o).key_mask(), 0xFF0, "C C# D D#");
}

#[test]
fn even_level_makeup_only_with_the_table() {
    let mut o = f1();
    let voc = |o: &Opts| Effects::of(o).voc_level(o) as f32;
    let bass = |o: &Opts| Effects::of(o).bass(o) as f32;
    let (v1, b1) = (voc(&o), bass(&o));
    o.carrier.even_level.value = OnOffDefaultOn::Off;
    assert_eq!((voc(&o), bass(&o)), (22000.0, 16384.0), "as before the table");
    assert!((v1 / voc(&o) - b1 / bass(&o)).abs() < 0.02, "same balance");
    o.carrier.even_level.value = OnOffDefaultOn::On;
    o.carrier.source.value = CarrierSource::In2;
    assert_eq!(voc(&o), 22000.0);
    o.vocoder.level.value = 200;
    o.mix.vocoder.value = 200;
    assert_eq!(voc(&o), 88000.0);
}

#[test]
fn switches_are_part_of_a_preset_and_old_presets_load_with_all_on() {
    let mut o = f1();
    o.perform.comp.value = false;
    o.perform.delay.value = false;
    let mut buf = [0u8; preset::BLOB_MAX];
    let n = preset::encode(&o, &mut buf).unwrap();
    let mut d = Opts::default();
    assert!(preset::decode(&mut d, &buf[..n]));
    assert!(!d.perform.comp.value && !d.perform.delay.value && d.perform.gate.value);

    // a record from before the PERFORM page: same, without its entries
    let drop = [o.perform.gate.key().value(), o.perform.comp.key().value(),
                o.perform.vocoder.key().value(),
                o.perform.delay.key().value(), o.perform.body.key().value(),
                o.carrier.even_level.key().value(), o.gate.cv_ramp.key().value(),
                // v0.2 options: a v0.1 preset has none of them
                o.delay.slap_time.key().value(), o.delay.slap_level.key().value(),
                o.mix.lofi.key().value()];
    let (mut old, mut pos) = (vec![buf[0], 0], 2);
    while pos < n {
        let end = pos + 5 + buf[pos + 4] as usize;
        if !drop.contains(&u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap())) {
            old.extend_from_slice(&buf[pos..end]);
            old[1] += 1;
        }
        pos = end;
    }
    assert_eq!(old[1], 53);
    assert!(preset::decode(&mut d, &old));
    assert!(d.perform.comp.value && d.perform.delay.value, "all on");
    assert!(d.delay.slap_level.value == 0 && d.mix.lofi.value == OnOff::Off, "v0.1 preset: no slap, no lo-fi");
    assert_eq!(d.mix.push.value, 24, "the sound itself is there");
}

#[test]
fn meter_level() {
    for env in 1..=32767u16 {
        let want = (20.0 * (env as f32 / 32768.0).log10()).max(-90.0);
        assert!((level_db(env) as f32 - want).abs() <= 1.1, "{env}: {} {want}", level_db(env));
    }
    assert_eq!(level_db(0), METER_MIN_DB);
    let mut m = Meter::default();
    m.update(20000, true, 5);
    for _ in 0..100 {
        m.update(0, false, 5);
    }
    assert!(m.level < 100, "falls within half a second");
    assert_eq!((m.peak, m.open), (20000, false), "peak holds for a second");
    for _ in 0..110 {
        m.update(0, false, 5);
    }
    assert_eq!(m.peak, 0);
}

#[test]
fn key_names_and_actions() {
    let mut o = Opts::default();
    assert_eq!(key_name(0, &o).as_str(), "C2");
    assert_eq!(key_name(6, &o).as_str(), "F#2");
    o.midi.fx_octave.tick_down();
    assert_eq!(key_name(11, &o).as_str(), "B1");
    // every key that acts is masked by its effect's switch (gate chop stays)
    for k in 0..12 {
        if let Some((_, f)) = key_action(k) {
            let mut off = Opts::default();
            match f {
                Fx::Vocoder => off.perform.vocoder.value = false,
                Fx::Delay => off.perform.delay.value = false,
                _ => continue,
            }
            assert_eq!(Effects::of(&off).key_mask() >> k & 1, 0, "key {k}");
        }
    }
}

#[test]
fn fixed_key_layout() {
    let names: Vec<_> = (0..12).map(|k| key_action(k).map(|(n, _)| n)).collect();
    assert_eq!(names, [Some("delay freeze"), Some("delay throw"), Some("delay runaway"),
                       Some("delay time / 2"), Some("carrier octave up"), Some("carrier octave down"),
                       Some("vocoder freeze"), Some("whisper"), Some("chord hold"),
                       Some("formant up"), Some("lo-fi voice"), Some("gate chop")]);
    let mut o = Opts::default();
    o.perform.vocoder.value = false;
    assert_eq!(Effects::of(&o).key_mask(), 0xFFF & !0x7F0, "E .. A# act on the vocoder");
}

#[test]
fn f5_dub_and_g8_throw() {
    for i in 0..crate::factory::N {
        let mut o = Opts::default();
        crate::factory::apply(&mut o, i);
        let want = if i == 4 || i == 15 { DelaySend::Throw } else { DelaySend::Always };
        assert!(o.delay.send.value == want, "factory {i}");
    }
}

#[test]
fn key_strip_on_every_page() {
    let mut o = Opts::default();
    assert_eq!(key_strip(0, 0, &o, 44).as_str(), "");
    assert_eq!(key_strip(1 << 1 | 1 << 8 | 1 << 11, 1 << 8, &o, 44).as_str(), "throw  [hold]  chop");
    assert_eq!(key_strip(1 << 10, 0, &o, 44).as_str(), "lo-fi");
    o.perform.delay.value = false;
    assert_eq!(key_strip(1 << 0 | 1 << 11, 0, &o, 44).as_str(), "chop", "delay switched off");
    let all = key_strip(0xFFF, 0xFFF, &Opts::default(), 44);
    assert!(all.len() <= 44 && all.ends_with(".."), "{}", all);
}

#[test]
fn playing_keeps_the_menu() {
    let lin = |db: f32| (32768.0 * 10f32.powf(db / 20.0)) as u16;
    assert!(voice_present(lin(-40.0), -45));
    assert!(!voice_present(lin(-50.0), -45));
    assert!(!voice_present(lin(-70.0), -90), "always-open gate: only real input counts");
    assert!(voice_present(lin(-55.0), -90));
}

#[test]
fn key_columns_follow_the_perform_switches() {
    // panel.rs puts a key under switch number `Fx as usize`
    let mut o = Opts::default();
    o.tracker.page.value = Page::Perform;
    let names: Vec<_> = o.view().options().iter().map(|x| x.name()).collect();
    assert_eq!(names, ["gate", "comp", "vocoder", "delay", "body"]);
    assert_eq!([Fx::Gate, Fx::Comp, Fx::Vocoder, Fx::Delay, Fx::Body].map(|f| f as usize), [0, 1, 2, 3, 4]);
    for k in 0..12 {
        if let Some((note, label, _)) = key_cell(k) {
            assert!(note.len() + 1 + label.len() <= 9, "{note} {label} fits the column");
        }
    }
}
