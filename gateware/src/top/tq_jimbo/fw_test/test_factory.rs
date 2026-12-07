//! Tests for `fw/src/factory.rs`: Juno-106 patch bytes -> patch options.
//!
//! The conversion tests use synthetic patch bytes. The checks against the real
//! factory data run only when the bank was generated locally
//! (`factory/make_bank.py` -> `tiliqua/gateware/build/tq-106-bank.bin`); the
//! repository holds no Roland data.

use opts::OptionTrait;

use crate::bank::Bank;
use crate::factory::*;
use crate::options::*;
use crate::preset;
use crate::testbank;

fn k(v: u32) -> u16 {
    ((v * 32768 + 63) / 127) as u16
}

#[test]
fn sliders_convert_one_by_one() {
    let d: [u8; 18] = [20, 49, 0, 102, 0, 35, 13, 58, 0, 86, 108, 3, 49, 45, 32, 0, 0x51, 0x11];
    let mut o = Opts::default();
    apply_j106(&mut o, &d);
    assert_eq!(o.lfo.rate.value, k(20));
    assert_eq!(o.lfo.delay.value, k(49));
    assert_eq!(o.dco.lfo.value, 0);
    assert_eq!(o.dco.pw.value, ((102 * 32768 + 52) / 105) as u16, "PWM is byte / 105");
    assert_eq!(o.dco.noise.value, 0);
    assert_eq!(o.vcf.cutoff.value, k(35));
    assert_eq!(o.vcf.reso.value, k(13));
    assert_eq!(o.vcf.env_amt.value, k(58));
    assert_eq!(o.vcf.lfo.value, 0);
    assert_eq!(o.vcf.kbd_track.value, k(86));
    assert_eq!(o.adsr.attack.value, k(3));
    assert_eq!(o.adsr.decay.value, k(49));
    assert_eq!(o.adsr.sustain.value, k(45));
    assert_eq!(o.adsr.release.value, k(32));
    assert_eq!(o.dco.sub.value, 0);
    // SW1 0x51: 16', saw, chorus I; SW2 0x11: PWM manual, HPF 1 (flat)
    assert_eq!(o.dco.range.value, DcoRange::Ft16);
    assert_eq!(o.dco.saw.value, Switch::On);
    assert_eq!(o.dco.pulse.value, Switch::Off);
    assert_eq!(o.effect.chorus.value, ChorusMode::I);
    assert_eq!(o.dco.pwm_mode.value, PwmMode::Man);
    assert_eq!(o.vcf.env_pol.value, EnvPolarity::Pos);
    assert_eq!(o.adsr.vca_mode.value, VcaMode::Env);
    assert_eq!(o.vcf.hpf.value, HpfMode::Flat);
    assert_eq!(o.lfo.mode.value, LfoMode::Auto);
}

#[test]
fn switch_bytes() {
    let mut d = [0u8; 18];
    let mut o = Opts::default();
    for (sw1, range, chorus) in [(0x01, DcoRange::Ft16, ChorusMode::II),
                                 (0x02 | 0x20, DcoRange::Ft8, ChorusMode::Off),
                                 (0x04 | 0x40, DcoRange::Ft4, ChorusMode::I)] {
        d[16] = sw1 | 0x08;
        apply_j106(&mut o, &d);
        assert_eq!((o.dco.range.value, o.effect.chorus.value), (range, chorus));
        assert_eq!((o.dco.pulse.value, o.dco.saw.value), (Switch::On, Switch::Off));
    }
    for (bits, hpf) in [(3, HpfMode::Boost), (2, HpfMode::Flat), (1, HpfMode::Hz240), (0, HpfMode::Hz720)] {
        d[17] = (bits << 3) | 0x02 | 0x04;
        apply_j106(&mut o, &d);
        assert_eq!(o.vcf.hpf.value, hpf);
        assert_eq!(o.vcf.env_pol.value, EnvPolarity::Neg);
        assert_eq!(o.adsr.vca_mode.value, VcaMode::Gate);
        assert_eq!(o.dco.pwm_mode.value, PwmMode::Lfo);
    }
}

#[test]
fn lfo_mode_bit() {
    // switch byte 2 bit 5 (our extension, set for Juno-60 patches) = LFO mode manual
    let mut d = [0u8; 18];
    let mut o = Opts::default();
    d[17] = 0x20;
    apply_j106(&mut o, &d);
    assert_eq!(o.lfo.mode.value, LfoMode::Manual);
    d[17] = 0;
    apply_j106(&mut o, &d);
    assert_eq!(o.lfo.mode.value, LfoMode::Auto, "reset by the next load");
}

#[test]
fn vca_level_maps_around_the_default_output_level() {
    let mut d = [0u8; 18];
    let mut o = Opts::default();
    let level = |o: &mut Opts, d: &mut [u8; 18], v: u8| { d[10] = v; apply_j106(o, d); o.effect.level.value };
    let def = EffectOpts::default().level.value;
    assert!(level(&mut o, &mut d, 96).abs_diff(def) <= 1, "slider 96 = default level");
    // +/-10 dB over the slider span: 127 -> +4.9 dB, 0 -> -15.1 dB (level gain ~ k^2)
    let hi = level(&mut o, &mut d, 127) as f32 / def as f32;
    let lo = level(&mut o, &mut d, 0) as f32 / def as f32;
    assert!((40.0 * hi.log10() - 4.88).abs() < 0.05, "{hi}");
    assert!((40.0 * lo.log10() + 15.12).abs() < 0.05, "{lo}");
}

#[test]
fn options_outside_a_juno_106_patch_are_reset() {
    let mut o = Opts::default();
    o.voice.porta.value = 1234;
    o.voice.assign.value = AssignMode::Unison;
    o.effect.drive.value = 4096;
    o.voice.wheel_vcf.value = 20000;
    o.cv.amt0.value = 77;                       // system option: untouched
    apply_j106(&mut o, &testbank::synthetic_record(128, 5).1);
    assert_eq!(o.voice.porta.value, 0);
    assert_eq!(o.voice.assign.value, AssignMode::Poly);
    assert_eq!(o.effect.drive.value, 0);
    assert_eq!(o.voice.wheel_vcf.value, 0, "wheel-vcf off on factory patches");
    assert_eq!(o.cv.amt0.value, 77);
}

fn every_patch(b: &Bank) -> Vec<Patch> {
    (0..b.n106()).filter_map(|i| b.j106(i)).chain((0..b.n60()).filter_map(|i| b.j60(i))).collect()
}

#[test]
fn every_factory_patch_survives_a_preset_record() {
    // writing a loaded factory patch to a USER slot stores exactly that sound
    for bytes in [Some(testbank::synthetic()), testbank::real()].into_iter().flatten() {
        let b = Bank::parse(bytes).unwrap();
        for p in every_patch(&b) {
            let mut o = Opts::default();
            apply_j106(&mut o, &p.data);
            let mut buf = [0u8; preset::BLOB_MAX];
            let n = preset::encode(&o, &mut buf).unwrap();
            let mut back = Opts::default();
            assert!(preset::decode(&mut back, &buf[..n]));
            assert_eq!(preset::patch_hash(&back), preset::patch_hash(&o), "{}", p.name);
            assert_eq!(back.vcf.cutoff.value(), o.vcf.cutoff.value());
        }
    }
}

// --- the real factory data (only with a locally generated bank) ---------------

#[test]
fn real_bank_matches_the_factory_lists() {
    let Some(bytes) = testbank::real() else {
        eprintln!("skipped: no build/tq-106-bank.bin (factory/make_bank.py)");
        return;
    };
    let b = Bank::parse(bytes).expect("real bank valid");
    assert_eq!((b.n106(), b.n60()), (128, 112));
    assert_eq!(b.j106(0).unwrap().name, "Brass");           // A11
    assert_eq!(b.j106(127).unwrap().name, "Owgan");         // B88
    assert_eq!(b.j60(0).unwrap().name, "Strings 1");        // 60 A11
    assert_eq!(b.j60(56).unwrap().name, "Low Strings");     // 60 B11
    assert_eq!(b.j60(111).unwrap().name, "The Surge");      // 60 B78
    // Strings 1: 8', saw, ENV VCA, HPF flat
    let mut o = Opts::default();
    apply_j106(&mut o, &b.j60(0).unwrap().data);
    assert_eq!(o.dco.range.value, DcoRange::Ft8);
    assert_eq!((o.dco.saw.value, o.dco.pulse.value), (Switch::On, Switch::Off));
    assert_eq!(o.adsr.vca_mode.value, VcaMode::Env);
    assert_eq!(o.vcf.hpf.value, HpfMode::Flat);
    assert_eq!(o.lfo.mode.value, LfoMode::Auto);
    // A21 Piano 1: LFO mode manual, with a DCO LFO amount for the trigger
    apply_j106(&mut o, &b.j60(8).unwrap().data);
    assert_eq!((b.j60(8).unwrap().name, o.lfo.mode.value), ("Piano 1", LfoMode::Manual));
    assert!(o.dco.lfo.value > 0);
    let manual = (0..112).filter(|&i| b.j60(i).unwrap().data[17] & 0x20 != 0).count();
    assert_eq!(manual, 29, "Juno-60 patches with LFO mode manual");
    assert!((0..128).all(|i| b.j106(i).unwrap().data[17] & 0x20 == 0), "no LFO mode on the 106");
}
