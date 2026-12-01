//! Tests for `fw/src/factory.rs`: Juno-106 SysEx patch bytes -> patch options.

use opts::OptionTrait;

use crate::factory::*;
use crate::options::*;
use crate::preset;

fn k(v: u32) -> u16 {
    ((v * 32768 + 63) / 127) as u16
}

#[test]
fn table_is_complete() {
    assert_eq!(J106.len(), 128);
    assert_eq!(J106[0].name, "Brass");           // A11
    assert_eq!(J106[1].name, "Brass Swell");     // A12
    assert!(J106.iter().all(|p| !p.name.is_empty() && p.data.iter().all(|&b| b < 128)));
}

#[test]
fn juno60_table() {
    assert_eq!(J60.len(), 112);
    assert_eq!(J60[0].name, "Strings 1");
    assert_eq!(J60[56].name, "Low Strings");
    assert!(J60.iter().all(|p| !p.name.is_empty() && p.data.iter().all(|&b| b < 128)));
    // Strings 1 (bank A 11): 8', saw, chorus II, gate off (ENV), HPF flat
    let mut o = Opts::default();
    apply_j106(&mut o, &J60[0].data);
    assert_eq!(o.dco.range.value, DcoRange::Ft8);
    assert_eq!((o.dco.saw.value, o.dco.pulse.value), (Switch::On, Switch::Off));
    assert_eq!(o.adsr.vca_mode.value, VcaMode::Env);
    assert_eq!(o.vcf.hpf.value, HpfMode::Flat);
}

#[test]
fn brass_a11_converts_slider_by_slider() {
    // A11 Brass: 14 31 00 66 00 23 0D 3A 00 56 6C 03 31 2D 20 00 51 11
    let mut o = Opts::default();
    apply_j106(&mut o, &J106[0].data);
    assert_eq!(o.lfo.rate.value, k(0x14));
    assert_eq!(o.lfo.delay.value, k(0x31));
    assert_eq!(o.dco.lfo.value, 0);
    assert_eq!(o.dco.pw.value, ((0x66 * 32768 + 52) / 105) as u16, "PWM is byte / 105");
    assert_eq!(o.dco.noise.value, 0);
    assert_eq!(o.vcf.cutoff.value, k(0x23));
    assert_eq!(o.vcf.reso.value, k(0x0D));
    assert_eq!(o.vcf.env_amt.value, k(0x3A));
    assert_eq!(o.vcf.lfo.value, 0);
    assert_eq!(o.vcf.kbd_track.value, k(0x56));
    assert_eq!(o.adsr.attack.value, k(0x03));
    assert_eq!(o.adsr.decay.value, k(0x31));
    assert_eq!(o.adsr.sustain.value, k(0x2D));
    assert_eq!(o.adsr.release.value, k(0x20));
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
    apply_j106(&mut o, &J106[5].data);
    assert_eq!(o.voice.porta.value, 0);
    assert_eq!(o.voice.assign.value, AssignMode::Poly);
    assert_eq!(o.effect.drive.value, 0);
    assert_eq!(o.voice.wheel_vcf.value, 0, "wheel-vcf off on factory patches");
    assert_eq!(o.cv.amt0.value, 77);
}

#[test]
fn every_factory_patch_survives_a_preset_record() {
    // writing a loaded factory patch to a USER slot stores exactly that sound
    for p in J106.iter() {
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

#[test]
fn juno60_lfo_mode() {
    // switch byte 2 bit 5 (our extension) = LFO mode manual
    let mut d = [0u8; 18];
    let mut o = Opts::default();
    d[17] = 0x20;
    apply_j106(&mut o, &d);
    assert_eq!(o.lfo.mode.value, LfoMode::Manual);
    d[17] = 0;
    apply_j106(&mut o, &d);
    assert_eq!(o.lfo.mode.value, LfoMode::Auto, "reset by the next load");
    // Juno-60 tape: A21 Piano 1 is manual (DCO LFO only with the trigger), A11 auto
    apply_j106(&mut o, &J60[8].data);
    assert_eq!((J60[8].name, o.lfo.mode.value), ("Piano 1", LfoMode::Manual));
    assert!(o.dco.lfo.value > 0);
    apply_j106(&mut o, &J60[0].data);
    assert_eq!(o.lfo.mode.value, LfoMode::Auto);
    assert_eq!(J60.iter().filter(|p| p.data[17] & 0x20 != 0).count(), 29);
    // Juno-106 patches have no LFO mode: all auto
    assert!(J106.iter().all(|p| p.data[17] & 0x20 == 0));
}
