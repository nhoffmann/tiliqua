//! Factory presets: read-only patches from the factory bank (`bank.rs`), which the
//! user generates from Roland's factory data cassettes with `factory/make_bank.py`
//! and writes to flash (see `factory/README.md`). No factory data is built into
//! the firmware.
//!
//! A patch is stored as its 18 Juno-106 SysEx data bytes (16 sliders, switch
//! bytes 1 and 2) and converted into the patch options when it is loaded. The
//! knobs are defined as Juno-106 slider / 127 (calibrated against KR-106
//! renders, see `docs/KR106_COMPARISON.md`), so most sliders map 1:1. Byte
//! layout = the Juno-106 SysEx patch data (Juno-106 MIDI implementation; the
//! factory cassette uses the same order, `factory/decode_tape.py`):
//!
//! | byte | slider      | byte | slider      |
//! |------|-------------|------|-------------|
//! | 0    | LFO rate    | 8    | VCF LFO     |
//! | 1    | LFO delay   | 9    | VCF KYBD    |
//! | 2    | DCO LFO     | 10   | VCA level   |
//! | 3    | DCO PWM     | 11-14| ENV A D S R |
//! | 4    | DCO noise   | 15   | DCO sub     |
//! | 5    | VCF freq    | 16   | SW1: bit 0-2 16'/8'/4', 3 pulse, 4 saw, 5 chorus off, 6 chorus I (else II) |
//! | 6    | VCF res     | 17   | SW2: bit 0 PWM manual, 1 env -, 2 VCA gate, 3-4 HPF (3 - value), 5 LFO manual (ours, Juno-60) |
//! | 7    | VCF env     |      |             |
//!
//! Options a Juno-106 patch doesn't hold (portamento, unison, detune, variance,
//! bend / wheel / wheel-vcf, drive) are reset to their defaults.

#[allow(unused_imports)]  // no_std powf; std has its own on the host tests
use micromath::F32Ext;

use crate::options::{ChorusMode, DcoRange, EnvPolarity, HpfMode, LfoMode, Opts, PwmMode, Switch, VcaMode};
use crate::preset;

/// A factory patch (from the factory bank in flash, `bank.rs`).
#[derive(Clone, Copy)]
pub struct Patch {
    pub name: &'static str,
    pub data: [u8; 18],
}

/// Slider 0..127 -> knob 0..32768.
fn knob(v: u8) -> u16 {
    ((u32::from(v.min(127)) * 32768 + 63) / 127) as u16
}

/// PWM slider: the Juno-106 uses 0..105 for the full PW range (the PW knob was
/// calibrated on that scale, `docs/KR106_COMPARISON.md`), so the knob is byte / 105.
fn pw_knob(v: u8) -> u16 {
    ((u32::from(v.min(105)) * 32768 + 52) / 105) as u16
}

/// Level knob at VCA slider 96 (the factory median): the default output level.
const VCA_REF: f32 = 96.0;
const LEVEL_DEFAULT: f32 = 14746.0;

/// VCA level slider -> output level knob. The slider spans about -10..+10 dB
/// (as the KR-106 models it); level gain = 4 k^2, so k scales with 10^(dB / 40).
/// Slider 96 gives the default level 0.45.
fn level_knob(v: u8) -> u16 {
    let db = (f32::from(v.min(127)) - VCA_REF) * 20.0 / 127.0;
    let k = LEVEL_DEFAULT * 10f32.powf(db / 40.0);
    k.clamp(0.0, 32768.0) as u16
}

/// Load the Juno-106 SysEx patch data `d` into the patch options of `o`.
pub fn apply_j106(o: &mut Opts, d: &[u8; 18]) {
    preset::reset(o);
    o.lfo.rate.value = knob(d[0]);
    o.lfo.delay.value = knob(d[1]);
    o.dco.lfo.value = knob(d[2]);
    o.dco.pw.value = pw_knob(d[3]);
    o.dco.noise.value = knob(d[4]);
    o.vcf.cutoff.value = knob(d[5]);
    o.vcf.reso.value = knob(d[6]);
    o.vcf.env_amt.value = knob(d[7]);
    o.vcf.lfo.value = knob(d[8]);
    o.vcf.kbd_track.value = knob(d[9]);
    o.effect.level.value = level_knob(d[10]);
    o.adsr.attack.value = knob(d[11]);
    o.adsr.decay.value = knob(d[12]);
    o.adsr.sustain.value = knob(d[13]);
    o.adsr.release.value = knob(d[14]);
    o.dco.sub.value = knob(d[15]);

    let sw1 = d[16];
    o.dco.range.value = if sw1 & 0x04 != 0 { DcoRange::Ft4 }
                        else if sw1 & 0x02 != 0 { DcoRange::Ft8 }
                        else { DcoRange::Ft16 };
    o.dco.pulse.value = if sw1 & 0x08 != 0 { Switch::On } else { Switch::Off };
    o.dco.saw.value = if sw1 & 0x10 != 0 { Switch::On } else { Switch::Off };
    o.effect.chorus.value = if sw1 & 0x20 != 0 { ChorusMode::Off }
                            else if sw1 & 0x40 != 0 { ChorusMode::I }
                            else { ChorusMode::II };

    let sw2 = d[17];
    o.dco.pwm_mode.value = if sw2 & 0x01 != 0 { PwmMode::Man } else { PwmMode::Lfo };
    o.vcf.env_pol.value = if sw2 & 0x02 != 0 { EnvPolarity::Neg } else { EnvPolarity::Pos };
    o.adsr.vca_mode.value = if sw2 & 0x04 != 0 { VcaMode::Gate } else { VcaMode::Env };
    o.vcf.hpf.value = match 3 - ((sw2 >> 3) & 0x03) {
        0 => HpfMode::Boost,
        1 => HpfMode::Flat,
        2 => HpfMode::Hz240,
        _ => HpfMode::Hz720,
    };
    // bit 5: our extension, not in Juno-106 data (always 0 there): Juno-60 LFO
    // mode manual (set by gen_factory.py from the Juno-60 tape)
    o.lfo.mode.value = if sw2 & 0x20 != 0 { LfoMode::Manual } else { LfoMode::Auto };
}
