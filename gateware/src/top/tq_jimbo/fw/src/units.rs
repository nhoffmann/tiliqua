//! Menu labels and values in physical units (TQ-Jimbo).
//!
//! - [`label`]: short column / row label (panel pages, max ~8 characters);
//! - [`long_name`]: full name for the value line under the panel;
//! - [`value_text`]: the value with its unit, from the same curves the firmware
//!   uses to drive the gateware (env.rs, lfo.rs, glide.rs, out.rs, dco.rs), so the
//!   number on screen is what the synth does.
//!
//! Options are identified by (page, field name): field names repeat across pages
//! (`lfo`, `attack`, ...). Values are read through `OptionTrait::percent()`, which
//! is exact for the integer options (value - min) / (max - min).

use core::fmt::Write;
use heapless::String;
use opts::OptionTrait;

use crate::options::Page;
use crate::{env, glide, lfo};

pub type Text = String<32>;

/// Short label for a panel column / row.
pub fn label(page: Page, name: &str) -> &str {
    match (page, name) {
        (Page::Voice, "variance") => "DRIFT",
        (Page::Voice, "bend-vcf") => "BEND>F",
        (Page::Voice, "wheel") => "WHL>VIB",
        (Page::Voice, "wheel-vcf") => "WHL>F",
        (Page::Dco, "lfo") => "VIB",
        (Page::Vcf, "cutoff") => "CUTOFF",
        (Page::Vcf, "env-pol") => "POL",
        (Page::Vcf, "env-amt") => "ENV",
        (Page::Vcf, "kbd-track") => "KEYS",
        (Page::Env, "vca-mode") => "VCA",
        (_, "assign") => "ASSIGN",
        (_, "porta") => "PORTA",
        (_, "detune") => "DETUNE",
        (_, "bend") => "BEND",
        (_, "rate") => "RATE",
        (_, "delay") => "DELAY",
        (_, "mode") => "MODE",
        (_, "range") => "RANGE",
        (_, "lfo") => "LFO",
        (_, "pw") => "PW",
        (_, "pwm-mode") => "PWM",
        (_, "pulse") => "PULSE",
        (_, "saw") => "SAW",
        (_, "sub") => "SUB",
        (_, "noise") => "NOISE",
        (_, "trig") => "TRIG",
        (_, "attack") => "ATTACK",
        (_, "decay") => "DECAY",
        (_, "sustain") => "SUSTAIN",
        (_, "release") => "RELEASE",
        (_, "chorus") => "CHORUS",
        (_, "level") => "LEVEL",
        (_, "drive") => "DRIVE",
        (_, other) => other,
    }
}

/// Full name of an option for the value line.
pub fn long_name(page: Page, name: &str) -> &str {
    match (page, name) {
        (Page::Voice, "assign") => "KEY ASSIGN",
        (Page::Voice, "porta") => "PORTAMENTO",
        (Page::Voice, "detune") => "UNISON DETUNE",
        (Page::Voice, "variance") => "VOICE DRIFT",
        (Page::Voice, "bend") => "BEND RANGE",
        (Page::Voice, "bend-vcf") => "BEND > CUTOFF",
        (Page::Voice, "wheel") => "WHEEL > VIBRATO",
        (Page::Voice, "wheel-vcf") => "WHEEL > CUTOFF",
        (Page::Lfo, "rate") => "LFO RATE",
        (Page::Lfo, "delay") => "LFO DELAY",
        (Page::Lfo, "mode") => "LFO MODE",
        (Page::Dco, "range") => "DCO RANGE",
        (Page::Dco, "lfo") => "VIBRATO",
        (Page::Dco, "pw") => "PULSE WIDTH",
        (Page::Dco, "pwm-mode") => "PWM SOURCE",
        (Page::Dco, "pulse") => "PULSE",
        (Page::Dco, "saw") => "SAW",
        (Page::Dco, "sub") => "SUB LEVEL",
        (Page::Dco, "noise") => "NOISE LEVEL",
        (Page::Vcf, "cutoff") => "CUTOFF CV",
        (Page::Vcf, "env-pol") => "ENV POLARITY",
        (Page::Vcf, "env-amt") => "ENV AMOUNT",
        (Page::Vcf, "lfo") => "LFO > CUTOFF",
        (Page::Vcf, "kbd-track") => "KEY TRACKING",
        (Page::Vcf, "trig") => "ENV TRIGGER",
        (Page::Fenv, "attack") => "FILTER ATTACK",
        (Page::Fenv, "decay") => "FILTER DECAY",
        (Page::Fenv, "sustain") => "FILTER SUSTAIN",
        (Page::Fenv, "release") => "FILTER RELEASE",
        (Page::Env, "vca-mode") => "VCA MODE",
        (Page::Env, "attack") => "AMP ATTACK",
        (Page::Env, "decay") => "AMP DECAY",
        (Page::Env, "sustain") => "AMP SUSTAIN",
        (Page::Env, "release") => "AMP RELEASE",
        (Page::Fx, "chorus") => "CHORUS",
        (Page::Fx, "level") => "OUTPUT LEVEL",
        (Page::Fx, "drive") => "DRIVE",
        (Page::CvIn, "in0") => "IN 0 TARGET",
        (Page::CvIn, "in1") => "IN 1 TARGET",
        (Page::CvIn, "in2") => "IN 2 TARGET",
        (Page::CvIn, "in3") => "IN 3 TARGET",
        (Page::CvIn, "amt0") => "IN 0 AMOUNT",
        (Page::CvIn, "amt1") => "IN 1 AMOUNT",
        (Page::CvIn, "amt2") => "IN 2 AMOUNT",
        (Page::CvIn, "amt3") => "IN 3 AMOUNT",
        (Page::CvOut, "out0") => "OUT 0 SOURCE",
        (Page::CvOut, "out1") => "OUT 1 SOURCE",
        (Page::CvOut, "route") => "AUDIO ROUTING",
        (Page::CvOut, "scale") => "FILTER CV SCALE",
        (Page::Misc, "cc-highlight") => "SHOW CC",
        (Page::Misc, "midi-ch") => "MIDI CHANNEL",
        (Page::Misc, "usb-host") => "USB HOST",
        (Page::Misc, "serial-debug") => "SERIAL LOG",
        (Page::Misc, "theme") => "THEME",
        (Page::Misc, "menu") => "MENU TIMEOUT",
        (Page::Misc, "accel") => "ENCODER ACCEL",
        (Page::Misc, "save-opts") => "SAVE OPTIONS",
        (Page::Misc, "wipe-opts") => "WIPE OPTIONS",
        (Page::Perf, "p1") => "SLOT 1",
        (Page::Perf, "p2") => "SLOT 2",
        (Page::Perf, "p3") => "SLOT 3",
        (Page::Perf, "p4") => "SLOT 4",
        (Page::Perf, "p5") => "SLOT 5",
        (Page::Perf, "p6") => "SLOT 6",
        (Page::Preset, "group") => "GROUP",
        (Page::Preset, "bank") => "BANK",
        (Page::Preset, "patch") => "PATCH",
        (Page::Preset, "status") => "STATUS",
        (Page::Preset, "write") => "WRITE",
        (Page::Preset, "init") => "INIT",
        (_, other) => other,
    }
}

/// Knob position 0..32768 of a 0..1 option.
fn knob(opt: &dyn OptionTrait) -> u16 {
    let p = opt.percent();
    let p = if p < 0.0 { 0.0 } else if p > 1.0 { 1.0 } else { p };
    (p * 32768.0 + 0.5) as u16
}

fn seconds(t: &mut Text, s: f32) {
    let _ = if s < 1.0 {
        write!(t, "{:.0} ms", s * 1000.0)
    } else if s < 10.0 {
        write!(t, "{s:.2} s")
    } else {
        write!(t, "{s:.1} s")
    };
}

fn signed(t: &mut Text, x: f32, prec: usize, unit: &str) {
    let _ = if x >= 0.0005 {
        write!(t, "+{x:.prec$} {unit}")
    } else if x <= -0.0005 {
        write!(t, "{x:.prec$} {unit}")
    } else {
        write!(t, "{:.prec$} {unit}", 0.0)
    };
}

fn percent(t: &mut Text, p: f32) {
    let _ = write!(t, "{:.0} %", p * 100.0);
}

/// log10 for the dB display. Own series: micromath 2.1.0's `ln` / `log10` are off
/// by up to 0.12 / 0.05 below 1.0 (fixed in 2.2.0). x = m * 2^e, m in [1, 2);
/// ln m = 2 atanh((m - 1) / (m + 1)), |s| <= 1/3, error < 1e-6.
fn log10(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xFF) as i32 - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let ln_m = 2.0 * s * (1.0 + s2 * (1.0 / 3.0 + s2 * (1.0 / 5.0 + s2 * (1.0 / 7.0 + s2 / 9.0))));
    (e as f32 * core::f32::consts::LN_2 + ln_m) / core::f32::consts::LN_10
}

fn db(t: &mut Text, gain: f32) {
    if gain <= 0.0 {
        let _ = t.push_str("off");
    } else {
        signed(t, 20.0 * log10(gain), 1, "dB");
    }
}

/// Value of a scaled integer option from its text (`-0.50`). The upstream
/// `IntOption::percent()` overflows for i16 options spanning more than 32767
/// (CV amounts -16384..16384: MAX - MIN wraps), so bipolar amounts are read here.
pub fn scaled_value(opt: &dyn OptionTrait) -> f32 {
    opt.value().as_str().trim().parse::<f32>().unwrap_or(0.0)
}

/// Value of an option with its unit. Options without a physical unit (switches,
/// enums, preset fields) show their plain value, upper case.
pub fn value_text(page: Page, opt: &dyn OptionTrait) -> Text {
    let mut t = Text::new();
    if page == Page::CvIn && opt.name().starts_with("amt") {
        signed(&mut t, scaled_value(opt) * 100.0, 0, "%");
        return t;
    }
    let k = knob(opt);
    let x = f32::from(k) / 32768.0;
    match (page, opt.name()) {
        // time constant: knob^3 x 3 s
        (Page::Voice, "porta") => {
            let s = glide::time(k);
            if s <= 0.0 { let _ = t.push_str("off"); } else { seconds(&mut t, s); }
        }
        // unison spread, outermost voices +-25 cents at 1.0 (variance.rs)
        (Page::Voice, "detune") => { let _ = write!(t, "+-{:.0} ct", x * 25.0); }
        (Page::Voice, "variance") => percent(&mut t, x),
        (Page::Voice, "bend") => { let _ = write!(t, "{:.0} st", opt.percent() * 12.0); }
        // bender: 2 octaves at full; mod wheel: 5 octaves at full (main.rs)
        (Page::Voice, "bend-vcf") => { let _ = write!(t, "+-{:.2} oct", x * 2.0); }
        (Page::Voice, "wheel-vcf") => { let _ = write!(t, "+{:.2} oct", x * 5.0); }
        (Page::Voice, "wheel") | (Page::Dco, "lfo") => {
            let _ = write!(t, "+-{:.2} st", f32::from(lfo::dco_depth(k)) / 1024.0);
        }
        (Page::Lfo, "rate") => {
            let hz = lfo::rate_hz(k);
            let _ = if hz < 1.0 { write!(t, "{hz:.2} Hz") } else if hz < 10.0 {
                write!(t, "{hz:.1} Hz") } else { write!(t, "{hz:.0} Hz") };
        }
        (Page::Lfo, "delay") => {
            let s = lfo::delay_s(k);
            if s <= 0.0 { let _ = t.push_str("off"); } else { seconds(&mut t, s); }
        }
        // pulse duty: 50 % (square) .. 26.4 % (dco.rs)
        (Page::Dco, "pw") => { let _ = write!(t, "{:.0} % duty", 50.0 - 23.6 * x); }
        (Page::Dco, "sub") | (Page::Dco, "noise") => percent(&mut t, x),
        // linear around the centre: +-5 octaves (main.rs); volts follow the CV scale
        (Page::Vcf, "cutoff") => signed(&mut t, (x - 0.5) * 10.0, 2, "oct"),
        // full envelope x 1.0 = 10 octaves (jimbo_fcv)
        (Page::Vcf, "env-amt") => { let _ = write!(t, "{:.1} oct", x * 10.0); }
        (Page::Vcf, "lfo") => {
            let _ = write!(t, "+-{:.2} oct", f32::from(lfo::vcf_depth(k)) / 32768.0 * 10.0);
        }
        (Page::Vcf, "kbd-track") => percent(&mut t, x),
        (Page::Fenv, "attack") | (Page::Env, "attack") => seconds(&mut t, env::knob_to_time(k, &env::ATTACK_S)),
        (Page::Fenv, "decay") | (Page::Env, "decay") => seconds(&mut t, env::knob_to_time(k, &env::DECAY_S)),
        (Page::Fenv, "release") | (Page::Env, "release") => seconds(&mut t, env::knob_to_time(k, &env::RELEASE_S)),
        (Page::Fenv, "sustain") | (Page::Env, "sustain") => percent(&mut t, x),
        // output level: gain 4 k^2 (out.rs, 0.45 = default); drive: 1 + 7 d^2
        (Page::Fx, "level") => db(&mut t, 4.0 * x * x),
        (Page::Fx, "drive") => {
            if k == 0 { let _ = t.push_str("off"); } else { db(&mut t, 1.0 + 7.0 * x * x); }
        }
        // bipolar -1..1
        // 0..2 V per octave
        (Page::CvOut, "scale") => { let _ = write!(t, "{:.2} V/oct", opt.percent() * 2.0); }
        _ => {
            for c in opt.value().chars() {
                let _ = t.push(c.to_ascii_uppercase());
            }
        }
    }
    t
}
