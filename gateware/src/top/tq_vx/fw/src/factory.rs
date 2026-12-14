//! Factory sounds F1..F8 (preset.rs): read-only starting points built into the
//! firmware. Each is the default sound plus a few changes, so options added
//! later keep their defaults here too. First drafts (2026-12-07), to be tuned
//! by ear.

use crate::options::*;
use crate::preset;

pub const N: usize = 8;

/// Names as shown on the PRESET page status (keep them short: status is
/// "F8 " + name + "*" in 32 characters).
pub const NAMES: [&str; N] = [
    "vocoder", "robot", "choir", "formant", "fuzz", "crush", "chopper", "abyss",
];

/// Load factory sound `i` into the sound pages of `o` (other pages untouched).
pub fn apply(o: &mut Opts, i: usize) {
    preset::reset(o);
    match i {
        // classic vocoder: clean, voice only through the bands, no delay
        // (user, 2026-12-13: also the lab's plain-vocoder reference, vx_lab `vocoder_f1*`).
        // Fuller (user by ear, 2026-12-14): more sub, 40 ms release, bass
        // channel ~-6 dB under the vocoder following the voice, light saturation,
        // +24 dB into the limiter (real limiting, user 2026-12-15).
        0 => {
            o.drive.gain.value = 0;
            o.mix.dry.value = 0;
            o.carrier.sub.value = 16384;
            o.vocoder.release.value = 40;
            o.mix.bass.value = 50;
            o.mix.saturate.value = 10;
            o.mix.push.value = 24;
            o.delay.level.value = 0;
        }
        // robot: octave-down square, instant envelopes (buzz), hard edge, dry off
        1 => {
            o.carrier.transpose.value = -12;
            o.carrier.pulse.value = OnOff::On;
            o.vocoder.attack.value = 0;
            o.vocoder.release.value = 3;
            o.drive.mode.value = DriveMode::Hard;
            o.drive.gain.value = 6;
            o.mix.dry.value = 0;
            o.delay.level.value = 0;
        }
        // choir: detuned saw + pulse, slow envelopes, a little dry, long echo
        2 => {
            o.drive.gain.value = 0;
            o.carrier.spread.value = 25;
            o.carrier.pulse.value = OnOff::On;
            o.carrier.pw.value = 12288;
            o.vocoder.attack.value = 30;
            o.vocoder.release.value = 150;
            o.mix.dry.value = 20;
            o.delay.time.value = 650;
            o.delay.feedback.value = 50;
            o.delay.level.value = 35;
        }
        // formant: bands shifted up 4 and wrapped
        3 => {
            o.drive.gain.value = 0;
            o.vocoder.shift.value = 4;
            o.vocoder.rotate.value = OnOff::On;
            o.mix.dry.value = 0;
            o.delay.time.value = 250;
            o.delay.feedback.value = 25;
            o.delay.level.value = 20;
        }
        // fuzz: squashed voice into an asymmetric wavefolder, no vocoder
        4 => {
            o.comp.threshold.value = -30;
            o.comp.ratio.value = Ratio::Inf;
            o.comp.attack.value = 0;
            o.comp.makeup.value = 12;
            o.drive.mode.value = DriveMode::Fold;
            o.drive.gain.value = 30;
            o.drive.bias.value = 20;
            o.mix.vocoder.value = 0;
            o.delay.time.value = 120;
            o.delay.feedback.value = 30;
            o.delay.level.value = 20;
        }
        // crush: 4 bits, sample-rate reduced, some vocoder under it
        5 => {
            o.drive.mode.value = DriveMode::Crush;
            o.drive.gain.value = 6;
            o.drive.bits.value = 4;
            o.drive.decimate.value = 10;
            o.mix.vocoder.value = 40;
            o.delay.level.value = 0;
        }
        // chopper: gate chops 1/16 at 120 BPM, into a ping of echoes
        6 => {
            o.gate.chop.value = OnOff::On;
            o.gate.chop_ms.value = 125;
            o.gate.chop_duty.value = 50;
            o.gate.chop_edge.value = 1;
            o.mix.vocoder.value = 60;
            o.delay.time.value = 380;
            o.delay.feedback.value = 60;
            o.delay.level.value = 40;
        }
        // abyss: two octaves down, smeared envelopes, long near-endless delay
        7 => {
            o.drive.gain.value = 0;
            o.carrier.transpose.value = -24;
            o.carrier.sub.value = 16384;
            o.vocoder.attack.value = 200;
            o.vocoder.release.value = 1500;
            o.mix.dry.value = 30;
            o.delay.time.value = 2000;
            o.delay.feedback.value = 95;
            o.delay.level.value = 60;
        }
        _ => {}
    }
}
