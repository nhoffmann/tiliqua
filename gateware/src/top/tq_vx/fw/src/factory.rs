//! Factory sounds F1..F8 and G1..G8 (preset.rs; bank G added in v0.2,
//! 2026-12-27): read-only starting points built into the firmware. Each is the default sound plus a few changes, so options added
//! later keep their defaults here too. First drafts (2026-12-07), to be tuned
//! by ear.

use crate::options::*;
use crate::preset;

pub const N: usize = 16;

/// Names as shown on the PRESET page status (keep them short: status is
/// "F8 " + name + "*" in 32 characters).
pub const NAMES: [&str; N] = [
    "vocoder", "robot", "choir", "formant", "dub", "slapback", "chopper", "abyss",
    "deep", "tiny", "smear", "whisper", "wide", "push", "radio", "slap+throw",
];

/// F1 "vocoder": the clean base of bank G (G1..G8 are F1 plus one idea each,
/// rendered for the user 2026-12-27, `build/perf_ideas`).
fn classic(o: &mut Opts) {
    o.mix.dry.value = 0;
    o.carrier.sub.value = 16384;
    o.vocoder.release.value = 40;
    o.mix.bass.value = 50;
    o.mix.saturate.value = 10;
    o.mix.push.value = 24;
    o.delay.level.value = 0;
}

/// Load factory sound `i` into the sound pages of `o` (other pages untouched).
pub fn apply(o: &mut Opts, i: usize) {
    preset::reset(o);
    match i {
        // classic vocoder: clean, voice only through the bands, no delay
        // (user, 2026-12-13: also the lab's plain-vocoder reference, vx_lab `vocoder_f1*`).
        // Fuller (user by ear, 2026-12-14): more sub, 40 ms release, bass
        // channel ~-6 dB under the vocoder following the voice, light saturation,
        // +24 dB into the limiter (real limiting, user 2026-12-15).
        0 => classic(o),
        // robot: octave-down square, instant envelopes (buzz), dry off; edge
        // from the output saturation (was the drive's hard clip, removed 2026-12-19)
        1 => {
            o.carrier.transpose.value = -12;
            o.carrier.pulse.value = OnOff::On;
            o.vocoder.attack.value = 0;
            o.vocoder.release.value = 3;
            o.mix.saturate.value = 40;
            o.mix.dry.value = 0;
            o.delay.level.value = 0;
        }
        // choir: detuned saw + pulse, slow envelopes, a little dry, long echo
        2 => {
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
            o.vocoder.shift.value = 4;
            o.vocoder.rotate.value = OnOff::On;
            o.mix.dry.value = 0;
            o.delay.time.value = 250;
            o.delay.feedback.value = 25;
            o.delay.level.value = 20;
        }
        // dub (replaces "fuzz", drive removed 2026-12-19; draft): vocoder with a
        // dotted-eighth echo at 120 BPM, long feedback; throw (user, 2026-12-20):
        // only what is sung while key C# acts goes into the delay
        4 => {
            o.mix.dry.value = 10;
            o.delay.send.value = DelaySend::Throw;
            o.delay.time.value = 375;
            o.delay.feedback.value = 70;
            o.delay.level.value = 45;
        }
        // slapback (replaces "crush"; draft): mostly dry voice, one short echo
        5 => {
            o.mix.dry.value = 70;
            o.mix.vocoder.value = 40;
            o.delay.time.value = 110;
            o.delay.feedback.value = 10;
            o.delay.level.value = 50;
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
            o.carrier.transpose.value = -24;
            o.carrier.sub.value = 16384;
            o.vocoder.attack.value = 200;
            o.vocoder.release.value = 1500;
            o.mix.dry.value = 30;
            o.delay.time.value = 2000;
            o.delay.feedback.value = 95;
            o.delay.level.value = 60;
        }
        // G1 deep: bands shifted 3 down (bigger, darker voice)
        8 => {
            classic(o);
            o.vocoder.shift.value = -3;
        }
        // G2 tiny: bands shifted 3 up, no wrap (smaller voice; F4 wraps at +4)
        9 => {
            classic(o);
            o.vocoder.shift.value = 3;
        }
        // G3 smear: slow release, words blur into a pad; a soft echo
        10 => {
            classic(o);
            o.vocoder.attack.value = 20;
            o.vocoder.release.value = 400;
            o.delay.time.value = 500;
            o.delay.feedback.value = 40;
            o.delay.level.value = 20;
        }
        // G4 whisper: noise carrier only (pitchless, breathy); auto level
        // makes up the level
        11 => {
            classic(o);
            o.carrier.saw.value = OnOffDefaultOn::Off;
            o.carrier.sub.value = 0;
            o.carrier.noise.value = 32768;
            o.mix.bass.value = 0;
        }
        // G5 wide: detuned carrier voices (ensemble)
        12 => {
            classic(o);
            o.carrier.spread.value = 10;
        }
        // G6 push: heavy output saturation
        13 => {
            classic(o);
            o.mix.saturate.value = 70;
        }
        // G7 radio: lo-fi voice with a short slapback
        14 => {
            classic(o);
            o.mix.lofi.value = OnOff::On;
            o.delay.slap_time.value = 80;
            o.delay.slap_level.value = 40;
        }
        // G8 slap+throw: slapback always, plus a long echo only while C# acts
        15 => {
            classic(o);
            o.mix.dry.value = 40;
            o.delay.slap_time.value = 110;
            o.delay.slap_level.value = 50;
            o.delay.send.value = DelaySend::Throw;
            o.delay.time.value = 375;
            o.delay.feedback.value = 50;
            o.delay.level.value = 40;
        }
        _ => {}
    }
}
