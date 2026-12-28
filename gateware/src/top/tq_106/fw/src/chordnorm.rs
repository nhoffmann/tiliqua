//! Chord normalisation (MISC page `chord norm`, a system setting; ported from
//! TQ-Jimbo): optionally make a chord about as loud as a single note, softly, as
//! modern polysynths do it. Default 0 = the Juno's plain voice sum (6 notes ~ +8 dB
//! over one), so TQ-106 sounds as before unless the setting is turned up.
//!
//! The firmware can't see the voice envelopes, so it models them from the tracker
//! gates and the ENV page (same times as the gateware ADSR, `env.rs`): attack ramp,
//! decay to sustain, release. A voice's modelled amplitude is `w` (0..1). Voices
//! that don't line up add in power, so the chord's level over its loudest voice is
//! `n_eff = sum(w^2) / max(w)^2` (6 equal voices: 6). The gain on the voice sum
//! is `n_eff ^ -k`, `k = 0.5 * amount`:
//!
//! - amount 0: Juno behaviour (gain 1);
//! - amount 1: a chord as loud as one note (for detuned / different notes);
//! - 0.625 (`k = 0.31`, TQ-Jimbo's default): a 6-note chord ~ +3 dB over one note.
//!
//! The model follows the envelopes, so the gain doesn't pump: a slow-attack note
//! joining a chord lowers the gain as it fades in, and a released chord keeps its
//! gain while its tails ring out (no swell). One note alone always gets gain 1.
//! Unison (all voices on one key) is one note press: gain 1, no normalisation.
//! The gain goes on the output pre-gain (before the soft limiter), so chords also
//! push less into the limiter.

#[allow(unused_imports)]
use micromath::F32Ext;

use crate::env;

pub const N: usize = 6;

/// Below this the voice is treated as silent (-60 dB).
const W_MIN: f32 = 0.001;
/// VCA gate mode: the Juno's VCA follows the gate with a short click-free ramp.
const GATE_RAMP_S: f32 = 0.002;
/// -60 dB in natural-log units (3 ln 10), as `env.rs`.
const LN_1000: f32 = 6.907755;

/// ENV page knobs (0..32768) as the firmware writes them: attack, decay, release,
/// sustain, VCA mode GATE.
pub type EnvKnobs = (u16, u16, u16, u16, bool);

#[derive(Clone, Copy, PartialEq)]
pub struct EnvParams {
    pub attack_s: f32,
    pub decay_s: f32,
    pub release_s: f32,
    pub sustain: f32,   // 0..1
    pub vca_gate: bool, // VCA mode GATE: amplitude = gate, not the envelope
}

impl EnvParams {
    /// From the ENV page knobs (0..32768), as the gateware gets them.
    pub fn from_knobs(k: EnvKnobs) -> Self {
        let (attack, decay, release, sustain, vca_gate) = k;
        Self {
            attack_s: env::knob_to_time(attack, &env::ATTACK_S),
            decay_s: env::knob_to_time(decay, &env::DECAY_S),
            release_s: env::knob_to_time(release, &env::RELEASE_S),
            sustain: f32::from(sustain.min(32768)) / 32768.0,
            vca_gate,
        }
    }
}

/// Per-tick coefficients (recomputed only when the ENV knobs change).
#[derive(Clone, Copy)]
struct Coefs {
    attack_step: f32,  // linear ramp per tick
    decay_mul: f32,    // per-tick factor towards sustain
    release_mul: f32,  // per-tick factor towards 0
    sustain: f32,
}

fn decay_factor(seconds: f32, dt: f32) -> f32 {
    (-LN_1000 * dt / seconds.max(1e-4)).exp()
}

impl Coefs {
    fn new(p: &EnvParams, dt: f32) -> Self {
        if p.vca_gate {
            Self {
                attack_step: (dt / GATE_RAMP_S).min(1.0),
                decay_mul: 0.0,
                release_mul: decay_factor(GATE_RAMP_S, dt),
                sustain: 1.0,
            }
        } else {
            Self {
                attack_step: (dt / p.attack_s.max(1e-4)).min(1.0),
                decay_mul: decay_factor(p.decay_s, dt),
                release_mul: decay_factor(p.release_s, dt),
                sustain: p.sustain,
            }
        }
    }
}

pub struct ChordNorm {
    dt: f32,
    w: [f32; N],
    attacking: [bool; N],
    gate: [bool; N],
    knobs: Option<EnvKnobs>,
    coefs: Coefs,
    // last n_eff while something sounded: held through silence, so the end of a
    // released chord's tail doesn't jump back to gain 1
    last_n: f32,
}

impl ChordNorm {
    /// `tick_s`: update period (the firmware tick, 5 ms).
    pub fn new(tick_s: f32) -> Self {
        Self {
            dt: tick_s,
            w: [0.0; N],
            attacking: [false; N],
            gate: [false; N],
            knobs: None,
            last_n: 1.0,
            coefs: Coefs { attack_step: 1.0, decay_mul: 0.0, release_mul: 0.0, sustain: 1.0 },
        }
    }

    /// Advance the voice model one tick and return the gain for the voice sum
    /// (0 < gain <= 1). `amount`: the `chord norm` knob, 0..32768.
    /// The envelope times are recomputed only when an ENV knob moves.
    pub fn tick(&mut self, gates: [bool; N], knobs: EnvKnobs, unison: bool, amount: u16) -> f32 {
        if self.knobs != Some(knobs) {
            self.knobs = Some(knobs);
            self.coefs = Coefs::new(&EnvParams::from_knobs(knobs), self.dt);
        }
        let c = self.coefs;
        for v in 0..N {
            if gates[v] && !self.gate[v] {
                // new note (or a stolen voice): attack from the current level
                self.attacking[v] = true;
            }
            self.gate[v] = gates[v];
            let w = &mut self.w[v];
            if gates[v] {
                if self.attacking[v] {
                    *w += c.attack_step;
                    if *w >= 1.0 {
                        *w = 1.0;
                        self.attacking[v] = false;
                    }
                } else {
                    *w = c.sustain + (*w - c.sustain) * c.decay_mul;
                }
            } else {
                self.attacking[v] = false;
                *w *= c.release_mul;
                if *w < W_MIN * W_MIN {
                    *w = 0.0;
                }
            }
        }
        if let Some(n) = n_eff_sounding(&self.w) {
            self.last_n = n;
        }
        if unison || amount == 0 {
            return 1.0;
        }
        gain(self.last_n, amount)
    }
}

/// Power sum over the loudest voice: the number of equally loud voices that would
/// give the same level (1 when at most one voice sounds).
pub fn n_eff(w: &[f32; N]) -> f32 {
    n_eff_sounding(w).unwrap_or(1.0)
}

/// `n_eff`, or None when every voice is below -60 dB.
fn n_eff_sounding(w: &[f32; N]) -> Option<f32> {
    let mut max = 0.0f32;
    let mut sum2 = 0.0f32;
    for &x in w {
        max = max.max(x);
        sum2 += x * x;
    }
    if max < W_MIN {
        None
    } else {
        Some((sum2 / (max * max)).max(1.0))
    }
}

/// `n_eff ^ (-0.5 * amount)`.
pub fn gain(n_eff: f32, amount: u16) -> f32 {
    let k = 0.5 * f32::from(amount.min(32768)) / 32768.0;
    if n_eff <= 1.0 || k <= 0.0 {
        1.0
    } else {
        (-k * n_eff.ln()).exp()
    }
}

/// Apply the gain to the `drive` (pre-gain) register value.
pub fn scale_pre(pre_raw: u16, g: f32) -> u16 {
    ((f32::from(pre_raw) * g.clamp(0.0, 1.0)) + 0.5) as u16
}
