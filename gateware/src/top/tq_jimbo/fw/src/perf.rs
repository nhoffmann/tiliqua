//! Performance page (TQ-Jimbo): six slots, each pointing at one sound parameter.
//!
//! A slot is an `EnumOption<PerfParam>` on the PERF page (system option, not part
//! of a preset). The UI (`jimbo_ui.rs`) routes the encoder to the slot's *target*
//! while a slot is being edited, and to the slot itself in assign mode; the panel
//! (`panel.rs`) draws the target's control. [`target`] / [`target_mut`] resolve a
//! slot to the option it points at.

use opts::OptionTrait;
use serde_derive::{Deserialize, Serialize};
use strum_macros::{EnumIter, IntoStaticStr};

use crate::options::{Opts, Page};

/// Parameters a PERF slot can show (the patch parameters a hand goes to while
/// playing; enum switches only where they matter live).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum PerfParam {
    #[default]
    Off,
    // filter CV / filter envelope
    Cutoff,
    EnvAmt,
    FcvLfo,
    KbdTrack,
    FenvAttack,
    FenvDecay,
    FenvSustain,
    FenvRelease,
    // amp envelope
    EnvAttack,
    EnvDecay,
    EnvSustain,
    EnvRelease,
    // LFO / DCO
    LfoRate,
    LfoDelay,
    Vibrato,
    Pw,
    Sub,
    Noise,
    Range,
    // voice
    Porta,
    Detune,
    // FX / output
    Chorus,
    Level,
    Drive,
}

/// Page of the parameter (for labels and units).
pub fn page(p: PerfParam) -> Page {
    use PerfParam::*;
    match p {
        Off => Page::Perf,
        Cutoff | EnvAmt | FcvLfo | KbdTrack => Page::Vcf,
        FenvAttack | FenvDecay | FenvSustain | FenvRelease => Page::Fenv,
        EnvAttack | EnvDecay | EnvSustain | EnvRelease => Page::Env,
        LfoRate | LfoDelay => Page::Lfo,
        Vibrato | Pw | Sub | Noise | Range => Page::Dco,
        Porta | Detune => Page::Voice,
        Chorus | Level | Drive => Page::Fx,
    }
}

macro_rules! targets {
    ($o:expr, $p:expr, $($r:tt)*) => {{
        use PerfParam::*;
        let o = $o;
        match $p {
            Off => None,
            Cutoff => Some($($r)* o.vcf.cutoff),
            EnvAmt => Some($($r)* o.vcf.env_amt),
            FcvLfo => Some($($r)* o.vcf.lfo),
            KbdTrack => Some($($r)* o.vcf.kbd_track),
            FenvAttack => Some($($r)* o.fenv.attack),
            FenvDecay => Some($($r)* o.fenv.decay),
            FenvSustain => Some($($r)* o.fenv.sustain),
            FenvRelease => Some($($r)* o.fenv.release),
            EnvAttack => Some($($r)* o.adsr.attack),
            EnvDecay => Some($($r)* o.adsr.decay),
            EnvSustain => Some($($r)* o.adsr.sustain),
            EnvRelease => Some($($r)* o.adsr.release),
            LfoRate => Some($($r)* o.lfo.rate),
            LfoDelay => Some($($r)* o.lfo.delay),
            Vibrato => Some($($r)* o.dco.lfo),
            Pw => Some($($r)* o.dco.pw),
            Sub => Some($($r)* o.dco.sub),
            Noise => Some($($r)* o.dco.noise),
            Range => Some($($r)* o.dco.range),
            Porta => Some($($r)* o.voice.porta),
            Detune => Some($($r)* o.voice.detune),
            Chorus => Some($($r)* o.effect.chorus),
            Level => Some($($r)* o.effect.level),
            Drive => Some($($r)* o.effect.drive),
        }
    }};
}

/// The option a slot points at (`None` for `off`).
pub fn target(o: &Opts, p: PerfParam) -> Option<&dyn OptionTrait> {
    targets!(o, p, &)
}

/// Mutable access to the option a slot points at.
pub fn target_mut(o: &mut Opts, p: PerfParam) -> Option<&mut dyn OptionTrait> {
    targets!(o, p, &mut)
}

/// Slot values of the PERF page, in page order.
pub fn slots(o: &Opts) -> [PerfParam; 6] {
    let p = &o.perf;
    [p.p1.value, p.p2.value, p.p3.value, p.p4.value, p.p5.value, p.p6.value]
}
