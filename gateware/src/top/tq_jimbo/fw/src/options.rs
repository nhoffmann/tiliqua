use opts::*;
use strum_macros::{EnumIter, IntoStaticStr};
use serde_derive::{Serialize, Deserialize};

#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "SCREAMING-KEBAB-CASE")]
pub enum Page {
    #[default]
    Help,
    Perf,
    Preset,
    Voice,
    Lfo,
    Dco,
    Vcf,
    Fenv,
    Env,
    Fx,
    CvIn,
    CvOut,
    Misc,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum Switch {
    Off,
    #[default]
    On,
}

// Juno DCO range (octave): 16' = one octave down, 8' = normal, 4' = one octave up.
#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum DcoRange {
    #[strum(serialize = "16'")]
    Ft16 = 0,
    #[default]
    #[strum(serialize = "8'")]
    Ft8 = 1,
    #[strum(serialize = "4'")]
    Ft4 = 2,
}

// Juno chorus (JunoFx): off, I, II, I+II.
#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum ChorusMode {
    #[default]
    Off = 0,
    #[strum(serialize = "I")]
    I = 1,
    #[strum(serialize = "II")]
    II = 2,
    #[strum(serialize = "I+II")]
    Both = 3,
}

// CV input targets (fw cv.rs). Pitch / cutoff: audio rate in gateware (1V/oct at
// amount 1.0); the rest: firmware knob offsets (+-5 V x amount 1.0 = full range).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum CvTarget {
    #[default]
    Off,
    Pitch,
    Cutoff,
    Pw,
    EnvAmt,
    LfoRate,
    Vibrato,
    VcfLfo,
    Porta,
    Level,
    Drive,
}

// CV output sources (juno_cv.JunoCvOut; values = gateware source index).
#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum CvOutSrc {
    Off = 0,
    #[default]
    Lfo = 1,
    Env = 2,
    Gate = 3,
    Pitch = 4,
    // TQ-Jimbo: filter CV (to the external filter's cutoff) and filter envelope (0..8 V)
    Fcv = 5,
    Fenv = 6,
}

// Filter envelope trigger: every new note restarts the attack, or only the first
// note after all keys are up (jimbo_fcv.FilterGate).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum FenvTrig {
    #[default]
    Retrig,
    Legato,
}

// Audio routing: A `direct` = chorus -> out2 / out3 -> external filter; B `loop` =
// insert loop: dry mono mix on out0 -> external filter -> in0 -> chorus -> out2 / out3.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum Routing {
    #[default]
    Direct,
    Loop,
}

// Key assign: poly (6 voices) or unison (all voices on the last note, legato).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum AssignMode {
    #[default]
    Poly,
    Unison,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum PwmMode {
    #[default]
    Man,
    Lfo,
}

/// Juno-60 LFO mode. Auto: the LFO always reaches DCO / VCF. Manual: only as far
/// as the mod wheel is up (the Juno-60 LFO trigger button, proportional).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum LfoMode {
    #[default]
    Auto,
    Manual,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum VcaMode {
    #[default]
    Env,
    Gate,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum EnvPolarity {
    #[default]
    Pos,
    Neg,
}

// Menu colours (theme.rs): the upstream linear palette, or high contrast (grey /
// white text, amber for the selection and lit LEDs).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum Theme {
    Normal,
    #[default]
    Contrast,
}

// How long the menu stays on screen after the last encoder touch.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
pub enum MenuTimeout {
    #[strum(serialize = "2 s")] S2,
    #[default]
    #[strum(serialize = "4 s")] S4,
    #[strum(serialize = "8 s")] S8,
    #[strum(serialize = "16 s")] S16,
    #[strum(serialize = "always")] Always,
}

impl MenuTimeout {
    /// Milliseconds, `None` = menu always shown.
    pub fn ms(self) -> Option<u32> {
        match self {
            Self::S2 => Some(2000),
            Self::S4 => Some(4000),
            Self::S8 => Some(8000),
            Self::S16 => Some(16000),
            Self::Always => None,
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum UsbHost {
    #[default]
    Off,
    On,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum UsbMidiSerialDebug {
    #[default]
    Off,
    On,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum CcHighlight {
    Off,
    #[default]
    On,
}

#[repr(u8)]
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum MidiChannel {
    #[default]
    All,
    Ch1,  Ch2,  Ch3,  Ch4,
    Ch5,  Ch6,  Ch7,  Ch8,
    Ch9,  Ch10, Ch11, Ch12,
    Ch13, Ch14, Ch15, Ch16,
}

impl MidiChannel {
    pub fn to_filter(self) -> Option<u8> {
        match self {
            Self::All => None,
            _ => Some(self as u8),
        }
    }
}

// Preset group (preset.rs locations): USER (flash, A1..H8) or a read-only
// factory group (factory.rs): Juno-60 bank A / B (A11..A78 / B11..B78),
// Juno-106 group A / B (A11..A88 / B11..B88).
#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
pub enum Group {
    #[default]
    #[strum(serialize = "user")] User = 0,
    #[strum(serialize = "60-a")] J60A = 1,
    #[strum(serialize = "60-b")] J60B = 2,
    #[strum(serialize = "106-a")] J106A = 3,
    #[strum(serialize = "106-b")] J106B = 4,
}

// Preset location, Juno-style: bank x patch 1-8 (preset.rs). USER banks are
// lettered A-H, factory banks numbered 1-8 (the panel shows the digits).
#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
pub enum Bank {
    #[default]
    #[strum(serialize = "A")] A = 0,
    #[strum(serialize = "B")] B = 1,
    #[strum(serialize = "C")] C = 2,
    #[strum(serialize = "D")] D = 3,
    #[strum(serialize = "E")] E = 4,
    #[strum(serialize = "F")] F = 5,
    #[strum(serialize = "G")] G = 6,
    #[strum(serialize = "H")] H = 7,
}

#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
pub enum PatchNum {
    #[default]
    #[strum(serialize = "1")] P1 = 0,
    #[strum(serialize = "2")] P2 = 1,
    #[strum(serialize = "3")] P3 = 2,
    #[strum(serialize = "4")] P4 = 3,
    #[strum(serialize = "5")] P5 = 4,
    #[strum(serialize = "6")] P6 = 5,
    #[strum(serialize = "7")] P7 = 6,
    #[strum(serialize = "8")] P8 = 7,
}

pub use crate::perf::PerfParam;

int_params!(PageNumParams<u16>    { step: 1, min: 0, max: 0 });
int_params!(BendParams<u16>       { step: 1, min: 0, max: 12 });
int_params!(CvAmtParams<i16>      { step: 512, min: -16384, max: 16384, format: IntFormat::Scaled { divisor: 16384, precision: 2, suffix: "" } });
int_params!(DriveParams<u16>    { step: 2048, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
int_params!(LevelParams<u16>      { step: 2048, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
int_params!(PwParams<u16>         { step: 2048, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
int_params!(CutoffParams<u16>     { step: 512, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
int_params!(EnvAmtParams<u16>     { step: 1024, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
// filter CV scale, volts per octave (16384 = 1.00 V/oct)
int_params!(FcvScaleParams<u16>   { step: 164, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 16384, precision: 2, suffix: "" } });
int_params!(KbdTrackParams<u16>   { step: 2048, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
// ADSR times: knob = Juno-106 slider / 127 (fw env.rs maps it to KR-106-measured times)
int_params!(AdsrTimeParams<u16>  { step: 1024, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
int_params!(AdsrLevelParams<u16> { step: 1024, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
// help text ~180 lines, 28 visible (upstream draw_help)
int_params!(ScrollParams<u8>      { step: 1, min: 0, max: 160 });

button_params!(OneShotButtonParams { mode: ButtonMode::OneShot });

#[derive(OptionPage, Clone)]
pub struct HelpOpts {
    #[option(0)]
    pub scroll: IntOption<ScrollParams>,
}

// Presets (Phase 6, preset.rs): group USER (64 slots A1..H8 in flash) or a
// read-only factory group (Juno-106 A11..B88). Turning group / bank / patch
// loads the location immediately (Juno-106 style; MIDI bank select CC 0 +
// program change does the same, docs/MIDI_CV.md).
// `write` stores the current sound: first press arms it (`status` shows the
// target, bank / patch now pick the target without loading), second press
// writes; USER slots only (arming on a factory patch moves the target to the
// USER slot with the same bank / patch). `init` loads the default sound. `status`: active location, `*` when
// edited since load / write.
#[derive(OptionPage, Clone)]
pub struct PresetOpts {
    #[option]
    pub group: EnumOption<Group>,
    #[option]
    pub bank: EnumOption<Bank>,
    #[option]
    pub patch: EnumOption<PatchNum>,
    #[option("init")]
    pub status: StringOption,
    #[option(false)]
    pub write: ButtonOption<OneShotButtonParams>,
    #[option(false)]
    pub init: ButtonOption<OneShotButtonParams>,
}

// Voice / keyboard controls (Juno-106 left-hand panel): key assign (poly /
// unison), portamento (per-voice exponential glide on the note pitch, juno_glide;
// knob^3 * 3 s, 0 = off), unison detune spread (0 .. +-25 cents) and per-voice
// variance (1.0 = KR-106 tolerances: pitch +-3 cents, cutoff +-5 %; fw variance.rs).
// Performance (Juno-106 bender section): bend range (semitones), bender -> VCF
// (0 .. +-2 octaves), mod wheel -> vibrato depth (the Juno-106 LFO lever; same
// curve as the DCO LFO knob, added to it), mod wheel -> VCF (opens the cutoff,
// 0 .. +5 octaves at full wheel; not on a Juno, default off).
#[derive(OptionPage, Clone)]
pub struct VoiceOpts {
    #[option]
    pub assign: EnumOption<AssignMode>,
    #[option(0)]
    pub porta: IntOption<LevelParams>,
    #[option(0)]
    pub detune: IntOption<LevelParams>,
    #[option(32768)]
    pub variance: IntOption<LevelParams>,
    #[option(2)]
    pub bend: IntOption<BendParams>,
    #[option(0)]
    pub bend_vcf: IntOption<LevelParams>,
    #[option(16384)]
    pub wheel: IntOption<LevelParams>,
    #[option(0)]
    pub wheel_vcf: IntOption<LevelParams>,
}

// Juno LFO (JunoLfo): one global triangle LFO with delay (fade-in after a new
// note). Knobs = Juno-106 sliders, KR-106-measured curves (fw lfo.rs).
// Pages and option order follow the Juno-106 panel: LFO, DCO, VCF (no resonance /
// HPF in TQ-Jimbo: filtering is external),
// ENV (VCA mode + ADSR), FX (chorus, output level, drive).
#[derive(OptionPage, Clone)]
pub struct LfoOpts {
    #[option(21299)]
    pub rate: IntOption<LevelParams>,
    #[option(0)]
    pub delay: IntOption<LevelParams>,
    #[option]
    pub mode: EnumOption<LfoMode>,
}

// Juno DCO mixer (MultiJunoOsc): saw / pulse on-off, pulse width,
// sub-oscillator and noise levels. All live (no table rewrite).
#[derive(OptionPage, Clone)]
pub struct DcoOpts {
    #[option]
    pub range: EnumOption<DcoRange>,
    #[option(0)]
    pub lfo: IntOption<LevelParams>,
    #[option(0)]
    pub pw: IntOption<PwParams>,
    #[option]
    pub pwm_mode: EnumOption<PwmMode>,
    #[option(Switch::Off)]
    pub pulse: EnumOption<Switch>,
    #[option(Switch::On)]
    pub saw: EnumOption<Switch>,
    #[option(0)]
    pub sub: IntOption<LevelParams>,
    #[option(0)]
    pub noise: IntOption<LevelParams>,
}

// Filter CV (TQ-Jimbo, external filter; page FCV): cutoff = offset, linear (0.5 =
// 0 V, 0 / 1 = -5 / +5 octaves), + filter envelope x amount, LFO, keyboard tracking
// (last note, relative to C4), bend / mod wheel (VOICE page), CV in (cutoff target).
#[derive(OptionPage, Clone)]
pub struct VcfOpts {
    #[option(16384)]
    pub cutoff: IntOption<CutoffParams>,
    #[option]
    pub env_pol: EnumOption<EnvPolarity>,
    #[option(19661)]
    pub env_amt: IntOption<EnvAmtParams>,
    #[option(0)]
    pub lfo: IntOption<LevelParams>,
    #[option(16384)]
    pub kbd_track: IntOption<KbdTrackParams>,
    #[option]
    pub trig: EnumOption<FenvTrig>,
}

// Filter envelope (page FENV): Juno-106 envelope curves, own A / D / S / R.
#[derive(OptionPage, Clone)]
pub struct FenvOpts {
    #[option(0)]
    pub attack: IntOption<AdsrTimeParams>,
    #[option(8192)]
    pub decay: IntOption<AdsrTimeParams>,
    #[option(16384)]
    pub sustain: IntOption<AdsrLevelParams>,
    #[option(6554)]
    pub release: IntOption<AdsrTimeParams>,
}

// Output stage (juno_output / fw out.rs): level (clean up to ~5 V, soft limiter
// above; default 0.45 = default 6-voice chord at ~5 V), drive (extra gain into the
// limiter with level compensation; 0 = off = clean Juno).
#[derive(OptionPage, Clone)]
pub struct EffectOpts {
    #[option]
    pub chorus: EnumOption<ChorusMode>,
    #[option(14746)]
    pub level: IntOption<LevelParams>,
    #[option(0)]
    pub drive: IntOption<DriveParams>,
}

#[derive(OptionPage, Clone)]
pub struct AdsrOpts {
    #[option]
    pub vca_mode: EnumOption<VcaMode>,
    #[option(0)]
    pub attack: IntOption<AdsrTimeParams>,
    #[option(8192)]
    pub decay: IntOption<AdsrTimeParams>,
    #[option(16384)]
    pub sustain: IntOption<AdsrLevelParams>,
    #[option(6554)]
    pub release: IntOption<AdsrTimeParams>,
}

// CV input jacks: in0..in3 target + amount (page CV IN).
#[derive(OptionPage, Clone)]
pub struct CvInOpts {
    #[option(CvTarget::Pitch)]
    pub in0: EnumOption<CvTarget>,
    #[option(16384)]
    pub amt0: IntOption<CvAmtParams>,
    #[option(CvTarget::Cutoff)]
    pub in1: EnumOption<CvTarget>,
    #[option(16384)]
    pub amt1: IntOption<CvAmtParams>,
    #[option(CvTarget::Off)]
    pub in2: EnumOption<CvTarget>,
    #[option(16384)]
    pub amt2: IntOption<CvAmtParams>,
    #[option(CvTarget::Off)]
    pub in3: EnumOption<CvTarget>,
    #[option(16384)]
    pub amt3: IntOption<CvAmtParams>,
}

// CV outputs out0 / out1, audio routing (direct / insert loop) and the filter CV
// scale (page CV OUT).
#[derive(OptionPage, Clone)]
pub struct CvOutOpts {
    #[option(CvOutSrc::Fcv)]
    pub out0: EnumOption<CvOutSrc>,
    #[option(CvOutSrc::Lfo)]
    pub out1: EnumOption<CvOutSrc>,
    #[option]
    pub route: EnumOption<Routing>,
    #[option(16384)]
    pub scale: IntOption<FcvScaleParams>,
}

// Performance page (perf.rs): six slots, each showing one sound parameter
// (`PerfParam`). Press + turn edits the parameter itself; a long press on a slot
// switches it to assign mode (turn picks the parameter, press ends). System
// options, not part of a preset.
#[derive(OptionPage, Clone)]
pub struct PerfOpts {
    #[option(PerfParam::Cutoff)]
    pub p1: EnumOption<PerfParam>,
    #[option(PerfParam::EnvAmt)]
    pub p2: EnumOption<PerfParam>,
    #[option(PerfParam::FenvDecay)]
    pub p3: EnumOption<PerfParam>,
    #[option(PerfParam::EnvRelease)]
    pub p4: EnumOption<PerfParam>,
    #[option(PerfParam::LfoRate)]
    pub p5: EnumOption<PerfParam>,
    #[option(PerfParam::Chorus)]
    pub p6: EnumOption<PerfParam>,
}

#[derive(OptionPage, Clone)]
pub struct MiscOpts {
    #[option]
    pub cc_highlight: EnumOption<CcHighlight>,
    #[option]
    pub midi_ch: EnumOption<MidiChannel>,
    #[option]
    pub usb_host: EnumOption<UsbHost>,
    #[option]
    pub serial_debug: EnumOption<UsbMidiSerialDebug>,
    #[option]
    pub theme: EnumOption<Theme>,
    #[option]
    pub menu: EnumOption<MenuTimeout>,
    #[option(Switch::On)]
    pub accel: EnumOption<Switch>,
    #[option(false)]
    pub save_opts: ButtonOption<OneShotButtonParams>,
    #[option(false)]
    pub wipe_opts: ButtonOption<OneShotButtonParams>,
}

#[derive(Options, Clone)]
pub struct Opts {
    pub tracker: ScreenTracker<Page>,
    #[page(Page::Help)]
    pub help: HelpOpts,
    #[page(Page::Perf)]
    pub perf: PerfOpts,
    #[page(Page::Preset)]
    pub preset: PresetOpts,
    #[page(Page::Voice)]
    pub voice: VoiceOpts,
    #[page(Page::Lfo)]
    pub lfo: LfoOpts,
    #[page(Page::Dco)]
    pub dco: DcoOpts,
    #[page(Page::Vcf)]
    pub vcf: VcfOpts,
    #[page(Page::Fenv)]
    pub fenv: FenvOpts,
    #[page(Page::Env)]
    pub adsr: AdsrOpts,
    #[page(Page::Fx)]
    pub effect: EffectOpts,
    #[page(Page::CvIn)]
    pub cv_in: CvInOpts,
    #[page(Page::CvOut)]
    pub cv: CvOutOpts,
    #[page(Page::Misc)]
    pub misc: MiscOpts,
}
