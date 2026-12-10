use opts::*;
use strum_macros::{EnumIter, IntoStaticStr};
use serde_derive::{Serialize, Deserialize};

// Menu pages in chain order (PLAN.md phase 4 step 3). Values are in user units
// (dB, ms, %, semitones); `params.rs` converts them to the raw gateware
// parameters on the parameter bus.
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "SCREAMING-KEBAB-CASE")]
pub enum Page {
    #[default]
    Help,
    Preset,
    Gate,
    Comp,
    Drive,
    Carrier,
    Vocoder,
    Mix,
    Delay,
    Out,
    Midi,
    Misc,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum OnOff {
    #[default]
    Off,
    On,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum OnOffDefaultOn {
    Off,
    #[default]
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

/// Preset bank (preset.rs): USER banks A / B (writable), F = factory (built in,
/// read-only).
#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
pub enum PresetBank {
    #[default]
    #[strum(serialize = "A")] A = 0,
    #[strum(serialize = "B")] B = 1,
    #[strum(serialize = "F")] F = 2,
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

/// Drive shaper (gateware `drive.py` modes, same order).
#[repr(u8)]
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum DriveMode {
    #[default]
    Soft,
    Hard,
    Fold,
    Crush,
    Rect,
}

/// Compressor ratio steps (slope = 1 - 1/ratio).
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum Ratio {
    #[strum(serialize = "1:1")]   R1,
    #[strum(serialize = "1.5:1")] R1_5,
    #[strum(serialize = "2:1")]   R2,
    #[strum(serialize = "3:1")]   R3,
    #[default]
    #[strum(serialize = "4:1")]   R4,
    #[strum(serialize = "6:1")]   R6,
    #[strum(serialize = "10:1")]  R10,
    #[strum(serialize = "20:1")]  R20,
    #[strum(serialize = "inf:1")] Inf,
}

impl Ratio {
    /// Q8 slope (256 = limiting).
    pub fn slope(self) -> i32 {
        match self {
            Self::R1 => 0, Self::R1_5 => 85, Self::R2 => 128, Self::R3 => 171,
            Self::R4 => 192, Self::R6 => 213, Self::R10 => 230, Self::R20 => 243,
            Self::Inf => 256,
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum CarrierSource {
    #[default]
    Internal,
    In2,
}

/// Vocoder voicing (gateware `vocoder.py`): classic = 16 log-spaced bands, 4th-order,
/// sibilance path; vsm = Sennheiser VSM 201 style (bark-spaced 3rd-order Butterworth
/// bands, channel emphasis, voiced / unvoiced hiss switch; no sibilance path).
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum Voicing {
    #[default]
    Classic,
    Vsm,
}

/// in1 -> delay time (gateware `dtime.py` modes).
#[repr(u8)]
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum In1Mode {
    #[default]
    Menu,
    Cv,
    Clock,
    Midi,
}

/// Delay time = clock period x ratio (gateware `dtime.RATIOS`, same order).
#[repr(u8)]
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum SyncRatio {
    #[strum(serialize = "1/4")] Quarter,
    #[strum(serialize = "1/2")] Half,
    #[strum(serialize = "3/4")] ThreeQuarter,
    #[default]
    #[strum(serialize = "1")]   One,
    #[strum(serialize = "3/2")] ThreeHalf,
    #[strum(serialize = "2")]   Two,
    #[strum(serialize = "3")]   Three,
    #[strum(serialize = "4")]   Four,
}

/// Performance octave (key range split): MIDI octave reserved for FX keys.
#[repr(u8)]
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum FxOctave {
    #[strum(serialize = "c-1")] Cm1,
    #[strum(serialize = "c0")]  C0,
    #[strum(serialize = "c1")]  C1,
    #[default]
    #[strum(serialize = "c2")]  C2,
    #[strum(serialize = "c3")]  C3,
    #[strum(serialize = "c4")]  C4,
    #[strum(serialize = "c5")]  C5,
    #[strum(serialize = "c6")]  C6,
    #[strum(serialize = "c7")]  C7,
    #[strum(serialize = "c8")]  C8,
    #[strum(serialize = "c9")]  C9,
    Off,
}

impl FxOctave {
    /// gateware `midi_fx_octave`: notes 12 * n .. 12 * n + 11; 15 = off
    pub fn raw(self) -> i32 {
        match self {
            Self::Off => 15,
            o => o as i32,
        }
    }
}

// Generic
int_params!(ScrollParams<u8>      { step: 1, min: 0, max: 125 });
int_params!(PercentParams<u16>    { step: 5, min: 0, max: 100, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "%" } });
int_params!(Percent200Params<u16> { step: 5, min: 0, max: 200, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "%" } });
int_params!(UnitParams<u16>       { step: 1024, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
button_params!(OneShotButtonParams { mode: ButtonMode::OneShot });

// Gate
int_params!(GateThreshParams<i8>  { step: 1, min: -90, max: 0, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(HoldParams<u16>       { step: 10, min: 0, max: 1360, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(ShiftParams<u8>       { step: 1, min: 0, max: 15 });
int_params!(RelShiftParams<u8>    { step: 1, min: 0, max: 20 });
int_params!(RangeParams<i8>       { step: 2, min: -80, max: 0, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(ChopMsParams<u16>     { step: 5, min: 10, max: 2000, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });

// Compressor / limiter
int_params!(CompThreshParams<i8>  { step: 1, min: -60, max: 0, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(AttackMsParams<u16>   { step: 1, min: 0, max: 200, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(ReleaseMsParams<u16>  { step: 5, min: 5, max: 3000, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(MakeupParams<u8>      { step: 1, min: 0, max: 24, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(CeilingParams<i16>    { step: 5, min: -120, max: 0, format: IntFormat::Scaled { divisor: 10, precision: 1, suffix: "dB" } });

// Drive
int_params!(DriveDbParams<u8>     { step: 1, min: 0, max: 48, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(BiasParams<i8>        { step: 5, min: -100, max: 100, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "%" } });
int_params!(TrimDbParams<i8>      { step: 1, min: -24, max: 12, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(BitsParams<u8>        { step: 1, min: 1, max: 16 });
int_params!(DecimateParams<u8>    { step: 1, min: 1, max: 255 });

// Carrier
int_params!(TransposeParams<i8>   { step: 1, min: -36, max: 36 });
int_params!(CentsParams<i8>       { step: 1, min: -100, max: 100, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ct" } });
int_params!(SpreadParams<u16>     { step: 5, min: 0, max: 1600, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ct" } });

// Vocoder
int_params!(EnvMsParams<u16>      { step: 1, min: 0, max: 2000, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(BandShiftParams<i8>   { step: 1, min: -15, max: 15 });

// Delay
int_params!(DelayMsParams<u16>    { step: 10, min: 0, max: 21800, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });

// MIDI
int_params!(BendRangeParams<u8>   { step: 1, min: 0, max: 24 });

#[derive(OptionPage, Clone)]
pub struct HelpOpts {
    #[option(0)]
    pub scroll: IntOption<ScrollParams>,
}

// Presets (preset.rs): bank / patch select a location (selecting loads it);
// write stores the sound there (two presses, USER banks only); init loads the
// default sound. Status: active location (+ factory name), `*` = edited.
#[derive(OptionPage, Clone)]
pub struct PresetOpts {
    #[option]
    pub bank: EnumOption<PresetBank>,
    #[option]
    pub patch: EnumOption<PatchNum>,
    #[option("init")]
    pub status: StringOption,
    #[option(false)]
    pub write: ButtonOption<OneShotButtonParams>,
    #[option(false)]
    pub init: ButtonOption<OneShotButtonParams>,
}

#[derive(OptionPage, Clone)]
pub struct GateOpts {
    #[option(-45)]
    pub threshold: IntOption<GateThreshParams>,
    #[option(50)]
    pub hold: IntOption<HoldParams>,
    #[option(4)]
    pub attack: IntOption<ShiftParams>,
    #[option(11)]
    pub release: IntOption<RelShiftParams>,
    #[option(-80)]
    pub range: IntOption<RangeParams>,
    #[option]
    pub chop: EnumOption<OnOff>,
    #[option(125)]
    pub chop_ms: IntOption<ChopMsParams>,
    #[option(50)]
    pub chop_duty: IntOption<PercentParams>,
    #[option(3)]
    pub chop_edge: IntOption<ShiftParams>,
}

#[derive(OptionPage, Clone)]
pub struct CompOpts {
    #[option(-24)]
    pub threshold: IntOption<CompThreshParams>,
    #[option]
    pub ratio: EnumOption<Ratio>,
    #[option(1)]
    pub attack: IntOption<AttackMsParams>,
    #[option(100)]
    pub release: IntOption<ReleaseMsParams>,
    #[option(6)]
    pub makeup: IntOption<MakeupParams>,
}

#[derive(OptionPage, Clone)]
pub struct DriveOpts {
    #[option]
    pub mode: EnumOption<DriveMode>,
    #[option(12)]
    pub gain: IntOption<DriveDbParams>,
    #[option(0)]
    pub bias: IntOption<BiasParams>,
    #[option(100)]
    pub mix: IntOption<PercentParams>,
    #[option(0)]
    pub trim: IntOption<TrimDbParams>,
    #[option]
    pub auto_trim: EnumOption<OnOffDefaultOn>,
    #[option(8)]
    pub bits: IntOption<BitsParams>,
    #[option(1)]
    pub decimate: IntOption<DecimateParams>,
}

#[derive(OptionPage, Clone)]
pub struct CarrierOpts {
    #[option(0)]
    pub transpose: IntOption<TransposeParams>,
    #[option(0)]
    pub fine: IntOption<CentsParams>,
    #[option(0)]
    pub spread: IntOption<SpreadParams>,
    #[option(8192)]
    pub level: IntOption<UnitParams>,
    #[option]
    pub saw: EnumOption<OnOffDefaultOn>,
    #[option]
    pub pulse: EnumOption<OnOff>,
    #[option(16384)]
    pub pw: IntOption<UnitParams>,
    #[option(0)]
    pub sub: IntOption<UnitParams>,
    #[option(0)]
    pub noise: IntOption<UnitParams>,
    #[option]
    pub source: EnumOption<CarrierSource>,
}

#[derive(OptionPage, Clone)]
pub struct VocoderOpts {
    #[option(100)]
    pub level: IntOption<Percent200Params>,
    #[option(100)]
    pub sibilance: IntOption<Percent200Params>,
    #[option(10)]
    pub attack: IntOption<EnvMsParams>,
    #[option(10)]
    pub release: IntOption<EnvMsParams>,
    #[option(0)]
    pub shift: IntOption<BandShiftParams>,
    #[option]
    pub rotate: EnumOption<OnOff>,
    #[option]
    pub freeze: EnumOption<OnOff>,
    #[option]
    pub voicing: EnumOption<Voicing>,
}

#[derive(OptionPage, Clone)]
pub struct MixOpts {
    #[option(100)]
    pub dry: IntOption<Percent200Params>,
    #[option(100)]
    pub vocoder: IntOption<Percent200Params>,
}

#[derive(OptionPage, Clone)]
pub struct DelayOpts {
    #[option(500)]
    pub time: IntOption<DelayMsParams>,
    #[option(40)]
    pub feedback: IntOption<Percent200Params>,
    #[option(30)]
    pub level: IntOption<PercentParams>,
    #[option]
    pub freeze: EnumOption<OnOff>,
    /// in1: menu time, CV (cv-min .. cv-max over 0..8 V), gate clock or MIDI
    /// clock (period x ratio)
    #[option]
    pub in1: EnumOption<In1Mode>,
    #[option(10)]
    pub cv_min: IntOption<DelayMsParams>,
    #[option(1000)]
    pub cv_max: IntOption<DelayMsParams>,
    #[option]
    pub ratio: EnumOption<SyncRatio>,
}

// Main output (out3): level, then the limiter.
#[derive(OptionPage, Clone)]
pub struct OutOpts {
    #[option(32768)]
    pub level: IntOption<UnitParams>,
    #[option(-5)]
    pub ceiling: IntOption<CeilingParams>,
    #[option(50)]
    pub release: IntOption<ReleaseMsParams>,
}

#[derive(OptionPage, Clone)]
pub struct MidiOpts {
    #[option]
    pub channel: EnumOption<MidiChannel>,
    #[option]
    pub fx_octave: EnumOption<FxOctave>,
    #[option(2)]
    pub bend_range: IntOption<BendRangeParams>,
}

#[derive(OptionPage, Clone)]
pub struct MiscOpts {
    #[option]
    pub cc_highlight: EnumOption<CcHighlight>,
    #[option]
    pub serial_debug: EnumOption<UsbMidiSerialDebug>,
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
    #[page(Page::Preset)]
    pub preset: PresetOpts,
    #[page(Page::Gate)]
    pub gate: GateOpts,
    #[page(Page::Comp)]
    pub comp: CompOpts,
    #[page(Page::Drive)]
    pub drive: DriveOpts,
    #[page(Page::Carrier)]
    pub carrier: CarrierOpts,
    #[page(Page::Vocoder)]
    pub vocoder: VocoderOpts,
    #[page(Page::Mix)]
    pub mix: MixOpts,
    #[page(Page::Delay)]
    pub delay: DelayOpts,
    #[page(Page::Out)]
    pub out: OutOpts,
    #[page(Page::Midi)]
    pub midi: MidiOpts,
    #[page(Page::Misc)]
    pub misc: MiscOpts,
}
