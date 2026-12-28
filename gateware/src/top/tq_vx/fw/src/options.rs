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
    Perform,
    Preset,
    Gate,
    Comp,
    Carrier,
    Octave,
    Vocoder,
    Mix,
    Delay,
    Out,
    Midi,
    CcMap,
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

/// Menu colours (theme.rs): grey / white with amber lights, or upstream's palette.
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum Theme {
    #[default]
    Contrast,
    Normal,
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
    #[strum(serialize = "G")] G = 3,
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

/// Octave stacking slot (CARRIER `oct 1` .. `oct 5`): off, or an extra octave
/// of every played note, -3 .. +3 (gateware `midi_in.py`).
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
pub enum OctSlot {
    #[default]
    #[strum(serialize = "off")] Off,
    #[strum(serialize = "-3")] M3,
    #[strum(serialize = "-2")] M2,
    #[strum(serialize = "-1")] M1,
    #[strum(serialize = "+1")] P1,
    #[strum(serialize = "+2")] P2,
    #[strum(serialize = "+3")] P3,
}

impl OctSlot {
    pub fn octaves(self) -> Option<i32> {
        match self {
            OctSlot::Off => None,
            OctSlot::M3 => Some(-3), OctSlot::M2 => Some(-2), OctSlot::M1 => Some(-1),
            OctSlot::P1 => Some(1), OctSlot::P2 => Some(2), OctSlot::P3 => Some(3),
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

/// in1 -> delay time (gateware `dtime.py` modes).
/// DELAY `send`: the voice always goes into the delay, or only while
/// performance key C# (throw) acts.
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum DelaySend {
    #[default]
    Always,
    Throw,
}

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

/// Vocoder band patterns for the freeze / mute masks (band 1 = lowest; bit
/// b = band b + 1, as the gateware `freeze_mask` / `mute_mask`).
#[repr(u8)]
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum BandMask {
    #[default]
    Off,
    /// bands 1-4
    Lows,
    /// bands 5-10
    Mids,
    /// bands 11-16
    Highs,
    /// bands 1-8
    LowHalf,
    /// bands 9-16
    HighHalf,
    /// bands 1, 3, 5, ...
    Odd,
    /// bands 2, 4, 6, ...
    Even,
    /// bands 1, 4, 7, ...
    Third,
    /// all but bands 1-4
    NoLows,
    /// all but bands 11-16
    NoHighs,
}

impl BandMask {
    pub fn bits(self) -> i32 {
        match self {
            Self::Off => 0,
            Self::Lows => 0x000F,
            Self::Mids => 0x03F0,
            Self::Highs => 0xFC00,
            Self::LowHalf => 0x00FF,
            Self::HighHalf => 0xFF00,
            Self::Odd => 0x5555,
            Self::Even => 0xAAAA,
            Self::Third => 0x9249,
            Self::NoLows => 0xFFF0,
            Self::NoHighs => 0x03FF,
        }
    }
}

/// CC-MAP targets: the options a MIDI CC can drive (absolute, the CC range
/// 0..127 spans the option's range).
#[repr(u8)]
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum CcTarget {
    #[default]
    Off,
    OutLevel,
    MixDry,
    MixVocoder,
    GateThreshold,
    CompThreshold,
    // the drive's three targets (drive removed 2026-12-19): kept as slots so
    // stored CC-MAP settings keep their index (serialized by position); the
    // reverb takes them over
    #[strum(serialize = "(unused 1)")] Unused1,
    #[strum(serialize = "(unused 2)")] Unused2,
    #[strum(serialize = "(unused 3)")] Unused3,
    CarTranspose,
    CarFine,
    CarSpread,
    CarLevel,
    CarPw,
    CarSub,
    CarNoise,
    VocLevel,
    VocAttack,
    VocRelease,
    VocShift,
    DelayTime,
    DelayFeedback,
    DelayLevel,
    MixBass,
    MixBassFollow,
    MixSaturate,
    MixPush,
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
int_params!(Percent400Params<u16> { step: 5, min: 0, max: 400, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "%" } });
int_params!(UnitParams<u16>       { step: 1024, min: 0, max: 32768, format: IntFormat::Scaled { divisor: 32768, precision: 2, suffix: "" } });
button_params!(OneShotButtonParams { mode: ButtonMode::OneShot });
button_params!(SwitchParams       { mode: ButtonMode::Toggle });

// Gate (lowest threshold: always open)
pub const GATE_OPEN_DB: i8 = -90;
int_params!(GateThreshParams<i8>  { step: 1, min: -90, max: 0, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(HoldParams<u16>       { step: 10, min: 0, max: 1360, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(ShiftParams<u8>       { step: 1, min: 0, max: 15 });
int_params!(RelShiftParams<u8>    { step: 1, min: 0, max: 20 });
int_params!(RangeParams<i8>       { step: 2, min: -80, max: 0, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(CvRampParams<u8>      { step: 1, min: 0, max: 50, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(ChopMsParams<u16>     { step: 5, min: 10, max: 2000, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });

// Compressor / limiter
int_params!(CompThreshParams<i8>  { step: 1, min: -60, max: 0, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(AttackMsParams<u16>   { step: 1, min: 0, max: 200, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(ReleaseMsParams<u16>  { step: 5, min: 5, max: 3000, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(MakeupParams<u8>      { step: 1, min: 0, max: 24, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "dB" } });
int_params!(CeilingParams<i16>    { step: 5, min: -120, max: 0, format: IntFormat::Scaled { divisor: 10, precision: 1, suffix: "dB" } });


// Carrier
int_params!(TransposeParams<i8>   { step: 1, min: -36, max: 36 });
int_params!(CentsParams<i8>       { step: 1, min: -100, max: 100, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ct" } });
int_params!(SpreadParams<u16>     { step: 5, min: 0, max: 1600, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ct" } });

// Vocoder
int_params!(EnvMsParams<u16>      { step: 1, min: 0, max: 2000, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(BandShiftParams<i8>   { step: 1, min: -15, max: 15 });

// Delay
int_params!(SlapMsParams<u16>     { step: 5, min: 10, max: 170, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });
int_params!(DelayMsParams<u16>    { step: 10, min: 0, max: 21800, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "ms" } });

// MIDI
int_params!(BendRangeParams<u8>   { step: 1, min: 0, max: 24 });
// CC number, 0 = slot off (CC 0 is bank select)
int_params!(CcNumParams<u8>       { step: 1, min: 0, max: 119 });

#[derive(OptionPage, Clone)]
pub struct HelpOpts {
    #[option(0)]
    pub scroll: IntOption<ScrollParams>,
}

// Effects on / off (effects.rs): one press of the encoder toggles the selected
// one; part of the presets. `body` = bass channel + saturation.
#[derive(OptionPage, Clone)]
pub struct PerformOpts {
    #[option(true)]
    pub gate: ButtonOption<SwitchParams>,
    #[option(true)]
    pub comp: ButtonOption<SwitchParams>,
    #[option(true)]
    pub vocoder: ButtonOption<SwitchParams>,
    #[option(true)]
    pub delay: ButtonOption<SwitchParams>,
    #[option(true)]
    pub body: ButtonOption<SwitchParams>,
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
    /// out2 (gate CV) rise / fall time: a 5 V jump clicked on a patched cable
    #[option(2)]
    pub cv_ramp: IntOption<CvRampParams>,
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
pub struct CarrierOpts {
    #[option(0)]
    pub transpose: IntOption<TransposeParams>,
    #[option(0)]
    pub fine: IntOption<CentsParams>,
    #[option(0)]
    pub spread: IntOption<SpreadParams>,
    #[option(8192)]
    pub level: IntOption<UnitParams>,
    /// scale the level down by the sum of the active sources (saw + pulse +
    /// sub + noise), so mixing sources doesn't clip; saw alone is unchanged
    #[option]
    pub auto_level: EnumOption<OnOffDefaultOn>,
    /// per-note level table (gateware `carrier.EVEN_LUT`): the vocoder is as
    /// loud in every octave
    #[option]
    pub even_level: EnumOption<OnOffDefaultOn>,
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

/// OCTAVE page (own page: CARRIER is at the 16-options-per-page limit): each
/// played note also sounds these octaves; the 6 voices are shared (1 slot on
/// -> 3 notes, 2 -> 2, 3..5 -> 1).
#[derive(OptionPage, Clone)]
pub struct OctaveOpts {
    #[option]
    pub oct1: EnumOption<OctSlot>,
    #[option]
    pub oct2: EnumOption<OctSlot>,
    #[option]
    pub oct3: EnumOption<OctSlot>,
    #[option]
    pub oct4: EnumOption<OctSlot>,
    #[option]
    pub oct5: EnumOption<OctSlot>,
}

impl OctaveOpts {
    /// Octave stacking registers: (number of active slots, their offsets
    /// packed as signed 3-bit fields, first active slot at bit 0).
    pub fn stack(&self) -> (i32, i32) {
        let (mut n, mut packed) = (0, 0);
        for s in [self.oct1.value, self.oct2.value, self.oct3.value, self.oct4.value, self.oct5.value] {
            if let Some(o) = s.octaves() {
                packed |= (o & 7) << (3 * n);
                n += 1;
            }
        }
        (n, packed)
    }
}

impl CarrierOpts {
    /// Raw carrier level (gateware `level`, 32768 = 1.0). With auto level the
    /// menu level is divided by the sum of the active sources (saw / pulse
    /// peak at half scale per voice when on, sub / noise by their gain,
    /// 32768 = 1.0); never boosted, so saw alone keeps the menu level.
    pub fn level_raw(&self) -> i32 {
        let level = self.level.value as i64;
        let sum = if self.auto_level.value == OnOffDefaultOn::On {
            (self.saw.value == OnOffDefaultOn::On) as i64 * 32768
                + (self.pulse.value == OnOff::On) as i64 * 32768
                + self.sub.value as i64 + self.noise.value as i64
        } else {
            32768
        };
        (level * 32768 / sum.max(32768)).min(65535) as i32
    }
}

#[derive(OptionPage, Clone)]
pub struct VocoderOpts {
    #[option(100)]
    pub level: IntOption<Percent200Params>,
    #[option(5)]
    pub attack: IntOption<EnvMsParams>,
    #[option(5)]
    pub release: IntOption<EnvMsParams>,
    #[option(0)]
    pub shift: IntOption<BandShiftParams>,
    #[option]
    pub rotate: EnumOption<OnOff>,
    #[option]
    pub freeze: EnumOption<OnOff>,
    #[option]
    pub freeze_bands: EnumOption<BandMask>,
    #[option]
    pub mute_bands: EnumOption<BandMask>,
}

#[derive(OptionPage, Clone)]
pub struct MixOpts {
    #[option(100)]
    pub dry: IntOption<Percent200Params>,
    #[option(100)]
    pub vocoder: IntOption<Percent200Params>,
    /// bass channel (body.py): carrier below ~150 Hz added after the delay;
    /// 100 % = the low-passed carrier at its own level, 0 = off
    #[option(0)]
    pub bass: IntOption<Percent400Params>,
    /// how much the voice envelope shapes the bass: 100 % only while the
    /// voice sounds, 0 whenever a key is held
    #[option(100)]
    pub bass_follow: IntOption<PercentParams>,
    /// output saturation before the limiter: 0 clean, 100 % = +24 dB into a
    /// soft clip
    #[option(0)]
    pub saturate: IntOption<PercentParams>,
    /// gain into the output limiter (on top of OUT level): the limiter holds
    /// the ceiling, so more push = denser, not louder peaks
    #[option(0)]
    pub push: IntOption<MakeupParams>,
    /// lo-fi voice (lofi.py, v0.2): telephone band, clip, 8-bit; also key A#
    #[option]
    pub lofi: EnumOption<OnOff>,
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
    #[option]
    pub send: EnumOption<DelaySend>,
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
    /// slapback (slap.py, v0.2): one short echo before the delay, so the
    /// delay repeats it too; level 0 = off
    #[option(100)]
    pub slap_time: IntOption<SlapMsParams>,
    #[option(0)]
    pub slap_level: IntOption<PercentParams>,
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

// MIDI CC map (rig setting, not in presets): 8 slots of CC number (0 = off)
// and target. Default: CC 7 -> out level.
#[derive(OptionPage, Clone)]
pub struct CcMapOpts {
    #[option(7)]
    pub cc1: IntOption<CcNumParams>,
    #[option(CcTarget::OutLevel)]
    pub to1: EnumOption<CcTarget>,
    #[option(0)]
    pub cc2: IntOption<CcNumParams>,
    #[option]
    pub to2: EnumOption<CcTarget>,
    #[option(0)]
    pub cc3: IntOption<CcNumParams>,
    #[option]
    pub to3: EnumOption<CcTarget>,
    #[option(0)]
    pub cc4: IntOption<CcNumParams>,
    #[option]
    pub to4: EnumOption<CcTarget>,
    #[option(0)]
    pub cc5: IntOption<CcNumParams>,
    #[option]
    pub to5: EnumOption<CcTarget>,
    #[option(0)]
    pub cc6: IntOption<CcNumParams>,
    #[option]
    pub to6: EnumOption<CcTarget>,
    #[option(0)]
    pub cc7: IntOption<CcNumParams>,
    #[option]
    pub to7: EnumOption<CcTarget>,
    #[option(0)]
    pub cc8: IntOption<CcNumParams>,
    #[option]
    pub to8: EnumOption<CcTarget>,
}

impl CcMapOpts {
    /// (CC number, target) per slot.
    pub fn slots(&self) -> [(u8, CcTarget); 8] {
        [(self.cc1.value, self.to1.value), (self.cc2.value, self.to2.value),
         (self.cc3.value, self.to3.value), (self.cc4.value, self.to4.value),
         (self.cc5.value, self.to5.value), (self.cc6.value, self.to6.value),
         (self.cc7.value, self.to7.value), (self.cc8.value, self.to8.value)]
    }
}

impl Opts {
    /// The option a CC-MAP target drives.
    pub fn cc_target(&self, t: CcTarget) -> Option<&dyn OptionTrait> {
        Some(match t {
            CcTarget::Off => return None,
            CcTarget::OutLevel => &self.out.level,
            CcTarget::MixDry => &self.mix.dry,
            CcTarget::MixVocoder => &self.mix.vocoder,
            CcTarget::GateThreshold => &self.gate.threshold,
            CcTarget::CompThreshold => &self.comp.threshold,
            CcTarget::Unused1 | CcTarget::Unused2 | CcTarget::Unused3 => return None,
            CcTarget::CarTranspose => &self.carrier.transpose,
            CcTarget::CarFine => &self.carrier.fine,
            CcTarget::CarSpread => &self.carrier.spread,
            CcTarget::CarLevel => &self.carrier.level,
            CcTarget::CarPw => &self.carrier.pw,
            CcTarget::CarSub => &self.carrier.sub,
            CcTarget::CarNoise => &self.carrier.noise,
            CcTarget::VocLevel => &self.vocoder.level,
            CcTarget::VocAttack => &self.vocoder.attack,
            CcTarget::VocRelease => &self.vocoder.release,
            CcTarget::VocShift => &self.vocoder.shift,
            CcTarget::DelayTime => &self.delay.time,
            CcTarget::DelayFeedback => &self.delay.feedback,
            CcTarget::DelayLevel => &self.delay.level,
            CcTarget::MixBass => &self.mix.bass,
            CcTarget::MixBassFollow => &self.mix.bass_follow,
            CcTarget::MixSaturate => &self.mix.saturate,
            CcTarget::MixPush => &self.mix.push,
        })
    }
}

#[derive(OptionPage, Clone)]
pub struct MiscOpts {
    #[option]
    pub cc_highlight: EnumOption<CcHighlight>,
    #[option]
    pub serial_debug: EnumOption<UsbMidiSerialDebug>,
    #[option]
    pub theme: EnumOption<Theme>,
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
    #[page(Page::Perform)]
    pub perform: PerformOpts,
    #[page(Page::Preset)]
    pub preset: PresetOpts,
    #[page(Page::Gate)]
    pub gate: GateOpts,
    #[page(Page::Comp)]
    pub comp: CompOpts,
    #[page(Page::Carrier)]
    pub carrier: CarrierOpts,
    #[page(Page::Octave)]
    pub octave: OctaveOpts,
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
    #[page(Page::CcMap)]
    pub cc_map: CcMapOpts,
    #[page(Page::Misc)]
    pub misc: MiscOpts,
}
