use opts::*;
use strum_macros::{EnumIter, IntoStaticStr};
use serde_derive::{Serialize, Deserialize};

// Menu pages. Values are in user units (BPM); `params.rs` converts them to the
// raw gateware parameters on the parameter bus.
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "SCREAMING-KEBAB-CASE")]
pub enum Page {
    #[default]
    Help,
    Cut,
    Midi,
    CcMap,
    Misc,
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

/// CC-MAP targets: the options a MIDI CC can drive (absolute, the CC range
/// 0..127 spans the option's range). Stored by position: append new ones.
#[repr(u8)]
#[derive(Default, Clone, Copy, PartialEq, Eq, EnumIter, IntoStaticStr, Serialize, Deserialize)]
#[strum(serialize_all = "kebab-case")]
pub enum CcTarget {
    #[default]
    Off,
    Tempo,
}

/// Performance keys: MIDI octave of the lower of the two FX-key octaves.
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
    /// gateware `midi_fx_octave`: notes 12 * n .. 12 * n + 23; 15 = off
    pub fn raw(self) -> i32 {
        match self {
            Self::Off => 15,
            o => o as i32,
        }
    }
}

int_params!(ScrollParams<u8>      { step: 1, min: 0, max: 125 });
button_params!(OneShotButtonParams { mode: ButtonMode::OneShot });
int_params!(TempoParams<u16>      { step: 1, min: 40, max: 240, format: IntFormat::Scaled { divisor: 1, precision: 0, suffix: "bpm" } });
// CC number, 0 = slot off
int_params!(CcNumParams<u8>       { step: 1, min: 0, max: 119 });

#[derive(OptionPage, Clone)]
pub struct HelpOpts {
    #[option(0)]
    pub scroll: IntOption<ScrollParams>,
}

/// CUT page: free-running tempo (used while no MIDI clock runs) and the clock
/// state (read only, written by the firmware).
#[derive(OptionPage, Clone)]
pub struct CutOpts {
    #[option(120)]
    pub tempo: IntOption<TempoParams>,
    #[option("free")]
    pub status: StringOption,
}

#[derive(OptionPage, Clone)]
pub struct MidiOpts {
    #[option]
    pub channel: EnumOption<MidiChannel>,
    #[option]
    pub fx_octave: EnumOption<FxOctave>,
}

// MIDI CC map: 8 slots of CC number (0 = off) and target; all off by default.
#[derive(OptionPage, Clone)]
pub struct CcMapOpts {
    #[option(0)]
    pub cc1: IntOption<CcNumParams>,
    #[option]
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
            CcTarget::Tempo => &self.cut.tempo,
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
    #[page(Page::Cut)]
    pub cut: CutOpts,
    #[page(Page::Midi)]
    pub midi: MidiOpts,
    #[page(Page::CcMap)]
    pub cc_map: CcMapOpts,
    #[page(Page::Misc)]
    pub misc: MiscOpts,
}
