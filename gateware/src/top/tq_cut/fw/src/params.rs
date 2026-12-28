//! Menu options (user units) -> raw gateware parameters on the parameter bus.
//!
//! Indices `P_*` and `N_PARAMS` are generated from the gateware parameter table
//! (`core.CutCore.param_table`). Each parameter is only written when its source
//! option changes: `ParamWriter` keeps the last source key per parameter.

use crate::keys::beat_of_bpm;
use crate::options::*;
use crate::pac::constants::*;
use crate::Cut;

pub struct ParamWriter {
    src: [i32; N_PARAMS],
}

impl ParamWriter {
    pub const fn new() -> Self {
        Self { src: [i32::MIN; N_PARAMS] }
    }

    /// Write parameter `idx` if its source `key` changed since the last write.
    fn put(&mut self, cut: &mut Cut, idx: u8, key: i32, raw: impl FnOnce() -> i32) {
        let i = idx as usize;
        if self.src[i] != key {
            self.src[i] = key;
            cut.set_param(idx, raw());
        }
    }

    /// Bring every gateware parameter in line with the options.
    pub fn update(&mut self, cut: &mut Cut, o: &Opts) {
        let v = o.midi.fx_octave.value.raw();
        self.put(cut, P_MIDI_FX_OCTAVE, v, || v);
        let v = o.cut.tempo.value;
        self.put(cut, P_CUT_FREE_BEAT, v as i32, || beat_of_bpm(v));
        self.put(cut, P_PERF_MASK, 0xFF_FFFF, || 0xFF_FFFF);
    }
}
