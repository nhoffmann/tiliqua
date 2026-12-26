//! TQ-CUT audio core registers (gateware `top.py`, `CutPeripheral`).

use crate::pac;

#[derive(Debug)]
pub struct Cut {
    registers: pac::CUT_PERIPH,
}

impl Cut {
    pub fn new(registers: pac::CUT_PERIPH) -> Self {
        Self { registers }
    }

    /// Parameter bus write: `index` is a `P_*` constant (generated from the
    /// gateware parameter table), `value` the raw parameter value.
    pub fn set_param(&mut self, index: u8, value: i32)  {
        let v = (value as u32) & 0x00FF_FFFF;
        self.registers.param().write(|w| unsafe { w.value().bits(v).index().bits(index) } );
    }

    pub fn midi_write(&mut self, value: u32)  {
        self.registers.midi_write().write(|w| unsafe { w.msg().bits(value) } );
    }

    pub fn midi_read(&mut self) -> u32  {
        self.registers.midi_read().read().bits()
    }

    /// Acting (held or latched) performance keys (bit = note - 12 * fx-octave,
    /// 0..23), MIDI clock running, capture buffer ready.
    pub fn status(&mut self) -> (u32, bool, bool) {
        let r = self.registers.status().read();
        (r.fx_keys().bits(), r.clock().bit(), r.ready().bit())
    }

    /// Latched performance keys (bits as in `status`; also in `status`).
    pub fn fx_latch(&mut self) -> u32 {
        self.registers.fx_latch().read().value().bits()
    }

    /// Samples per quarter note in use (MIDI clock or free tempo).
    pub fn beat(&mut self) -> u32 {
        self.registers.beat().read().value().bits()
    }

    /// None = all channels, Some(1..16) = one channel.
    pub fn set_midi_channel_filter(&mut self, channel: Option<u8>)  {
        let value = channel.unwrap_or(0);
        self.registers.midi_ch_filter().write(|w| unsafe { w.value().bits(value) } );
    }
}
