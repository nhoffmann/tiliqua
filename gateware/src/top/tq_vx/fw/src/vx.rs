//! TQ-VX audio core registers (gateware `top.py`, `VxPeripheral`).

use crate::pac;

#[derive(Debug)]
pub struct Vx {
    registers: pac::VX_PERIPH,
}

impl Vx {
    pub fn new(registers: pac::VX_PERIPH) -> Self {
        Self { registers }
    }

    /// Parameter bus write: `index` is a `P_*` constant (generated from the
    /// gateware parameter table), `value` the raw parameter value (signed
    /// values are sent sign-extended to 24 bits; gateware truncates to the
    /// parameter's width).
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

    /// Gate detector (envelope, 32767 = full scale; gate open) and the active
    /// (held or latched) performance-octave keys (bit = note % 12).
    pub fn gate_status(&mut self) -> (u16, bool, u16) {
        let r = self.registers.gate_status().read();
        (r.env().bits(), r.is_open().bit(), r.fx_keys().bits())
    }

    /// Latched performance-octave keys (bit = note % 12; also in `gate_status`).
    pub fn fx_latch(&mut self) -> u16 {
        self.registers.fx_latch().read().value().bits()
    }

    /// None = all channels, Some(1..16) = one channel.
    pub fn set_midi_channel_filter(&mut self, channel: Option<u8>)  {
        let value = channel.unwrap_or(0);
        self.registers.midi_ch_filter().write(|w| unsafe { w.value().bits(value) } );
    }
}
