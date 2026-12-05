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

    pub fn usb_host_vbus(&mut self, enable: bool)  {
        self.registers.usb_midi_host().write(|w| w.host().bit(enable) );
    }

    pub fn usb_host_midi(&mut self, cfg_id: u8, endpt_id: u8)  {
        self.registers.usb_midi_cfg().write(|w| unsafe { w.value().bits(cfg_id) } );
        self.registers.usb_midi_endp().write(|w| unsafe { w.value().bits(endpt_id) } );
    }

    /// None = all channels, Some(1..16) = one channel.
    pub fn set_midi_channel_filter(&mut self, channel: Option<u8>)  {
        let value = channel.unwrap_or(0);
        self.registers.midi_ch_filter().write(|w| unsafe { w.value().bits(value) } );
    }
}
