//! Encoder, LEDs and menu visibility for TQ-Jimbo. Adapted from the upstream
//! `tiliqua_lib::ui::UI` (which stays untouched); differences:
//!
//! - own encoder reading ([`JimboEncoder`], the upstream `Encoder0` logic plus the
//!   button level), so [`gesture::Gestures`] can see long presses and hold + turn;
//! - hold + turn jumps between pages from anywhere;
//! - acceleration (MISC `accel`) while a continuous control is edited;
//! - PERF page: editing a slot edits its target parameter; a long press on a slot
//!   switches it to assign mode (turn picks the parameter, press ends);
//! - menu timeout from MISC `menu` instead of the fixed 1 s fade.

use embedded_hal::i2c::I2c;
use opts::{Options, OptionsEncoderInterface};
use tiliqua_hal::pca9635::{Pca9635, Pca9635Driver};
use tiliqua_hal::pmod::EurorackPmod;
use tiliqua_lib::leds;

use crate::gesture::{self, Gestures};
use crate::options::{Opts, Page, Switch};
use crate::pac;
use crate::perf;

/// Encoder registers -> detents + button level (same detent logic as the upstream
/// `impl_encoder!`: two raw steps per detent).
pub struct JimboEncoder {
    regs: pac::ENCODER0,
    rot: i16,
    lrot: i16,
}

impl JimboEncoder {
    pub fn new(regs: pac::ENCODER0) -> Self {
        Self { regs, rot: 0, lrot: 0 }
    }

    /// (detents since the last call, button down).
    pub fn read(&mut self) -> (i8, bool) {
        self.rot += (self.regs.step().read().bits() as i8) as i16;
        let btn = self.regs.button().read().bits() != 0;
        let mut delta = self.rot - self.lrot;
        let mut ticks = 0i8;
        while delta > 1 {
            ticks = ticks.saturating_add(1);
            delta -= 2;
        }
        while delta < -1 {
            ticks = ticks.saturating_sub(1);
            delta += 2;
        }
        self.lrot = self.rot - delta;
        (ticks, btn)
    }
}

pub struct UI<PmodT, MoboI2CT>
where
    PmodT: EurorackPmod,
    MoboI2CT: I2c,
{
    pub opts: Opts,
    encoder: JimboEncoder,
    gestures: Gestures,
    pub pca9635: Pca9635Driver<MoboI2CT>,
    pub pmod: PmodT,
    pub uptime_ms: u32,
    time_since_encoder_touched: u32,
    time_since_midi_activity: u32,
    toggle_leds: bool,
    period_ms: u32,
    /// PERF slot in assign mode (turn changes the slot's parameter).
    pub perf_assign: bool,
}

/// LED fade after the last touch (upstream `encoder_fade_ms`).
const LED_FADE_MS: u32 = 1000;

impl<PmodT: EurorackPmod, MoboI2CT: I2c> UI<PmodT, MoboI2CT> {
    pub fn new(opts: Opts, period_ms: u32, encoder: JimboEncoder,
               pca9635: Pca9635Driver<MoboI2CT>, pmod: PmodT) -> Self {
        Self {
            opts,
            encoder,
            gestures: Gestures::new(),
            pca9635,
            pmod,
            uptime_ms: 0,
            time_since_encoder_touched: u32::MAX,
            time_since_midi_activity: u32::MAX,
            toggle_leds: false,
            period_ms,
            perf_assign: false,
        }
    }

    pub fn midi_activity(&mut self) {
        self.time_since_midi_activity = 0;
    }

    /// Resets the encoder-touched timer so the menu shows.
    pub fn external_modify(&mut self) {
        self.time_since_encoder_touched = 0;
    }

    /// Menu on screen: within the MISC `menu` timeout of the last touch, while
    /// editing, or always.
    pub fn draw(&self) -> bool {
        self.opts.modify() || match self.opts.misc.menu.value.ms() {
            Some(ms) => self.time_since_encoder_touched < ms,
            None => true,
        }
    }

    fn perf_slot(&self) -> Option<usize> {
        if self.opts.tracker.page.value == Page::Perf { self.opts.selected() } else { None }
    }

    /// Detents to the selected PERF slot's target (accelerated if continuous).
    fn perf_ticks(&mut self, slot: usize, ticks: i8, accel: i8) {
        let p = perf::slots(&self.opts)[slot];
        let accel_on = self.opts.misc.accel.value == Switch::On;
        if let Some(t) = perf::target_mut(&mut self.opts, p) {
            let n = if accel_on && t.n_unique_values() == 0 { gesture::accelerate(ticks, accel) } else { ticks };
            for _ in 0..n.unsigned_abs() {
                if n > 0 { t.tick_up() } else { t.tick_down() }
            }
        }
    }

    fn handle_encoder(&mut self) {
        let (detents, btn) = self.encoder.read();
        let ev = self.gestures.step(detents, btn, self.period_ms);
        let touched = detents != 0 || btn || ev.click;
        if touched {
            self.time_since_encoder_touched = 0;
        }

        // hold + turn: page jump (leaves edit / assign mode, page selected)
        if ev.page_ticks != 0 {
            self.perf_assign = false;
            self.opts.modify_mut(false);
            self.opts.set_selected(None);
            let page = self.opts.page_mut();
            for _ in 0..ev.page_ticks.unsigned_abs() {
                if ev.page_ticks > 0 { page.tick_up() } else { page.tick_down() }
            }
        }

        // long press on a PERF slot: assign mode on / off
        if ev.long {
            if self.perf_slot().is_some() {
                self.perf_assign = !self.perf_assign;
                self.opts.modify_mut(true);
            }
        }

        if ev.ticks != 0 {
            match self.perf_slot() {
                Some(slot) if self.opts.modify() && !self.perf_assign => {
                    self.perf_ticks(slot, ev.ticks, ev.accel)
                }
                _ => {
                    let editing_int = self.opts.modify() && self.opts.selected()
                        .and_then(|i| self.opts.view().options().get(i).map(|o| o.n_unique_values() == 0))
                        .unwrap_or(false);
                    let n = if editing_int && self.opts.misc.accel.value == Switch::On {
                        gesture::accelerate(ev.ticks, ev.accel)
                    } else {
                        ev.ticks
                    };
                    self.opts.consume_ticks(n);
                }
            }
        }

        if ev.click {
            if self.perf_assign {
                // end assign mode (and the edit)
                self.perf_assign = false;
                self.opts.modify_mut(false);
            } else {
                self.opts.toggle_modify();
            }
        }
        if !self.opts.modify() || self.perf_slot().is_none() {
            self.perf_assign = false;
        }
    }

    pub fn update(&mut self) {
        self.time_since_encoder_touched = self.time_since_encoder_touched.saturating_add(self.period_ms);
        self.time_since_midi_activity = self.time_since_midi_activity.saturating_add(self.period_ms);
        self.uptime_ms = self.uptime_ms.wrapping_add(self.period_ms);

        self.handle_encoder();

        //
        // LEDs (as upstream)
        //

        if self.uptime_ms.is_multiple_of(20 * self.period_ms) {
            self.toggle_leds = !self.toggle_leds;
        }

        for n in 0..16 {
            self.pca9635.leds[n] = 0u8;
        }

        leds::mobo_pca9635_set_bargraph(&self.opts, &mut self.pca9635.leds, self.toggle_leds);

        if self.time_since_midi_activity < 100 {
            leds::mobo_pca9635_set_midi(&mut self.pca9635.leds, 0xff, 0xff);
        } else {
            leds::mobo_pca9635_set_midi(&mut self.pca9635.leds, 0x0, 0x0);
        }

        if self.opts.modify() {
            // Flashing if we're modifying something
            self.pmod.led_all_auto();
            if self.toggle_leds {
                if let Some(n) = self.opts.selected() {
                    if n < 8 {
                        self.pmod.led_set_manual(n, i8::MAX);
                    }
                } else {
                    let n = (self.opts.page().percent() * (self.opts.page().n_unique_values() as f32)) as usize;
                    if n < 8 {
                        self.pmod.led_set_manual(n, i8::MIN);
                    }
                }
            }
        } else if self.time_since_encoder_touched < LED_FADE_MS {
            for n in 0..8 {
                self.pmod.led_set_manual(n, 0i8);
            }
            let fade: i8 = (((LED_FADE_MS - self.time_since_encoder_touched) * 120) / LED_FADE_MS) as i8;
            if let Some(n) = self.opts.selected() {
                if n < 8 {
                    self.pmod.led_set_manual(n, fade);
                }
            } else {
                self.pmod.led_set_manual(0, -fade);
            }
        } else {
            self.pmod.led_all_auto();
        }

        self.pca9635.push().ok();
    }
}
