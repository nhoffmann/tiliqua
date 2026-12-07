//! Encoder gestures and acceleration (TQ-Jimbo), hardware-independent so the host
//! tests can drive it (`fw_test`). `jimbo_ui.rs` feeds it the encoder's detents and
//! button level once per UI tick.
//!
//! - turn: detents ([`Events::ticks`]), as before;
//! - click: press and release without turning, shorter than [`LONG_MS`];
//! - long press: held [`LONG_MS`] without turning; fires once while still held, the
//!   release afterwards is not a click;
//! - hold + turn: detents while the button is down go to [`Events::page_ticks`]
//!   (page jump); the release afterwards is not a click.
//!
//! Acceleration: a leaky detent-rate estimate; fast turns multiply the detents
//! (x2 from ~15 detents/s, x4 from ~30 detents/s). The UI applies it only while a
//! continuous control is being edited.

/// Hold time for a long press.
pub const LONG_MS: u32 = 600;

/// Rate estimate: `rate += |detents| * RATE_IN` per tick, then `rate -= rate >> RATE_SHIFT`
/// (time constant 2^RATE_SHIFT ticks = 80 ms at 5 ms). Read at a detent, one detent
/// every N ticks gives rate = 240 / (1 - (15/16)^N): ~245 at 3 detents/s, 331 at
/// 10/s, 417 at 15/s, 686 at 30/s, 1053 at 50/s.
const RATE_IN: u32 = 256;
const RATE_SHIFT: u32 = 4;
/// ~15 / ~30 detents per second.
const RATE_X2: u32 = 420;
const RATE_X4: u32 = 690;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Events {
    /// Detents turned with the button up.
    pub ticks: i8,
    /// Detents turned with the button down (page jump).
    pub page_ticks: i8,
    /// Short press released.
    pub click: bool,
    /// Long press reached (once per press).
    pub long: bool,
    /// Acceleration factor for `ticks` (1, 2 or 4).
    pub accel: i8,
}

#[derive(Debug, Default, Clone)]
pub struct Gestures {
    down: bool,
    held_ms: u32,
    /// Turned or long-fired during this press: no click on release.
    used: bool,
    rate: u32,
}

impl Gestures {
    pub fn new() -> Self {
        Self::default()
    }

    /// One UI tick: `detents` since the last tick, button level now, tick period.
    pub fn step(&mut self, detents: i8, button: bool, period_ms: u32) -> Events {
        let mut ev = Events { accel: 1, ..Events::default() };

        self.rate += u32::from(detents.unsigned_abs()) * RATE_IN;
        self.rate -= self.rate >> RATE_SHIFT;
        ev.accel = if self.rate >= RATE_X4 { 4 } else if self.rate >= RATE_X2 { 2 } else { 1 };

        if button {
            if !self.down {
                self.down = true;
                self.held_ms = 0;
                self.used = false;
            } else {
                self.held_ms = self.held_ms.saturating_add(period_ms);
            }
            if detents != 0 {
                ev.page_ticks = detents;
                self.used = true;
            } else if !self.used && self.held_ms >= LONG_MS {
                ev.long = true;
                self.used = true;
            }
        } else {
            if self.down {
                self.down = false;
                ev.click = !self.used;
            }
            ev.ticks = detents;
        }
        ev
    }

    /// Button currently down.
    pub fn held(&self) -> bool {
        self.down
    }
}

/// Detents x acceleration, saturated to i8.
pub fn accelerate(ticks: i8, accel: i8) -> i8 {
    (i16::from(ticks) * i16::from(accel)).clamp(-127, 127) as i8
}
