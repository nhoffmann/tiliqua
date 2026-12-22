//! Menu pages for the round 720x720 screen, after TQ-Jimbo's row pages
//! (`tq_jimbo/fw/src/panel.rs`): one row per option with a large label, a slider /
//! light / window and the value. The upstream `tiliqua_lib::draw` menu is only
//! used for the HELP page.
//!
//! - Header: preset status, then previous page, current page (framed), next page.
//! - PERFORM: mic level (as on GATE), then one row of effect switches (amber =
//!   on, a press toggles the selected one). Below each effect its
//!   performance keys in fixed places, lit while they act.
//! - GATE: mic level above the threshold slider on the same scale, gate state.
//! - CC-MAP: one row per slot (CC number, target).
//! - Every other page: acting FX keys in one line at the bottom (latched ones
//!   in brackets), so a latched key isn't forgotten.
//!
//! Intensities are mapped to colours by theme.rs (12..15 amber in `contrast`).
//! Everything must stay inside the visible circle: `fw_test/test_panel.rs`.
//! Nothing is inlined: one merged frame would cost ~0.5 KiB of the scarce stack.

use core::fmt::Write as _;
use strum::IntoEnumIterator;
use tiliqua_hal::embedded_graphics::{
    mono_font::{ascii::FONT_10X20, MonoTextStyle},
    prelude::*,
    primitives::{Line, PrimitiveStyle},
    text::{Alignment, Text},
};
use tiliqua_lib::color::HI8;
use opts::{OptionTrait, Options};

use crate::effects::{key_cell, key_strip, level_db, Effects, Meter, METER_MIN_DB};
use crate::options::{Opts, Page, GATE_OPEN_DB};

const I_OFF: u8 = 3;      // unlit light
const I_TRACK: u8 = 5;    // slider tracks
const I_FRAME: u8 = 6;    // inactive frames
const I_TEXT: u8 = 9;     // labels
const I_BRIGHT: u8 = 11;  // values
const I_SEL: u8 = 15;     // selection, lit lights

// Layout relative to the screen centre.
const Y_STATUS: i32 = -272;
const Y_HEADER: i32 = -232;
const Y_TOP: i32 = -206;        // rows between these two
const Y_BOTTOM: i32 = 234;
const Y_KEYS: i32 = 260;        // key strip (every page but PERFORM)
const KEYS_CHARS: usize = 44;   // fits the circle at Y_KEYS
const ROW_MAX: i32 = 44;
const ROW_SWITCH: i32 = 44;     // PERFORM effect switches, one row
const W_SWITCH: i32 = 100;
const GAP_SWITCH: i32 = 10;
const ROW_KEY: i32 = 26;        // PERFORM key table rows
const X_LABEL: i32 = -98;       // labels end here
const X_WIDGET: i32 = -80;
const W_WIDGET: i32 = 180;
const X_VALUE: i32 = 122;
const HALF_W: i32 = 240;        // selection frame
const CW: i32 = 10;             // FONT_10X20 advance

/// Pages that stay on screen (others hide after a while).
pub fn stays(page: Page) -> bool {
    matches!(page, Page::Help | Page::Perform | Page::Gate)
}

/// Draws relative to the screen centre (`c`), straight on the display: glyphs
/// and 1 px lines are hardware accelerated there, but not through
/// `DrawTarget::translated` (3x slower, visible flicker). Frames and fills are
/// made of lines for the same reason.
struct Pen<'a, D> {
    d: &'a mut D,
    c: Point,
    hue: u8,
}

impl<D: DrawTarget<Color = HI8>> Pen<'_, D> {
    #[inline(never)]
    fn text(&mut self, s: &str, x: i32, mid: i32, i: u8, align: Alignment) -> Result<(), D::Error> {
        Text::with_alignment(s, self.c + Point::new(x, mid + 6),
                             MonoTextStyle::new(&FONT_10X20, HI8::new(self.hue, i)), align)
            .draw(self.d)?;
        Ok(())
    }

    #[inline(never)]
    fn fill(&mut self, x: i32, y: i32, w: i32, h: i32, i: u8) -> Result<(), D::Error> {
        if w <= 0 || h <= 0 {
            return Ok(());
        }
        if w >= h {
            (y..y + h).try_for_each(|y| self.line(x, y, x + w - 1, y, i))
        } else {
            (x..x + w).try_for_each(|x| self.line(x, y, x, y + h - 1, i))
        }
    }

    #[inline(never)]
    fn frame(&mut self, x: i32, y: i32, w: i32, h: i32, i: u8) -> Result<(), D::Error> {
        let (x1, y1) = (x + w - 1, y + h - 1);
        self.line(x, y, x1, y, i)?;
        self.line(x, y1, x1, y1, i)?;
        self.line(x, y, x, y1, i)?;
        self.line(x1, y, x1, y1, i)
    }

    #[inline(never)]
    fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, i: u8) -> Result<(), D::Error> {
        Line::new(self.c + Point::new(x0, y0), self.c + Point::new(x1, y1))
            .into_styled(PrimitiveStyle::with_stroke(HI8::new(self.hue, i), 1)).draw(self.d)
    }

    /// Light: filled amber when on, dark when off.
    #[inline(never)]
    fn light(&mut self, x: i32, mid: i32, w: i32, h: i32, on: bool) -> Result<(), D::Error> {
        self.fill(x, mid - h / 2, w, h, if on { I_SEL } else { I_OFF })?;
        self.frame(x, mid - h / 2, w, h, if on { I_BRIGHT } else { I_FRAME })
    }

    /// Display window with the value, `<` `>` while it is edited.
    #[inline(never)]
    fn window(&mut self, s: &str, x: i32, mid: i32, w: i32, sel: bool, editing: bool)
        -> Result<(), D::Error> {
        self.frame(x, mid - 14, w, 28, if sel { I_BRIGHT } else { I_FRAME })?;
        self.text(s, x + w / 2, mid, if sel { I_SEL } else { I_BRIGHT }, Alignment::Center)?;
        if sel && editing {
            self.text("<", x - 12, mid, I_SEL, Alignment::Left)?;
            self.text(">", x + w + 2, mid, I_SEL, Alignment::Left)?;
        }
        Ok(())
    }

    #[inline(never)]
    fn slider(&mut self, p: f32, mid: i32, sel: bool) -> Result<(), D::Error> {
        self.line(X_WIDGET, mid, X_WIDGET + W_WIDGET, mid, I_TRACK)?;
        for k in [0, 5, 10] {
            let x = X_WIDGET + k * W_WIDGET / 10;
            self.line(x, mid - 5, x, mid + 5, I_TRACK)?;
        }
        let x = X_WIDGET + (p.clamp(0.0, 1.0) * W_WIDGET as f32) as i32;
        self.fill(x - 6, mid - 11, 13, 23, if sel { I_SEL } else { I_BRIGHT - 1 })
    }

    /// Frame around the selected row, double while it is edited.
    #[inline(never)]
    fn select(&mut self, y: i32, h: i32, editing: bool) -> Result<(), D::Error> {
        self.frame(-HALF_W, y + 1, 2 * HALF_W, h - 2, if editing { I_SEL } else { I_FRAME })?;
        if editing {
            self.frame(-HALF_W + 2, y + 3, 2 * HALF_W - 4, h - 6, I_SEL - 1)?;
        }
        Ok(())
    }
}

/// The option's value as text, with the tick interrupt held off: formatting the
/// fractional ones takes ~2 KiB of stack, which must not add up with the tick's.
#[inline(never)]
fn value_of(opt: &dyn OptionTrait) -> opts::OptionString {
    critical_section::with(|_| opt.value())
}

/// Slider position 0..1. Not `percent()` for the -100..100 options: their range
/// overflows its i8 arithmetic upstream.
#[inline(never)]
fn fraction(opt: &dyn OptionTrait) -> f32 {
    match opt.name() {
        "bias" | "fine" => {
            let v = value_of(opt);
            let digits = v.as_str().trim_end_matches(|c: char| !c.is_ascii_digit());
            digits.parse::<i32>().map_or(0.5, |n| (n + 100) as f32 / 200.0)
        }
        _ => opt.percent(),
    }
}

/// Draw the menu (every page but HELP), centred on (`cx`, `cy`).
#[inline(never)]
pub fn draw_menu<D>(d: &mut D, opts: &Opts, meter: &Meter, cx: i32, cy: i32, hue: u8)
    -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let mut p = Pen { d, c: Point::new(cx, cy), hue };
    let page = opts.tracker.page.value;
    header(&mut p, opts)?;
    match page {
        Page::Help => return Ok(()),
        Page::Perform => perform(&mut p, opts, meter),
        Page::CcMap => cc_map(&mut p, opts),
        Page::Gate => {
            meter_rows(&mut p, opts, meter)?;
            rows(&mut p, opts, Y_TOP + 2 * ROW_METER)
        }
        _ => rows(&mut p, opts, Y_TOP),
    }?;
    if page != Page::Perform {
        let s = key_strip(meter.keys, meter.latched, opts, KEYS_CHARS);
        if !s.is_empty() {
            p.text(&s, 0, Y_KEYS, I_SEL, Alignment::Center)?;
        }
    }
    Ok(())
}

#[inline(never)]
fn header<D: DrawTarget<Color = HI8>>(p: &mut Pen<D>, opts: &Opts) -> Result<(), D::Error> {
    p.text(&opts.preset.status.value, 0, Y_STATUS, I_BRIGHT, Alignment::Center)?;
    let page = opts.tracker.page.value;
    let sel = opts.selected().is_none();
    let name: &str = page.into();
    let w = name.len() as i32 * CW + 20;
    p.frame(-w / 2, Y_HEADER - 14, w, 28, if sel { I_SEL } else { I_FRAME })?;
    p.text(name, 0, Y_HEADER, if sel { I_SEL } else { I_BRIGHT }, Alignment::Center)?;
    if sel && opts.modify() {
        p.frame(-w / 2 + 2, Y_HEADER - 12, w - 4, 24, I_SEL - 1)?;
    }
    let i = Page::iter().position(|q| q == page).unwrap_or(0);
    if let Some(q) = i.checked_sub(1).and_then(|k| Page::iter().nth(k)) {
        p.text(q.into(), -w / 2 - 20, Y_HEADER, I_TEXT - 2, Alignment::Right)?;
    }
    if let Some(q) = Page::iter().nth(i + 1) {
        p.text(q.into(), w / 2 + 20, Y_HEADER, I_TEXT - 2, Alignment::Left)?;
    }
    Ok(())
}

#[inline(never)]
fn upper(s: &str) -> heapless::String<32> {
    let mut u = heapless::String::new();
    for c in s.chars() {
        u.push(c.to_ascii_uppercase()).ok();
    }
    u
}

#[inline(never)]
fn perform<D: DrawTarget<Color = HI8>>(p: &mut Pen<D>, opts: &Opts, m: &Meter) -> Result<(), D::Error> {
    let view = opts.view().options();
    // mic level first: is the gate set up right?
    level_row(p, opts, m, "MIC LEVEL", Y_TOP + ROW_METER / 2)?;
    // effect switches: one box per effect, amber = on; a press toggles the
    // selected one (until the performance keys switch effects)
    let mid = Y_TOP + ROW_METER + 12 + ROW_SWITCH / 2;
    let n = view.len() as i32;
    let x0 = -(n * W_SWITCH + (n - 1) * GAP_SWITCH) / 2;
    for (i, opt) in view.iter().enumerate() {
        let x = x0 + i as i32 * (W_SWITCH + GAP_SWITCH);
        let (on, sel) = (opt.percent() > 0.5, opts.selected() == Some(i));
        let label = if opt.name() == "body" { "BASS+SAT" } else if opt.name() == "vocoder" { "VOCODER" }
                    else { &upper(opt.name()) };
        p.light(x, mid, W_SWITCH, 36, on)?;
        p.text(label, x + W_SWITCH / 2, mid, if on { 0 } else { I_TEXT - 2 }, Alignment::Center)?;
        if sel {
            p.frame(x - 4, mid - 22, W_SWITCH + 8, 44, I_SEL)?;
        }
    }
    // the performance keys, fixed places in the column of their effect:
    // dim = idle, amber = held, amber box = latched; a switched-off effect's
    // keys stay dim
    let fx = Effects::of(opts);
    let mut rows = [0i32; 5];
    for k in 0..12 {
        let Some((note, label, f)) = key_cell(k) else { continue };
        let col = f as usize;
        let x = x0 + col as i32 * (W_SWITCH + GAP_SWITCH);
        let y = mid + ROW_SWITCH / 2 + 26 + rows[col] * ROW_KEY;
        rows[col] += 1;
        let (acts, latched) = (fx.on(f) && m.keys >> k & 1 != 0, m.latched >> k & 1 != 0);
        let i = if !acts {
            if fx.on(f) { I_TEXT - 2 } else { I_FRAME - 1 }
        } else if latched {
            p.fill(x, y - 12, W_SWITCH, 24, I_SEL)?;
            0
        } else {
            I_SEL
        };
        let mut s: heapless::String<12> = heapless::String::new();
        write!(s, "{:<2} {}", note, label).ok();
        p.text(&s, x + 6, y, i, Alignment::Left)?;
    }
    Ok(())
}

#[inline(never)]
fn rows<D: DrawTarget<Color = HI8>>(p: &mut Pen<D>, opts: &Opts, top: i32) -> Result<(), D::Error> {
    let page = opts.tracker.page.value;
    let view = opts.view().options();
    let n = view.len().max(1) as i32;
    let h = ((Y_BOTTOM - top) / n).min(ROW_MAX);
    let y0 = if page == Page::Gate { top } else { (top + Y_BOTTOM - h * n) / 2 };
    for (i, opt) in view.iter().enumerate() {
        let y = y0 + i as i32 * h;
        let mid = y + h / 2;
        let sel = opts.selected() == Some(i);
        p.text(opt.name(), X_LABEL, mid, if sel { I_SEL } else { I_TEXT }, Alignment::Right)?;
        let value = value_of(*opt);
        let vi = if sel { I_SEL } else { I_BRIGHT };
        match opt.n_unique_values() {
            // numbers
            0 => {
                p.slider(fraction(*opt), mid, sel)?;
                let v = if page == Page::Gate && opt.name() == "threshold"
                    && opts.gate.threshold.value <= GATE_OPEN_DB { "off" } else { value.as_str() };
                p.text(v, X_VALUE, mid, vi, Alignment::Left)?;
            }
            // push buttons and status text
            1 if opt.name() == "status" => {
                p.text(&value, X_WIDGET, mid, vi, Alignment::Left)?;
            }
            1 => {
                let fired = !value.is_empty();
                if fired {
                    p.fill(X_WIDGET, mid - 14, 80, 28, I_SEL)?;
                }
                p.frame(X_WIDGET, mid - 14, 80, 28, if sel { I_BRIGHT } else { I_FRAME })?;
                p.text("press", X_WIDGET + 40, mid, if fired { 0 } else { vi }, Alignment::Center)?;
            }
            2 if value == "on" || value == "off" => {
                let on = value == "on";
                p.light(X_WIDGET, mid, 44, 22, on)?;
                p.text(&value, X_WIDGET + 60, mid, vi, Alignment::Left)?;
            }
            _ => p.window(&value, X_WIDGET, mid, W_WIDGET, sel, opts.modify())?,
        }
        if sel {
            p.select(y, h, opts.modify())?;
        }
    }
    Ok(())
}

const ROW_METER: i32 = 36;

/// Mic level on the threshold slider's scale, threshold mark, gate state.
#[inline(never)]
fn meter_rows<D: DrawTarget<Color = HI8>>(p: &mut Pen<D>, opts: &Opts, m: &Meter)
    -> Result<(), D::Error> {
    let mid = Y_TOP + ROW_METER / 2;
    level_row(p, opts, m, "mic level", mid)?;
    let thr = opts.gate.threshold.value;
    let mid = mid + ROW_METER;
    p.text("gate", X_LABEL, mid, I_TEXT, Alignment::Right)?;
    p.light(X_WIDGET, mid, 44, 22, m.open)?;
    let state = if !opts.perform.gate.value {
        "switched off"
    } else if thr <= GATE_OPEN_DB {
        "always open"
    } else if m.open {
        "OPEN"
    } else {
        "CLOSED"
    };
    p.text(state, X_WIDGET + 60, mid, if m.open { I_SEL } else { I_BRIGHT }, Alignment::Left)
}

/// Mic level bar on the threshold slider's scale (amber while the gate is
/// open), peak and threshold marks, peak in dB. GATE and PERFORM pages.
#[inline(never)]
fn level_row<D: DrawTarget<Color = HI8>>(p: &mut Pen<D>, opts: &Opts, m: &Meter, label: &str,
                                        mid: i32) -> Result<(), D::Error> {
    let x_of = |db: i32| X_WIDGET + (db - METER_MIN_DB) * W_WIDGET / -METER_MIN_DB;
    p.text(label, X_LABEL, mid, I_TEXT, Alignment::Right)?;
    p.frame(X_WIDGET - 1, mid - 11, W_WIDGET + 2, 22, I_FRAME)?;
    let level = x_of(level_db(m.level));
    p.fill(X_WIDGET, mid - 8, level - X_WIDGET, 16, if m.open { I_SEL } else { I_TEXT - 2 })?;
    let peak = level_db(m.peak);
    p.fill(x_of(peak) - 1, mid - 10, 2, 20, I_BRIGHT)?;
    let t = x_of(opts.gate.threshold.value as i32);
    p.fill(t - 1, mid - 15, 3, 30, I_BRIGHT)?;
    let mut s: heapless::String<12> = heapless::String::new();
    write!(s, "{}dB", peak).ok();
    p.text(&s, X_VALUE, mid, I_BRIGHT, Alignment::Left)
}

#[inline(never)]
fn cc_map<D: DrawTarget<Color = HI8>>(p: &mut Pen<D>, opts: &Opts) -> Result<(), D::Error> {
    let view = opts.view().options();
    let n = view.len() as i32 / 2;
    let y0 = (Y_TOP + Y_BOTTOM - ROW_MAX * n) / 2;
    for (k, slot) in view.chunks(2).enumerate() {
        let y = y0 + k as i32 * ROW_MAX;
        let mid = y + ROW_MAX / 2;
        let sel = |j: usize| opts.selected() == Some(2 * k + j);
        let mut s: heapless::String<8> = heapless::String::new();
        write!(s, "{}  CC", k + 1).ok();
        p.text(&s, -160, mid, if sel(0) || sel(1) { I_SEL } else { I_TEXT }, Alignment::Right)?;
        let cc = value_of(slot[0]);
        p.window(if cc == "0" { "--" } else { &cc }, -142, mid, 60, sel(0), opts.modify())?;
        if let Some(to) = slot.get(1) {
            p.window(&value_of(*to), -44, mid, 200, sel(1), opts.modify())?;
        }
        if sel(0) || sel(1) {
            p.select(y, ROW_MAX, false)?;
        }
    }
    Ok(())
}
