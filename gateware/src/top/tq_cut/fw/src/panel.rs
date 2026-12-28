//! Menu pages for the round 720x720 screen, after TQ-VX's (`tq_vx/fw/src/panel.rs`): one row per option with a large label, a slider /
//! light / window and the value. The upstream `tiliqua_lib::draw` menu is only
//! used for the HELP page.
//!
//! - Header: clock status, then previous page, current page (framed), next page.
//! - CUT: tempo / clock rows, then the two performance octaves as a table
//!   (lower left, upper right; lit while a key acts, filled while latched;
//!   keys still to come and free keys are dim).
//! - CC-MAP: one row per slot (CC number, target).
//! - Every page but CUT: acting keys in one line at the bottom (latched ones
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

use crate::keys::{fx_octave_number, key_action, key_label, key_strip, Status, N_KEYS, NOTE_NAMES};
use crate::options::{Opts, Page};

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
const Y_KEYS: i32 = 260;        // key strip (every page but CUT)
const KEYS_CHARS: usize = 44;   // fits the circle at Y_KEYS
const ROW_MAX: i32 = 44;
const ROW_KEY: i32 = 22;        // CUT key table rows (12 per column)
const W_KEY: i32 = 200;         // CUT key table column
const GAP_KEY: i32 = 20;
const X_LABEL: i32 = -98;       // labels end here
const X_WIDGET: i32 = -80;
const W_WIDGET: i32 = 180;
const X_VALUE: i32 = 122;
const HALF_W: i32 = 240;        // selection frame
const CW: i32 = 10;             // FONT_10X20 advance

/// Pages that stay on screen (others hide after a while).
pub fn stays(page: Page) -> bool {
    matches!(page, Page::Help | Page::Cut)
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
pub fn draw_menu<D>(d: &mut D, opts: &Opts, st: &Status, cx: i32, cy: i32, hue: u8)
    -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let mut p = Pen { d, c: Point::new(cx, cy), hue };
    let page = opts.tracker.page.value;
    header(&mut p, opts)?;
    match page {
        Page::Help => return Ok(()),
        Page::Cut => {
            rows(&mut p, opts, Y_TOP, Y_TOP + 2 * ROW_MAX)?;
            key_table(&mut p, opts, st, Y_TOP + 2 * ROW_MAX + 24)
        }
        Page::CcMap => cc_map(&mut p, opts),
        _ => rows(&mut p, opts, Y_TOP, Y_BOTTOM),
    }?;
    if page != Page::Cut {
        let s = key_strip(st.keys, st.latched, KEYS_CHARS);
        if !s.is_empty() {
            p.text(&s, 0, Y_KEYS, I_SEL, Alignment::Center)?;
        }
    }
    Ok(())
}

#[inline(never)]
fn header<D: DrawTarget<Color = HI8>>(p: &mut Pen<D>, opts: &Opts) -> Result<(), D::Error> {
    p.text(&opts.cut.status.value, 0, Y_STATUS, I_BRIGHT, Alignment::Center)?;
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

/// The two performance octaves, one column each (lower: rates, upper:
/// play), twelve keys per column: note and action. Dim: not built yet or
/// free; bright: idle; amber: acting; amber fill: latched.
#[inline(never)]
fn key_table<D: DrawTarget<Color = HI8>>(p: &mut Pen<D>, opts: &Opts, st: &Status, top: i32)
    -> Result<(), D::Error> {
    let x0 = -(2 * W_KEY + GAP_KEY) / 2;
    let oct = fx_octave_number(opts);
    for col in 0..2 {
        let x = x0 + col as i32 * (W_KEY + GAP_KEY);
        let mut s: heapless::String<24> = heapless::String::new();
        match oct {
            Some(n) => write!(s, "{} c{}", ["rates", "play"][col], n + col as i32),
            None => write!(s, "{} (off)", ["rates", "play"][col]),
        }.ok();
        p.text(&s, x + 8, top, I_TEXT, Alignment::Left)?;
    }
    for k in 0..N_KEYS {
        let (col, row) = (k / 12, k % 12);
        let x = x0 + col as i32 * (W_KEY + GAP_KEY);
        let y = top + 26 + row as i32 * ROW_KEY;
        let (acts, latched) = (st.keys >> k & 1 != 0, st.latched >> k & 1 != 0);
        let built = key_action(k).is_some();
        let i = if !built {
            I_FRAME - 1
        } else if acts && latched {
            p.fill(x, y - 11, W_KEY, 22, I_SEL)?;
            0
        } else if acts {
            I_SEL
        } else {
            I_TEXT
        };
        let mut s: heapless::String<16> = heapless::String::new();
        write!(s, "{:<2}  {}", NOTE_NAMES[k % 12], key_label(k)).ok();
        p.text(&s, x + 8, y, i, Alignment::Left)?;
    }
    Ok(())
}

#[inline(never)]
fn rows<D: DrawTarget<Color = HI8>>(p: &mut Pen<D>, opts: &Opts, top: i32, bottom: i32)
    -> Result<(), D::Error> {
    let view = opts.view().options();
    let n = view.len().max(1) as i32;
    let h = ((bottom - top) / n).min(ROW_MAX);
    let y0 = (top + bottom - h * n) / 2;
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
                p.text(value.as_str(), X_VALUE, mid, vi, Alignment::Left)?;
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
