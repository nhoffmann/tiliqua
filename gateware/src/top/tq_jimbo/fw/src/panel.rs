//! Juno-style screen elements (TQ-Jimbo firmware; the upstream `tiliqua_lib::draw`
//! menu stays untouched and is still used for the HELP page).
//!
//! - [`draw_patch`]: 7-segment patch display (`A3`), unlit segments glow faintly
//!   like an LED display; the preset status (`*`, `empty`, `write?`, `init`) next to it.
//! - [`draw_sections`]: section bar in panel order, current page framed.
//! - [`draw_panel`]: the current page as a panel section, generically from the
//!   option list: continuous options as sliders, 2-4 position enums as LED buttons,
//!   short labels, the selected control framed and its full name + value (with
//!   unit, units.rs) printed below. The PERF page draws each slot's target.
//! - [`draw_rows`]: PRESET, CV IN, CV OUT and MISC as labelled rows of the same kind
//!   of controls (LED keys, display windows, horizontal sliders, push buttons).
//!
//! Step 4 (UI / accessibility): larger fonts (9x15 labels, 10x20 value line) and
//! controls, fixed intensity levels (theme.rs maps them to colours).
//!
//! The Tiliqua screen is round (720x720, only the inscribed circle is visible):
//! everything has to stay inside it on every page, checked on the host by
//! `fw_test/test_panel.rs`. The `Y_*` positions are relative to the screen centre.

use tiliqua_hal::embedded_graphics::{
    mono_font::{ascii::{FONT_10X20, FONT_6X13, FONT_6X13_BOLD, FONT_8X13, FONT_9X15,
                        FONT_9X15_BOLD},
                MonoFont, MonoTextStyle},
    prelude::*,
    primitives::{Line, PrimitiveStyle, Rectangle},
    text::{Alignment, Text},
};
use tiliqua_lib::color::HI8;
use opts::{Options, OptionTrait};

use crate::options::{Opts, Page};
use crate::perf;
use crate::units;

// Intensity levels (theme.rs: 12..15 amber in the contrast theme).
const I_OFF: u8 = 3;      // unlit LED / segment (2 is too dark in the contrast palette)
const I_TRACK: u8 = 4;    // slider tracks, ticks
const I_FRAME: u8 = 6;    // inactive frames
const I_TEXT: u8 = 9;     // labels
const I_BRIGHT: u8 = 11;  // values, active text
const I_SEL: u8 = 15;     // selection, lit LEDs

// Vertical layout, relative to the screen centre.
pub const Y_PATCH: i32 = -225;      // patch display (top)
pub const Y_SECTIONS: i32 = -125;   // section bar (text baseline)
pub const Y_PANEL: i32 = -77;      // sliders (top)
pub const Y_ROWS: i32 = -105;       // first row of the row pages (top)
pub const Y_GRAPH: i32 = 181;       // envelope / waveform preview (top)
/// Width of the slider pages (fits the circle at the sliders' height).
pub const PANEL_W: i32 = 640;

/// Pages drawn as panel sections (sliders / LED groups in columns).
pub fn is_panel_page(page: Page) -> bool {
    matches!(page, Page::Perf | Page::Voice | Page::Lfo | Page::Dco | Page::Vcf
                   | Page::Env | Page::Fx)
}

/// Pages drawn as rows ([`draw_rows`]).
pub fn is_row_page(page: Page) -> bool {
    matches!(page, Page::Preset | Page::CvIn | Page::CvOut | Page::Misc)
}

const SECTIONS: [(Page, &str); 12] = [
    (Page::Help, "HELP"), (Page::Perf, "PERF"), (Page::Preset, "PRESET"), (Page::Voice, "VOICE"),
    (Page::Lfo, "LFO"), (Page::Dco, "DCO"), (Page::Vcf, "VCF"),
    (Page::Env, "ENV"), (Page::Fx, "FX"), (Page::CvIn, "CV IN"), (Page::CvOut, "CV OUT"),
    (Page::Misc, "MISC"),
];

/// Labels next to the LEDs of a button group (top to bottom = first to last value).
fn led_labels(name: &str) -> &'static [&'static str] {
    match name {
        "range" => &["16'", "8'", "4'"],
        "chorus" => &["off", "I", "II", "I+II"],
        "assign" => &["poly", "uni"],
        "pwm-mode" => &["man", "lfo"],
        "env-pol" => &["+", "-"],
        "hpf" => &["0", "1", "2", "3"],
        "vca-mode" => &["env", "gate"],
        "mode" => &["auto", "man"],
        _ => &[],
    }
}

fn color(hue: u8, i: u8) -> HI8 {
    HI8::new(hue, i)
}

fn style(hue: u8, i: u8) -> PrimitiveStyle<HI8> {
    PrimitiveStyle::with_fill(color(hue, i))
}

fn stroke(hue: u8, i: u8) -> PrimitiveStyle<HI8> {
    PrimitiveStyle::with_stroke(color(hue, i), 1)
}

fn text<D>(d: &mut D, s: &str, x: i32, y: i32, font: &'static MonoFont<'static>, hue: u8, i: u8,
           align: Alignment) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    Text::with_alignment(s, Point::new(x, y), MonoTextStyle::new(font, color(hue, i)), align)
        .draw(d)?;
    Ok(())
}

// --- patch display ----------------------------------------------------------

/// Segments a..g (bit 0 = a) for the characters the patch display needs.
fn segments(c: u8) -> u8 {
    match c {
        b'0' => 0x3F, b'1' => 0x06, b'2' => 0x5B, b'3' => 0x4F, b'4' => 0x66,
        b'5' => 0x6D, b'6' => 0x7D, b'7' => 0x07, b'8' => 0x7F, b'9' => 0x6F,
        b'A' => 0x77, b'B' => 0x7C, b'C' => 0x39, b'D' => 0x5E, b'E' => 0x79,
        b'F' => 0x71, b'G' => 0x3D, b'H' => 0x76, b'-' => 0x40,
        _ => 0x00,
    }
}

fn draw_digit<D>(d: &mut D, c: u8, x: i32, y: i32, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    const W: i32 = 22;      // segment length
    const T: i32 = 4;       // thickness
    let lit = segments(c);
    // (x, y, w, h) per segment a..g, relative to the digit's top left
    let seg: [(i32, i32, i32, i32); 7] = [
        (T, 0, W, T), (W + T, T, T, W), (W + T, 2 * T + W, T, W), (T, 2 * (T + W), W, T),
        (0, 2 * T + W, T, W), (0, T, T, W), (T, T + W, W, T),
    ];
    for (k, &(sx, sy, sw, sh)) in seg.iter().enumerate() {
        let on = lit & (1 << k) != 0;
        Rectangle::new(Point::new(x + sx, y + sy), Size::new(sw as u32, sh as u32))
            .into_styled(style(hue, if on { I_SEL } else { I_OFF }))
            .draw(d)?;
    }
    Ok(())
}

/// Patch display centred on `cx`, from the preset status:
/// - USER slot (`A3`): the slot in the digits, the rest of the status (`*`,
///   `empty`, `write A3?`) as text to the right;
/// - LIB patch (`LIB A11`): bank and patch number in the digits (like the Juno
///   display), `LIB` + group and the patch `name` to the right;
/// - no location (`init`): `--`.
pub fn draw_patch<D>(d: &mut D, status: &str, name: &str, cx: i32, y: i32, hue: u8)
    -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let b = status.as_bytes();
    let digit = |c: u8| (b'1'..=b'8').contains(&c);
    // "LIB A11": group letter, bank digit, patch digit
    const LIB: &[u8] = b"LIB ";
    let lib = (0..b.len().saturating_sub(LIB.len() + 2)).find(|&i| {
        b[i..].starts_with(LIB) && (b[i + LIB.len()] == b'A' || b[i + LIB.len()] == b'B')
            && digit(b[i + LIB.len() + 1]) && digit(b[i + LIB.len() + 2])
    }).map(|i| i + LIB.len());
    if let Some(g) = lib {
        draw_digit(d, b[g + 1], cx - 34, y, hue)?;
        draw_digit(d, b[g + 2], cx + 4, y, hue)?;
        let group = if b[g] == b'A' { "LIB  A" } else { "LIB  B" };
        text(d, group, cx + 40, y + 18, &FONT_10X20, hue, I_BRIGHT, Alignment::Left)?;
        let mut line: heapless::String<40> = heapless::String::new();
        let _ = line.push_str(name);
        let _ = line.push_str(&status[g + 3..]);
        text(d, &line, cx + 40, y + 42, &FONT_9X15, hue, I_BRIGHT, Alignment::Left)?;
        return Ok(());
    }
    let slot = (0..b.len().saturating_sub(1))
        .find(|&i| (b'A'..=b'H').contains(&b[i]) && digit(b[i + 1])
                   && !b.get(i + 2).is_some_and(|c| c.is_ascii_digit()))
        .map(|i| (b[i], b[i + 1]));
    let (c0, c1) = slot.unwrap_or((b'-', b'-'));
    draw_digit(d, c0, cx - 34, y, hue)?;
    draw_digit(d, c1, cx + 4, y, hue)?;
    let extra = match slot {
        Some(_) if status.len() == 2 => "",
        Some(_) if status.ends_with('*') && status.len() == 3 => "*",
        _ => status,
    };
    if !extra.is_empty() {
        text(d, extra, cx + 42, y + 36, &FONT_10X20, hue, I_BRIGHT, Alignment::Left)?;
    }
    Ok(())
}

// --- section bar ----------------------------------------------------------------

/// Section names in panel order, the current page framed (bright while the page
/// itself is selected, with arrows while it is being changed).
pub fn draw_sections<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    const GAP: i32 = 16;    // room for the frame and the < > arrows
    const CW: i32 = 6;      // FONT_6X13 advance
    let total: i32 = SECTIONS.iter().map(|(_, s)| s.len() as i32 * CW).sum::<i32>()
        + GAP * (SECTIONS.len() as i32 - 1);
    let page_sel = opts.selected().is_none();
    let cur = opts.tracker.page.value;
    let mut x = cx - total / 2;
    for (page, name) in SECTIONS.iter() {
        let w = name.len() as i32 * CW;
        let is_cur = *page == cur;
        let i = if is_cur { if page_sel { I_SEL } else { I_BRIGHT } } else { I_TEXT - 2 };
        let font = if is_cur { &FONT_6X13_BOLD } else { &FONT_6X13 };
        text(d, name, x, y, font, hue, i, Alignment::Left)?;
        if is_cur {
            Rectangle::new(Point::new(x - 4, y - 12), Size::new((w + 7) as u32, 17))
                .into_styled(stroke(hue, i)).draw(d)?;
            if page_sel && opts.modify() {
                text(d, "<", x - 12, y, &FONT_6X13_BOLD, hue, I_SEL, Alignment::Left)?;
                text(d, ">", x + w + 6, y, &FONT_6X13_BOLD, hue, I_SEL, Alignment::Left)?;
            }
        }
        x += w + GAP;
    }
    Ok(())
}

// --- panel ------------------------------------------------------------------------

const SLIDER_H: i32 = 150;
/// Maximum column width (pages with few columns; 8 columns get PANEL_W / 8).
const COL_MAX: i32 = 110;

fn draw_slider<D>(d: &mut D, x: i32, y: i32, p: f32, sel: bool, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    // track + ticks every 10 %
    Line::new(Point::new(x, y), Point::new(x, y + SLIDER_H)).into_styled(stroke(hue, I_TRACK + 1)).draw(d)?;
    for k in 0..=10 {
        let ty = y + SLIDER_H - k * SLIDER_H / 10;
        let half = if k % 5 == 0 { 9 } else { 5 };
        Line::new(Point::new(x - 16 - half, ty), Point::new(x - 16, ty))
            .into_styled(stroke(hue, I_TRACK)).draw(d)?;
    }
    // cap
    let p = if p < 0.0 { 0.0 } else if p > 1.0 { 1.0 } else { p };
    let cy = y + SLIDER_H - (p * SLIDER_H as f32) as i32;
    Rectangle::new(Point::new(x - 13, cy - 7), Size::new(27, 15))
        .into_styled(style(hue, if sel { I_SEL } else { I_BRIGHT - 1 })).draw(d)?;
    Line::new(Point::new(x - 12, cy), Point::new(x + 12, cy))
        .into_styled(stroke(hue, I_OFF)).draw(d)?;
    Ok(())
}

fn draw_leds<D>(d: &mut D, x: i32, y: i32, name: &str, value: &str, n: usize, p: f32,
                sel: bool, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let ti = if sel { I_BRIGHT + 1 } else { I_TEXT };
    if n == 2 && (value == "on" || value == "off") {
        // single on / off switch: one LED in the middle of the column
        let on = value == "on";
        let r = Rectangle::new(Point::new(x - 12, y + SLIDER_H / 2 - 7), Size::new(25, 14));
        r.into_styled(style(hue, if on { I_SEL } else { I_OFF })).draw(d)?;
        r.into_styled(stroke(hue, if sel { I_BRIGHT } else { I_FRAME })).draw(d)?;
        text(d, if on { "on" } else { "off" }, x, y + SLIDER_H / 2 + 26, &FONT_8X13, hue, ti,
             Alignment::Center)?;
        return Ok(());
    }
    let idx = ((p * n as f32) + 0.5) as usize;
    let idx = if idx >= n { n - 1 } else { idx };
    let labels = led_labels(name);
    let step = SLIDER_H / 4;
    for k in 0..n {
        let ly = y + 8 + k as i32 * step;
        let lit = k == idx;
        Rectangle::new(Point::new(x - 22, ly), Size::new(16, 11))
            .into_styled(style(hue, if lit { I_SEL } else { I_OFF })).draw(d)?;
        if let Some(t) = labels.get(k) {
            text(d, t, x + 0, ly + 10, &FONT_8X13, hue, if lit { I_BRIGHT + 1 } else { ti },
                 Alignment::Left)?;
        }
    }
    Ok(())
}

/// One panel column (slider or LED group + label) centred on `x`.
fn draw_column<D>(d: &mut D, opt: &dyn OptionTrait, page: Page, x: i32, y: i32, sel: bool, hue: u8)
    -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let nv = opt.n_unique_values();
    if (2..=4).contains(&nv) {
        draw_leds(d, x, y, opt.name(), &opt.value(), nv, opt.percent(), sel, hue)?;
    } else {
        draw_slider(d, x, y, opt.percent(), sel, hue)?;
    }
    let font = if sel { &FONT_9X15_BOLD } else { &FONT_9X15 };
    text(d, units::label(page, opt.name()), x, y + SLIDER_H + 30, font, hue,
         if sel { I_SEL } else { I_TEXT }, Alignment::Center)
}

/// The current page as a panel section, centred on `cx`, sliders from `y`.
/// `perf_assign`: the selected PERF slot is in assign mode.
pub fn draw_panel<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, width: i32, perf_assign: bool,
                     hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let page = opts.tracker.page.value;
    let view = opts.view().options();
    let n = view.len() as i32;
    if n == 0 {
        return Ok(());
    }
    let col = core::cmp::min(COL_MAX, width / n);
    let x0 = cx - col * n / 2 + col / 2;
    let selected = opts.selected();
    let editing = opts.modify();
    let slots = perf::slots(opts);
    for (i, opt) in view.iter().enumerate() {
        let x = x0 + i as i32 * col;
        let sel = selected == Some(i);
        if page == Page::Perf {
            match perf::target(opts, slots[i]) {
                Some(t) => draw_column(d, t, perf::page(slots[i]), x, y, sel, hue)?,
                None => {
                    Line::new(Point::new(x, y), Point::new(x, y + SLIDER_H))
                        .into_styled(stroke(hue, I_OFF)).draw(d)?;
                    text(d, "--", x, y + SLIDER_H + 30, &FONT_9X15, hue,
                         if sel { I_SEL } else { I_TEXT }, Alignment::Center)?;
                }
            }
        } else {
            draw_column(d, *opt, page, x, y, sel, hue)?;
        }
        if sel {
            // frame the selected column; brighter + double while editing
            let f = Rectangle::new(Point::new(x - col / 2 + 3, y - 14),
                                   Size::new((col - 6) as u32, (SLIDER_H + 56) as u32));
            sel_frame(d, f, editing, hue)?;
        }
    }
    let ly = y + SLIDER_H + 78;
    if page == Page::Perf {
        perf_value_line(d, opts, cx, ly, perf_assign, hue)
    } else {
        value_line(d, opts, cx, ly, hue)
    }
}

/// `NAME  value` in the 10x20 font, centred on `cx`.
fn name_value<D>(d: &mut D, name: &str, value: &str, cx: i32, y: i32, hue: u8)
    -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let mut s: heapless::String<64> = heapless::String::new();
    let _ = s.push_str(name);
    let _ = s.push_str("   ");
    let _ = s.push_str(value);
    text(d, &s, cx, y, &FONT_10X20, hue, I_SEL, Alignment::Center)
}

/// Selected option's full name + value with unit, centred on `cx`.
fn value_line<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let page = opts.tracker.page.value;
    let view = opts.view().options();
    if let Some(opt) = opts.selected().and_then(|i| view.get(i)) {
        // LIB banks are numbered (the option value is the USER letter)
        let bank = page == Page::Preset && opts.selected() == Some(1);
        let mut v = units::value_text(page, *opt);
        if bank && lib_group(opts) {
            v.clear();
            let _ = v.push((b'1' + opts.preset.bank.value as u8) as char);
        }
        name_value(d, units::long_name(page, opt.name()), &v, cx, y, hue)?;
    }
    Ok(())
}

/// PERF value line: the selected slot's target name + value, or in assign mode
/// `SLOT n  < NAME >` (turn picks the parameter).
fn perf_value_line<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, assign: bool, hue: u8)
    -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let Some(i) = opts.selected() else { return Ok(()) };
    let p = perf::slots(opts)[i];
    let target = perf::target(opts, p);
    if assign {
        let mut slot: heapless::String<16> = heapless::String::new();
        let _ = slot.push_str("SLOT ");
        let _ = slot.push((b'1' + i as u8) as char);
        let name = target.map(|t| units::long_name(perf::page(p), t.name())).unwrap_or("OFF");
        let mut v: heapless::String<40> = heapless::String::new();
        let _ = v.push_str("< ");
        let _ = v.push_str(name);
        let _ = v.push_str(" >");
        name_value(d, &slot, &v, cx, y, hue)?;
        text(d, "turn: choose parameter   press: done", cx, y + 28, &FONT_9X15, hue, I_TEXT,
             Alignment::Center)
    } else {
        match target {
            Some(t) => {
                let pg = perf::page(p);
                name_value(d, units::long_name(pg, t.name()), &units::value_text(pg, t), cx, y, hue)?;
            }
            None => name_value(d, "EMPTY SLOT", "", cx, y, hue)?,
        }
        text(d, "hold button: assign slot", cx, y + 28, &FONT_9X15, hue, I_TEXT - 2,
             Alignment::Center)
    }
}

/// Frame around a selected control; brighter + double while editing.
fn sel_frame<D>(d: &mut D, r: Rectangle, editing: bool, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    r.into_styled(stroke(hue, if editing { I_SEL } else { I_BRIGHT - 2 })).draw(d)?;
    if editing {
        r.offset(-2).into_styled(stroke(hue, I_SEL - 1)).draw(d)?;
    }
    Ok(())
}

// --- row pages (PRESET, CV IN, CV OUT, MISC) ------------------------------------

/// How one option is drawn in a row.
#[derive(Clone, Copy)]
enum W {
    /// Square keys with the label inside, the current one lit (bank / patch buttons).
    Keys(&'static [&'static str]),
    /// Preset bank keys: A-H in the USER group, 1-8 in a LIB group.
    BankKeys,
    /// LED + label per position, the current one lit (Juno-style switch).
    Leds(&'static [&'static str]),
    /// Single on / off LED.
    Switch,
    /// Display window of the given width showing the value (long lists).
    Window(i32),
    /// Horizontal slider of the given width; bipolar ones get a centre mark.
    HSlider(i32, bool),
    /// Push button (one-shot), lit while it fires.
    Button(&'static str),
}

const ROW_H: i32 = 40;

/// (row label, [(option index on the page, widget)])
type Row = (&'static str, &'static [(usize, W)]);

const ON_OFF: W = W::Switch;
const CV_IN: W = W::Window(120);
const CV_AMT: W = W::HSlider(220, true);
const CV_OUT: W = W::Leds(&["off", "lfo", "env", "gate", "pitch"]);

// Option indices follow the struct order in options.rs (PresetOpts, CvInOpts,
// CvOutOpts, MiscOpts).
const NUM_KEYS: &[&str] = &["1", "2", "3", "4", "5", "6", "7", "8"];
const LETTER_KEYS: &[&str] = &["A", "B", "C", "D", "E", "F", "G", "H"];
const PRESET_ROWS: &[Row] = &[
    ("GROUP", &[(0, W::Leds(&["user", "lib A", "lib B"]))]),
    ("BANK", &[(1, W::BankKeys)]),
    ("PATCH", &[(2, W::Keys(NUM_KEYS))]),
    ("STATUS", &[(3, W::Window(160))]),
    ("", &[(4, W::Button("WRITE")), (5, W::Button("INIT"))]),
];

/// Preset bank shown as a number (LIB groups) instead of the USER letter.
fn lib_group(opts: &Opts) -> bool {
    opts.preset.group.value != crate::options::Group::User
}
const CV_IN_ROWS: &[Row] = &[
    ("IN 0", &[(0, CV_IN), (1, CV_AMT)]),
    ("IN 1", &[(2, CV_IN), (3, CV_AMT)]),
    ("IN 2", &[(4, CV_IN), (5, CV_AMT)]),
    ("IN 3", &[(6, CV_IN), (7, CV_AMT)]),
];
const CV_OUT_ROWS: &[Row] = &[
    ("OUT 0", &[(0, CV_OUT)]),
    ("OUT 1", &[(1, CV_OUT)]),
];
const MISC_ROWS: &[Row] = &[
    ("SHOW CC", &[(0, ON_OFF)]),
    ("MIDI CH", &[(1, W::Window(80))]),
    ("USB HOST", &[(2, ON_OFF)]),
    ("SERIAL", &[(3, ON_OFF)]),
    ("THEME", &[(4, W::Leds(&["normal", "contrast"]))]),
    ("MENU", &[(5, W::Leds(&["2 s", "4 s", "8 s", "16 s", "always"]))]),
    ("ACCEL", &[(6, ON_OFF)]),
    ("CHORD", &[(7, W::HSlider(220, false))]),
    ("OPTIONS", &[(8, W::Button("SAVE")), (9, W::Button("WIPE"))]),
];

fn rows_for(page: Page) -> &'static [Row] {
    match page {
        Page::Preset => PRESET_ROWS,
        Page::CvIn => CV_IN_ROWS,
        Page::CvOut => CV_OUT_ROWS,
        Page::Misc => MISC_ROWS,
        _ => &[],
    }
}

fn index_of(p: f32, n: usize) -> usize {
    let i = ((p * n as f32) + 0.5) as usize;
    if i >= n { n - 1 } else { i }
}

/// Draw one widget with its top left at (x, y) (row of height ROW_H); returns its width.
#[allow(clippy::too_many_arguments)]
fn draw_widget<D>(d: &mut D, w: W, opt: &dyn OptionTrait, x: i32, y: i32, sel: bool,
                  editing: bool, hue: u8) -> Result<i32, D::Error>
where D: DrawTarget<Color = HI8> {
    let ti = if sel { I_BRIGHT + 1 } else { I_TEXT };
    let mid = y + ROW_H / 2;
    match w {
        W::BankKeys => Ok(0),  // resolved to Keys in draw_rows
        W::Keys(labels) => {
            const KW: i32 = 36;
            const KH: i32 = 30;
            const PITCH: i32 = 42;
            let cur = index_of(opt.percent(), labels.len());
            for (k, t) in labels.iter().enumerate() {
                let kx = x + k as i32 * PITCH;
                let lit = k == cur;
                let r = Rectangle::new(Point::new(kx, mid - KH / 2), Size::new(KW as u32, KH as u32));
                if lit {
                    r.into_styled(style(hue, I_TRACK)).draw(d)?;
                    // LED strip on top of the lit key
                    Rectangle::new(Point::new(kx + 5, mid - KH / 2 + 3), Size::new((KW - 10) as u32, 4))
                        .into_styled(style(hue, I_SEL)).draw(d)?;
                }
                r.into_styled(stroke(hue, if lit { I_BRIGHT } else { I_FRAME })).draw(d)?;
                text(d, t, kx + KW / 2, mid + 11, &FONT_10X20, hue, if lit { I_SEL } else { I_TEXT },
                     Alignment::Center)?;
            }
            Ok(labels.len() as i32 * PITCH - (PITCH - KW))
        }
        W::Leds(labels) => {
            let cur = index_of(opt.percent(), labels.len());
            let mut lx = x;
            for (k, t) in labels.iter().enumerate() {
                let lit = k == cur;
                Rectangle::new(Point::new(lx, mid - 6), Size::new(16, 12))
                    .into_styled(style(hue, if lit { I_SEL } else { I_OFF })).draw(d)?;
                text(d, t, lx + 21, mid + 5, &FONT_9X15, hue, if lit { I_BRIGHT + 1 } else { ti },
                     Alignment::Left)?;
                lx += 21 + t.len() as i32 * 9 + 16;
            }
            Ok(lx - x - 16)
        }
        W::Switch => {
            let on = opt.value() == "on";
            let r = Rectangle::new(Point::new(x, mid - 7), Size::new(25, 14));
            r.into_styled(style(hue, if on { I_SEL } else { I_OFF })).draw(d)?;
            r.into_styled(stroke(hue, if sel { I_BRIGHT } else { I_FRAME })).draw(d)?;
            text(d, if on { "on" } else { "off" }, x + 33, mid + 5, &FONT_9X15, hue, ti,
                 Alignment::Left)?;
            Ok(33 + 27)
        }
        W::Window(ww) => {
            let r = Rectangle::new(Point::new(x, mid - 15), Size::new(ww as u32, 30));
            r.into_styled(stroke(hue, if sel { I_BRIGHT } else { I_FRAME })).draw(d)?;
            let mut s: heapless::String<24> = heapless::String::new();
            for c in opt.value().chars() {
                let _ = s.push(c.to_ascii_uppercase());
            }
            text(d, &s, x + ww / 2, mid + 6, &FONT_10X20, hue, if sel { I_SEL } else { I_BRIGHT },
                 Alignment::Center)?;
            if sel && editing {
                text(d, "<", x + 4, mid + 5, &FONT_9X15_BOLD, hue, I_SEL, Alignment::Left)?;
                text(d, ">", x + ww - 13, mid + 5, &FONT_9X15_BOLD, hue, I_SEL, Alignment::Left)?;
            }
            Ok(ww)
        }
        W::HSlider(ww, bipolar) => {
            Line::new(Point::new(x, mid), Point::new(x + ww, mid)).into_styled(stroke(hue, I_TRACK + 1)).draw(d)?;
            for k in 0..=10 {
                let tx = x + k * ww / 10;
                let big = k % 5 == 0 && (bipolar || k != 5);
                let h = if big { 7 } else { 4 };
                Line::new(Point::new(tx, mid + 10), Point::new(tx, mid + 10 + h))
                    .into_styled(stroke(hue, I_TRACK)).draw(d)?;
            }
            // bipolar amounts (-1..1) from the value: upstream percent() overflows
            // for them (units::scaled_value)
            let p = if bipolar { (units::scaled_value(opt) + 1.0) / 2.0 } else { opt.percent() };
            let p = if p < 0.0 { 0.0 } else if p > 1.0 { 1.0 } else { p };
            let px = x + (p * ww as f32) as i32;
            Rectangle::new(Point::new(px - 7, mid - 12), Size::new(15, 25))
                .into_styled(style(hue, if sel { I_SEL } else { I_BRIGHT - 1 })).draw(d)?;
            Line::new(Point::new(px, mid - 11), Point::new(px, mid + 11))
                .into_styled(stroke(hue, I_OFF)).draw(d)?;
            Ok(ww)
        }
        W::Button(label) => {
            const BW: i32 = 80;
            let fired = !opt.value().is_empty();
            let r = Rectangle::new(Point::new(x, mid - 15), Size::new(BW as u32, 30));
            if fired {
                r.into_styled(style(hue, I_BRIGHT)).draw(d)?;
            }
            r.into_styled(stroke(hue, if sel { I_BRIGHT } else { I_FRAME })).draw(d)?;
            text(d, label, x + BW / 2, mid + 5, &FONT_9X15_BOLD, hue,
                 if fired { 0 } else if sel { I_SEL } else { I_TEXT }, Alignment::Center)?;
            Ok(BW)
        }
    }
}

/// PRESET / CV IN / CV OUT / MISC as labelled rows from `y`: label column
/// right-aligned left of `cx - 150`, controls to its right; selection frame + value
/// line as on the panels.
pub fn draw_rows<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let rows = rows_for(opts.tracker.page.value);
    let view = opts.view().options();
    let selected = opts.selected();
    let editing = opts.modify();
    let x0 = cx - 150;
    let mut ry = y;
    for (label, items) in rows.iter() {
        let row_sel = items.iter().any(|(i, _)| selected == Some(*i));
        let font = if row_sel { &FONT_9X15_BOLD } else { &FONT_9X15 };
        text(d, label, x0 - 20, ry + ROW_H / 2 + 5, font, hue, if row_sel { I_SEL } else { I_TEXT },
             Alignment::Right)?;
        let mut x = x0;
        for &(i, w) in items.iter() {
            let Some(opt) = view.get(i) else { continue };
            let w = match w {
                W::BankKeys if lib_group(opts) => W::Keys(NUM_KEYS),
                W::BankKeys => W::Keys(LETTER_KEYS),
                w => w,
            };
            let sel = selected == Some(i);
            let width = draw_widget(d, w, *opt, x, ry, sel, editing, hue)?;
            if sel {
                sel_frame(d, Rectangle::new(Point::new(x - 7, ry + 2),
                                            Size::new((width + 14) as u32, (ROW_H - 4) as u32)),
                          editing, hue)?;
            }
            x += width + 26;
        }
        ry += ROW_H;
    }
    value_line(d, opts, cx, ry + 30, hue)
}
