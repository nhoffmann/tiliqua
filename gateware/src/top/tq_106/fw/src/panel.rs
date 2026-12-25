//! Juno-style screen elements (juno firmware only; the upstream `tiliqua_lib::draw`
//! menu stays untouched and is still used for the text pages).
//!
//! - [`draw_patch`]: 7-segment patch display (`A3`), unlit segments glow faintly
//!   like an LED display; the preset status (`*`, `empty`, `write?`, `init`) next to it.
//! - [`draw_sections`]: section bar in panel order, current page framed.
//! - [`draw_panel`]: the current page as a Juno panel section, generically from the
//!   option list: continuous options as sliders, 2-4 position enums as LED buttons,
//!   Juno labels, the selected control highlighted and its value printed below.
//!
//! - [`draw_rows`]: PRESET, CV and MISC as labelled rows of the same kind of
//!   controls (LED keys, display windows, horizontal sliders, push buttons).
//!
//! Navigation is unchanged (turn = select, press = edit), only the drawing differs.

use tiliqua_hal::embedded_graphics::{
    mono_font::{ascii::{FONT_6X10, FONT_9X15, FONT_9X15_BOLD}, MonoTextStyle},
    prelude::*,
    primitives::{Line, PrimitiveStyle, Rectangle},
    text::{Alignment, Text},
};
use tiliqua_lib::color::HI8;
use opts::Options;

use crate::options::{Opts, Page};

/// Pages drawn as panel sections (sliders / LED groups in columns).
pub fn is_panel_page(page: Page) -> bool {
    matches!(page, Page::Voice | Page::Lfo | Page::Dco | Page::Vcf | Page::Env | Page::Fx)
}

/// Pages drawn as rows ([`draw_rows`]).
pub fn is_row_page(page: Page) -> bool {
    matches!(page, Page::Preset | Page::Cv | Page::Misc)
}

const SECTIONS: [(Page, &str); 10] = [
    (Page::Help, "HELP"), (Page::Preset, "PRESET"), (Page::Voice, "VOICE"),
    (Page::Lfo, "LFO"), (Page::Dco, "DCO"), (Page::Vcf, "VCF"), (Page::Env, "ENV"),
    (Page::Fx, "FX"), (Page::Cv, "CV"), (Page::Misc, "MISC"),
];

/// Juno panel label for an option (kebab-case field name).
fn label(name: &str) -> &str {
    match name {
        "assign" => "ASSIGN", "porta" => "PORTA", "detune" => "DETUNE",
        "variance" => "VAR", "bend" => "BEND", "bend-vcf" => "B>VCF", "wheel" => "WHEEL", "wheel-vcf" => "W>VCF",
        "rate" => "RATE", "delay" => "DELAY", "mode" => "MODE",
        "range" => "RANGE", "lfo" => "LFO", "pw" => "PW", "pwm-mode" => "PWM",
        "pulse" => "PULSE", "saw" => "SAW", "sub" => "SUB", "noise" => "NOISE",
        "hpf" => "HPF", "cutoff" => "FREQ", "reso" => "RES", "env-pol" => "POL",
        "env-amt" => "ENV", "kbd-track" => "KYBD",
        "vca-mode" => "VCA", "attack" => "A", "decay" => "D", "sustain" => "S",
        "release" => "R",
        "chorus" => "CHORUS", "level" => "LEVEL", "drive" => "DRIVE",
        other => other,
    }
}

/// Labels next to the LEDs of a button group (top to bottom = first to last value).
fn led_labels(name: &str) -> &'static [&'static str] {
    match name {
        "range" => &["16'", "8'", "4'"],
        "hpf" => &["0", "1", "2", "3"],
        "chorus" => &["off", "I", "II", "I+II"],
        "assign" => &["poly", "uni"],
        "pwm-mode" => &["man", "lfo"],
        "env-pol" => &["+", "-"],
        "vca-mode" => &["env", "gate"],
        "mode" => &["auto", "man"],
        _ => &[],
    }
}

fn style(hue: u8, i: u8) -> PrimitiveStyle<HI8> {
    PrimitiveStyle::with_fill(HI8::new(hue, i))
}

fn stroke(hue: u8, i: u8) -> PrimitiveStyle<HI8> {
    PrimitiveStyle::with_stroke(HI8::new(hue, i), 1)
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
            .into_styled(style(hue, if on { 15 } else { 2 }))
            .draw(d)?;
    }
    Ok(())
}

/// Patch display centred on `cx`, from the preset status:
/// - USER slot (`A3`): the slot in the digits, the rest of the status (`*`,
///   `empty`, `write A3?`) as small text to the right;
/// - factory patch (`106 A11`, `60 A11`): bank and patch number in the digits
///   (like the Juno display), model, group and patch `name` to the right;
/// - no location (`init`): `--`.
pub fn draw_patch<D>(d: &mut D, status: &str, name: &str, cx: i32, y: i32, hue: u8)
    -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let b = status.as_bytes();
    let digit = |c: u8| (b'1'..=b'8').contains(&c);
    // "106 A11" / "60 A11": model, group letter, bank digit, patch digit
    let factory = [&b"106 "[..], &b"60 "[..]].iter().find_map(|m| {
        (0..b.len().saturating_sub(m.len() + 2)).find(|&i| {
            b[i..].starts_with(m) && (b[i + m.len()] == b'A' || b[i + m.len()] == b'B')
                && digit(b[i + m.len() + 1]) && digit(b[i + m.len() + 2])
        }).map(|i| (i + m.len(), m.len() == 4))
    });
    let small = MonoTextStyle::new(&FONT_9X15, HI8::new(hue, 12));
    if let Some((g, j106)) = factory {
        draw_digit(d, b[g + 1], cx - 34, y, hue)?;
        draw_digit(d, b[g + 2], cx + 4, y, hue)?;
        let group = match (j106, b[g] == b'A') {
            (true, true) => "106  A",
            (true, false) => "106  B",
            (false, true) => "60  A",
            (false, false) => "60  B",
        };
        Text::with_alignment(group, Point::new(cx + 40, y + 18), small, Alignment::Left).draw(d)?;
        let mut line: heapless::String<40> = heapless::String::new();
        let _ = line.push_str(name);
        let _ = line.push_str(&status[g + 3..]);
        Text::with_alignment(&line, Point::new(cx + 40, y + 40), small, Alignment::Left).draw(d)?;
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
        Text::with_alignment(extra, Point::new(cx + 40, y + 34), small, Alignment::Left).draw(d)?;
    }
    Ok(())
}

// --- section bar ----------------------------------------------------------------

/// Section names in panel order, the current page framed (bright while the page
/// itself is selected, with arrows while it is being changed).
pub fn draw_sections<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    const GAP: i32 = 26;     // room for the frame and the < > arrows
    const CW: i32 = 6;      // FONT_6X10 advance
    let total: i32 = SECTIONS.iter().map(|(_, s)| s.len() as i32 * CW).sum::<i32>()
        + GAP * (SECTIONS.len() as i32 - 1);
    let page_sel = opts.selected().is_none();
    let cur = opts.tracker.page.value;
    let mut x = cx - total / 2;
    for (page, name) in SECTIONS.iter() {
        let w = name.len() as i32 * CW;
        let is_cur = *page == cur;
        let i = if is_cur { if page_sel { 15 } else { 12 } } else { 6 };
        Text::with_alignment(name, Point::new(x, y), MonoTextStyle::new(&FONT_6X10, HI8::new(hue, i)),
                             Alignment::Left).draw(d)?;
        if is_cur {
            Rectangle::new(Point::new(x - 4, y - 10), Size::new((w + 7) as u32, 15))
                .into_styled(stroke(hue, i)).draw(d)?;
            if page_sel && opts.modify() {
                let s = MonoTextStyle::new(&FONT_6X10, HI8::new(hue, 15));
                Text::with_alignment("<", Point::new(x - 14, y), s, Alignment::Left).draw(d)?;
                Text::with_alignment(">", Point::new(x + w + 8, y), s, Alignment::Left).draw(d)?;
            }
        }
        x += w + GAP;
    }
    Ok(())
}

// --- panel ------------------------------------------------------------------------

const SLIDER_H: i32 = 110;

fn draw_slider<D>(d: &mut D, x: i32, y: i32, p: f32, sel: bool, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    // track + ticks every 10 %
    Line::new(Point::new(x, y), Point::new(x, y + SLIDER_H)).into_styled(stroke(hue, 5)).draw(d)?;
    for k in 0..=10 {
        let ty = y + SLIDER_H - k * SLIDER_H / 10;
        let half = if k % 5 == 0 { 7 } else { 4 };
        Line::new(Point::new(x - 12 - half, ty), Point::new(x - 12, ty))
            .into_styled(stroke(hue, 4)).draw(d)?;
    }
    // cap
    let p = if p < 0.0 { 0.0 } else if p > 1.0 { 1.0 } else { p };
    let cy = y + SLIDER_H - (p * SLIDER_H as f32) as i32;
    Rectangle::new(Point::new(x - 9, cy - 5), Size::new(19, 11))
        .into_styled(style(hue, if sel { 15 } else { 9 })).draw(d)?;
    Line::new(Point::new(x - 8, cy), Point::new(x + 8, cy))
        .into_styled(stroke(hue, if sel { 4 } else { 2 })).draw(d)?;
    Ok(())
}

fn draw_leds<D>(d: &mut D, x: i32, y: i32, name: &str, value: &str, n: usize, p: f32,
                sel: bool, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let small = MonoTextStyle::new(&FONT_6X10, HI8::new(hue, if sel { 13 } else { 8 }));
    if n == 2 && (value == "on" || value == "off") {
        // single on / off switch: one LED in the middle of the column
        let on = value == "on";
        Rectangle::new(Point::new(x - 8, y + SLIDER_H / 2 - 5), Size::new(17, 10))
            .into_styled(style(hue, if on { 15 } else { 2 })).draw(d)?;
        Rectangle::new(Point::new(x - 8, y + SLIDER_H / 2 - 5), Size::new(17, 10))
            .into_styled(stroke(hue, if sel { 12 } else { 6 })).draw(d)?;
        return Ok(());
    }
    let idx = ((p * n as f32) + 0.5) as usize;
    let idx = if idx >= n { n - 1 } else { idx };
    let labels = led_labels(name);
    let step = SLIDER_H / 4;
    for k in 0..n {
        let ly = y + 6 + k as i32 * step;
        let lit = k == idx;
        Rectangle::new(Point::new(x - 14, ly), Size::new(12, 8))
            .into_styled(style(hue, if lit { 15 } else { 2 })).draw(d)?;
        if let Some(t) = labels.get(k) {
            Text::with_alignment(t, Point::new(x + 2, ly + 8), small, Alignment::Left).draw(d)?;
        }
    }
    Ok(())
}

/// The current page as a panel section, centred on `cx`, sliders from `y`.
pub fn draw_panel<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, width: i32, hue: u8)
    -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let view = opts.view().options();
    let n = view.len() as i32;
    if n == 0 {
        return Ok(());
    }
    let col = core::cmp::min(66, width / n);
    let x0 = cx - col * n / 2 + col / 2;
    let selected = opts.selected();
    let editing = opts.modify();
    for (i, opt) in view.iter().enumerate() {
        let x = x0 + i as i32 * col;
        let sel = selected == Some(i);
        let nv = opt.n_unique_values();
        let value = opt.value();
        if (2..=4).contains(&nv) {
            draw_leds(d, x, y, opt.name(), &value, nv, opt.percent(), sel, hue)?;
        } else {
            draw_slider(d, x, y, opt.percent(), sel, hue)?;
        }
        let lab = MonoTextStyle::new(&FONT_6X10, HI8::new(hue, if sel { 15 } else { 9 }));
        Text::with_alignment(label(opt.name()), Point::new(x, y + SLIDER_H + 20), lab, Alignment::Center)
            .draw(d)?;
        if sel {
            // frame the selected column; brighter + double while editing
            let f = Rectangle::new(Point::new(x - col / 2 + 2, y - 10),
                                   Size::new((col - 4) as u32, (SLIDER_H + 36) as u32));
            sel_frame(d, f, editing, hue)?;
        }
    }
    value_line(d, opts, cx, y + SLIDER_H + 50, hue)
}

/// Selected option's full name + value, centred on `cx`.
fn value_line<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let view = opts.view().options();
    if let Some(opt) = opts.selected().and_then(|i| view.get(i)) {
        let big = MonoTextStyle::new(&FONT_9X15_BOLD, HI8::new(hue, 15));
        let mut s: heapless::String<48> = heapless::String::new();
        let _ = s.push_str(opt.name());
        let _ = s.push_str("  ");
        // factory banks are numbered (the option value is the USER letter)
        let bank = opts.tracker.page.value == Page::Preset && opts.selected() == Some(1);
        if bank && factory_group(opts) {
            let _ = s.push((b'1' + opts.preset.bank.value as u8) as char);
        } else {
            let _ = s.push_str(&opt.value());
        }
        Text::with_alignment(&s, Point::new(cx, y), big, Alignment::Center).draw(d)?;
    }
    Ok(())
}

/// Frame around a selected control; brighter + double while editing (same as the
/// panel columns).
fn sel_frame<D>(d: &mut D, r: Rectangle, editing: bool, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    r.into_styled(stroke(hue, if editing { 15 } else { 7 })).draw(d)?;
    if editing {
        r.offset(-2).into_styled(stroke(hue, 10)).draw(d)?;
    }
    Ok(())
}

// --- row pages (PRESET, CV, MISC) -------------------------------------------------

/// How one option is drawn in a row.
#[derive(Clone, Copy)]
enum W {
    /// Square keys with the label inside, the current one lit (bank / patch buttons).
    Keys(&'static [&'static str]),
    /// Preset bank keys: A-H in the USER group, 1-8 in a factory group.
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

const ROW_H: i32 = 34;

/// (row label, [(option index on the page, widget)])
type Row = (&'static str, &'static [(usize, W)]);

const ON_OFF: W = W::Switch;
const CV_IN: W = W::Window(96);
const CV_AMT: W = W::HSlider(150, true);
const CV_OUT: W = W::Leds(&["off", "lfo", "env", "gate", "pitch"]);

// Option indices follow the struct order in options.rs (PresetOpts, CvOpts, MiscOpts).
const NUM_KEYS: &[&str] = &["1", "2", "3", "4", "5", "6", "7", "8"];
const LETTER_KEYS: &[&str] = &["A", "B", "C", "D", "E", "F", "G", "H"];
const PRESET_ROWS: &[Row] = &[
    ("GROUP", &[(0, W::Leds(&["user", "60 A", "60 B", "106 A", "106 B"]))]),
    ("BANK", &[(1, W::BankKeys)]),
    ("PATCH", &[(2, W::Keys(NUM_KEYS))]),
    ("STATUS", &[(3, W::Window(120))]),
    ("", &[(4, W::Button("WRITE")), (5, W::Button("INIT"))]),
];

/// Preset bank shown as a number (factory groups) instead of the USER letter.
fn factory_group(opts: &Opts) -> bool {
    opts.preset.group.value != crate::options::Group::User
}
const CV_ROWS: &[Row] = &[
    ("IN0", &[(0, CV_IN), (1, CV_AMT)]),
    ("IN1", &[(2, CV_IN), (3, CV_AMT)]),
    ("IN2", &[(4, CV_IN), (5, CV_AMT)]),
    ("IN3", &[(6, CV_IN), (7, CV_AMT)]),
    ("OUT0", &[(8, CV_OUT)]),
    ("OUT1", &[(9, CV_OUT)]),
];
const MISC_ROWS: &[Row] = &[
    ("CC SHOW", &[(0, ON_OFF)]),
    ("MIDI CH", &[(1, W::Window(60))]),
    ("USB HOST", &[(2, ON_OFF)]),
    ("SERIAL", &[(3, ON_OFF)]),
    ("CHORD", &[(4, W::HSlider(150, false))]),
    ("OPTIONS", &[(5, W::Button("SAVE")), (6, W::Button("WIPE"))]),
];

fn rows_for(page: Page) -> &'static [Row] {
    match page {
        Page::Preset => PRESET_ROWS,
        Page::Cv => CV_ROWS,
        Page::Misc => MISC_ROWS,
        _ => &[],
    }
}

fn index_of(p: f32, n: usize) -> usize {
    let i = ((p * n as f32) + 0.5) as usize;
    if i >= n { n - 1 } else { i }
}

/// Draw one widget with its top left at (x, y) (row of height ROW_H); returns its width.
fn draw_widget<D>(d: &mut D, w: W, opt: &dyn opts::OptionTrait, x: i32, y: i32, sel: bool,
                  editing: bool, hue: u8) -> Result<i32, D::Error>
where D: DrawTarget<Color = HI8> {
    let small = MonoTextStyle::new(&FONT_6X10, HI8::new(hue, if sel { 13 } else { 8 }));
    let mid = y + ROW_H / 2;
    match w {
        W::BankKeys => Ok(0),  // resolved to Keys in draw_rows
        W::Keys(labels) => {
            const KW: i32 = 30;
            const KH: i32 = 22;
            const PITCH: i32 = 34;
            let cur = index_of(opt.percent(), labels.len());
            for (k, t) in labels.iter().enumerate() {
                let kx = x + k as i32 * PITCH;
                let lit = k == cur;
                let r = Rectangle::new(Point::new(kx, mid - KH / 2), Size::new(KW as u32, KH as u32));
                if lit {
                    r.into_styled(style(hue, 4)).draw(d)?;
                    // LED strip on top of the lit key
                    Rectangle::new(Point::new(kx + 4, mid - KH / 2 + 2), Size::new((KW - 8) as u32, 3))
                        .into_styled(style(hue, 15)).draw(d)?;
                }
                r.into_styled(stroke(hue, if lit { 12 } else { 5 })).draw(d)?;
                let ts = MonoTextStyle::new(&FONT_9X15, HI8::new(hue, if lit { 15 } else { 8 }));
                Text::with_alignment(t, Point::new(kx + KW / 2, mid + 8), ts, Alignment::Center)
                    .draw(d)?;
            }
            Ok(labels.len() as i32 * PITCH - (PITCH - KW))
        }
        W::Leds(labels) => {
            let cur = index_of(opt.percent(), labels.len());
            let mut lx = x;
            for (k, t) in labels.iter().enumerate() {
                Rectangle::new(Point::new(lx, mid - 4), Size::new(12, 8))
                    .into_styled(style(hue, if k == cur { 15 } else { 2 })).draw(d)?;
                Text::with_alignment(t, Point::new(lx + 16, mid + 4), small, Alignment::Left).draw(d)?;
                lx += 16 + t.len() as i32 * 6 + 14;
            }
            Ok(lx - x - 14)
        }
        W::Switch => {
            let on = opt.value() == "on";
            let r = Rectangle::new(Point::new(x, mid - 5), Size::new(17, 10));
            r.into_styled(style(hue, if on { 15 } else { 2 })).draw(d)?;
            r.into_styled(stroke(hue, if sel { 12 } else { 6 })).draw(d)?;
            Text::with_alignment(if on { "on" } else { "off" }, Point::new(x + 24, mid + 4), small,
                                 Alignment::Left).draw(d)?;
            Ok(24 + 18)
        }
        W::Window(ww) => {
            let r = Rectangle::new(Point::new(x, mid - 11), Size::new(ww as u32, 22));
            r.into_styled(stroke(hue, if sel { 10 } else { 5 })).draw(d)?;
            let mut s: heapless::String<24> = heapless::String::new();
            for c in opt.value().chars() {
                let _ = s.push(c.to_ascii_uppercase());
            }
            let ts = MonoTextStyle::new(&FONT_9X15, HI8::new(hue, if sel { 15 } else { 11 }));
            Text::with_alignment(&s, Point::new(x + ww / 2, mid + 5), ts, Alignment::Center).draw(d)?;
            if sel && editing {
                let a = MonoTextStyle::new(&FONT_6X10, HI8::new(hue, 15));
                Text::with_alignment("<", Point::new(x + 3, mid + 4), a, Alignment::Left).draw(d)?;
                Text::with_alignment(">", Point::new(x + ww - 9, mid + 4), a, Alignment::Left).draw(d)?;
            }
            Ok(ww)
        }
        W::HSlider(ww, bipolar) => {
            Line::new(Point::new(x, mid), Point::new(x + ww, mid)).into_styled(stroke(hue, 5)).draw(d)?;
            for k in 0..=10 {
                let tx = x + k * ww / 10;
                let big = k % 5 == 0 && (bipolar || k != 5);
                let h = if big { 6 } else { 3 };
                Line::new(Point::new(tx, mid + 8), Point::new(tx, mid + 8 + h))
                    .into_styled(stroke(hue, 4)).draw(d)?;
            }
            // bipolar amounts (-1..1) from the value text: the upstream
            // IntOption::percent() overflows for i16 -16384..16384 (MAX - MIN wraps),
            // which drew amount 0.00 at the left end instead of the centre
            let p = if bipolar {
                (opt.value().as_str().trim().parse::<f32>().unwrap_or(0.0) + 1.0) / 2.0
            } else {
                opt.percent()
            };
            let p = if p < 0.0 { 0.0 } else if p > 1.0 { 1.0 } else { p };
            let px = x + (p * ww as f32) as i32;
            Rectangle::new(Point::new(px - 5, mid - 9), Size::new(11, 19))
                .into_styled(style(hue, if sel { 15 } else { 9 })).draw(d)?;
            Line::new(Point::new(px, mid - 8), Point::new(px, mid + 8))
                .into_styled(stroke(hue, if sel { 4 } else { 2 })).draw(d)?;
            Ok(ww)
        }
        W::Button(label) => {
            const BW: i32 = 64;
            let fired = !opt.value().is_empty();
            let r = Rectangle::new(Point::new(x, mid - 11), Size::new(BW as u32, 22));
            if fired {
                r.into_styled(style(hue, 10)).draw(d)?;
            }
            r.into_styled(stroke(hue, if sel { 12 } else { 6 })).draw(d)?;
            let ts = MonoTextStyle::new(&FONT_6X10, HI8::new(hue, if fired { 0 } else if sel { 15 } else { 9 }));
            Text::with_alignment(label, Point::new(x + BW / 2, mid + 4), ts, Alignment::Center).draw(d)?;
            Ok(BW)
        }
    }
}

/// PRESET / CV / MISC as labelled rows from `y`: label column right-aligned left of
/// `cx - 130`, controls to its right; selection frame + value line as on the panels.
pub fn draw_rows<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let rows = rows_for(opts.tracker.page.value);
    let view = opts.view().options();
    let selected = opts.selected();
    let editing = opts.modify();
    let x0 = cx - 130;
    let mut ry = y;
    for (label, items) in rows.iter() {
        let row_sel = items.iter().any(|(i, _)| selected == Some(*i));
        let ls = MonoTextStyle::new(&FONT_6X10, HI8::new(hue, if row_sel { 15 } else { 9 }));
        Text::with_alignment(label, Point::new(x0 - 16, ry + ROW_H / 2 + 4), ls, Alignment::Right)
            .draw(d)?;
        let mut x = x0;
        for &(i, w) in items.iter() {
            let Some(opt) = view.get(i) else { continue };
            let w = match w {
                W::BankKeys if factory_group(opts) => W::Keys(NUM_KEYS),
                W::BankKeys => W::Keys(LETTER_KEYS),
                w => w,
            };
            let sel = selected == Some(i);
            let width = draw_widget(d, w, *opt, x, ry, sel, editing, hue)?;
            if sel {
                sel_frame(d, Rectangle::new(Point::new(x - 6, ry + 2),
                                            Size::new((width + 12) as u32, (ROW_H - 4) as u32)),
                          editing, hue)?;
            }
            x += width + 20;
        }
        ry += ROW_H;
    }
    value_line(d, opts, cx, ry + 26, hue)
}
