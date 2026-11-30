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

/// Pages drawn as panel sections; the others stay text lists.
pub fn is_panel_page(page: Page) -> bool {
    matches!(page, Page::Voice | Page::Lfo | Page::Dco | Page::Vcf | Page::Env | Page::Fx)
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
        "variance" => "VAR", "bend" => "BEND", "bend-vcf" => "B>VCF", "wheel" => "WHEEL",
        "rate" => "RATE", "delay" => "DELAY",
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
        b'A' => 0x77, b'B' => 0x7C, b'C' => 0x39, b'D' => 0x5E, b'-' => 0x40,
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

/// Patch display centred on `cx`: the slot (`A3`) found in the preset status,
/// `--` without one; the rest of the status as small text to the right.
pub fn draw_patch<D>(d: &mut D, status: &str, cx: i32, y: i32, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    let b = status.as_bytes();
    let slot = (0..b.len().saturating_sub(1))
        .find(|&i| (b'A'..=b'D').contains(&b[i]) && (b'1'..=b'8').contains(&b[i + 1]))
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
        Text::with_alignment(extra, Point::new(cx + 40, y + 34),
                             MonoTextStyle::new(&FONT_9X15, HI8::new(hue, 12)), Alignment::Left)
            .draw(d)?;
    }
    Ok(())
}

// --- section bar ----------------------------------------------------------------

/// Section names in panel order, the current page framed (bright while the page
/// itself is selected, with arrows while it is being changed).
pub fn draw_sections<D>(d: &mut D, opts: &Opts, cx: i32, y: i32, hue: u8) -> Result<(), D::Error>
where D: DrawTarget<Color = HI8> {
    const GAP: i32 = 10;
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
                Text::with_alignment("<", Point::new(x - 12, y), s, Alignment::Left).draw(d)?;
                Text::with_alignment(">", Point::new(x + w + 6, y), s, Alignment::Left).draw(d)?;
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
            f.into_styled(stroke(hue, if editing { 15 } else { 7 })).draw(d)?;
            if editing {
                f.offset(-2).into_styled(stroke(hue, 10)).draw(d)?;
            }
        }
    }
    // value line: selected option's full name + value, or the page while choosing it
    let vy = y + SLIDER_H + 50;
    let big = MonoTextStyle::new(&FONT_9X15_BOLD, HI8::new(hue, 15));
    if let Some(i) = selected {
        if let Some(opt) = view.get(i) {
            let mut s: heapless::String<48> = heapless::String::new();
            let _ = s.push_str(opt.name());
            let _ = s.push_str("  ");
            let _ = s.push_str(&opt.value());
            Text::with_alignment(&s, Point::new(cx, vy), big, Alignment::Center).draw(d)?;
        }
    }
    Ok(())
}
