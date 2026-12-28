//! Menu geometry (from TQ-VX / TQ-Jimbo): the screen is round, so every page has to stay
//! inside the visible circle, with each option selected, browsing and editing,
//! at its lowest and highest value.
//!
//! `PANEL_OUT=<dir> cargo test panel` also writes the pages as PPM images in the
//! contrast theme's colours.

use opts::Options;
use strum::IntoEnumIterator;
use tiliqua_hal::embedded_graphics::{prelude::*, primitives::Rectangle};
use tiliqua_lib::color::HI8;

use crate::keys::Status;
use crate::options::{Opts, Page};
use crate::panel::draw_menu;
use crate::theme::CONTRAST;

const SIZE: i32 = 720;
/// Visible radius 360, minus a margin for the bezel.
const SAFE_R: i32 = 348;

struct Frame {
    px: Vec<u8>,
    outside: Option<Point>,
}

impl Frame {
    fn write_ppm(&self, path: &std::path::Path) {
        let mut out = format!("P6\n{SIZE} {SIZE}\n255\n").into_bytes();
        for y in 0..SIZE {
            for x in 0..SIZE {
                let (r, g, b) = CONTRAST[self.px[(y * SIZE + x) as usize] as usize];
                let (dx, dy) = (x - SIZE / 2, y - SIZE / 2);
                let hidden = dx * dx + dy * dy > SIZE * SIZE / 4;
                out.extend_from_slice(&if hidden { [70, 70, 80] } else { [r, g, b] });
            }
        }
        std::fs::write(path, out).unwrap();
    }
}

impl Dimensions for Frame {
    fn bounding_box(&self) -> Rectangle {
        Rectangle::new(Point::zero(), Size::new(SIZE as u32, SIZE as u32))
    }
}

impl DrawTarget for Frame {
    type Color = HI8;
    type Error = core::convert::Infallible;

    fn draw_iter<I: IntoIterator<Item = Pixel<HI8>>>(&mut self, pixels: I) -> Result<(), Self::Error> {
        for Pixel(p, c) in pixels {
            let (dx, dy) = (p.x - SIZE / 2, p.y - SIZE / 2);
            if dx * dx + dy * dy > SAFE_R * SAFE_R {
                self.outside.get_or_insert(p);
            }
            if (0..SIZE).contains(&p.x) && (0..SIZE).contains(&p.y) {
                self.px[(p.y * SIZE + p.x) as usize] = c.intensity();
            }
        }
        Ok(())
    }
}

fn draw(o: &Opts, m: &Status) -> Frame {
    let mut f = Frame { px: vec![0; (SIZE * SIZE) as usize], outside: None };
    draw_menu(&mut f, o, m, SIZE / 2, SIZE / 2, 10).unwrap();
    f
}

#[test]
fn panel_stays_inside_the_round_screen() {
    let mut bad = Vec::new();
    let m = Status { keys: 0xFF_FFFF, latched: 0xFF_FFFF };
    for page in Page::iter().filter(|p| *p != Page::Help) {
        let name: &str = page.into();
        for turn in [0i32, -400, 400] {
            let mut o = Opts::default();
            o.tracker.page.value = page;
            o.cut.status.value = "midi 240.0 bpm".parse().unwrap();
            for opt in o.view_mut().options_mut() {
                for _ in 0..turn.abs() {
                    if turn > 0 { opt.tick_up() } else { opt.tick_down() }
                }
            }
            let n = o.view().options().len();
            for sel in core::iter::once(None).chain((0..n).map(Some)) {
                for modify in [false, true] {
                    o.tracker.selected = sel;
                    o.tracker.modify = modify;
                    if let Some(p) = draw(&o, &m).outside {
                        bad.push(format!("{name} turn {turn} sel {sel:?} edit {modify}: {p:?}"));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "outside the circle:\n{}", bad.join("\n"));
}

#[test]
fn panel_images() {
    let Ok(dir) = std::env::var("PANEL_OUT") else { return };
    // keys acting: G (1/16), upper C (reverse, latched)
    let m = Status { keys: 1 << 7 | 1 << 12, latched: 1 << 12 };
    for (i, page) in Page::iter().enumerate().filter(|(_, p)| *p != Page::Help) {
        let mut o = Opts::default();
        o.cut.status.value = "midi 120.0 bpm".parse().unwrap();
        o.tracker.page.value = page;
        o.tracker.selected = Some(1);
        o.tracker.modify = page != Page::Cut;
        let name: &str = page.into();
        draw(&o, &m).write_ppm(&std::path::Path::new(&dir).join(format!("{i:02}_{}.ppm", name.to_lowercase())));
    }
}
