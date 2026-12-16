//! Menu geometry: the Tiliqua screen is round, so everything the panel draws has
//! to stay inside the visible circle. Every page is drawn into a 720x720 frame with
//! each option selected, browsing and editing.
//!
//! `PANEL_OUT=<dir> cargo test panel` also writes the frames as PPM images.

use opts::Options;
use strum::IntoEnumIterator;
use tiliqua_hal::embedded_graphics::{prelude::*, primitives::Rectangle};
use tiliqua_lib::{color::HI8, draw};

use crate::options::{Opts, Page};
use crate::panel::{self, *};

const SIZE: i32 = 720;
const HUE: u8 = 10;
/// Visible radius 360, minus a margin for the bezel.
const SAFE_R: i32 = 348;

struct Frame {
    px: Vec<u8>,
    /// Lit pixels outside the safe circle (first one, count).
    outside: Option<(Point, usize)>,
}

impl Frame {
    fn new() -> Self {
        Frame { px: vec![0; (SIZE * SIZE) as usize], outside: None }
    }

    fn write_ppm(&self, path: &std::path::Path) {
        let mut out = format!("P6\n{SIZE} {SIZE}\n255\n").into_bytes();
        for y in 0..SIZE {
            for x in 0..SIZE {
                let v = self.px[(y * SIZE + x) as usize] * 17;
                let (dx, dy) = (x - SIZE / 2, y - SIZE / 2);
                let hidden = dx * dx + dy * dy > (SIZE / 2) * (SIZE / 2);
                out.extend_from_slice(&if hidden { [90, v / 2, v / 2] } else { [v, v, v] });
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
                let n = self.outside.map_or((p, 0), |o| o);
                self.outside = Some((n.0, n.1 + 1));
            }
            if (0..SIZE).contains(&p.x) && (0..SIZE).contains(&p.y) {
                self.px[(p.y * SIZE + p.x) as usize] = c.intensity();
            }
        }
        Ok(())
    }
}

/// As in `main.rs` (menu shown, not the HELP page).
fn draw_page(opts: &Opts, status: &str, name: &str, assign: bool) -> Frame {
    let mut f = Frame::new();
    let (cx, cy) = (SIZE / 2, SIZE / 2);
    let page = opts.tracker.page.value;
    panel::draw_patch(&mut f, status, name, cx, cy + Y_PATCH, HUE).unwrap();
    panel::draw_sections(&mut f, opts, cx, cy + Y_SECTIONS, HUE).unwrap();
    if is_panel_page(page) {
        panel::draw_panel(&mut f, opts, cx, cy + Y_PANEL, PANEL_W, assign, HUE).unwrap();
    } else {
        assert!(is_row_page(page));
        panel::draw_rows(&mut f, opts, cx, cy + Y_ROWS, HUE).unwrap();
    }
    if page == Page::Env {
        draw::draw_adsr(&mut f, (cx - 125) as u32, (cy + Y_GRAPH) as u32, 250, 80,
                        opts.adsr.attack.value, opts.adsr.decay.value, opts.adsr.sustain.value,
                        opts.adsr.release.value, HUE, None).unwrap();
    }
    if page == Page::Dco {
        draw::draw_waveform_preview(&mut f, (cx - 125) as u32, (cy + Y_GRAPH) as u32, 250, 80, HUE,
                                    &[12000i16; 64]).unwrap();
    }
    f
}

#[test]
fn panel_stays_inside_the_round_screen() {
    let out = std::env::var("PANEL_OUT").ok().map(std::path::PathBuf::from);
    let mut bad = Vec::new();
    for page in Page::iter().filter(|p| *p != Page::Help) {
        let pname: &str = page.into();
        let mut opts = Opts::default();
        opts.tracker.page.value = page;
        let n = opts.view().options().len();
        for sel in core::iter::once(None).chain((0..n).map(Some)) {
            for modify in [false, true] {
                opts.tracker.selected = sel;
                opts.tracker.modify = modify;
                for assign in [false, page == Page::Perf] {
                    // longest LIB name libbank.rs allows, longest USER status
                    for (status, name) in [("LIB A11*", "WWWWWWWWWWWWWWWWWWWWWWW"),
                                           ("write A3?", "")] {
                        let f = draw_page(&opts, status, name, assign);
                        if let Some((p, count)) = f.outside {
                            bad.push(format!("{pname} sel {sel:?} edit {modify}: {count} px, first {p:?}"));
                        }
                        if let (Some(dir), true) = (&out, modify && !name.is_empty()) {
                            let s = sel.map_or("page".into(), |i| i.to_string());
                            f.write_ppm(&dir.join(format!("{pname}_{s}.ppm")));
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "outside the circle:\n{}", bad.join("\n"));
}
