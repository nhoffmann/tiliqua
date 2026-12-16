//! Menu colours (MISC `theme`), from TQ-Jimbo (`tq_jimbo/fw/src/theme.rs`).
//!
//! The menu is drawn in one hue with intensities 0..15 (`HI8`); the palette maps
//! each intensity to RGB. `normal` is the upstream linear palette (blue at the menu
//! hue). `contrast` is the same for every hue: black, a grey ramp for unlit /
//! inactive parts, white for text (intensity 8..11) and amber for the selection
//! and lit LEDs (12..15). The display's persistence fades pixels down through the
//! intensities, so the ramp stays monotonic in brightness.
//!
//! Intensity levels the panel uses (panel.rs): 3 unlit light, 5 tracks, 6 frames,
//! 9 text, 11 bright text, 15 selected / lit.

use tiliqua_hal::dma_framebuffer::DMAFramebuffer;
use tiliqua_lib::palette::{ColorPalette, PX_HUE_MAX, PX_INTENSITY_MAX};

use crate::options::Theme;

pub const CONTRAST: [(u8, u8, u8); PX_INTENSITY_MAX] = [
    (0, 0, 0),
    (30, 30, 30), (50, 50, 50), (72, 72, 72), (96, 96, 96),
    (122, 122, 122), (150, 150, 150), (178, 178, 178),
    (205, 205, 205), (228, 228, 228), (244, 244, 244), (255, 255, 255),
    (255, 214, 110), (255, 200, 70), (255, 188, 30), (255, 176, 0),
];

/// Write the theme's palette to the display.
pub fn apply(theme: Theme, video: &mut impl DMAFramebuffer) {
    match theme {
        Theme::Normal => ColorPalette::Linear.write_to_hardware(video),
        Theme::Contrast => {
            for (i, &(r, g, b)) in CONTRAST.iter().enumerate() {
                for h in 0..PX_HUE_MAX {
                    video.set_palette_rgb(i as u8, h as u8, r, g, b);
                }
            }
        }
    }
}
