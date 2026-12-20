//! Native visual layer. No WebView: per-pixel-alpha layered windows that are click-through,
//! never take focus, and are invisible to every screen capture (ours included).

pub mod halo;
pub mod hotkey;
pub mod layered;
pub mod ripple;

pub use halo::Halo;
pub use hotkey::{HotkeyConfig, HotkeyEvent, HotkeyListener};
pub use ripple::{PrismCursor, Ripple};

use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE};

/// Opal V4 iridescent active palette: soft pale rose, ice cyan, pearl.
pub const OPAL_ROSE_RGB: u32 = 0xF4B8D4;
pub const OPAL_ICE_CYAN_RGB: u32 = 0xA6E6FF;
pub const OPAL_PEARL_RGB: u32 = 0xF2ECFF;
pub const OPAL_ACTIVE_PALETTE: [u32; 3] = [OPAL_ROSE_RGB, OPAL_ICE_CYAN_RGB, OPAL_PEARL_RGB];

/// Opal V4 warm pastel-orange palette for paused/waiting states.
pub const OPAL_ORANGE_RGB: u32 = 0xF6C18B;
pub const OPAL_ORANGE_LIGHT_RGB: u32 = 0xFCE2B8;
pub const OPAL_ORANGE_PALETTE: [u32; 2] = [OPAL_ORANGE_RGB, OPAL_ORANGE_LIGHT_RGB];

/// Hide any window (e.g. the Tauri command bar) from screenshots, screen sharing and our own BitBlt.
pub fn exclude_from_capture(hwnd: HWND) -> anyhow::Result<()> {
    unsafe { SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)? };
    Ok(())
}

/// Premultiplied BGRA pixel for `UpdateLayeredWindow`.
pub fn premultiply(rgb: u32, alpha: f32) -> u32 {
    let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u32;
    let ch = |shift: u32| (((rgb >> shift) & 0xFF) * a + 127) / 255;
    (a << 24) | (ch(16) << 16) | (ch(8) << 8) | ch(0)
}

/// Smooth cyclic RGB blend across `palette`; `p` wraps seamlessly in `0..1`.
pub(crate) fn sample_palette(palette: &[u32], p: f32) -> u32 {
    debug_assert!(!palette.is_empty());
    if palette.len() == 1 {
        return palette[0];
    }
    let f = p.rem_euclid(1.0) * palette.len() as f32;
    let i = (f.floor() as usize) % palette.len();
    let t = f.fract();
    let t = t * t * (3.0 - 2.0 * t); // smoothstep: no visible seams between hues
    let (a, b) = (palette[i], palette[(i + 1) % palette.len()]);
    let mix = |sh: u32| {
        let (x, y) = (((a >> sh) & 0xFF) as f32, ((b >> sh) & 0xFF) as f32);
        ((x + (y - x) * t).round() as u32) << sh
    };
    mix(16) | mix(8) | mix(0)
}

/// Porter-Duff `over` composite of straight `src_rgb` at `src_alpha` onto premultiplied `[r, g, b, a]` in `0..=1`.
pub(crate) fn blend_over(dst: [f32; 4], src_rgb: u32, src_alpha: f32) -> [f32; 4] {
    let sa = src_alpha.clamp(0.0, 1.0);
    if sa <= 0.0 {
        return dst;
    }
    let sr = ((src_rgb >> 16) & 0xFF) as f32 / 255.0;
    let sg = ((src_rgb >> 8) & 0xFF) as f32 / 255.0;
    let sb = (src_rgb & 0xFF) as f32 / 255.0;
    let inv = 1.0 - sa;
    [
        sr * sa + dst[0] * inv,
        sg * sa + dst[1] * inv,
        sb * sa + dst[2] * inv,
        sa + dst[3] * inv,
    ]
}

/// Pack premultiplied linear `[r, g, b, a]` (each in `0..=1`, with `r, g, b <= a`) into BGRA `u32`.
pub(crate) fn pack_premultiplied(rgba: [f32; 4]) -> u32 {
    let a = (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u32;
    let r = (rgba[0].clamp(0.0, 1.0) * 255.0).round().min(a as f32) as u32;
    let g = (rgba[1].clamp(0.0, 1.0) * 255.0).round().min(a as f32) as u32;
    let b = (rgba[2].clamp(0.0, 1.0) * 255.0).round().min(a as f32) as u32;
    (a << 24) | (r << 16) | (g << 8) | b
}

pub(crate) fn ease_out_cubic(t: f32) -> f32 {
    1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3)
}

pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premultiplied_pixels() {
        assert_eq!(premultiply(OPAL_ROSE_RGB, 1.0), 0xFFF4B8D4);
        assert_eq!(premultiply(OPAL_ROSE_RGB, 0.0), 0);
        let half = premultiply(0xFFFFFF, 0.5);
        assert_eq!(half >> 24, 128);
        assert_eq!(half & 0xFF, 128);
    }

    #[test]
    fn palette_wraps_cleanly() {
        assert_eq!(sample_palette(&OPAL_ACTIVE_PALETTE, 0.0), OPAL_ROSE_RGB);
        assert_eq!(sample_palette(&OPAL_ACTIVE_PALETTE, 1.0 / 3.0), OPAL_ICE_CYAN_RGB);
        assert_eq!(sample_palette(&OPAL_ACTIVE_PALETTE, 2.0 / 3.0 + 1e-6), OPAL_PEARL_RGB);
        assert_eq!(sample_palette(&OPAL_ACTIVE_PALETTE, 1.0), OPAL_ROSE_RGB);
        assert_eq!(sample_palette(&OPAL_ORANGE_PALETTE, 0.0), OPAL_ORANGE_RGB);
        assert_eq!(sample_palette(&OPAL_ORANGE_PALETTE, 0.5), OPAL_ORANGE_LIGHT_RGB);
        assert_eq!(sample_palette(&OPAL_ORANGE_PALETTE, 1.0), OPAL_ORANGE_RGB);
    }

    #[test]
    fn porter_duff_over_clamps_premultiplied() {
        let base = blend_over([0.0; 4], 0x000000, 0.5);
        let top = blend_over(base, 0xFFFFFF, 0.5);
        let packed = pack_premultiplied(top);
        let a = packed >> 24;
        let r = (packed >> 16) & 0xFF;
        assert_eq!(a, 191); // 0.75 * 255 = 191.25
        assert_eq!(r, 128); // 0.50 * 255 = 127.5
        assert!(r <= a);
    }
}
