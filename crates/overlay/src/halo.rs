//! Whisper-thin, softly diffused per-monitor screen edge glow rendered across four
//! non-overlapping layered edge strips (`WDA_EXCLUDEFROMCAPTURE`, click-through, no-activate).
//!
//! - `Glow::Rose` (Active): iridescent chromatic light (`0xF4B8D4` pale rose, `0xA6E6FF` ice cyan,
//!   `0xF2ECFF` pearl) flowing smoothly along the screen perimeter.
//! - `Glow::Orange` (Paused/Waiting): smooth warm pastel-orange diffused glow (`0xF6C18B` / `0xFCE2B8`).
//! - `Glow::Off`: all strips hidden and timer killed (0% CPU).

use std::f32::consts::{FRAC_PI_2, TAU};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use opal_core::Glow;
use windows::Win32::Foundation::RECT;
use windows::Win32::UI::WindowsAndMessaging::{KillTimer, SetTimer, WM_APP, WM_QUIT, WM_TIMER};

use crate::layered::{self, Surface, WM_OPAL_REBUILD};
use crate::{OPAL_ACTIVE_PALETTE, OPAL_ORANGE_PALETTE, ease_out_cubic, sample_palette};

const WM_GLOW: u32 = WM_APP + 0x51;
const FADE_MS: f32 = 240.0;
const FADE_TICK_MS: u32 = 16;
const DRIFT_TICK_MS: u32 = 33;
/// Full chromatic perimeter drift cycle duration in seconds.
const DRIFT_CYCLE_SECS: f32 = 12.0;
/// Number of chromatic waves distributed smoothly around the full monitor perimeter.
const PERIMETER_WAVES: f32 = 2.0;
const COLOR_LUT_LEN: usize = 512;

/// Glow depth at 100% DPI scaling.
pub const DEPTH_DIP: f32 = 46.0;
/// Whisper-thin chromatic rim right along the outer screen edge.
pub const RIM_PEAK: f32 = 0.52;
/// Airy, softly diffused inward light bloom.
pub const BLOOM_PEAK: f32 = 0.32;
/// Peak opacity at the outermost pixel (`RIM_PEAK + BLOOM_PEAK`).
pub const PEAK: f32 = RIM_PEAK + BLOOM_PEAK;

pub struct Halo {
    thread_id: u32,
    target: Arc<Mutex<Glow>>,
    handle: Option<JoinHandle<()>>,
}

impl Halo {
    pub fn spawn() -> anyhow::Result<Self> {
        let target = Arc::new(Mutex::new(Glow::Off));
        let t = target.clone();
        let (thread_id, handle) = layered::spawn_gui_thread("opal-halo", move || run(t))?;
        Ok(Self { thread_id, target, handle: Some(handle) })
    }

    /// Fade to a glow state. Cheap; safe to call on every state transition.
    pub fn set(&self, glow: Glow) {
        *self.target.lock().unwrap_or_else(|e| e.into_inner()) = glow;
        layered::post(self.thread_id, WM_GLOW);
    }
}

impl Drop for Halo {
    fn drop(&mut self) {
        layered::post(self.thread_id, WM_QUIT);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Softly diffused edge falloff from distance `d` (in physical pixels) to the nearest screen edge.
fn glow_alpha_dist(d: f32, depth: f32) -> f32 {
    if depth <= 0.0 || d < 0.0 || d >= depth {
        return 0.0;
    }
    let inv = 1.0 - d / depth;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    let inv6 = inv3 * inv3;
    RIM_PEAK * inv6 + BLOOM_PEAK * inv3
}

/// Glow opacity at a pixel from its distance to the nearest screen edge.
/// Corners meet in a miter at the same intensity as straight edges, avoiding bright corner hotspots.
pub fn glow_alpha(x: i32, y: i32, w: i32, h: i32, depth: f32) -> f32 {
    if w <= 0 || h <= 0 || x < 0 || y < 0 || x >= w || y >= h {
        return 0.0;
    }
    let d = x.min(w - 1 - x).min(y).min(h - 1 - y) as f32;
    glow_alpha_dist(d, depth)
}

/// Smooth cyclic blend of the Opal V4 active iridescent palette (`p` wraps cleanly in `0..1`).
pub fn palette_at(p: f32) -> u32 {
    sample_palette(&OPAL_ACTIVE_PALETTE, p)
}

/// Smooth cyclic blend of the Opal V4 warm pastel-orange paused palette (`p` wraps cleanly in `0..1`).
pub fn orange_at(p: f32) -> u32 {
    sample_palette(&OPAL_ORANGE_PALETTE, p)
}

/// `C^1`-continuous perimeter coordinate in `[0.0, 1.0)` for edge pixel `(x, y)` inside `w x h`.
/// Flows at uniform speed along all four straight sides and curves smoothly across all four corners.
pub fn perimeter_t(x: i32, y: i32, w: i32, h: i32, band: i32) -> f32 {
    if w <= 0 || h <= 0 {
        return 0.0;
    }
    let wf = w as f32;
    let hf = h as f32;
    let perim = 2.0 * (wf + hf);
    let b = band.min(w / 2).min(h / 2).max(1) as f32;
    let fx = x as f32 + 0.5;
    let fy = y as f32 + 0.5;

    let s = if fy < b {
        if fx < b {
            let u = (b - fy).atan2(b - fx) / FRAC_PI_2;
            (perim - b) + 2.0 * b * u
        } else if fx > wf - b {
            let u = (fx - (wf - b)).atan2(b - fy) / FRAC_PI_2;
            (wf - b) + 2.0 * b * u
        } else {
            fx
        }
    } else if fy > hf - b {
        if fx > wf - b {
            let u = (fy - (hf - b)).atan2(fx - (wf - b)) / FRAC_PI_2;
            (wf + hf - b) + 2.0 * b * u
        } else if fx < b {
            let u = (b - fx).atan2(fy - (hf - b)) / FRAC_PI_2;
            (2.0 * wf + hf - b) + 2.0 * b * u
        } else {
            wf + hf + (wf - fx)
        }
    } else if fx > wf - b {
        wf + fy
    } else if fx < b {
        2.0 * wf + hf + (hf - fy)
    } else {
        let a = (fy - hf * 0.5).atan2(fx - wf * 0.5);
        return (a / TAU + 0.5).rem_euclid(1.0);
    };

    (s / perim).rem_euclid(1.0)
}

/// Chromatic color at monitor pixel `(x, y)` for `glow` at drift phase `phase` (`0..1`).
pub fn color_at(glow: Glow, x: i32, y: i32, w: i32, h: i32, band: i32, phase: f32) -> u32 {
    let p = perimeter_t(x, y, w, h, band) * PERIMETER_WAVES;
    match glow {
        Glow::Rose => palette_at(p + phase),
        Glow::Orange => orange_at(p + phase * 0.6),
        Glow::Off => 0,
    }
}

/// One non-overlapping edge strip rect in monitor-local coordinates `(ox, oy, sw, sh)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StripRect {
    pub ox: i32,
    pub oy: i32,
    pub sw: i32,
    pub sh: i32,
}

/// Partition the `band`-pixel perimeter of a `w x h` monitor into up to four disjoint strips.
pub(crate) fn strip_rects(w: i32, h: i32, band: i32) -> Vec<StripRect> {
    if w <= 0 || h <= 0 || band <= 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(4);
    let top_h = band.min(h);
    out.push(StripRect { ox: 0, oy: 0, sw: w, sh: top_h });

    let bot_h = band.min(h - top_h);
    if bot_h > 0 {
        out.push(StripRect { ox: 0, oy: h - bot_h, sw: w, sh: bot_h });
    }

    let mid_h = h - top_h - bot_h;
    if mid_h > 0 {
        let left_w = band.min(w);
        out.push(StripRect { ox: 0, oy: top_h, sw: left_w, sh: mid_h });
        let right_w = band.min(w - left_w);
        if right_w > 0 {
            out.push(StripRect { ox: w - right_w, oy: top_h, sw: right_w, sh: mid_h });
        }
    }
    out
}

#[inline]
fn premultiply_u8(rgb: u32, alpha_u8: u8) -> u32 {
    let a = alpha_u8 as u32;
    let r = (((rgb >> 16) & 0xFF) * a + 127) / 255;
    let g = (((rgb >> 8) & 0xFF) * a + 127) / 255;
    let b = ((rgb & 0xFF) * a + 127) / 255;
    (a << 24) | (r << 16) | (g << 8) | b
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StripPixel {
    lut_idx: u16,
    alpha_u8: u8,
}

fn precompute_strip_pixels(w: i32, h: i32, band: i32, alpha_u8_lut: &[u8], sr: StripRect) -> Vec<StripPixel> {
    let lut_scale = COLOR_LUT_LEN as f32;
    let lut_mask = COLOR_LUT_LEN - 1;
    let mut out = Vec::with_capacity((sr.sw * sr.sh) as usize);
    for ly in 0..sr.sh {
        let y = sr.oy + ly;
        let dy = y.min(h - 1 - y);
        for lx in 0..sr.sw {
            let x = sr.ox + lx;
            let d = x.min(w - 1 - x).min(dy);
            let alpha_u8 = alpha_u8_lut.get(d as usize).copied().unwrap_or(0);
            let lut_idx = if alpha_u8 == 0 {
                0
            } else {
                (((perimeter_t(x, y, w, h, band) * lut_scale) as usize) & lut_mask) as u16
            };
            out.push(StripPixel { lut_idx, alpha_u8 });
        }
    }
    out
}

fn render_strip(dst: &mut [u32], map: &[StripPixel], color_lut: &[u32; COLOR_LUT_LEN]) {
    const LUT_MASK: usize = COLOR_LUT_LEN - 1;
    for (px, &cell) in dst.iter_mut().zip(map.iter()) {
        *px = if cell.alpha_u8 == 0 {
            0
        } else {
            premultiply_u8(color_lut[(cell.lut_idx as usize) & LUT_MASK], cell.alpha_u8)
        };
    }
}

fn should_skip_redundant_glow(glow: Glow, rendered: Glow, to: f32, opacity: f32) -> bool {
    glow != Glow::Off && glow == rendered && to >= 1.0 && opacity >= 1.0
}

struct EdgeStrip {
    surface: Surface,
    pixels: Vec<StripPixel>,
}

struct MonitorHalo {
    strips: Vec<EdgeStrip>,
}

impl MonitorHalo {
    fn new(rect: RECT, scale: f32) -> Option<Self> {
        let w = rect.right - rect.left;
        let h = rect.bottom - rect.top;
        if w <= 0 || h <= 0 {
            return None;
        }
        let depth = (DEPTH_DIP * scale).max(6.0);
        let band = (depth.ceil() as i32).min(w / 2).min(h / 2).max(1);
        let alpha_u8_lut: Vec<u8> = (0..band)
            .map(|d| (glow_alpha_dist(d as f32, depth).clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();

        let mut strips = Vec::with_capacity(4);
        for sr in strip_rects(w, h, band) {
            match Surface::new(rect.left + sr.ox, rect.top + sr.oy, sr.sw, sr.sh, true) {
                Ok(surface) => {
                    let pixels = precompute_strip_pixels(w, h, band, &alpha_u8_lut, sr);
                    strips.push(EdgeStrip { surface, pixels });
                }
                Err(e) => tracing::warn!("halo strip surface: {e:#}"),
            }
        }
        if strips.is_empty() {
            return None;
        }
        Some(Self { strips })
    }

    fn render(&mut self, color_lut: &[u32; COLOR_LUT_LEN]) {
        for strip in &mut self.strips {
            render_strip(strip.surface.pixels(), &strip.pixels, color_lut);
        }
    }

    fn present(&mut self, opacity: f32) {
        let alpha_u8 = (opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
        for strip in &mut self.strips {
            if alpha_u8 == 0 {
                strip.surface.hide();
            } else if let Err(e) = strip.surface.present(alpha_u8) {
                tracing::warn!("halo present: {e:#}");
            }
        }
    }

    fn hide(&mut self) {
        for strip in &mut self.strips {
            strip.surface.hide();
        }
    }
}

fn build_color_lut(glow: Glow, phase: f32) -> [u32; COLOR_LUT_LEN] {
    let mut lut = [0u32; COLOR_LUT_LEN];
    for (i, slot) in lut.iter_mut().enumerate() {
        let p = (i as f32 / COLOR_LUT_LEN as f32) * PERIMETER_WAVES;
        *slot = match glow {
            Glow::Rose => palette_at(p + phase),
            Glow::Orange => orange_at(p + phase * 0.6),
            Glow::Off => 0,
        };
    }
    lut
}

fn build() -> Vec<MonitorHalo> {
    layered::monitors()
        .into_iter()
        .filter_map(|(r, scale)| MonitorHalo::new(r, scale))
        .collect()
}

fn set_timer(timer: &mut usize, current_interval: &mut u32, interval_ms: u32) {
    if *timer != 0 && *current_interval == interval_ms {
        return;
    }
    unsafe {
        if *timer != 0 {
            let _ = KillTimer(None, *timer);
        }
        *timer = SetTimer(None, 0, interval_ms, None);
    }
    *current_interval = interval_ms;
}

fn stop_timer(timer: &mut usize, current_interval: &mut u32) {
    if *timer != 0 {
        unsafe {
            let _ = KillTimer(None, *timer);
        }
        *timer = 0;
        *current_interval = 0;
    }
}

fn run(target: Arc<Mutex<Glow>>) {
    let mut monitors = build();
    let mut rendered = Glow::Off;
    let (mut opacity, mut from, mut to) = (0.0f32, 0.0f32, 0.0f32);
    let mut fade_started = Instant::now();
    let drift_origin = Instant::now();
    let mut timer = 0usize;
    let mut timer_interval = 0u32;

    let current_phase = |origin: Instant| (origin.elapsed().as_secs_f32() / DRIFT_CYCLE_SECS).fract();

    let render_all = |monitors: &mut [MonitorHalo], glow: Glow, phase: f32| {
        let lut = build_color_lut(glow, phase);
        for m in monitors.iter_mut() {
            m.render(&lut);
        }
    };

    let present_all = |monitors: &mut [MonitorHalo], opacity: f32| {
        for m in monitors.iter_mut() {
            m.present(opacity);
        }
    };

    layered::pump(|msg| match msg.message {
        WM_GLOW => {
            layered::drain_thread_msg(WM_GLOW);
            let glow = *target.lock().unwrap_or_else(|e| e.into_inner());
            if glow == Glow::Off {
                if opacity <= 0.0 && to <= 0.0 {
                    rendered = Glow::Off;
                    for m in &mut monitors {
                        m.hide();
                    }
                    stop_timer(&mut timer, &mut timer_interval);
                    return;
                }
                to = 0.0;
            } else {
                if should_skip_redundant_glow(glow, rendered, to, opacity) {
                    return;
                }
                rendered = glow;
                to = 1.0;
            }
            from = opacity;
            fade_started = Instant::now();
            set_timer(&mut timer, &mut timer_interval, FADE_TICK_MS);
        }
        WM_TIMER => {
            let t = fade_started.elapsed().as_secs_f32() * 1000.0 / FADE_MS;
            opacity = if t >= 1.0 { to } else { from + (to - from) * ease_out_cubic(t) };

            if to <= 0.0 && t >= 1.0 {
                opacity = 0.0;
                rendered = Glow::Off;
                for m in &mut monitors {
                    m.hide();
                }
                stop_timer(&mut timer, &mut timer_interval);
                return;
            }

            if rendered != Glow::Off {
                render_all(&mut monitors, rendered, current_phase(drift_origin));
                present_all(&mut monitors, opacity);
            }

            // Once fade-in settles, drop to gentle 30 fps perimeter drift.
            if t >= 1.0 && to > 0.0 {
                set_timer(&mut timer, &mut timer_interval, DRIFT_TICK_MS);
            }
        }
        WM_OPAL_REBUILD => {
            layered::drain_thread_msg(WM_OPAL_REBUILD);
            monitors = build();
            if rendered != Glow::Off && opacity > 0.0 {
                render_all(&mut monitors, rendered, current_phase(drift_origin));
                present_all(&mut monitors, opacity);
            } else {
                for m in &mut monitors {
                    m.hide();
                }
                if to <= 0.0 {
                    stop_timer(&mut timer, &mut timer_interval);
                }
            }
        }
        _ => {}
    });

    stop_timer(&mut timer, &mut timer_interval);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OPAL_ICE_CYAN_RGB, OPAL_ORANGE_LIGHT_RGB, OPAL_ORANGE_RGB, OPAL_PEARL_RGB, OPAL_ROSE_RGB, premultiply};

    #[test]
    fn glow_profile_is_whisper_thin_and_mitered() {
        let (w, h, d) = (400, 300, DEPTH_DIP);
        // Peak at the outermost edge is soft, never a harsh solid neon bar.
        let a0 = glow_alpha(0, 150, w, h, d);
        assert!((a0 - PEAK).abs() < 1e-6);
        assert!(a0 <= 0.85, "the 0778038 glow boost still keeps the rim translucent");
        // Interior is completely transparent.
        assert_eq!(glow_alpha(200, 150, w, h, d), 0.0);
        // Monotonic inward decay, faster near the rim than a flat bar.
        let a4 = glow_alpha(4, 150, w, h, d);
        let a12 = glow_alpha(12, 150, w, h, d);
        assert!(a0 > a4 && a4 > a12 && a12 > 0.0);
        assert!(a12 < a0 * 0.3, "diffusion should melt softly inward: a0={a0}, a12={a12}");
        // Symmetric across opposite edges.
        assert_eq!(glow_alpha(3, 150, w, h, d), glow_alpha(w - 1 - 3, 150, w, h, d));
        assert_eq!(glow_alpha(150, 3, w, h, d), glow_alpha(150, h - 1 - 3, w, h, d));
        // Corners match straight edge intensity at the same depth (zero hotspot).
        assert_eq!(glow_alpha(0, 0, w, h, d), PEAK);
        assert_eq!(glow_alpha(10, 10, w, h, d), glow_alpha(10, 150, w, h, d));
    }

    #[test]
    fn iridescent_and_orange_palettes_flow_smoothly() {
        assert_eq!(palette_at(0.0), OPAL_ROSE_RGB);
        assert_eq!(palette_at(1.0 / 3.0), OPAL_ICE_CYAN_RGB);
        assert_eq!(palette_at(2.0 / 3.0 + 1e-6), OPAL_PEARL_RGB);
        assert_eq!(palette_at(1.0), OPAL_ROSE_RGB);

        assert_eq!(orange_at(0.0), OPAL_ORANGE_RGB);
        assert_eq!(orange_at(0.5), OPAL_ORANGE_LIGHT_RGB);
        assert_eq!(orange_at(1.0), OPAL_ORANGE_RGB);

        // Phase drift smoothly shifts chromatic edge color along the perimeter.
        let c0 = color_at(Glow::Rose, 100, 0, 1920, 1080, 26, 0.0);
        let c1 = color_at(Glow::Rose, 100, 0, 1920, 1080, 26, 0.25);
        assert_ne!(c0, c1);
        let o0 = color_at(Glow::Orange, 100, 0, 1920, 1080, 26, 0.0);
        let o1 = color_at(Glow::Orange, 100, 0, 1920, 1080, 26, 0.5);
        assert_ne!(o0, o1);
        assert_eq!(color_at(Glow::Off, 0, 0, 100, 100, 26, 0.0), 0);
    }

    #[test]
    fn perimeter_t_is_continuous_across_corners() {
        let (w, h, b) = (1920, 1080, 26);
        // Just left vs just right of top-left corner junction x = b.
        let t_corner = perimeter_t(b - 1, 5, w, h, b);
        let t_straight = perimeter_t(b, 5, w, h, b);
        assert!((t_corner - t_straight).abs() < 0.005, "top-left seam: {t_corner} vs {t_straight}");

        // Top-right corner junction x = w - b.
        let t_tr_straight = perimeter_t(w - b - 1, 5, w, h, b);
        let t_tr_corner = perimeter_t(w - b, 5, w, h, b);
        assert!((t_tr_straight - t_tr_corner).abs() < 0.005, "top-right seam: {t_tr_straight} vs {t_tr_corner}");
    }

    #[test]
    fn edge_strips_cover_perimeter_without_overlap() {
        let (w, h, band) = (200, 120, 26);
        let strips = strip_rects(w, h, band);
        assert_eq!(strips.len(), 4);

        let mut covered = vec![0u8; (w * h) as usize];
        for s in &strips {
            assert!(s.sw > 0 && s.sh > 0);
            for y in s.oy..(s.oy + s.sh) {
                for x in s.ox..(s.ox + s.sw) {
                    covered[(y * w + x) as usize] += 1;
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                let d = x.min(w - 1 - x).min(y).min(h - 1 - y);
                let expected = u8::from(d < band);
                assert_eq!(covered[(y * w + x) as usize], expected, "pixel ({x},{y}) d={d}");
            }
        }

        // Tiny monitor rect still produces disjoint valid strips.
        let tiny = strip_rects(20, 10, 26);
        assert!(!tiny.is_empty());
        assert!(tiny.iter().all(|s| s.sw > 0 && s.sh > 0));
    }

    #[test]
    fn precomputed_strip_lut_matches_reference_render_bit_for_bit() {
        let (w, h, scale) = (320, 200, 1.5f32);
        let depth = (DEPTH_DIP * scale).max(6.0);
        let band = (depth.ceil() as i32).min(w / 2).min(h / 2).max(1);
        let alpha_u8_lut: Vec<u8> = (0..band)
            .map(|d| (glow_alpha_dist(d as f32, depth).clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let color_lut = build_color_lut(Glow::Rose, 0.37);
        let lut_scale = COLOR_LUT_LEN as f32;
        let lut_mask = COLOR_LUT_LEN - 1;

        for sr in strip_rects(w, h, band) {
            let pre = precompute_strip_pixels(w, h, band, &alpha_u8_lut, sr);
            let mut fast = vec![0u32; (sr.sw * sr.sh) as usize];
            render_strip(&mut fast, &pre, &color_lut);

            for ly in 0..sr.sh {
                let y = sr.oy + ly;
                for lx in 0..sr.sw {
                    let x = sr.ox + lx;
                    let alpha = glow_alpha(x, y, w, h, depth);
                    let expected = if alpha <= 0.0 {
                        0
                    } else {
                        let idx = ((perimeter_t(x, y, w, h, band) * lut_scale) as usize) & lut_mask;
                        premultiply(color_lut[idx], alpha)
                    };
                    assert_eq!(
                        fast[(ly * sr.sw + lx) as usize],
                        expected,
                        "mismatch at ({x}, {y}) in strip {sr:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn redundant_glow_short_circuits_only_when_settled_on_same_glow() {
        assert!(should_skip_redundant_glow(Glow::Rose, Glow::Rose, 1.0, 1.0));
        assert!(should_skip_redundant_glow(Glow::Orange, Glow::Orange, 1.0, 1.0));
        assert!(!should_skip_redundant_glow(Glow::Rose, Glow::Orange, 1.0, 1.0));
        assert!(!should_skip_redundant_glow(Glow::Rose, Glow::Rose, 1.0, 0.5));
        assert!(!should_skip_redundant_glow(Glow::Rose, Glow::Rose, 0.0, 1.0));
        assert!(!should_skip_redundant_glow(Glow::Off, Glow::Off, 1.0, 1.0));
    }
}
