//! Native click feedback (`Ripple`) and stemless frosted-glass dart cursor (`PrismCursor`).
//! Both render onto click-through, no-activate, `WDA_EXCLUDEFROMCAPTURE` layered windows and
//! consume 0% CPU when idle or hidden.

use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::thread::JoinHandle;
use std::time::Instant;

use opal_core::Glow;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateCursor, DestroyCursor, KillTimer, OCR_APPSTARTING, OCR_CROSS, OCR_HAND, OCR_IBEAM,
    OCR_NO, OCR_NORMAL, OCR_SIZEALL, OCR_SIZENESW, OCR_SIZENS, OCR_SIZENWSE, OCR_SIZEWE, OCR_UP,
    OCR_WAIT, SPI_SETCURSORS, SYSTEM_CURSOR_ID, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
    SetSystemCursor, SetTimer, SystemParametersInfoW, WM_APP, WM_QUIT, WM_TIMER,
};

use crate::layered::{self, Surface, WM_OPAL_REBUILD};
use crate::{
    OPAL_ACTIVE_PALETTE, OPAL_ORANGE_PALETTE, blend_over, ease_out_cubic, pack_premultiplied, premultiply,
    sample_palette, smoothstep,
};

const WM_PLAY: u32 = WM_APP + 0x52;
const WM_CURSOR_SYNC: u32 = WM_APP + 0x53;

// --- Ripple visual parameters (Opal V4) ---
const DURATION_MS: f32 = 420.0;
const SIZE_DIP: f32 = 72.0;
/// Peak opacity of the primary airy click wave (~0.28–0.35 range).
pub const RIPPLE_PEAK_ALPHA: f32 = 0.31;
/// Compact radius range in DIP (~10–28 px at 100% DPI).
pub const RIPPLE_MIN_RADIUS_DIP: f32 = 10.0;
pub const RIPPLE_MAX_RADIUS_DIP: f32 = 28.0;

struct WaveSpec {
    delay: f32,
    peak: f32,
    r_from: f32,
    r_to: f32,
    sigma_from: f32,
    sigma_to: f32,
    wobble_amp: f32,
}

const WAVES: [WaveSpec; 2] = [
    WaveSpec {
        delay: 0.0,
        peak: RIPPLE_PEAK_ALPHA,
        r_from: RIPPLE_MIN_RADIUS_DIP,
        r_to: RIPPLE_MAX_RADIUS_DIP - 0.5,
        sigma_from: 1.35,
        sigma_to: 2.15,
        wobble_amp: 1.10,
    },
    WaveSpec {
        delay: 0.16,
        peak: 0.15,
        r_from: 8.5,
        r_to: 23.5,
        sigma_from: 1.15,
        sigma_to: 1.95,
        wobble_amp: 0.85,
    },
];

pub struct Ripple {
    thread_id: u32,
    pending: Arc<Mutex<Option<(i32, i32, Glow)>>>,
    handle: Option<JoinHandle<()>>,
}

impl Ripple {
    pub fn spawn() -> anyhow::Result<Self> {
        let pending = Arc::new(Mutex::new(None));
        let p = pending.clone();
        let (thread_id, handle) = layered::spawn_gui_thread("opal-ripple", move || run_ripple(p))?;
        Ok(Self { thread_id, pending, handle: Some(handle) })
    }

    /// Flash a faint, airy, subtly undulating click wave at physical screen coordinates `(x, y)`.
    /// `Glow::Off` is a no-op.
    pub fn flash(&self, x: i32, y: i32, glow: Glow) {
        if glow == Glow::Off {
            return;
        }
        *self.pending.lock().unwrap_or_else(|e| e.into_inner()) = Some((x, y, glow));
        layered::post(self.thread_id, WM_PLAY);
    }

    /// Convenience alias for `flash(x, y, Glow::Rose)`.
    pub fn play(&self, x: i32, y: i32) {
        self.flash(x, y, Glow::Rose);
    }
}

impl Drop for Ripple {
    fn drop(&mut self) {
        layered::post(self.thread_id, WM_QUIT);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Delicate undulating wave opacity at polar coordinates `(d, theta)` and normalized time `t` in `0..=1`.
pub fn wave_alpha(d: f32, theta: f32, t: f32, scale: f32) -> f32 {
    if !(0.0..1.0).contains(&t) || scale <= 0.0 {
        return 0.0;
    }
    let shimmer = 0.84 + 0.16 * (2.0 * theta + t * 2.4).cos();
    let alpha = WAVES
        .iter()
        .filter(|w| t >= w.delay)
        .map(|w| {
            let local = ((t - w.delay) / (1.0 - w.delay)).clamp(0.0, 1.0);
            let eased = ease_out_cubic(local);
            let base_r = w.r_from + (w.r_to - w.r_from) * eased;
            let growth = 0.35 + 0.65 * eased;
            let wobble = (0.65 * (3.0 * theta + local * 1.4).sin() + 0.35 * (5.0 * theta - local * 2.1).cos())
                * w.wobble_amp
                * growth;
            let radius = (base_r + wobble) * scale;
            let sigma = (w.sigma_from + (w.sigma_to - w.sigma_from) * local) * scale;
            let dist = (d - radius) / sigma;
            let ring = (-dist * dist).exp();
            w.peak * (1.0 - local).powi(2) * ring * shimmer
        })
        .fold(0.0f32, f32::max);
    if alpha < 0.002 { 0.0 } else { alpha }
}

/// Chromatic color around the click wave at angle `theta` and normalized time `t`.
pub fn wave_color(glow: Glow, theta: f32, t: f32) -> u32 {
    let p = theta / TAU + 0.5;
    match glow {
        Glow::Rose => sample_palette(&OPAL_ACTIVE_PALETTE, p + t * 0.25),
        Glow::Orange => sample_palette(&OPAL_ORANGE_PALETTE, p + t * 0.15),
        Glow::Off => 0,
    }
}

fn draw_ripple(s: &mut Surface, glow: Glow, t: f32, scale: f32) {
    let (w, c) = (s.w, s.w as f32 * 0.5);
    for (i, px) in s.pixels().iter_mut().enumerate() {
        let dx = (i as i32 % w) as f32 + 0.5 - c;
        let dy = (i as i32 / w) as f32 + 0.5 - c;
        let d = (dx * dx + dy * dy).sqrt();
        let theta = dy.atan2(dx);
        let a = wave_alpha(d, theta, t, scale);
        *px = if a > 0.0 { premultiply(wave_color(glow, theta, t), a) } else { 0 };
    }
}

fn run_ripple(pending: Arc<Mutex<Option<(i32, i32, Glow)>>>) {
    let mut surface: Option<Surface> = None;
    let mut scale = 1.0f32;
    let mut active_glow = Glow::Rose;
    let mut started = Instant::now();
    let mut timer = 0usize;

    layered::pump(|msg| match msg.message {
        WM_PLAY => {
            layered::drain_thread_msg(WM_PLAY);
            let Some((x, y, glow)) = pending.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                return;
            };
            active_glow = glow;
            scale = layered::scale_at(x, y);
            let size = (SIZE_DIP * scale).round() as i32;
            if surface.as_ref().is_none_or(|s| s.w != size) {
                surface = Surface::new(x - size / 2, y - size / 2, size, size, true)
                    .map_err(|e| tracing::warn!("ripple: {e:#}"))
                    .ok();
            }
            if let Some(s) = surface.as_mut() {
                s.move_to(x - size / 2, y - size / 2);
                draw_ripple(s, active_glow, 0.0, scale);
                let _ = s.present(255);
                started = Instant::now();
                if timer == 0 {
                    timer = unsafe { SetTimer(None, 0, 15, None) };
                }
            } else if timer != 0 {
                unsafe {
                    let _ = KillTimer(None, timer);
                }
                timer = 0;
            }
        }
        WM_TIMER => {
            let t = started.elapsed().as_secs_f32() * 1000.0 / DURATION_MS;
            let Some(s) = surface.as_mut() else {
                if timer != 0 {
                    unsafe {
                        let _ = KillTimer(None, timer);
                    }
                    timer = 0;
                }
                return;
            };
            if t >= 1.0 {
                s.hide();
                unsafe {
                    let _ = KillTimer(None, timer);
                }
                timer = 0;
                return;
            }
            draw_ripple(s, active_glow, t, scale);
            let _ = s.present(255);
        }
        _ => {}
    });

    if timer != 0 {
        unsafe {
            let _ = KillTimer(None, timer);
        }
    }
}

// --- PrismCursor: ~20px stemless frosted-glass triangular dart cursor ---

/// Surface extent in DIP (20px dart + generous margin for AA and subtle contact shadow).
pub const CURSOR_CANVAS_DIP: f32 = 28.0;
/// Dart tip offset inside the surface in DIP so the sharp tip lands directly on `(x, y)`.
pub const CURSOR_HOTSPOT_DIP: f32 = 4.0;

/// Four vertices of the sleek stemless triangular dart in DIP, tip at `(0, 0)` (~19.2 DIP length).
const DART_VERTS: [(f32, f32); 4] = [
    (0.00, 0.00),   // sharp tip (hotspot)
    (1.44, 19.19),  // sleek left wing
    (5.49, 11.78),  // clean concave rear notch (no stem)
    (13.77, 13.44), // swept right wing
];

/// Unit axis pointing from the dart tip along its spine (`65 deg` from +x, `25 deg` off vertical).
const AXIS_X: f32 = 0.422_618_26;
const AXIS_Y: f32 = 0.906_307_8;

/// Exact 2D signed distance to the stemless triangular dart polygon in DIP coordinates.
/// Negative inside the dart, zero on the boundary (including tip `(0, 0)`), positive outside.
pub fn dart_sdf(px: f32, py: f32) -> f32 {
    let mut d = (px - DART_VERTS[0].0).powi(2) + (py - DART_VERTS[0].1).powi(2);
    let mut s = 1.0f32;
    let n = DART_VERTS.len();
    for (i, &(bx, by)) in DART_VERTS.iter().enumerate() {
        let j = if i == 0 { n - 1 } else { i - 1 };
        let (ax, ay) = DART_VERTS[j];
        let (ex, ey) = (ax - bx, ay - by);
        let (wx, wy) = (px - bx, py - by);
        let denom = ex * ex + ey * ey;
        let t = ((wx * ex + wy * ey) / denom).clamp(0.0, 1.0);
        let (qx, qy) = (wx - ex * t, wy - ey * t);
        d = d.min(qx * qx + qy * qy);

        let c1 = py >= by;
        let c2 = py < ay;
        let c3 = ex * wy > ey * wx;
        if (c1 && c2 && c3) || (!c1 && !c2 && !c3) {
            s = -s;
        }
    }
    s * d.sqrt()
}

/// Render one premultiplied BGRA pixel of the frosted-glass dart cursor at DIP offset `(px, py)` from tip.
pub fn dart_pixel(px: f32, py: f32, scale: f32) -> u32 {
    let aa = (0.75 / scale.max(0.5)).clamp(0.30, 0.85);
    let sdf = dart_sdf(px, py);
    let mut acc = [0.0f32; 4];

    // 1. Subtle soft contact shadow for effortless readability on bright and dark windows alike.
    let s_shadow = dart_sdf(px - 0.55, py - 0.95);
    if s_shadow < 2.6 {
        let falloff = (-(s_shadow.max(0.0) / 1.15).powi(2)).exp();
        let shadow_alpha = 0.20 * falloff;
        acc = blend_over(acc, 0x0A0B12, shadow_alpha);
    }

    // 2. Translucent frosted glass interior with subtle folded-prism facet contrast.
    let inside_cov = smoothstep(aa, -aa, sdf);
    if inside_cov > 0.0 {
        let along = ((px * AXIS_X + py * AXIS_Y) / 19.2).clamp(0.0, 1.0);
        let side = px * (-AXIS_Y) + py * AXIS_X; // >0 left wing, <0 right wing
        let facet_t = smoothstep(-0.6, 0.6, side);

        // Cool frosted dark-glass base so the cursor stays translucent yet grounded on white pages.
        let base_alpha = (0.34 + 0.08 * facet_t) * inside_cov;
        acc = blend_over(acc, 0x1E2130, base_alpha);

        // Luminous pearl-frost top layer, brightest near the tip and right/upper crystal facet.
        let frost_alpha = (0.30 - 0.10 * along + 0.10 * (1.0 - facet_t)) * inside_cov;
        let frost_rgb = sample_palette(&OPAL_ACTIVE_PALETTE, 0.68 - along * 0.22);
        acc = blend_over(acc, frost_rgb, frost_alpha);
    }

    // 3. Whisper-thin iridescent chromatic edge sheen along the dart silhouette.
    let outer_mask = smoothstep(aa, -aa, sdf - 0.12);
    if outer_mask > 0.0 {
        let edge_dist = (sdf + 0.36).abs();
        let rim_cov = (1.0 - smoothstep(0.22, 0.68 + aa * 0.5, edge_dist)) * outer_mask;
        if rim_cov > 0.0 {
            let p = (py - 8.5).atan2(px - 5.5) / TAU + 0.5;
            let rim_rgb = sample_palette(&OPAL_ACTIVE_PALETTE, p);
            acc = blend_over(acc, rim_rgb, 0.88 * rim_cov);
        }
    }

    if acc[3] < 0.002 { 0 } else { pack_premultiplied(acc) }
}

fn draw_cursor(s: &mut Surface, scale: f32) {
    let w = s.w;
    let inv_scale = 1.0 / scale.max(0.5);
    for (i, px) in s.pixels().iter_mut().enumerate() {
        let px_dip = ((i as i32 % w) as f32 + 0.5) * inv_scale - CURSOR_HOTSPOT_DIP;
        let py_dip = ((i as i32 / w) as f32 + 0.5) * inv_scale - CURSOR_HOTSPOT_DIP;
        *px = dart_pixel(px_dip, py_dip, scale);
    }
}

#[derive(Clone, Copy)]
struct CursorState {
    x: i32,
    y: i32,
    visible: bool,
}

/// Click-through, capture-excluded (`WDA_EXCLUDEFROMCAPTURE`) frosted-glass triangular dart cursor.
pub struct PrismCursor {
    thread_id: u32,
    state: Arc<Mutex<CursorState>>,
    handle: Option<JoinHandle<()>>,
}

impl PrismCursor {
    pub fn spawn() -> anyhow::Result<Self> {
        let state = Arc::new(Mutex::new(CursorState { x: 0, y: 0, visible: false }));
        let st = state.clone();
        let (thread_id, handle) = layered::spawn_gui_thread("opal-cursor", move || run_cursor(st))?;
        Ok(Self { thread_id, state, handle: Some(handle) })
    }

    /// Position the sharp dart tip at physical screen coordinates `(x, y)`.
    pub fn move_to(&self, x: i32, y: i32) {
        let visible = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.x = x;
            st.y = y;
            st.visible
        };
        if visible {
            layered::post(self.thread_id, WM_CURSOR_SYNC);
        }
    }

    /// Show the prism cursor at its last `move_to` position.
    pub fn show(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).visible = true;
        layered::post(self.thread_id, WM_CURSOR_SYNC);
    }

    /// Hide the prism cursor and synchronously restore the Windows system cursor (0% CPU while hidden).
    pub fn hide(&self) {
        {
            let _guard = SYSTEM_CURSOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            self.state.lock().unwrap_or_else(|e| e.into_inner()).visible = false;
            if SYSTEM_CURSOR_HIDDEN.load(Ordering::Acquire) {
                restore_system_cursors_locked();
            }
        }
        layered::post(self.thread_id, WM_CURSOR_SYNC);
    }
}

impl Drop for PrismCursor {
    fn drop(&mut self) {
        self.hide();
        layered::post(self.thread_id, WM_QUIT);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Standard Windows cursor slots hidden while Opal's `PrismCursor` is visible on screen.
const SYSTEM_CURSORS: &[SYSTEM_CURSOR_ID] = &[
    OCR_NORMAL,
    OCR_IBEAM,
    OCR_WAIT,
    OCR_CROSS,
    OCR_UP,
    OCR_SIZENWSE,
    OCR_SIZENESW,
    OCR_SIZEWE,
    OCR_SIZENS,
    OCR_SIZEALL,
    OCR_NO,
    OCR_HAND,
    OCR_APPSTARTING,
];

static SYSTEM_CURSOR_LOCK: Mutex<()> = Mutex::new(());
static SYSTEM_CURSOR_HIDDEN: AtomicBool = AtomicBool::new(false);
static PANIC_HOOK_ONCE: Once = Once::new();

fn install_cursor_panic_guard() {
    PANIC_HOOK_ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if SYSTEM_CURSOR_HIDDEN.load(Ordering::Acquire) {
                restore_system_cursors_locked();
            }
            prev(info);
        }));
    });
}

/// Replaces all standard Windows cursors with a 1x1 transparent blank cursor so only Opal's
/// `PrismCursor` is visible while Opal drives the mouse (zero double-cursor overlap).
/// Caller MUST hold `SYSTEM_CURSOR_LOCK`.
fn hide_system_cursors_locked() {
    if SYSTEM_CURSOR_HIDDEN.load(Ordering::Acquire) {
        return;
    }
    install_cursor_panic_guard();
    // 1x1 transparent cursor: AND bit = 1 (keep screen), XOR bit = 0 (invert nothing).
    let and_mask: [u8; 4] = [0xFF, 0xFF, 0xFF, 0xFF];
    let xor_mask: [u8; 4] = [0x00, 0x00, 0x00, 0x00];
    let mut hid_any = false;
    for &id in SYSTEM_CURSORS {
        unsafe {
            let Ok(hcursor) = CreateCursor(
                None,
                0,
                0,
                1,
                1,
                and_mask.as_ptr().cast(),
                xor_mask.as_ptr().cast(),
            ) else {
                continue;
            };
            // `SetSystemCursor` takes ownership of `hcursor` on success.
            if SetSystemCursor(hcursor, id).is_ok() {
                hid_any = true;
            } else {
                let _ = DestroyCursor(hcursor);
            }
        }
    }
    if hid_any {
        SYSTEM_CURSOR_HIDDEN.store(true, Ordering::Release);
    }
}

/// Caller MUST hold `SYSTEM_CURSOR_LOCK` (or be inside the panic hook).
fn restore_system_cursors_locked() {
    unsafe {
        let _ = SystemParametersInfoW(
            SPI_SETCURSORS,
            0,
            None,
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        );
    }
    SYSTEM_CURSOR_HIDDEN.store(false, Ordering::Release);
}

/// Restores all standard Windows system cursors from the user's active Windows cursor scheme.
pub fn restore_system_cursors() {
    let _guard = SYSTEM_CURSOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    restore_system_cursors_locked();
}

fn run_cursor(state: Arc<Mutex<CursorState>>) {
    let mut surface: Option<Surface> = None;
    let mut current_scale = 0.0f32;

    let sync = |surface: &mut Option<Surface>,
                current_scale: &mut f32,
                force_rebuild: bool| {
        let st = *state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.visible {
            if let Some(s) = surface.as_mut() {
                s.hide();
            }
            let _guard = SYSTEM_CURSOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if SYSTEM_CURSOR_HIDDEN.load(Ordering::Acquire) {
                restore_system_cursors_locked();
            }
            return;
        }
        let scale = layered::scale_at(st.x, st.y);
        let canvas = (CURSOR_CANVAS_DIP * scale).round() as i32;
        let hotspot = (CURSOR_HOTSPOT_DIP * scale).round() as i32;
        let sx = st.x - hotspot;
        let sy = st.y - hotspot;

        let needs_new = force_rebuild
            || surface.as_ref().is_none_or(|s| s.w != canvas)
            || (*current_scale - scale).abs() > 0.01;
        let mut presented_ok = false;
        if needs_new {
            match Surface::new(sx, sy, canvas, canvas, true) {
                Ok(mut s) => {
                    draw_cursor(&mut s, scale);
                    match s.present(255) {
                        Ok(()) => presented_ok = true,
                        Err(e) => tracing::warn!("prism cursor present: {e:#}"),
                    }
                    *surface = Some(s);
                    *current_scale = scale;
                }
                Err(e) => tracing::warn!("prism cursor surface: {e:#}"),
            }
        } else if let Some(s) = surface.as_mut() {
            if s.is_shown() {
                s.move_shown(sx, sy);
                presented_ok = true;
            } else {
                s.move_to(sx, sy);
                match s.present(255) {
                    Ok(()) => presented_ok = true,
                    Err(e) => tracing::warn!("prism cursor show: {e:#}"),
                }
            }
        }
        // Re-check `visible` under the global cursor lock so a concurrent `hide()` can never race
        // with `hide_system_cursors_locked()`.
        if presented_ok {
            let _guard = SYSTEM_CURSOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if state.lock().unwrap_or_else(|e| e.into_inner()).visible {
                hide_system_cursors_locked();
            } else {
                if let Some(s) = surface.as_mut() {
                    s.hide();
                }
                if SYSTEM_CURSOR_HIDDEN.load(Ordering::Acquire) {
                    restore_system_cursors_locked();
                }
            }
        }
    };

    layered::pump(|msg| match msg.message {
        WM_CURSOR_SYNC => {
            layered::drain_thread_msg(WM_CURSOR_SYNC);
            sync(&mut surface, &mut current_scale, false);
        }
        WM_OPAL_REBUILD => {
            layered::drain_thread_msg(WM_OPAL_REBUILD);
            sync(&mut surface, &mut current_scale, true);
        }
        _ => {}
    });

    let _guard = SYSTEM_CURSOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if SYSTEM_CURSOR_HIDDEN.load(Ordering::Acquire) {
        restore_system_cursors_locked();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_is_airy_compact_undulating_and_never_a_blob() {
        // Center is always completely transparent (no filled color blob).
        for t in [0.0, 0.15, 0.35, 0.7] {
            assert_eq!(wave_alpha(0.0, 0.0, t, 1.0), 0.0, "center blob at t={t}");
        }

        // Starts near compact ~10px radius and expands smoothly toward ~28px.
        assert!(wave_alpha(10.0, 0.0, 0.0, 1.0) > 0.20);
        assert_eq!(wave_alpha(26.0, 0.0, 0.0, 1.0), 0.0);
        assert!(wave_alpha(24.0, 0.0, 0.45, 1.0) > 0.02);

        // Peak opacity stays faint and airy (<= RIPPLE_PEAK_ALPHA in 0.28..=0.35).
        assert!((0.28..=0.35).contains(&RIPPLE_PEAK_ALPHA));
        for t in [0.0, 0.1, 0.25, 0.5, 0.75] {
            for d in 0..38 {
                for step in 0..8 {
                    let theta = step as f32 * TAU / 8.0;
                    assert!(wave_alpha(d as f32, theta, t, 1.0) <= RIPPLE_PEAK_ALPHA + 1e-6);
                }
            }
        }

        // Organic angular undulation varies subtly with theta rather than a rigid compass circle.
        let samples: Vec<f32> = (0..12).map(|k| wave_alpha(18.0, k as f32 * TAU / 12.0, 0.2, 1.0)).collect();
        let min_a = samples.iter().copied().fold(f32::INFINITY, f32::min);
        let max_a = samples.iter().copied().fold(0.0f32, f32::max);
        assert!(max_a - min_a > 0.01, "expected subtle angular undulation: {samples:?}");

        // Completely faded out at t = 1.0.
        assert!((0..40).all(|d| wave_alpha(d as f32, 0.0, 1.0, 1.0) == 0.0));
    }

    #[test]
    fn wave_colors_respect_glow_state() {
        let rose_a = wave_color(Glow::Rose, 0.0, 0.0);
        let rose_b = wave_color(Glow::Rose, 2.0, 0.0);
        assert_ne!(rose_a, rose_b);
        let orange = wave_color(Glow::Orange, 0.0, 0.0);
        assert_ne!(orange, 0);
        assert_eq!(wave_color(Glow::Off, 0.0, 0.0), 0);
    }

    #[test]
    fn prism_cursor_is_stemless_20px_frosted_glass_dart() {
        // Exact sharp tip sits at the (0, 0) hotspot.
        assert!(dart_sdf(0.0, 0.0).abs() < 1e-5);
        // Interior is clearly negative (inside).
        assert!(dart_sdf(4.5, 9.0) < -1.0);
        // Rear notch area where a traditional arrow tail stem would sit is strictly outside (> 0).
        assert!(dart_sdf(8.5, 17.5) > 1.0);
        assert!(dart_sdf(7.0, 15.5) > 0.5);
        // Compact normal desktop size (~20px): far outside 22px is fully transparent.
        assert!(dart_sdf(22.0, 22.0) > 5.0);
        assert_eq!(dart_pixel(22.0, 22.0, 1.0), 0);

        // Interior is translucent frosted glass (neither invisible nor solid opaque).
        let interior = dart_pixel(4.5, 9.0, 1.0);
        let interior_a = (interior >> 24) as f32 / 255.0;
        assert!(
            (0.35..=0.78).contains(&interior_a),
            "interior should be translucent frosted glass, got alpha={interior_a:.2}"
        );

        // Edge rim has higher alpha sheen than interior.
        let rim = dart_pixel(0.6, 5.0, 1.0);
        let rim_a = (rim >> 24) as f32 / 255.0;
        assert!(rim_a > interior_a, "iridescent edge sheen ({rim_a:.2}) should stand out over interior ({interior_a:.2})");
    }
}
