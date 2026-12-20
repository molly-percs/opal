//! Win32 perception and execution. Everything here speaks physical pixels: call
//! [`ensure_dpi_awareness`] once per process before touching UIA, capture or input.

pub mod capture;
pub mod exec;
pub mod input;
pub mod read_channel;
pub mod som;
pub mod uia;
pub mod uia_bg;
pub mod windows_mgr;

use std::sync::Once;

use opal_core::{ScreenObservation, safety};
use windows::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext};

pub use exec::Executor;
pub use uia::{ScanOptions, UiaScan, UiaScanner};

/// Per-monitor-v2 DPI awareness, so UIA rects, BitBlt and SetCursorPos share one coordinate space.
/// Fails silently when a manifest (Tauri) already set it, which is the same outcome.
pub fn ensure_dpi_awareness() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    });
}

/// One look at the foreground window: UIA elements, optional screenshot, safety gates.
pub fn observe(scanner: &UiaScanner, seq: u64, screenshot: bool) -> anyhow::Result<ScreenObservation> {
    let hwnd = windows_mgr::foreground();
    let window = hwnd.and_then(windows_mgr::window_info);
    let scan = match hwnd {
        Some(h) => scanner.scan(h)?,
        None => UiaScan::default(),
    };
    let screenshot = if screenshot {
        let rect = hwnd.map_or_else(capture::primary_monitor_rect, windows_mgr::capture_rect);
        // Set-of-Mark: the `[id]` tags match `obs.elements`.
        Some(capture::capture_rect_annotated(rect, capture::MAX_WIDTH, &scan.elements)?)
    } else {
        None
    };
    let mut obs = ScreenObservation {
        seq,
        window,
        url: scan.url,
        elements: scan.elements,
        visible_text: scan.visible_text,
        screenshot,
        blocked: None,
        scan_ms: scan.elapsed_ms,
    };
    // The scanner saw every element before pruning; the gate re-checks title and URL.
    obs.blocked = scan.captcha.or_else(|| safety::gate_observation(&obs));
    Ok(obs)
}

/// Full text and form fields of the foreground window, including parts scrolled out of view.
pub fn read_foreground_page(scanner: &UiaScanner) -> anyhow::Result<String> {
    let hwnd = windows_mgr::foreground().ok_or_else(|| anyhow::anyhow!("no foreground window"))?;
    scanner.scan_full_page_text(hwnd)
}
