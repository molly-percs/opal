//! Win32 window positioning, focus-safe show, and input-tick helpers for the Opal floating UI.

use opal_core::Rect;
use windows::Win32::Foundation::{HWND, POINT};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint,
};
use windows::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::WindowsAndMessaging::{
    BringWindowToTop, GetCursorPos, GetForegroundWindow, GetWindowThreadProcessId, HWND_TOPMOST,
    IsWindowVisible, SW_HIDE, SW_SHOW, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetForegroundWindow,
    SetWindowPos, ShowWindow,
};

/// Work area (excluding taskbar) in physical pixels and DPI scale of the monitor holding the cursor.
pub fn active_monitor_work_area() -> (Rect, f64) {
    let mut pt = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut pt);
    }
    let mut mi = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    unsafe {
        let mon = MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST);
        if GetMonitorInfoW(mon, &mut mi).as_bool() {
            let (mut dpi_x, mut dpi_y) = (96u32, 96u32);
            let _ = GetDpiForMonitor(mon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y);
            let r = mi.rcWork;
            let work = Rect { left: r.left, top: r.top, right: r.right, bottom: r.bottom };
            return (work, f64::from(dpi_x.max(1)) / 96.0);
        }
    }
    (opal_desktop::capture::primary_monitor_rect(), 1.0)
}

/// Physical size the window will have on the destination monitor: its DIP size at that monitor's
/// scale, not the scale of the monitor it still sits on.
pub fn size_on_monitor(outer: (u32, u32), current_scale: f64, dest_scale: f64) -> (i32, i32) {
    let ratio = dest_scale / current_scale.max(0.1);
    ((f64::from(outer.0) * ratio).round() as i32, (f64::from(outer.1) * ratio).round() as i32)
}

/// Computes the top-left physical pixel position to center a `win_w x win_h` overlay cleanly
/// near the top-middle of `work`, leaving room below the centered bar so the 2-stage popover never clips.
pub fn compute_top_middle_position(work: Rect, win_w: i32, win_h: i32) -> (i32, i32) {
    let work_w = work.width().max(1);
    let work_h = work.height().max(1);

    let x = work.left + (work_w - win_w) / 2;
    // Place the top-aligned floating command bar close to the top edge of the active monitor.
    let desired_y = work.top + ((work_h as f32) * 0.018).round() as i32;
    let max_y = (work.bottom - win_h).max(work.top);
    let y = desired_y.clamp(work.top, max_y);
    (x, y)
}

/// Reliably shows and focuses the Opal floating bar from a background hotkey thread on Windows 11.
pub fn show_window_focused(hwnd: HWND) {
    unsafe {
        let fg = GetForegroundWindow();
        let cur_tid = GetCurrentThreadId();
        let fg_tid = if !fg.0.is_null() {
            GetWindowThreadProcessId(fg, None)
        } else {
            0
        };
        let attached = fg_tid != 0 && fg_tid != cur_tid && AttachThreadInput(cur_tid, fg_tid, true).as_bool();
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOPMOST),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE,
        );
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        if attached {
            let _ = AttachThreadInput(cur_tid, fg_tid, false);
        }
    }
}

/// Hides through Win32 because the shows above do. tao only applies visibility changes against
/// its own cached flag, which these raw shows never set, so `WebviewWindow::hide()` alone was a
/// no-op and left an invisible topmost window swallowing clicks at the top of the screen.
pub fn hide_window_raw(hwnd: HWND) {
    unsafe {
        let _ = ShowWindow(hwnd, SW_HIDE);
    }
}

/// Diagnostic: did a show call really leave the window on screen, and does it own the foreground?
pub fn is_visible_and_foreground(hwnd: HWND) -> (bool, bool) {
    unsafe { (IsWindowVisible(hwnd).as_bool(), GetForegroundWindow() == hwnd) }
}

/// Shows an already-positioned floating window topmost without stealing foreground focus
/// (used for the tiny `"listening"` voice badge during PTT / hands-free).
pub fn show_window_no_activate(hwnd: HWND) {
    unsafe {
        let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOPMOST),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_top_middle_across_primary_4k_and_negative_monitors() {
        // 1920x1040 work area, 680x420 window
        let (x, y) = compute_top_middle_position(
            Rect { left: 0, top: 0, right: 1920, bottom: 1040 },
            680,
            420,
        );
        assert_eq!(x, 620);
        assert_eq!(y, 19);

        // 4K 150% DPI monitor to the left of primary (negative X)
        let (x2, y2) = compute_top_middle_position(
            Rect { left: -3840, top: 0, right: 0, bottom: 2080 },
            1020,
            630,
        );
        assert_eq!(x2, -3840 + (3840 - 1020) / 2);
        assert_eq!(y2, 37);

        // Surface Pro at 200 percent, including the 540 DIP picker canvas.
        assert_eq!(compute_top_middle_position(
            Rect { left: 0, top: 0, right: 2196, bottom: 1368 }, 1360, 1080,
        ), (418, 25));

        // Small display clamps safely within vertical bounds
        let (_, y_small) = compute_top_middle_position(
            Rect { left: 0, top: 0, right: 800, bottom: 440 },
            680,
            420,
        );
        assert_eq!(y_small, 8);
    }

    #[test]
    fn sizes_the_window_for_the_destination_monitor_dpi() {
        // 680x540 DIP sitting on a 150 percent monitor, moving to a 100 percent one and back to 200.
        assert_eq!(size_on_monitor((1020, 810), 1.5, 1.0), (680, 540));
        assert_eq!(size_on_monitor((680, 540), 1.0, 2.0), (1360, 1080));
        assert_eq!(size_on_monitor((1360, 1080), 2.0, 2.0), (1360, 1080));
    }
}
