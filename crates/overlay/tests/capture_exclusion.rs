//! End-to-end Win32 verification: prove `WDA_EXCLUDEFROMCAPTURE` + `UpdateLayeredWindow` work
//! together across `Halo`, `Ripple`, `PrismCursor`, and `HotkeyListener`.

use std::thread::sleep;
use std::time::Duration;

use opal_core::{Glow, Rect};
use opal_desktop::capture::{grab_bgra, primary_monitor_rect};
use opal_overlay::{
    Halo, HotkeyConfig, HotkeyListener, OPAL_ROSE_RGB, PrismCursor, Ripple, layered::Surface, premultiply,
};

fn diff(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as i32 - *y as i32).unsigned_abs() as f64).sum::<f64>() / a.len() as f64
}

fn flash_and_measure(rect: Rect, exclude: bool) -> f64 {
    let before = grab_bgra(rect).expect("BitBlt before");
    let during = {
        let mut s = Surface::new(rect.left, rect.top, rect.width(), rect.height(), exclude).expect("surface");
        s.pixels().fill(premultiply(OPAL_ROSE_RGB, 1.0));
        s.present(255).expect("UpdateLayeredWindow");
        sleep(Duration::from_millis(200)); // a few DWM frames
        grab_bgra(rect).expect("BitBlt during")
    };
    sleep(Duration::from_millis(60));
    let after = grab_bgra(rect).expect("BitBlt after");
    diff(&before, &during).min(diff(&during, &after))
}

#[test]
fn m0_overlay_is_invisible_to_capture() {
    opal_desktop::ensure_dpi_awareness();
    let screen = primary_monitor_rect();
    let mid = screen.height() / 2;
    let strip = Rect { left: 0, top: mid - 60, right: 48, bottom: mid + 60 };

    let d_hidden = flash_and_measure(strip, true);
    let d_shown = flash_and_measure(strip, false);
    println!("capture diff: control surface {d_shown:.1}, excluded surface {d_hidden:.1} (0-255 per channel)");
    assert!(d_shown > 20.0, "control surface not captured: BitBlt misses layered windows, test is void");
    assert!(d_hidden < 3.0, "WDA_EXCLUDEFROMCAPTURE surface leaked into BitBlt");

    // The real 4-strip halo, end to end: spawn, fade in iridescent rose, switch to orange, fade out, tear down.
    let edge = Rect { left: 0, top: 0, right: screen.width(), bottom: 40 };
    let before = grab_bgra(edge).unwrap();
    let halo = Halo::spawn().expect("halo");
    halo.set(Glow::Rose);
    sleep(Duration::from_millis(400));
    let during = grab_bgra(edge).unwrap();
    halo.set(Glow::Orange);
    sleep(Duration::from_millis(250));
    halo.set(Glow::Off);
    sleep(Duration::from_millis(300));
    drop(halo);
    let after = grab_bgra(edge).unwrap();
    let d = diff(&before, &during).min(diff(&during, &after));
    println!("halo capture diff: {d:.1}");
    assert!(d < 3.0, "halo leaked into capture");
}

#[test]
fn m2_hook_ripple_and_prism_cursor_lifecycle() {
    opal_desktop::ensure_dpi_awareness();
    // Installs the real lock-free WH_KEYBOARD_LL hook (it never swallows keys) and removes it cleanly on drop.
    let hook = HotkeyListener::spawn(HotkeyConfig::default(), |_| {}).expect("WH_KEYBOARD_LL");

    let s = primary_monitor_rect();
    let cx = s.left + s.width() / 2;
    let cy = s.top + s.height() / 2;

    // PrismCursor: show, move, verify invisible to BitBlt capture, hide, drop.
    let cursor_rect = Rect { left: cx - 24, top: cy - 24, right: cx + 48, bottom: cy + 48 };
    let before = grab_bgra(cursor_rect).unwrap();
    let cursor = PrismCursor::spawn().expect("prism cursor");
    cursor.move_to(cx, cy);
    cursor.show();
    sleep(Duration::from_millis(120));
    cursor.move_to(cx + 8, cy + 6);
    sleep(Duration::from_millis(120));
    let during = grab_bgra(cursor_rect).unwrap();
    cursor.hide();
    drop(cursor);
    sleep(Duration::from_millis(60));
    let after = grab_bgra(cursor_rect).unwrap();
    let d_cursor = diff(&before, &during).min(diff(&during, &after));
    println!("prism cursor capture diff: {d_cursor:.1}");
    assert!(d_cursor < 3.0, "PrismCursor leaked into capture");

    // Ripple: flash rose and orange waves and tear down cleanly.
    let ripple = Ripple::spawn().expect("ripple");
    ripple.flash(cx, cy, Glow::Rose);
    sleep(Duration::from_millis(250));
    ripple.flash(cx + 20, cy + 20, Glow::Orange);
    sleep(Duration::from_millis(450));
    drop(ripple);
    drop(hook);
}
