//! Synthetic input: minimum-jerk cursor glide, clicks, wheel, chords, Unicode text, clipboard paste.
//! Text goes in as KEYEVENTF_UNICODE, so the keyboard layout (German QWERTZ, AltGr) never matters.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use windows::Win32::Foundation::{GlobalFree, HANDLE, POINT};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, GetClipboardSequenceNumber, OpenClipboard, SetClipboardData,
};
use windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};
use windows::Win32::System::Ole::CF_UNICODETEXT;
use windows::Win32::UI::Input::KeyboardAndMouse::*;
use windows::Win32::UI::WindowsAndMessaging::{GetCursorPos, SetCursorPos, WHEEL_DELTA};

use crate::exec::RunGuard;

/// Tag in `dwExtraInfo` of every event we inject, so hooks can tell our input from the user's.
pub const OPAL_INPUT_TAG: usize = 0x4F50_414C; // "OPAL"
/// Above this many characters, paste via clipboard instead of typing.
pub const PASTE_THRESHOLD: usize = 200;

/// Minimum-jerk position profile: s(t) = 10t^3 - 15t^4 + 6t^5. Zero velocity and acceleration at both ends.
pub fn min_jerk(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
}

/// 70 ms for short hops, up to 140 ms across a 4K screen.
pub fn glide_duration_ms(distance: f64) -> f64 {
    (70.0 + distance * 0.025).clamp(70.0, 140.0)
}

/// Point on a quadratic Bezier from `a` to `b` that bows slightly sideways, like a wrist arc.
pub fn arc_point(a: (f64, f64), b: (f64, f64), s: f64) -> (f64, f64) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let bow = 0.08;
    let c = (a.0 + dx * 0.5 - dy * bow, a.1 + dy * 0.5 + dx * bow);
    let u = 1.0 - s;
    (u * u * a.0 + 2.0 * u * s * c.0 + s * s * b.0, u * u * a.1 + 2.0 * u * s * c.1 + s * s * b.1)
}

pub fn cursor_pos() -> (i32, i32) {
    let mut p = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut p);
    }
    (p.x, p.y)
}

/// Glide the real cursor to a physical screen point.
pub fn glide_to(x: i32, y: i32) -> anyhow::Result<()> {
    glide_guarded(x, y, &mut RunGuard::new(&|| false))
}

pub(crate) fn glide_guarded(x: i32, y: i32, guard: &mut RunGuard<'_>) -> anyhow::Result<()> {
    glide(cursor_pos(), (x, y), |x, y| {
        guard.check()?;
        unsafe { SetCursorPos(x, y)? };
        guard.mark();
        Ok(())
    })
}

fn glide(
    a: (i32, i32),
    (x, y): (i32, i32),
    mut move_to: impl FnMut(i32, i32) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let (a, b) = ((a.0 as f64, a.1 as f64), (x as f64, y as f64));
    let dist = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
    if dist >= 3.0 {
        let dur = Duration::from_secs_f64(glide_duration_ms(dist) / 1000.0);
        let start = Instant::now();
        loop {
            let t = start.elapsed().as_secs_f64() / dur.as_secs_f64();
            if t >= 1.0 {
                break;
            }
            let (px, py) = arc_point(a, b, min_jerk(t));
            move_to(px.round() as i32, py.round() as i32)?;
            std::thread::sleep(Duration::from_millis(4).min(dur.saturating_sub(start.elapsed())));
        }
    }
    move_to(x, y)
}

fn mouse(flags: MOUSE_EVENT_FLAGS, data: i32) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT { dwFlags: flags, mouseData: data as _, dwExtraInfo: OPAL_INPUT_TAG, ..Default::default() },
        },
    }
}

fn key(vk: VIRTUAL_KEY, up: bool) -> INPUT {
    let mut flags = if up { KEYEVENTF_KEYUP } else { KEYBD_EVENT_FLAGS(0) };
    if is_extended(vk) {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    let scan = unsafe { MapVirtualKeyW(vk.0 as u32, MAPVK_VK_TO_VSC) } as u16;
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: vk, wScan: scan, dwFlags: flags, time: 0, dwExtraInfo: OPAL_INPUT_TAG } },
    }
}

fn unicode(unit: u16, up: bool) -> INPUT {
    let flags = if up { KEYEVENTF_UNICODE | KEYEVENTF_KEYUP } else { KEYEVENTF_UNICODE };
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: VIRTUAL_KEY(0), wScan: unit, dwFlags: flags, time: 0, dwExtraInfo: OPAL_INPUT_TAG } },
    }
}

fn send(inputs: &[INPUT]) -> anyhow::Result<()> {
    let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
    if sent as usize != inputs.len() {
        // UIPI: an elevated foreground window silently drops input from a non-elevated process.
        bail!("SendInput delivered {sent}/{} events; is the target window elevated?", inputs.len());
    }
    Ok(())
}

/// Lets the foreground-lock rule hand focus to us (see `windows_mgr::focus_window`).
pub(crate) fn nudge() {
    let _ = send(&[mouse(MOUSE_EVENT_FLAGS(0), 0)]);
}

pub fn click(double: bool) -> anyhow::Result<()> {
    let one = [mouse(MOUSEEVENTF_LEFTDOWN, 0), mouse(MOUSEEVENTF_LEFTUP, 0)];
    if double {
        send(&[one[0], one[1], one[0], one[1]])
    } else {
        send(&one)
    }
}

/// Wheel notches at the cursor: positive `dy` scrolls down, positive `dx` right.
pub fn scroll(dx: i32, dy: i32) -> anyhow::Result<()> {
    let mut v = Vec::new();
    if dy != 0 {
        v.push(mouse(MOUSEEVENTF_WHEEL, dy.checked_mul(-(WHEEL_DELTA as i32)).context("invalid vertical scroll")?));
    }
    if dx != 0 {
        v.push(mouse(MOUSEEVENTF_HWHEEL, dx.checked_mul(WHEEL_DELTA as i32).context("invalid horizontal scroll")?));
    }
    send(&v)
}

fn is_extended(vk: VIRTUAL_KEY) -> bool {
    matches!(
        vk,
        VK_LEFT | VK_RIGHT | VK_UP | VK_DOWN | VK_HOME | VK_END | VK_PRIOR | VK_NEXT | VK_INSERT | VK_DELETE | VK_RCONTROL | VK_RMENU | VK_LWIN | VK_RWIN | VK_APPS
    )
}

/// Key names the model may use in `press_keys`.
pub fn parse_key(name: &str) -> Option<VIRTUAL_KEY> {
    let n = name.trim().to_ascii_lowercase();
    let vk = match n.as_str() {
        "ctrl" | "control" => VK_CONTROL,
        "shift" => VK_SHIFT,
        "alt" => VK_MENU,
        "win" | "meta" | "cmd" | "super" => VK_LWIN,
        "enter" | "return" => VK_RETURN,
        "tab" => VK_TAB,
        "esc" | "escape" => VK_ESCAPE,
        "backspace" => VK_BACK,
        "delete" | "del" => VK_DELETE,
        "insert" => VK_INSERT,
        "space" => VK_SPACE,
        "up" => VK_UP,
        "down" => VK_DOWN,
        "left" => VK_LEFT,
        "right" => VK_RIGHT,
        "home" => VK_HOME,
        "end" => VK_END,
        "pageup" => VK_PRIOR,
        "pagedown" => VK_NEXT,
        "menu" | "apps" => VK_APPS,
        f if f.len() <= 3 && f.starts_with('f') && f[1..].parse::<u16>().is_ok_and(|i| (1..=24).contains(&i)) => {
            VIRTUAL_KEY(VK_F1.0 + f[1..].parse::<u16>().ok()? - 1)
        }
        c if c.len() == 1 && c.as_bytes()[0].is_ascii_alphanumeric() => VIRTUAL_KEY(c.as_bytes()[0].to_ascii_uppercase() as u16),
        _ => return None,
    };
    Some(vk)
}

/// Press a chord in order, release in reverse: ["ctrl", "shift", "t"].
pub fn press_keys(keys: &[String]) -> anyhow::Result<()> {
    let vks = keys.iter().map(|k| parse_key(k).with_context(|| format!("unknown key {k:?}"))).collect::<anyhow::Result<Vec<_>>>()?;
    let mut v: Vec<INPUT> = vks.iter().map(|&vk| key(vk, false)).collect();
    v.extend(vks.iter().rev().map(|&vk| key(vk, true)));
    send(&v)
}

/// Type text at the current focus, layout-independent.
pub fn type_text(text: &str) -> anyhow::Result<()> {
    type_guarded(text, &mut RunGuard::new(&|| false))
}

fn type_guarded(text: &str, guard: &mut RunGuard<'_>) -> anyhow::Result<()> {
    let mut batch = Vec::with_capacity(128);
    for ch in text.chars() {
        if ch == '\r' {
            continue;
        }
        // Never split a surrogate pair, and only yield if another batch follows.
        if batch.len() + 2 * ch.len_utf16() > 128 {
            guard.check()?;
            send(&batch)?;
            guard.mark();
            batch.clear();
            guard.wait(Duration::from_millis(2))?;
        }
        match ch {
            '\n' => batch.extend([key(VK_RETURN, false), key(VK_RETURN, true)]),
            '\t' => batch.extend([key(VK_TAB, false), key(VK_TAB, true)]),
            _ => {
                for &unit in ch.encode_utf16(&mut [0; 2]).iter() {
                    batch.extend([unicode(unit, false), unicode(unit, true)]);
                }
            }
        }
    }
    if !batch.is_empty() {
        guard.check()?;
        send(&batch)?;
        guard.mark();
    }
    Ok(())
}

/// Paste long text through the clipboard, then put the user's previous clipboard text back.
pub fn paste_text(text: &str) -> anyhow::Result<()> {
    paste_guarded(text, &mut RunGuard::new(&|| false))
}

// A mutex guard cannot move to the delayed restore thread. This lease can, so a
// second paste never saves the first paste's temporary text as the user's clipboard.
static PASTE_ACTIVE: AtomicBool = AtomicBool::new(false);

struct PasteLease;

impl PasteLease {
    fn acquire(guard: &mut RunGuard<'_>) -> anyhow::Result<Self> {
        loop {
            guard.check()?;
            if PASTE_ACTIVE.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                return Ok(Self);
            }
            guard.wait(Duration::from_millis(4))?;
        }
    }
}

impl Drop for PasteLease {
    fn drop(&mut self) {
        PASTE_ACTIVE.store(false, Ordering::Release);
    }
}

fn paste_guarded(text: &str, guard: &mut RunGuard<'_>) -> anyhow::Result<()> {
    let lease = PasteLease::acquire(guard)?;
    let Some(previous) = clipboard_text() else {
        drop(lease);
        return type_guarded(text, guard);
    };
    guard.check()?;
    let sequence = set_clipboard_text(text, None)?;
    let chord = guard.check().and_then(|_| press_keys(&["ctrl".into(), "v".into()]));
    if chord.is_ok() {
        guard.mark();
        // The target may still be reading Ctrl+V when the user stops us. Never put
        // their old clipboard contents into a pending paste, or delay the stop report.
        let deadline = Instant::now() + Duration::from_millis(120);
        if let Err(e) = guard.wait(deadline.saturating_duration_since(Instant::now())) {
            std::thread::spawn(move || {
                std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
                let _ = set_clipboard_text(&previous, Some(sequence));
                drop(lease);
            });
            return Err(e);
        }
    }
    set_clipboard_text(&previous, Some(sequence))?;
    chord
}

/// Type short text, paste long text.
pub fn enter_text(text: &str) -> anyhow::Result<()> {
    enter_guarded(text, &mut RunGuard::new(&|| false))
}

pub(crate) fn enter_guarded(text: &str, guard: &mut RunGuard<'_>) -> anyhow::Result<()> {
    if text.chars().nth(PASTE_THRESHOLD).is_some() { paste_guarded(text, guard) } else { type_guarded(text, guard) }
}

fn clipboard_text() -> Option<String> {
    crate::read_channel::clipboard_unicode().ok().flatten()
}

fn set_clipboard_text(text: &str, expected: Option<u32>) -> anyhow::Result<u32> {
    let wide: Vec<u16> = text.encode_utf16().chain([0]).collect();
    unsafe {
        // EmptyClipboard requires a non-null owner for SetClipboardData.
        use windows::Win32::UI::WindowsAndMessaging::*;
        use windows::core::w;
        let owner = CreateWindowExW(WINDOW_EX_STYLE::default(), w!("STATIC"), None, WINDOW_STYLE::default(),
            0, 0, 0, 0, Some(HWND_MESSAGE), None, None, None)?;
        if let Err(e) = OpenClipboard(Some(owner)) {
            let _ = DestroyWindow(owner);
            return Err(e).context("OpenClipboard");
        }
        let result = (|| {
            // Check while holding the clipboard lock, including for delayed cleanup.
            let current = GetClipboardSequenceNumber();
            if expected.is_some_and(|seq| seq != current) {
                return Ok(current);
            }
            let hg = GlobalAlloc(GMEM_MOVEABLE, wide.len() * 2)?;
            let p = GlobalLock(hg) as *mut u16;
            if p.is_null() {
                let err = windows::core::Error::from_thread();
                let _ = GlobalFree(Some(hg));
                return Err(err);
            }
            std::ptr::copy_nonoverlapping(wide.as_ptr(), p, wide.len());
            let _ = GlobalUnlock(hg);
            // On success the clipboard owns the memory.
            if let Err(e) = EmptyClipboard()
                .and_then(|_| SetClipboardData(CF_UNICODETEXT.0 as u32, Some(HANDLE(hg.0))))
            {
                let _ = GlobalFree(Some(hg));
                return Err(e);
            }
            Ok::<_, windows::core::Error>(GetClipboardSequenceNumber())
        })();
        let _ = CloseClipboard();
        let _ = DestroyWindow(owner);
        result.context("set clipboard")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_paste_retains_ownership_until_background_restore() {
        let lease = PasteLease::acquire(&mut RunGuard::new(&|| false)).unwrap();
        let (release, wait) = std::sync::mpsc::channel();
        let restore = std::thread::spawn(move || {
            wait.recv().unwrap();
            drop(lease);
        });
        let checks = std::cell::Cell::new(0);
        let cancel = || {
            checks.set(checks.get() + 1);
            checks.get() > 1
        };
        assert!(PasteLease::acquire(&mut RunGuard::new(&cancel)).is_err());
        release.send(()).unwrap();
        restore.join().unwrap();
        assert!(PasteLease::acquire(&mut RunGuard::new(&|| false)).is_ok());
    }

    #[test]
    fn min_jerk_profile() {
        assert_eq!(min_jerk(0.0), 0.0);
        assert_eq!(min_jerk(1.0), 1.0);
        assert!((min_jerk(0.5) - 0.5).abs() < 1e-12);
        // Gentle start: after 10% of the time only ~0.9% of the distance is covered.
        assert!(min_jerk(0.1) < 0.01);
        let mut last = 0.0;
        for i in 1..=100 {
            let s = min_jerk(i as f64 / 100.0);
            assert!(s >= last);
            last = s;
        }
    }

    #[test]
    fn glide_timing_and_path() {
        assert_eq!(glide_duration_ms(0.0), 70.0);
        assert_eq!(glide_duration_ms(5000.0), 140.0);
        assert_eq!(glide_duration_ms(1000.0), 95.0);
        assert_eq!(arc_point((0.0, 0.0), (100.0, 0.0), 0.0), (0.0, 0.0));
        assert_eq!(arc_point((0.0, 0.0), (100.0, 0.0), 1.0), (100.0, 0.0));
        let mid = arc_point((0.0, 0.0), (100.0, 0.0), 0.5);
        assert!(mid.1 > 0.0 && mid.1 < 10.0, "bows gently: {mid:?}");
    }

    #[test]
    fn glide_reaches_target_without_injecting_input() {
        for distance in [10, 1000, 3840] {
            let mut last = None;
            let started = Instant::now();
            glide((0, 0), (distance, 0), |x, y| {
                last = Some((x, y));
                Ok(())
            }).unwrap();
            println!("Glide {distance}px (mock cursor): {:?}", started.elapsed());
            assert_eq!(last, Some((distance, 0)));
        }
    }

    #[test]
    fn interrupted_glide_does_not_jump_to_target() {
        let mut moves = 0;
        let result = glide((0, 0), (500, 300), |_, _| {
            moves += 1;
            bail!("stop")
        });
        assert!(result.is_err());
        assert_eq!(moves, 1);
    }

    #[test]
    fn rejects_scroll_overflow_without_injection() {
        assert!(scroll(0, i32::MIN).is_err());
        assert!(scroll(i32::MAX, 0).is_err());
    }

    #[test]
    fn key_names() {
        assert_eq!(parse_key("Ctrl"), Some(VK_CONTROL));
        assert_eq!(parse_key("l"), Some(VIRTUAL_KEY(b'L' as u16)));
        assert_eq!(parse_key("7"), Some(VIRTUAL_KEY(b'7' as u16)));
        assert_eq!(parse_key("F5"), Some(VK_F5));
        assert_eq!(parse_key("f24"), Some(VK_F24));
        assert_eq!(parse_key("f25"), None);
        assert_eq!(parse_key("€"), None);
        assert!(press_keys(&["ctrl".into(), "nope".into()]).is_err());
    }
}
