//! Top-level windows: list, find, focus, open URLs/apps, and detect the user taking over.

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use opal_core::{Rect, WindowInfo, safety};
use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute};
use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
use windows::Win32::System::SystemInformation::GetTickCount;
use windows::Win32::System::Threading::{OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW};
use windows::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};
use windows::Win32::UI::Shell::ShellExecuteW;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{BOOL, HSTRING, PCWSTR, PWSTR, w};

use crate::exec::RunGuard;

pub fn hwnd_from_u64(v: u64) -> HWND {
    HWND(v as usize as *mut c_void)
}

pub fn foreground() -> Option<HWND> {
    let h = unsafe { GetForegroundWindow() };
    (!h.is_invalid()).then_some(h)
}

/// Cheap foreground identity check without a UIA scan, process query or frame lookup.
pub fn foreground_hwnd_and_title() -> Option<(isize, String)> {
    let hwnd = foreground()?;
    let caption = title(hwnd);
    (foreground() == Some(hwnd)).then_some((hwnd.0 as isize, caption))
}

pub(crate) fn title(hwnd: HWND) -> String {
    let mut buf = [0u16; 512];
    let n = unsafe { GetWindowTextW(hwnd, &mut buf) }.max(0) as usize;
    String::from_utf16_lossy(&buf[..n])
}

pub(crate) fn process_name(hwnd: HWND) -> String {
    let mut pid = 0u32;
    unsafe {
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        let Ok(h) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else { return String::new() };
        let mut buf = [0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len).is_ok();
        let _ = CloseHandle(h);
        if !ok {
            return String::new();
        }
        let path = String::from_utf16_lossy(&buf[..len as usize]);
        path.rsplit('\\').next().unwrap_or_default().to_string()
    }
}

/// Visible frame without the invisible resize borders Windows 10+ adds around windows.
pub fn frame_rect(hwnd: HWND) -> Rect {
    let mut r = RECT::default();
    unsafe {
        if DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, &mut r as *mut _ as *mut c_void, size_of::<RECT>() as u32).is_err() {
            let _ = GetWindowRect(hwnd, &mut r);
        }
    }
    Rect { left: r.left, top: r.top, right: r.right, bottom: r.bottom }
}

/// What to screenshot for a window: its frame clipped to its monitor.
pub fn capture_rect(hwnd: HWND) -> Rect {
    let f = frame_rect(hwnd);
    let mut mi = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
    unsafe {
        let _ = GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut mi);
    }
    let m = mi.rcMonitor;
    Rect { left: f.left.max(m.left), top: f.top.max(m.top), right: f.right.min(m.right), bottom: f.bottom.min(m.bottom) }
}

pub fn window_info(hwnd: HWND) -> Option<WindowInfo> {
    unsafe { IsWindow(Some(hwnd)).as_bool() }.then(|| WindowInfo {
        hwnd: hwnd.0 as usize as u64,
        title: title(hwnd),
        process: process_name(hwnd),
        rect: frame_rect(hwnd),
    })
}

fn is_user_window(hwnd: HWND) -> bool {
    unsafe {
        if !IsWindowVisible(hwnd).as_bool() || GetWindowTextLengthW(hwnd) == 0 {
            return false;
        }
        if GetWindow(hwnd, GW_OWNER).is_ok_and(|o| !o.is_invalid()) {
            return false;
        }
        if GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32 & WS_EX_TOOLWINDOW.0 != 0 {
            return false;
        }
        // Cloaked: on another virtual desktop or a suspended UWP frame.
        let mut cloaked = 0u32;
        let _ = DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, &mut cloaked as *mut _ as *mut c_void, 4);
        cloaked == 0
    }
}

/// Collect handles only. Shell polling shouldn't query every process and DWM frame.
fn visible_windows() -> Vec<HWND> {
    unsafe extern "system" fn collect(hwnd: HWND, lparam: LPARAM) -> BOOL {
        unsafe {
            if IsWindowVisible(hwnd).as_bool() {
                (*(lparam.0 as *mut Vec<HWND>)).push(hwnd);
            }
        }
        true.into()
    }
    let mut all: Vec<HWND> = Vec::new();
    unsafe {
        let _ = EnumWindows(Some(collect), LPARAM(&mut all as *mut _ as isize));
    }
    all
}

/// Alt-Tab style list, front to back.
pub fn list_windows() -> Vec<WindowInfo> {
    visible_windows().into_iter().filter(|&h| is_user_window(h)).filter_map(window_info).collect()
}

/// First window whose title or process contains `query`, case-insensitive. Front-most wins.
pub fn find_window(query: &str) -> Option<WindowInfo> {
    let q = query.to_lowercase();
    visible_windows().into_iter().filter(|&h| is_user_window(h)).filter_map(window_info)
        .find(|w| w.title.to_lowercase().contains(&q) || w.process.to_lowercase().contains(&q))
}

fn can_maximize(style: u32, extended: u32) -> bool {
    style & (WS_CHILD.0 | WS_MAXIMIZEBOX.0) == WS_MAXIMIZEBOX.0 && extended & WS_EX_TOOLWINDOW.0 == 0
}

fn fullscreen(frame: RECT, monitor: RECT) -> bool {
    let covers = |a: i32, b: i32, start: i32, end: i32| {
        let span = i64::from(end) - i64::from(start);
        let overlap = i64::from(b.min(end)) - i64::from(a.max(start));
        span > 0 && overlap * 100 >= span * 98
            && i64::from(a.abs_diff(start)) * 100 <= span * 2
            && i64::from(b.abs_diff(end)) * 100 <= span * 2
    };
    covers(frame.left, frame.right, monitor.left, monitor.right)
        && covers(frame.top, frame.bottom, monitor.top, monitor.bottom)
}

fn normal_window(hwnd: HWND) -> bool {
    unsafe { can_maximize(GetWindowLongPtrW(hwnd, GWL_STYLE) as u32, GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32) }
}

/// Leave borderless fullscreen apps and native maximized windows alone, including on secondary monitors.
pub fn maximize_if_appropriate(hwnd: HWND) {
    unsafe {
        if !normal_window(hwnd) || IsZoomed(hwnd).as_bool() {
            return;
        }
        let mut frame = RECT::default();
        let mut mi = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
        if GetWindowRect(hwnd, &mut frame).is_ok()
            && GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut mi).as_bool()
            && !fullscreen(frame, mi.rcMonitor)
        {
            let _ = ShowWindow(hwnd, SW_SHOWMAXIMIZED);
        }
    }
}

pub fn focus_window(hwnd: HWND) -> anyhow::Result<()> {
    focus_guarded(hwnd, &mut RunGuard::new(&|| false))
}

pub(crate) fn focus_guarded(hwnd: HWND, guard: &mut RunGuard<'_>) -> anyhow::Result<()> {
    guard.check()?;
    if safety::is_banking_target(&title(hwnd), None) {
        bail!("blocked banking window");
    }
    unsafe {
        if IsIconic(hwnd).as_bool() {
            let _ = ShowWindow(hwnd, SW_RESTORE);
            guard.check()?;
        }
        maximize_if_appropriate(hwnd);
        guard.check()?;
        if GetForegroundWindow() == hwnd {
            return Ok(());
        }
        // Foreground lock: Windows only lets the process that produced the last input take the
        // foreground. An empty injected mouse event makes that us (same trick as PowerToys).
        crate::input::nudge();
        guard.mark();
        let _ = SetForegroundWindow(hwnd);
        if GetForegroundWindow() != hwnd {
            bail!("Windows refused to focus the window");
        }
    }
    Ok(())
}

const URL_TLDS: &[&str] = &["com", "de", "org", "net", "io", "ai", "app", "dev", "co", "eu", "uk", "jobs", "at", "ch", "fr", "edu", "gov", "me"];

/// URL with scheme, `www.`, or a bare domain with a common TLD ("linkedin.com/jobs"). Files and apps are not URLs.
pub fn looks_like_url(t: &str) -> bool {
    let t = t.trim();
    if t.starts_with("http://") || t.starts_with("https://") || t.starts_with("www.") {
        return true;
    }
    // "mailto:", "ms-settings:" and other non-web schemes go to the shell.
    if t.contains(char::is_whitespace) || t.contains(['\\', ':', '@']) {
        return false;
    }
    safety::host_of(t).is_some_and(|h| h.rsplit('.').next().is_some_and(|tld| URL_TLDS.contains(&tld)))
}

fn shell_open(file: &str, params: Option<&str>) -> anyhow::Result<()> {
    let file = HSTRING::from(file);
    let params = params.map(HSTRING::from);
    let r = unsafe {
        ShellExecuteW(None, w!("open"), &file, params.as_ref().map_or(PCWSTR::null(), |p| PCWSTR(p.as_ptr())), PCWSTR::null(), SW_SHOWMAXIMIZED)
    };
    // ShellExecute reports success as a value above 32.
    if r.0 as isize <= 32 {
        bail!("ShellExecute failed with code {}", r.0 as isize);
    }
    Ok(())
}

/// Open a URL in the user's real Chrome profile (a new tab, no flags, no debugging port), or launch an app/file/URI.
pub fn open_target(target: &str) -> anyhow::Result<()> {
    open_guarded(target, &mut RunGuard::new(&|| false))
}

fn app_name(target: &str) -> &str {
    match target.to_ascii_lowercase().as_str() {
        "chrome" => "chrome.exe",
        "edge" | "msedge" => "msedge.exe",
        "calc" => "calc.exe",
        "wt" => "wt.exe",
        "outlook" => "outlook.exe",
        "notepad" => "notepad.exe",
        "explorer" => "explorer.exe",
        _ => target,
    }
}

fn matches_process(expected: &str, actual: &str) -> bool {
    expected.eq_ignore_ascii_case(actual)
        || [
            ("calc.exe", "CalculatorApp.exe"),
            ("wt.exe", "WindowsTerminal.exe"),
            ("outlook.exe", "olk.exe"),
        ].iter().any(|(alias, process)| expected.eq_ignore_ascii_case(alias) && actual.eq_ignore_ascii_case(process))
}

/// How long a launch waits for a new, activated or retitled window before assuming it reused one.
const REUSE_DELAY: Duration = Duration::from_millis(200);

/// The one unchanged window a launch may have reused, never a guess between several.
fn sole<T>(mut candidates: impl Iterator<Item = T>) -> Option<T> {
    let only = candidates.next()?;
    candidates.next().is_none().then_some(only)
}

pub(crate) fn open_guarded(target: &str, guard: &mut RunGuard<'_>) -> anyhow::Result<()> {
    let t = target.trim();
    if t.is_empty() {
        bail!("empty target");
    }
    if safety::is_banking_url(t) {
        bail!("blocked banking URL");
    }
    guard.check()?;
    let before = visible_windows();
    let previous = foreground();
    let previous_title = previous.map(title);
    let web = looks_like_url(t);
    let file = app_name(t);
    let executable = Path::new(file).file_name().and_then(|s| s.to_str())
        .filter(|s| s.to_ascii_lowercase().ends_with(".exe"));
    // Preserve z-order and pre-launch titles so a reused background tab can win
    // even if Windows leaves the foreground locked on a different application.
    let browsers: Vec<_> = if web || executable.is_some_and(crate::uia::is_browser_process) {
        before.iter().copied()
            .filter(|&h| normal_window(h) && is_user_window(h) && crate::uia::is_browser_process(&process_name(h)))
            .map(|h| (h, title(h))).collect()
    } else {
        Vec::new()
    };
    guard.check()?;
    let expected = if web {
        let url = if t.contains("://") { t.to_string() } else { format!("https://{t}") };
        if shell_open("chrome.exe", Some(&url)).is_ok() {
            Some("chrome.exe")
        } else {
            guard.check()?;
            shell_open(&url, None).context("open URL")?;
            None
        }
    } else {
        shell_open(file, None).context("open target")?;
        executable
    };

    let eligible = |h| {
        normal_window(h) && is_user_window(h)
            && match expected {
                Some(name) => matches_process(name, &process_name(h)),
                None => !web || crate::uia::is_browser_process(&process_name(h)),
            }
    };
    let opened = poll_for_window(guard, |elapsed| {
        let current = foreground();
        if current != previous && current.is_some_and(eligible) {
            return current;
        }
        if let Some(new) = visible_windows().into_iter().find(|h| !before.contains(h) && eligible(*h)) {
            return Some(new);
        }
        if let Some(&(h, _)) = browsers.iter().find(|(h, old)| title(*h) != *old && eligible(*h)) {
            return Some(h);
        }
        // Several unchanged browser windows are ambiguous: keep polling for a change, else time out.
        if elapsed >= REUSE_DELAY
            && let Some(h) = sole(browsers.iter().map(|&(h, _)| h).filter(|&h| eligible(h)))
        {
            return Some(h);
        }
        current.filter(|&h| {
            current == previous && expected.is_some()
                && (previous_title.as_ref() != Some(&title(h)) || elapsed >= REUSE_DELAY)
                && eligible(h)
        })
    })?;
    if let Some(hwnd) = opened {
        focus_guarded(hwnd, guard)?;
    }
    Ok(())
}

fn poll_for_window(guard: &mut RunGuard<'_>, mut find: impl FnMut(Duration) -> Option<HWND>) -> anyhow::Result<Option<HWND>> {
    let start = Instant::now();
    let timeout = Duration::from_millis(1200);
    loop {
        guard.check()?;
        if let Some(hwnd) = find(start.elapsed()) {
            guard.check()?;
            return Ok(Some(hwnd));
        }
        let remaining = timeout.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            // Some shell actions have no window (e.g. background apps).
            return Ok(None);
        }
        guard.wait(remaining.min(Duration::from_millis(12)))?;
    }
}

/// Tick of the latest input that must not count as a takeover (Opal's own hotkey and mute key).
static IGNORED_TICK: AtomicU32 = AtomicU32::new(0);

/// Call from the hotkey hook with the event's tick: pressing the Opal chord or mute key mid-run
/// is talking to Opal, not taking over.
pub fn ignore_input_at(tick: u32) {
    // Single hook thread, in event order. DWORD ticks wrap every 49.7 days.
    IGNORED_TICK.store(tick, Ordering::Release);
}

fn last_input_tick() -> u32 {
    let mut lii = LASTINPUTINFO { cbSize: size_of::<LASTINPUTINFO>() as u32, dwTime: 0 };
    unsafe {
        let _ = GetLastInputInfo(&mut lii);
    }
    lii.dwTime
}

/// Detects the user touching mouse or keyboard while the agent runs.
/// `GetLastInputInfo` also counts our own injected input, so `mark` after every action.
/// shortcut: input the user makes *during* one of our actions is masked by the next `mark`; upgrade to a
/// WH_MOUSE_LL/WH_KEYBOARD_LL check of LLMHF_INJECTED + `input::OPAL_INPUT_TAG` in M2.
#[derive(Debug)]
pub struct TakeoverMonitor {
    marked: u32,
}

impl Default for TakeoverMonitor {
    fn default() -> Self {
        Self::new()
    }
}

fn ignored_input(last: u32, ignored: u32) -> bool {
    // Hook and last-input timestamps can fall on adjacent Windows timer ticks.
    last.wrapping_sub(ignored) <= 32 || ignored.wrapping_sub(last) <= 16
}

impl TakeoverMonitor {
    pub fn new() -> Self {
        Self { marked: last_input_tick() }
    }
    pub fn mark(&mut self) {
        self.marked = last_input_tick();
    }
    pub fn user_took_over(&self) -> bool {
        let last = last_input_tick();
        last.wrapping_sub(self.marked) as i32 > 0 && !ignored_input(last, IGNORED_TICK.load(Ordering::Acquire))
    }
    pub fn idle_ms(&self) -> u32 {
        unsafe { GetTickCount() }.wrapping_sub(last_input_tick())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maximize_respects_styles_and_fullscreen_threshold() {
        let normal = WS_OVERLAPPEDWINDOW.0;
        assert!(can_maximize(normal, 0));
        assert!(!can_maximize(normal | WS_CHILD.0, 0));
        assert!(!can_maximize(normal, WS_EX_TOOLWINDOW.0));
        assert!(!can_maximize(WS_CAPTION.0 | WS_SYSMENU.0, 0));
        let monitor = RECT { left: -2000, top: 100, right: 0, bottom: 1100 };
        assert!(fullscreen(monitor, monitor));
        assert!(!fullscreen(RECT { left: -1000, right: 1000, ..monitor }, monitor));
        assert!(!fullscreen(RECT { right: 2000, ..monitor }, monitor));
        assert!(!fullscreen(RECT { top: 0, bottom: 1000, ..monitor }, monitor));
        assert!(!fullscreen(RECT { top: -900, ..monitor }, monitor));
        let edge = RECT { right: -40, bottom: 1080, ..monitor };
        assert!(fullscreen(edge, monitor));
        assert!(!fullscreen(RECT { bottom: 1079, ..edge }, monitor));
        assert!(!fullscreen(RECT { right: -1000, ..monitor }, monitor));
    }

    #[test]
    fn cancelled_launch_never_hands_off_a_window() {
        let cancelled = std::cell::Cell::new(false);
        let stop = || cancelled.get();
        let mut guard = RunGuard::new(&stop);
        let result = poll_for_window(&mut guard, |_| {
            cancelled.set(true);
            Some(hwnd_from_u64(42))
        });
        assert!(result.is_err());
        assert!(guard.check().is_err());
    }

    #[test]
    fn resolves_shell_aliases_without_modifying_paths() {
        assert!(matches_process("CALC.EXE", "CalculatorApp.exe"));
        assert!(matches_process("wt.exe", "WINDOWSTERMINAL.EXE"));
        assert!(matches_process("outlook.exe", "olk.exe"));
        assert!(matches_process("chrome.exe", "Chrome.EXE"));
        assert!(!matches_process("wt.exe", "other.exe"));
        assert_eq!(app_name("Chrome"), "chrome.exe");
        assert_eq!(app_name("edge"), "msedge.exe");
        assert_eq!(app_name("explorer"), "explorer.exe");
        let path = r"C:\Program Files\Example\app.exe";
        assert_eq!(app_name(path), path);
    }

    #[test]
    fn reuse_fallback_needs_one_unambiguous_window() {
        assert_eq!(sole([7].into_iter()), Some(7));
        assert_eq!(sole([7, 9].into_iter()), None, "two unchanged Chrome windows: no guess");
        assert_eq!(sole(std::iter::empty::<u64>()), None);
        assert!(REUSE_DELAY >= Duration::from_millis(180) && REUSE_DELAY <= Duration::from_millis(250));
    }

    #[test]
    fn hotkey_tick_survives_dword_wrap() {
        assert!(ignored_input(132, 100));
        assert!(ignored_input(84, 100));
        assert!(!ignored_input(133, 100));
        assert!(!ignored_input(83, 100));
        assert!(ignored_input(15, u32::MAX - 16));
        assert!(ignored_input(u32::MAX, 15));
        assert!(!ignored_input(16, u32::MAX - 16));
        ignore_input_at(u32::MAX);
        ignore_input_at(2);
        assert_eq!(IGNORED_TICK.load(Ordering::Acquire), 2);
    }

    #[test]
    fn url_detection() {
        for u in ["https://x.y", "www.linkedin.com", "linkedin.com/jobs", "stepstone.de", "careers.example.com/x"] {
            assert!(looks_like_url(u), "{u}");
        }
        for u in ["notepad", "report.docx", r"C:\Users\a\cv.pdf", "ms-settings:display", "code .", "chrome.exe", "mailto:a@b.de"] {
            assert!(!looks_like_url(u), "{u}");
        }
    }
}
