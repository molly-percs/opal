//! Background UI Automation executor for native windows.
//!
//! Drives a window that need not be in the foreground, only through UIA patterns. Never calls
//! SendInput, SetCursorPos, SetForegroundWindow, SetFocus or the clipboard. An action without a
//! background route fails with `opal_core::NEEDS_FOREGROUND` in the batch error.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use opal_core::{Action, ActionBatch, BatchReport, BatchStatus, NEEDS_FOREGROUND, ScreenObservation, Target, safety};
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::Accessibility::*;
use windows::Win32::UI::WindowsAndMessaging::{GetDesktopWindow, GetWindowThreadProcessId, IsIconic, IsWindow};
use windows::core::{BSTR, Interface};

use crate::uia::{ScanOptions, UiaScanner};
use crate::{read_channel, windows_mgr};

/// MSAA state of a dialog's default push button; UIA has no own property for it.
const STATE_SYSTEM_DEFAULT: u32 = 0x100;
const MAX_WAIT_MS: u32 = 30_000;
const MAX_SCROLL_NOTCHES: i32 = 50;

/// Latest observation of one window plus the live element behind each element id.
struct WindowState {
    pid: u32,
    obs: ScreenObservation,
    refs: Vec<IUIAutomationElement>,
    /// Virtual focus for `type_text`: set by clicking an Edit/Document, survives re-observation.
    focus: Option<IUIAutomationElement>,
    /// `ctrl+a` on the focus since the last type: the next type replaces instead of appending.
    replace: bool,
}

/// Owns its own UIA scanner and live element references: create and use it on one COM thread.
pub struct BackgroundUia {
    windows: HashMap<u64, WindowState>,
    live: IUIAutomationCacheRequest,
    // Last field so COM interfaces release before the scanner's apartment teardown.
    scanner: UiaScanner,
}

#[derive(Debug, PartialEq)]
enum Keys {
    SelectAll,
    Enter,
}

fn key_route(keys: &[String]) -> Option<Keys> {
    let keys: Vec<String> = keys.iter().map(|k| k.trim().to_ascii_lowercase()).collect();
    match keys.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["ctrl" | "control", "a"] => Some(Keys::SelectAll),
        ["enter" | "return"] => Some(Keys::Enter),
        _ => None,
    }
}

fn typed_value(current: &str, text: &str, replace: bool) -> String {
    if replace { text.to_string() } else { format!("{current}{text}") }
}

fn needs_foreground(what: &str) -> anyhow::Error {
    anyhow::anyhow!("{NEEDS_FOREGROUND}: {what} has no background route on this window")
}

fn pid_of(hwnd: HWND) -> u32 {
    let mut pid = 0;
    unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
    pid
}

/// WM_SETTEXT for classic Win32 edits, ValuePattern for windowless fields (WPF, WinUI, web).
fn set_text(el: &IUIAutomationElement, value: &IUIAutomationValuePattern, text: &str) -> Result<()> {
    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::UI::WindowsAndMessaging::{GetClassNameW, SMTO_ABORTIFHUNG, SendMessageTimeoutW, WM_SETTEXT};
    unsafe {
        // The Win32 Edit/RichEdit proxies focus the control inside SetValue, which flashes the
        // window into the foreground (measured by bg_probe). Their own HWND takes WM_SETTEXT
        // without any focus change, so classic edits never reach the pattern.
        let hwnd = el.CurrentNativeWindowHandle().unwrap_or_default();
        let mut class = [0u16; 64];
        let len = if hwnd.is_invalid() { 0 } else { GetClassNameW(hwnd, &mut class) as usize };
        let class = String::from_utf16_lossy(&class[..len]).to_ascii_lowercase();
        if class == "edit" || class.starts_with("richedit") {
            let wide = windows::core::HSTRING::from(text);
            let mut result = 0;
            let sent = SendMessageTimeoutW(hwnd, WM_SETTEXT, WPARAM(0), LPARAM(wide.as_ptr() as isize), SMTO_ABORTIFHUNG, 1500, Some(&mut result));
            if sent.0 == 0 || result == 0 {
                bail!("the field refused the text");
            }
            return Ok(());
        }
        value.SetValue(&BSTR::from(text))?;
    }
    Ok(())
}

fn pattern<T: Interface>(el: &IUIAutomationElement, id: UIA_PATTERN_ID) -> Option<T> {
    unsafe { el.GetCurrentPatternAs::<T>(id) }.ok()
}

/// Invoke, Toggle, Select or ExpandCollapse, the first the element supports.
fn activate(el: &IUIAutomationElement) -> Result<()> {
    unsafe {
        if let Some(p) = pattern::<IUIAutomationInvokePattern>(el, UIA_InvokePatternId) {
            return Ok(p.Invoke()?);
        }
        if let Some(p) = pattern::<IUIAutomationTogglePattern>(el, UIA_TogglePatternId) {
            return Ok(p.Toggle()?);
        }
        if let Some(p) = pattern::<IUIAutomationSelectionItemPattern>(el, UIA_SelectionItemPatternId) {
            return Ok(p.Select()?);
        }
        if let Some(p) = pattern::<IUIAutomationExpandCollapsePattern>(el, UIA_ExpandCollapsePatternId) {
            let collapsed = p.CurrentExpandCollapseState()? == ExpandCollapseState_Collapsed;
            return Ok(if collapsed { p.Expand() } else { p.Collapse() }?);
        }
    }
    Err(needs_foreground("click on this element"))
}

impl BackgroundUia {
    pub fn new() -> Result<Self> {
        let scanner = UiaScanner::new(ScanOptions::default())?;
        Ok(Self { windows: HashMap::new(), live: scanner.live_subtree()?, scanner })
    }

    /// A live, non-minimized top-level window other than the desktop.
    fn check_window(hwnd: u64) -> Result<HWND> {
        let h = windows_mgr::hwnd_from_u64(hwnd);
        unsafe {
            if hwnd == 0 || h == GetDesktopWindow() || !IsWindow(Some(h)).as_bool() {
                bail!("window {hwnd} does not exist");
            }
            if IsIconic(h).as_bool() {
                bail!("window minimized");
            }
        }
        Ok(h)
    }

    /// Scan `hwnd` wherever it is on screen; `seq` comes from the caller.
    pub fn observe(&mut self, hwnd: u64, seq: u64) -> Result<ScreenObservation> {
        let h = Self::check_window(hwnd)?;
        let (scan, refs) = self.scanner.scan_with(h, &self.live)?;
        let mut obs = ScreenObservation {
            seq,
            window: windows_mgr::window_info(h),
            url: scan.url,
            elements: scan.elements,
            visible_text: scan.visible_text,
            screenshot: None,
            blocked: None,
            scan_ms: scan.elapsed_ms,
        };
        obs.blocked = scan.captcha.or_else(|| safety::gate_observation(&obs));
        let pid = pid_of(h);
        let old = self.windows.remove(&hwnd).filter(|s| s.pid == pid);
        let (focus, replace) = old.map_or((None, false), |s| (s.focus, s.replace));
        self.windows.insert(hwnd, WindowState { pid, obs: obs.clone(), refs, focus, replace });
        Ok(obs)
    }

    /// Element ids resolve strictly against the latest observation of `hwnd` with `batch.observation_seq`.
    pub fn execute(&mut self, hwnd: u64, batch: &ActionBatch, cancel: &AtomicBool) -> BatchReport {
        let report = |executed: usize, status, error: Option<String>| BatchReport {
            executed: executed as u32, status, error, observation: None, read_output: None,
        };
        let h = match Self::check_window(hwnd) {
            Ok(h) => h,
            Err(e) => return report(0, BatchStatus::Failed, Some(format!("{e:#}"))),
        };
        let Some(state) = self.windows.get(&hwnd) else {
            return report(0, BatchStatus::Failed, Some("stale observation: this window was not observed yet. Observe again.".into()));
        };
        if state.obs.seq != batch.observation_seq {
            return report(0, BatchStatus::Failed, Some(format!("stale observation {}; latest is {}. Observe again.", batch.observation_seq, state.obs.seq)));
        }
        if state.pid != pid_of(h) {
            return report(0, BatchStatus::Failed, Some("window was replaced by another process. Observe again.".into()));
        }
        if let Some(reason) = state.obs.blocked {
            return report(0, BatchStatus::Blocked(reason), None);
        }
        let mut output: Option<String> = None;
        let user_had_it = windows_mgr::foreground() == Some(h);
        // The user clicking into the target window means they took it over.
        let interrupted = || cancel.load(Ordering::SeqCst) || (!user_had_it && windows_mgr::foreground() == Some(h));
        let done = |output: &mut Option<String>, i: usize, status, error| BatchReport { read_output: output.take(), ..report(i, status, error) };
        for (i, action) in batch.actions.iter().enumerate() {
            if interrupted() {
                return done(&mut output, i, BatchStatus::Interrupted, None);
            }
            let fail = |e: anyhow::Error| Some(format!("action {i} {}: {e:#}", action.kind()));
            match action {
                Action::AskUser { .. } => return done(&mut output, i + 1, BatchStatus::NeedsUser, None),
                Action::Done { .. } => return done(&mut output, i + 1, BatchStatus::Done, None),
                Action::WaitMs { ms } => {
                    let end = Instant::now() + Duration::from_millis((*ms).min(MAX_WAIT_MS).into());
                    while Instant::now() < end {
                        if interrupted() {
                            return done(&mut output, i, BatchStatus::Interrupted, None);
                        }
                        std::thread::sleep(Duration::from_millis(15).min(end - Instant::now()));
                    }
                    continue;
                }
                Action::OpenTarget { .. } | Action::FocusWindow { .. } | Action::ReadClipboard => {
                    return done(&mut output, i, BatchStatus::Failed, fail(anyhow::anyhow!("not allowed in a background batch")));
                }
                _ => {}
            }
            let read = match action {
                Action::ReadFile { path } => Some(read_channel::read_local_file(path)),
                // The scanner refuses banking and captcha pages itself.
                Action::ReadPage => Some(self.scanner.scan_full_page_text(h)),
                _ => None,
            };
            if let Some(result) = read {
                match result {
                    Ok(text) => {
                        let out = output.get_or_insert_with(String::new);
                        if !out.is_empty() {
                            out.push_str("\n\n");
                        }
                        out.push_str(&format!("[{}]\n{text}", action.kind()));
                    }
                    Err(e) => return done(&mut output, i, BatchStatus::Failed, fail(e)),
                }
                continue;
            }
            // Re-check before every mutating action: the window may have navigated into banking.
            if safety::is_banking_target(&windows_mgr::title(h), None) {
                return done(&mut output, i, BatchStatus::Blocked(opal_core::BlockReason::Banking), None);
            }
            if let Err(e) = self.step(hwnd, action) {
                return done(&mut output, i, BatchStatus::Failed, fail(e));
            }
        }
        done(&mut output, batch.actions.len(), BatchStatus::Completed, None)
    }

    fn element(&self, hwnd: u64, target: &Target) -> Result<(&opal_core::UiElement, &IUIAutomationElement)> {
        let state = &self.windows[&hwnd];
        let Target::Element { element } = *target else {
            return Err(needs_foreground("a screen point"));
        };
        let e = state.obs.element(element).with_context(|| format!("no element {element}"))?;
        if !e.enabled {
            bail!("element {element} {:?} is disabled", e.name);
        }
        Ok((e, &state.refs[element as usize]))
    }

    fn step(&mut self, hwnd: u64, action: &Action) -> Result<()> {
        match action {
            Action::Click { target } | Action::DoubleClick { target } => {
                let (e, el) = self.element(hwnd, target)?;
                if matches!(e.control_type.as_str(), "Edit" | "Document") {
                    let el = el.clone();
                    let state = self.windows.get_mut(&hwnd).expect("checked in execute");
                    state.focus = Some(el);
                    state.replace = false;
                    return Ok(());
                }
                activate(el)
            }
            Action::TypeText { text } => {
                let state = self.windows.get_mut(&hwnd).expect("checked in execute");
                let el = state.focus.as_ref().ok_or_else(|| needs_foreground("typing without a clicked text field"))?;
                let value = pattern::<IUIAutomationValuePattern>(el, UIA_ValuePatternId)
                    .ok_or_else(|| needs_foreground("typing into a field without ValuePattern"))?;
                unsafe {
                    if value.CurrentIsReadOnly()?.as_bool() {
                        bail!("the field is read-only");
                    }
                    // RichEdit reports its final paragraph mark as part of the value.
                    let current = if state.replace { String::new() } else { value.CurrentValue()?.to_string() };
                    let new = typed_value(current.strip_suffix('\r').unwrap_or(&current), text, state.replace);
                    set_text(el, &value, &new)?;
                }
                state.replace = false;
                Ok(())
            }
            Action::PressKeys { keys } => match key_route(keys) {
                Some(Keys::SelectAll) => {
                    let state = self.windows.get_mut(&hwnd).expect("checked in execute");
                    if state.focus.is_none() {
                        return Err(needs_foreground("ctrl+a without a clicked text field"));
                    }
                    state.replace = true;
                    Ok(())
                }
                Some(Keys::Enter) => {
                    let state = &self.windows[&hwnd];
                    let default = state.obs.elements.iter().filter(|e| e.control_type == "Button" && e.enabled).find_map(|e| {
                        let el = &state.refs[e.id as usize];
                        let legacy = pattern::<IUIAutomationLegacyIAccessiblePattern>(el, UIA_LegacyIAccessiblePatternId)?;
                        (unsafe { legacy.CurrentState() }.ok()? & STATE_SYSTEM_DEFAULT != 0).then_some(el)
                    });
                    activate(default.ok_or_else(|| needs_foreground("enter without a default button"))?)
                }
                None => Err(needs_foreground(&format!("keys {}", keys.join("+")))),
            },
            Action::Scroll { target, dx, dy } => {
                let start = match target {
                    Some(t) => self.element(hwnd, t)?.1.clone(),
                    None => match &self.windows[&hwnd].focus {
                        Some(f) => f.clone(),
                        None => unsafe { self.scanner.automation.ElementFromHandle(windows_mgr::hwnd_from_u64(hwnd))? },
                    },
                };
                self.scroll(start, *dx, *dy)
            }
            _ => unreachable!("handled in execute"),
        }
    }

    /// ScrollPattern on the element or its nearest scrollable ancestor.
    fn scroll(&self, start: IUIAutomationElement, dx: i32, dy: i32) -> Result<()> {
        let amount = |d: i32| match d.signum() {
            1 => ScrollAmount_SmallIncrement,
            -1 => ScrollAmount_SmallDecrement,
            _ => ScrollAmount_NoAmount,
        };
        unsafe {
            let walker = self.scanner.automation.ControlViewWalker()?;
            let mut el = start;
            let scroll = loop {
                if let Some(p) = pattern::<IUIAutomationScrollPattern>(&el, UIA_ScrollPatternId) {
                    break p;
                }
                el = walker.GetParentElement(&el).map_err(|_| needs_foreground("scrolling without ScrollPattern"))?;
            };
            for n in 0..dx.abs().max(dy.abs()).min(MAX_SCROLL_NOTCHES) {
                let pick = |d: i32| if n < d.abs() { amount(d) } else { ScrollAmount_NoAmount };
                scroll.Scroll(pick(dx), pick(dy))?;
            }
        }
        Ok(())
    }

    pub fn read_page(&mut self, hwnd: u64) -> Result<String> {
        self.scanner.scan_full_page_text(Self::check_window(hwnd)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_and_typing_follow_the_contract() {
        let k = |ks: &[&str]| key_route(&ks.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(k(&["Ctrl", "A"]), Some(Keys::SelectAll));
        assert_eq!(k(&["enter"]), Some(Keys::Enter));
        assert_eq!(k(&["ctrl", "v"]), None);
        assert_eq!(k(&["tab"]), None);
        assert_eq!(typed_value("ab", "c", false), "abc");
        assert_eq!(typed_value("ab", "c", true), "c");
    }

    /// Run with `cargo test -p opal-desktop --lib -- --ignored bg_live --nocapture`.
    /// Character Map: classic Win32, Invoke + ValuePattern, and unlike Win11 Notepad it restores no session tabs.
    #[test]
    #[ignore]
    fn bg_live_charmap_stays_in_background() {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::UI::WindowsAndMessaging::{GetCursorPos, GetForegroundWindow, SW_SHOWNOACTIVATE, ShowWindow};
        let before: Vec<u64> = windows_mgr::list_windows().iter().map(|w| w.hwnd).collect();
        // `start /min` launches without activation, so the test itself never steals focus.
        std::process::Command::new("cmd").args(["/c", "start", "/min", "", "charmap.exe"]).status().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let w = loop {
            let found = windows_mgr::list_windows().into_iter().find(|w| w.process.eq_ignore_ascii_case("charmap.exe") && !before.contains(&w.hwnd));
            if let Some(w) = found {
                break w;
            }
            assert!(Instant::now() < deadline, "charmap did not start");
            std::thread::sleep(Duration::from_millis(100));
        };
        let h = windows_mgr::hwnd_from_u64(w.hwnd);
        let mut bg = BackgroundUia::new().unwrap();
        assert_eq!(bg.observe(w.hwnd, 1).unwrap_err().to_string(), "window minimized");
        // Test scaffolding only: restore without activating.
        unsafe {
            let _ = ShowWindow(h, SW_SHOWNOACTIVATE);
        }
        std::thread::sleep(Duration::from_millis(500));

        let t = Instant::now();
        let obs = bg.observe(w.hwnd, 2).unwrap();
        println!("observe {} ms, {} elements", t.elapsed().as_millis(), obs.elements.len());
        for e in &obs.elements { println!("  [{}] {} {:?} {:?}", e.id, e.control_type, e.name, e.value); }
        let edit = obs.elements.iter().find(|e| e.control_type == "Edit").expect("characters-to-copy edit");
        let select = obs.elements.iter().find(|e| e.control_type == "Button" && matches!(e.name.as_str(), "Auswählen" | "Select")).expect("select button");
        let batch = |seq, actions| ActionBatch { observation_seq: seq, actions, observe_after: false, memory: None, plan: None };
        let cancel = AtomicBool::new(false);
        let actions = vec![
            Action::Click { target: Target::Element { element: edit.id } },
            Action::TypeText { text: "hello ".into() },
            Action::TypeText { text: "opal".into() },
            Action::PressKeys { keys: vec!["ctrl".into(), "a".into()] },
            Action::TypeText { text: "background opal".into() },
            Action::Click { target: Target::Element { element: select.id } },
            Action::ReadPage,
            Action::PressKeys { keys: vec!["ctrl".into(), "v".into()] },
        ];
        // Sampled tightly around the batch: the user may be working with the mouse meanwhile.
        let (mut c0, mut c1) = (POINT::default(), POINT::default());
        let fg0 = unsafe { GetForegroundWindow() };
        unsafe { GetCursorPos(&mut c0).unwrap() };
        let t = Instant::now();
        let r = bg.execute(w.hwnd, &batch(2, actions), &cancel);
        let ms = t.elapsed().as_millis();
        unsafe { GetCursorPos(&mut c1).unwrap() };
        let fg1 = unsafe { GetForegroundWindow() };
        println!("batch {ms} ms: executed {} {:?} {:?}", r.executed, r.status, r.error);
        let page = r.read_output.clone().unwrap_or_default();
        println!("{page}");
        let stale = bg.execute(w.hwnd, &batch(1, vec![Action::WaitMs { ms: 1 }]), &cancel);
        let pid = pid_of(h);
        std::process::Command::new("taskkill").args(["/f", "/pid", &pid.to_string()]).status().unwrap();

        assert_eq!(fg0, fg1, "foreground changed");
        // The user may move the mouse meanwhile; a pointer-driven batch would end on an acted element.
        println!("cursor {:?} -> {:?}", (c0.x, c0.y), (c1.x, c1.y));
        assert!([edit.rect.center(), select.rect.center()].iter().all(|&c| c != (c1.x, c1.y)), "cursor moved to an element");
        assert_eq!(r.executed, 7);
        assert!(r.error.as_deref().unwrap().contains(NEEDS_FOREGROUND));
        // Select inserts the highlighted glyph at the caret, which WM_SETTEXT leaves at the start.
        assert!(page.contains("background opal\""), "edit value not set");
        assert!(!page.contains("hello"), "ctrl+a did not replace");
        assert!(stale.error.unwrap().contains("stale"));
    }
}
