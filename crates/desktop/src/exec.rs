//! Runs an `ActionBatch` against the real desktop, stopping at the first reason to stop.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use opal_core::{Action, ActionBatch, BatchReport, BatchStatus, ScreenObservation, Target, safety};

use crate::{ScanOptions, UiaScanner, input, read_channel, windows_mgr};

/// Longest single wait a model may request.
const MAX_WAIT_MS: u32 = 10_000;
const CHECK_INTERVAL: Duration = Duration::from_millis(4);

/// One monitor spans the batch. Mark only our own input, never a wait or a shell launch.
pub(crate) struct RunGuard<'a> {
    cancelled: &'a dyn Fn() -> bool,
    takeover: windows_mgr::TakeoverMonitor,
    interrupted: bool,
}

impl<'a> RunGuard<'a> {
    pub(crate) fn new(cancelled: &'a dyn Fn() -> bool) -> Self {
        Self { cancelled, takeover: windows_mgr::TakeoverMonitor::new(), interrupted: false }
    }

    pub(crate) fn check(&mut self) -> anyhow::Result<()> {
        if self.interrupted || (self.cancelled)() || self.takeover.user_took_over() {
            self.interrupted = true;
            bail!("desktop action interrupted");
        }
        Ok(())
    }

    pub(crate) fn mark(&mut self) {
        self.takeover.mark();
    }

    pub(crate) fn wait(&mut self, duration: Duration) -> anyhow::Result<()> {
        let start = Instant::now();
        loop {
            self.check()?;
            let remaining = duration.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Ok(());
            }
            sleep(remaining.min(CHECK_INTERVAL));
        }
    }
}

fn is_window_switch(action: &Action) -> bool {
    matches!(action, Action::OpenTarget { .. } | Action::FocusWindow { .. })
}

/// Launch, focus or Alt+Tab: input after it lands in another window than the batch was planned on.
pub fn switches_window(action: &Action) -> bool {
    let has = |keys: &[String], key: &str| keys.iter().any(|k| k.eq_ignore_ascii_case(key));
    match action {
        Action::PressKeys { keys } => has(keys, "alt") && has(keys, "tab"),
        _ => is_window_switch(action),
    }
}

/// Element ids and screenshot points that only mean something in the planned observation.
fn targets_observation(action: &Action) -> bool {
    matches!(action, Action::Click { .. } | Action::DoubleClick { .. } | Action::Scroll { target: Some(_), .. })
}

/// Alt+Tab hands the foreground over asynchronously.
const SWITCH_SETTLE: Duration = Duration::from_millis(250);

pub const SWITCHED_WINDOW: &str = "the batch switched windows; observe the new window before clicking or scrolling at elements";
pub const LEFT_DESTINATION: &str = "the foreground left the window this batch switched to; observe again";

pub struct Executor {
    /// Set by `stop` from any thread. Checked during waits, input and window polling.
    pub cancel: Arc<AtomicBool>,
    /// Called with the physical click point, for the ripple overlay.
    pub on_click: Option<Box<dyn Fn(i32, i32) + Send>>,
}

impl Executor {
    pub fn new(cancel: Arc<AtomicBool>) -> Self {
        Self { cancel, on_click: None }
    }

    /// Element and point targets resolve against `obs`; it must be the observation the batch was planned on.
    /// `AskUser` and `Done` end the batch and count as executed, so `actions[executed - 1]` is the one that stopped it.
    pub fn run(&mut self, batch: &ActionBatch, obs: &ScreenObservation) -> BatchReport {
        self.run_guarded(batch, obs, || false, || Ok(None))
    }

    /// Keep target coordinates tied to the planned observation, but gate on the live screen.
    pub fn run_guarded(
        &mut self,
        batch: &ActionBatch,
        obs: &ScreenObservation,
        abandoned: impl Fn() -> bool,
        mut inspect: impl FnMut() -> anyhow::Result<Option<opal_core::BlockReason>>,
    ) -> BatchReport {
        self.run_guarded_with_action(batch, obs, abandoned, |_| inspect())
    }

    /// Like run_guarded, exposing each input action for live checks against the planned HWND.
    /// Launch and focus validate their destinations independently of the current foreground.
    /// Read actions append their text to `read_output`, also when a later action stops the batch.
    pub fn run_guarded_with_action(
        &mut self,
        batch: &ActionBatch,
        obs: &ScreenObservation,
        abandoned: impl Fn() -> bool,
        inspect: impl FnMut(&Action) -> anyhow::Result<Option<opal_core::BlockReason>>,
    ) -> BatchReport {
        let mut output = None;
        let mut report = self.run_actions(batch, obs, abandoned, inspect, &mut output);
        report.read_output = output;
        report
    }

    fn run_actions(
        &mut self,
        batch: &ActionBatch,
        obs: &ScreenObservation,
        abandoned: impl Fn() -> bool,
        mut inspect: impl FnMut(&Action) -> anyhow::Result<Option<opal_core::BlockReason>>,
        output: &mut Option<String>,
    ) -> BatchReport {
        let report = |executed: usize, status, error: Option<String>| BatchReport { executed: executed as u32, status, error, observation: None, read_output: None };
        let mut append = |action: &Action, text: String| {
            let out = output.get_or_insert_with(String::new);
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(&format!("[{}]\n{text}", action.kind()));
        };
        let uses_targets = batch.actions.iter().any(|a| matches!(a, Action::Click { .. } | Action::DoubleClick { .. } | Action::Scroll { target: Some(_), .. }));
        if uses_targets && batch.observation_seq != obs.seq {
            return report(0, BatchStatus::Failed, Some(format!("stale observation {}; latest is {}. Observe again.", batch.observation_seq, obs.seq)));
        }
        if let Some(reason) = obs.blocked
            && !batch.actions.iter().all(is_window_switch)
        {
            return report(0, BatchStatus::Blocked(reason), None);
        }
        let cancelled = || abandoned() || self.cancel.load(Ordering::SeqCst);
        let mut guard = RunGuard::new(&cancelled);
        // Live foreground right after an in-batch window switch: later input must land there.
        let mut destination: Option<u64> = None;
        for (i, action) in batch.actions.iter().enumerate() {
            if guard.check().is_err() {
                return report(i, BatchStatus::Interrupted, None);
            }
            if let Some(reason) = safety::gate_action(action) {
                return report(i, BatchStatus::Blocked(reason), None);
            }
            match action {
                Action::AskUser { .. } => return report(i + 1, BatchStatus::NeedsUser, None),
                Action::Done { .. } => return report(i + 1, BatchStatus::Done, None),
                _ => {}
            }
            if let Action::WaitMs { ms } = action {
                if guard.wait(Duration::from_millis((*ms).min(MAX_WAIT_MS).into())).is_err() {
                    return report(i, BatchStatus::Interrupted, None);
                }
                // A wait injects no input. Never mask a takeover by marking it as our own.
                continue;
            }
            // Local data, not the foreground window: no screen inspection, no input, no mark.
            let local = match action {
                Action::ReadClipboard => Some(read_channel::read_clipboard_text()),
                Action::ReadFile { path } => Some(read_channel::read_local_file(path)),
                _ => None,
            };
            if let Some(result) = local {
                match result {
                    Ok(text) => append(action, text),
                    Err(e) => return report(i, BatchStatus::Failed, Some(format!("action {i} {}: {e:#}", action.kind()))),
                }
                continue;
            }
            let inspection = if is_window_switch(action) { Ok(None) } else { inspect(action) };
            if guard.check().is_err() {
                return report(i, BatchStatus::Interrupted, None);
            }
            match inspection {
                Ok(Some(reason)) => return report(i, BatchStatus::Blocked(reason), None),
                Ok(None) => {}
                Err(_) => return report(i, BatchStatus::Failed, Some("cannot verify foreground safety".into())),
            }
            // After the safety scan, so the scanned window is still the one the switch confirmed.
            if let Some(error) = switch_violation(destination, action, foreground_u64()) {
                return report(i, BatchStatus::Failed, Some(error.into()));
            }
            if let Action::ReadPage = action {
                // The scanner gates banking and captcha pages itself, behind the inspection above.
                match UiaScanner::new(ScanOptions::default()).and_then(|s| crate::read_foreground_page(&s)) {
                    Ok(text) => append(action, text),
                    Err(e) => return report(i, BatchStatus::Failed, Some(format!("action {i} {}: {e:#}", action.kind()))),
                }
                continue;
            }
            let before = foreground_u64();
            let result = self.step(action, obs, &mut guard);
            if guard.check().is_err() {
                return report(i, BatchStatus::Interrupted, None);
            }
            if let Err(e) = result {
                return report(i, BatchStatus::Failed, Some(format!("action {i} {}: {e:#}", action.kind())));
            }
            if switches_window(action) {
                if !is_window_switch(action) {
                    let start = Instant::now();
                    while foreground_u64() == before && start.elapsed() < SWITCH_SETTLE {
                        if guard.wait(CHECK_INTERVAL).is_err() {
                            return report(i + 1, BatchStatus::Interrupted, None);
                        }
                    }
                }
                destination = foreground_u64();
                if destination.is_none() {
                    return report(i + 1, BatchStatus::Failed, Some(LEFT_DESTINATION.into()));
                }
            }
            // Let the final input reach the UI before the worker requests a fresh observation.
            if batch.observe_after && i + 1 == batch.actions.len()
                && matches!(action, Action::Click { .. } | Action::DoubleClick { .. } | Action::PressKeys { .. } | Action::Scroll { .. })
                && guard.wait(Duration::from_millis(8)).is_err()
            {
                return report(i + 1, BatchStatus::Interrupted, None);
            }
        }
        report(batch.actions.len(), BatchStatus::Completed, None)
    }

    fn step(&self, action: &Action, obs: &ScreenObservation, guard: &mut RunGuard<'_>) -> anyhow::Result<()> {
        match action {
            Action::Click { target } | Action::DoubleClick { target } => {
                let (x, y) = resolve(target, obs)?;
                input::glide_guarded(x, y, guard)?;
                if let Some(f) = &self.on_click {
                    f(x, y);
                }
                guard.check()?;
                input::click(matches!(action, Action::DoubleClick { .. }))?;
            }
            Action::TypeText { text } => return input::enter_guarded(text, guard),
            Action::PressKeys { keys } => input::press_keys(keys)?,
            Action::Scroll { target, dx, dy } => {
                if let Some(t) = target {
                    let (x, y) = resolve(t, obs)?;
                    input::glide_guarded(x, y, guard)?;
                }
                guard.check()?;
                input::scroll(*dx, *dy)?;
            }
            Action::WaitMs { .. } => unreachable!("handled in interruptible loop"),
            Action::OpenTarget { target } => return windows_mgr::open_guarded(target, guard),
            Action::FocusWindow { query } => {
                let w = windows_mgr::find_window(query).with_context(|| format!("no window matches {query:?}"))?;
                return windows_mgr::focus_guarded(windows_mgr::hwnd_from_u64(w.hwnd), guard);
            }
            Action::AskUser { .. } | Action::Done { .. } => unreachable!("handled before inspection"),
            Action::ReadClipboard | Action::ReadFile { .. } | Action::ReadPage => unreachable!("read actions inject no input"),
        }
        guard.mark();
        Ok(())
    }
}

/// Input after an in-batch window switch: never at the old observation's elements or points, and
/// only into the destination the switch confirmed. A further switch picks its own destination.
fn switch_violation(destination: Option<u64>, action: &Action, live: Option<u64>) -> Option<&'static str> {
    destination?;
    if targets_observation(action) {
        Some(SWITCHED_WINDOW)
    } else if !is_window_switch(action) && live != destination {
        Some(LEFT_DESTINATION)
    } else {
        None
    }
}

fn foreground_u64() -> Option<u64> {
    windows_mgr::foreground().map(|h| h.0 as usize as u64)
}

/// Physical screen point for a target.
pub fn resolve(target: &Target, obs: &ScreenObservation) -> anyhow::Result<(i32, i32)> {
    match *target {
        Target::Element { element } => {
            let e = obs.element(element).with_context(|| format!("no element {element}"))?;
            if !e.enabled {
                bail!("element {element} {:?} is disabled", e.name);
            }
            Ok(e.rect.center())
        }
        Target::Point { x, y } => {
            let s = obs.screenshot.as_ref().context("point target needs an observation with a screenshot")?;
            if x < 0 || y < 0 || x as u32 >= s.width || y as u32 >= s.height {
                bail!("point outside screenshot");
            }
            Ok(s.to_physical(x, y))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opal_core::{BlockReason, QuestionPrompt, Rect, Screenshot, UiElement};

    fn obs() -> ScreenObservation {
        ScreenObservation {
            seq: 4,
            window: None,
            url: None,
            elements: vec![
                UiElement { id: 0, name: "Save".into(), control_type: "Button".into(), rect: Rect { left: 10, top: 10, right: 30, bottom: 20 }, value: None, enabled: true },
                UiElement { id: 1, name: "Off".into(), control_type: "Button".into(), rect: Rect::default(), value: None, enabled: false },
            ],
            screenshot: Some(Screenshot { mime: "image/jpeg".into(), base64: String::new(), width: 640, height: 360, scale: 0.5, origin_x: 100, origin_y: 0 }),
            blocked: None,
            visible_text: vec![],
            scan_ms: 1,
        }
    }

    #[test]
    fn resolves_targets() {
        let o = obs();
        assert_eq!(resolve(&Target::Element { element: 0 }, &o).unwrap(), (20, 15));
        assert!(resolve(&Target::Point { x: 640, y: 1 }, &o).is_err());
        assert!(resolve(&Target::Point { x: -1, y: 1 }, &o).is_err());
        assert!(resolve(&Target::Element { element: 1 }, &o).is_err());
        assert!(resolve(&Target::Element { element: 9 }, &o).is_err());
        assert_eq!(resolve(&Target::Point { x: 10, y: 10 }, &o).unwrap(), (120, 20));
    }

    #[test]
    fn stops_during_wait_and_after_inspection() {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut ex = Executor::new(cancel.clone());
        let mut batch = ActionBatch {
            observation_seq: 4, memory: None, plan: None, observe_after: true,
            actions: vec![Action::WaitMs { ms: MAX_WAIT_MS }],
        };
        let flag = cancel.clone();
        let stop = std::thread::spawn(move || {
            sleep(Duration::from_millis(5));
            let cancelled_at = Instant::now();
            flag.store(true, Ordering::SeqCst);
            cancelled_at
        });
        let r = ex.run(&batch, &obs());
        let returned = Instant::now();
        let cancelled_at = stop.join().unwrap();
        if returned >= cancelled_at {
            println!("Wait cancellation to report: {:?}", returned - cancelled_at);
        }
        assert_eq!((r.executed, r.status), (0, BatchStatus::Interrupted));
        assert!(CHECK_INTERVAL < Duration::from_millis(20));

        cancel.store(false, Ordering::SeqCst);
        batch.actions = vec![Action::PressKeys { keys: vec!["invalid".into()] }];
        let r = ex.run_guarded(&batch, &obs(), || false, || {
            cancel.store(true, Ordering::SeqCst);
            Ok(None)
        });
        assert_eq!((r.executed, r.status), (0, BatchStatus::Interrupted));
    }

    #[test]
    fn window_changes_skip_foreground_inspection_but_input_does_not() {
        let mut ex = Executor::new(Arc::default());
        let mut o = obs();
        o.blocked = Some(BlockReason::Captcha);
        // Fail before invoking the shell or switching focus.
        for action in [
            Action::OpenTarget { target: String::new() },
            Action::FocusWindow { query: "opal-missing-window-8702cb6a".into() },
        ] {
            let batch = ActionBatch { observation_seq: o.seq, actions: vec![action], memory: None, plan: None, observe_after: false };
            let report = ex.run_guarded(&batch, &o, || false, || panic!("unexpected inspection"));
            assert_eq!(report.status, BatchStatus::Failed);
        }
        let batch = ActionBatch {
            observation_seq: o.seq, memory: None, plan: None, observe_after: false,
            actions: vec![Action::Click { target: Target::Element { element: 0 } }],
        };
        let report = ex.run_guarded_with_action(&batch, &obs(), || false, |action| {
            assert_eq!(action, &batch.actions[0]);
            Ok(Some(BlockReason::Banking))
        });
        assert_eq!(report.status, BatchStatus::Blocked(BlockReason::Banking));
    }

    #[test]
    fn rechecks_live_safety_and_abandoned_requests_before_input() {
        let mut ex = Executor::new(Arc::default());
        let batch = ActionBatch {
            observation_seq: 4, memory: None, plan: None, observe_after: false,
            actions: vec![Action::WaitMs { ms: 0 }, Action::TypeText { text: String::new() }],
        };
        for reason in [BlockReason::Banking, BlockReason::Captcha] {
            let r = ex.run_guarded(&batch, &obs(), || false, || Ok(Some(reason)));
            assert_eq!((r.executed, r.status), (1, BatchStatus::Blocked(reason)));
        }
        let r = ex.run_guarded(&batch, &obs(), || true, || unreachable!());
        assert_eq!(r.status, BatchStatus::Interrupted);
    }

    #[test]
    fn input_after_a_window_switch_needs_a_new_observation_and_the_destination() {
        let click = Action::Click { target: Target::Element { element: 0 } };
        let scroll_at = Action::Scroll { target: Some(Target::Point { x: 1, y: 1 }), dx: 0, dy: 3 };
        let typing = Action::TypeText { text: "a".into() };
        let keys = Action::PressKeys { keys: vec!["enter".into()] };
        // No switch yet: the planned observation still holds.
        assert_eq!(switch_violation(None, &click, Some(9)), None);
        // After a switch, element ids and points describe the old window.
        for action in [&click, &Action::DoubleClick { target: Target::Point { x: 1, y: 1 } }, &scroll_at] {
            assert_eq!(switch_violation(Some(7), action, Some(7)), Some(SWITCHED_WINDOW));
        }
        // Keyboard and plain wheel input only reach the confirmed destination.
        for action in [&typing, &keys, &Action::Scroll { target: None, dx: 0, dy: 3 }] {
            assert_eq!(switch_violation(Some(7), action, Some(7)), None);
            assert_eq!(switch_violation(Some(7), action, Some(9)), Some(LEFT_DESTINATION));
            assert_eq!(switch_violation(Some(7), action, None), Some(LEFT_DESTINATION));
        }
        // A second launch or focus finds its own destination.
        assert_eq!(switch_violation(Some(7), &Action::FocusWindow { query: "x".into() }, Some(9)), None);
        assert!(switches_window(&Action::PressKeys { keys: vec!["Alt".into(), "Tab".into()] }));
        assert!(switches_window(&Action::OpenTarget { target: "chrome".into() }));
        assert!(!switches_window(&keys));
    }

    #[test]
    fn local_reads_skip_screen_inspection_and_collect_output() {
        let mut ex = Executor::new(Arc::default());
        let dir = std::env::current_exe().unwrap().parent().unwrap().join(format!("opal-exec-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("notes.txt");
        std::fs::write(&file, "Termin: Freitag").unwrap();
        let path = file.to_str().unwrap().to_string();
        let batch = ActionBatch {
            observation_seq: 4, memory: None, plan: None, observe_after: false,
            actions: vec![Action::ReadFile { path: path.clone() }, Action::ReadClipboard, Action::Done { summary: String::new() }],
        };
        let r = ex.run_guarded_with_action(&batch, &obs(), || false, |_| panic!("local reads need no screen inspection"));
        assert_eq!((r.executed, r.status), (3, BatchStatus::Done));
        let out = r.read_output.unwrap();
        assert!(out.starts_with("[read_file]\nTermin: Freitag\n\n[read_clipboard]\n"), "{out:?}");

        // A refused path fails the batch but keeps what was already read.
        let batch = ActionBatch {
            actions: vec![Action::ReadFile { path }, Action::ReadFile { path: r"C:\x\.env".into() }],
            ..batch
        };
        let r = ex.run(&batch, &obs());
        assert_eq!((r.executed, r.status), (1, BatchStatus::Failed));
        assert!(r.error.unwrap().contains("restricted"));
        assert_eq!(r.read_output.as_deref(), Some("[read_file]\nTermin: Freitag"));
        std::fs::remove_dir_all(dir).unwrap();

        // The page is the foreground window: a banking or captcha screen stops the read.
        let page = ActionBatch { actions: vec![Action::ReadPage], ..batch };
        let r = ex.run_guarded(&page, &obs(), || false, || Ok(Some(BlockReason::Banking)));
        assert_eq!((r.status, r.read_output), (BatchStatus::Blocked(BlockReason::Banking), None));
    }

    // These batches stop before any input is injected, so they are safe to run on a live desktop.
    #[test]
    fn stops_without_touching_the_desktop() {
        let mut ex = Executor::new(Arc::default());
        let o = obs();
        let stale = ActionBatch { observation_seq: 3, actions: vec![Action::Click { target: Target::Element { element: 0 } }], memory: None, plan: None, observe_after: false };
        assert_eq!(ex.run(&stale, &o).status, BatchStatus::Failed);

        let ask = ActionBatch {
            observation_seq: 4,
            actions: vec![Action::AskUser { prompt: QuestionPrompt::Text { question: "?".into() } }, Action::WaitMs { ms: 1 }],
            memory: None, plan: None,
            observe_after: false,
        };
        let r = ex.run(&ask, &o);
        assert_eq!((r.status, r.executed), (BatchStatus::NeedsUser, 1));

        let bank = ActionBatch { observation_seq: 4, actions: vec![Action::OpenTarget { target: "https://banking.dkb.de".into() }], memory: None, plan: None, observe_after: false };
        assert_eq!(ex.run(&bank, &o).status, BatchStatus::Blocked(BlockReason::Banking));

        let mut captcha = o.clone();
        captcha.blocked = Some(BlockReason::Captcha);
        let any = ActionBatch { observation_seq: 4, actions: vec![Action::WaitMs { ms: 1 }], memory: None, plan: None, observe_after: false };
        assert_eq!(ex.run(&any, &captcha).status, BatchStatus::Blocked(BlockReason::Captcha));

        ex.cancel.store(true, Ordering::SeqCst);
        assert_eq!(ex.run(&any, &o).status, BatchStatus::Interrupted);
    }
}
