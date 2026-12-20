//! Dedicated COM/UIA desktop worker thread shared by both the Opal floating bar (`TaskOrchestrator`)
//! and T3 Code MCP clients (`PipeServer`).

use std::collections::VecDeque;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{Context, Result, anyhow};
use opal_browser::AgentBrowser;
use opal_core::{
    Action, ActionBatch, BatchReport, BatchStatus, BlockReason, ExecTarget, NEEDS_FOREGROUND,
    ScreenObservation, Screenshot, WindowInfo, safety,
};
use opal_desktop::exec::switches_window;
use opal_desktop::uia_bg::BackgroundUia;
use opal_desktop::{Executor, ScanOptions, UiaScanner};
use tokio::sync::oneshot;

const MAX_OBS_HISTORY: usize = 8;

/// Outcome of `DesktopBackend::open`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenResult {
    Ok,
    Blocked(BlockReason),
}

/// Async abstraction over the Windows desktop worker so runtime/daemon logic can be tested cleanly.
pub trait DesktopBackend: Send + Sync + 'static {
    fn observe(&self, screenshot: bool) -> impl Future<Output = Result<ScreenObservation>> + Send;

    /// `cancel` is the operation's own token, admitted by the runtime; setting it stops the batch.
    fn execute_batch(
        &self,
        batch: ActionBatch,
        explicit_obs: Option<ScreenObservation>,
        cancel: Arc<AtomicBool>,
    ) -> impl Future<Output = Result<BatchReport>> + Send;

    fn screenshot(&self) -> impl Future<Output = Result<Screenshot>> + Send;

    fn open(&self, target: String, cancel: Arc<AtomicBool>) -> impl Future<Output = Result<OpenResult>> + Send;

    fn list_windows(&self) -> impl Future<Output = Result<Vec<WindowInfo>>> + Send;

    fn focus_window(&self, query: String, cancel: Arc<AtomicBool>) -> impl Future<Output = Result<()>> + Send;

    fn read_page(&self) -> impl Future<Output = Result<String>> + Send;

    fn read_clipboard(&self) -> impl Future<Output = Result<String>> + Send;

    fn read_file(&self, path: String) -> impl Future<Output = Result<String>> + Send;

    // Background mode: the agent browser and UIA patterns only, never the user's mouse,
    // keyboard focus, foreground window or clipboard.

    /// New agent-browser tab, or `None` after `show` opened a visible login window.
    fn bg_open(&self, url: String, show: bool) -> impl Future<Output = Result<Option<ExecTarget>>> + Send;

    fn bg_observe(&self, target: ExecTarget, screenshot: bool) -> impl Future<Output = Result<ScreenObservation>> + Send;

    fn bg_execute(
        &self,
        target: ExecTarget,
        batch: ActionBatch,
        cancel: Arc<AtomicBool>,
    ) -> impl Future<Output = Result<BatchReport>> + Send;

    fn bg_read_page(&self, target: ExecTarget) -> impl Future<Output = Result<String>> + Send;

    fn bg_screenshot(&self, target: ExecTarget) -> impl Future<Output = Result<Screenshot>> + Send;

    /// Closes the agent browser (idle, `opal_stop`, "Stopp Opal", quit).
    fn bg_shutdown(&self) -> impl Future<Output = ()> + Send;
}

type BgUiaJob = Box<dyn FnOnce(&mut BackgroundUia) + Send>;

enum WorkerCmd {
    Observe {
        screenshot: bool,
        reply: oneshot::Sender<Result<ScreenObservation>>,
    },
    ExecuteBatch {
        cancel: Arc<AtomicBool>,
        batch: ActionBatch,
        explicit_obs: Option<Box<ScreenObservation>>,
        reply: oneshot::Sender<Result<BatchReport>>,
    },
    Screenshot {
        reply: oneshot::Sender<Result<Screenshot>>,
    },
    Open {
        cancel: Arc<AtomicBool>,
        target: String,
        reply: oneshot::Sender<Result<OpenResult>>,
    },
    ListWindows {
        reply: oneshot::Sender<Result<Vec<WindowInfo>>>,
    },
    FocusWindow {
        cancel: Arc<AtomicBool>,
        query: String,
        reply: oneshot::Sender<Result<()>>,
    },
    ReadPage {
        reply: oneshot::Sender<Result<String>>,
    },
    ReadClipboard {
        reply: oneshot::Sender<Result<String>>,
    },
    ReadFile {
        path: String,
        reply: oneshot::Sender<Result<String>>,
    },
    Shutdown,
}

/// Owns the dedicated UIA COM thread holding `UiaScanner` (`!Send`) and `Executor`.
pub struct DesktopWorker {
    tx: mpsc::Sender<WorkerCmd>,
    /// Token of the latest operation sent, so dropping the worker stops it instead of waiting.
    latest: Mutex<Arc<AtomicBool>>,
    handle: Option<JoinHandle<()>>,
    browser: AgentBrowser,
    /// Second COM thread owning `BackgroundUia`, so native background batches never queue
    /// behind foreground work on the first one.
    bg_uia: mpsc::Sender<BgUiaJob>,
}

impl DesktopWorker {
    /// Spawns the dedicated COM/UIA worker thread and waits until `UiaScanner` initializes.
    pub fn spawn(on_click: Option<Box<dyn Fn(i32, i32) + Send>>) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<WorkerCmd>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();

        let handle = std::thread::Builder::new()
            .name("opal-desktop-worker".into())
            .spawn(move || run_worker(rx, ready_tx, on_click))
            .context("spawn desktop worker thread")?;

        ready_rx
            .recv()
            .context("desktop worker exited during startup")??;

        Ok(Self {
            tx,
            latest: Mutex::default(),
            handle: Some(handle),
            browser: AgentBrowser::new(),
            bg_uia: spawn_bg_uia()?,
        })
    }

    async fn on_bg_uia<R: Send + 'static>(&self, job: impl FnOnce(&mut BackgroundUia) -> R + Send + 'static) -> Result<R> {
        let (reply, rx) = oneshot::channel();
        self.bg_uia
            .send(Box::new(move |uia| {
                let _ = reply.send(job(uia));
            }))
            .map_err(|_| anyhow!("background UIA unavailable"))?;
        rx.await.context("background UIA dropped its reply")
    }

    fn track(&self, cancel: &Arc<AtomicBool>) -> Arc<AtomicBool> {
        *self.latest.lock().unwrap_or_else(|e| e.into_inner()) = cancel.clone();
        cancel.clone()
    }
}

impl DesktopBackend for DesktopWorker {
    async fn observe(&self, screenshot: bool) -> Result<ScreenObservation> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(WorkerCmd::Observe { screenshot, reply })
            .map_err(|_| anyhow!("desktop worker channel closed"))?;
        rx.await.context("desktop worker dropped observe reply")?
    }

    async fn execute_batch(
        &self,
        batch: ActionBatch,
        explicit_obs: Option<ScreenObservation>,
        cancel: Arc<AtomicBool>,
    ) -> Result<BatchReport> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(WorkerCmd::ExecuteBatch {
                cancel: self.track(&cancel),
                batch,
                explicit_obs: explicit_obs.map(Box::new),
                reply,
            })
            .map_err(|_| anyhow!("desktop worker channel closed"))?;
        rx.await.context("desktop worker dropped batch reply")?
    }

    async fn screenshot(&self) -> Result<Screenshot> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(WorkerCmd::Screenshot { reply })
            .map_err(|_| anyhow!("desktop worker channel closed"))?;
        rx.await.context("desktop worker dropped screenshot reply")?
    }

    async fn open(&self, target: String, cancel: Arc<AtomicBool>) -> Result<OpenResult> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(WorkerCmd::Open { cancel: self.track(&cancel), target, reply })
            .map_err(|_| anyhow!("desktop worker channel closed"))?;
        rx.await.context("desktop worker dropped open reply")?
    }

    async fn list_windows(&self) -> Result<Vec<WindowInfo>> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(WorkerCmd::ListWindows { reply })
            .map_err(|_| anyhow!("desktop worker channel closed"))?;
        rx.await.context("desktop worker dropped list_windows reply")?
    }

    async fn focus_window(&self, query: String, cancel: Arc<AtomicBool>) -> Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(WorkerCmd::FocusWindow { cancel: self.track(&cancel), query, reply })
            .map_err(|_| anyhow!("desktop worker channel closed"))?;
        rx.await.context("desktop worker dropped focus_window reply")?
    }

    async fn read_page(&self) -> Result<String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(WorkerCmd::ReadPage { reply })
            .map_err(|_| anyhow!("desktop worker channel closed"))?;
        rx.await.context("desktop worker dropped read_page reply")?
    }

    async fn read_clipboard(&self) -> Result<String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(WorkerCmd::ReadClipboard { reply })
            .map_err(|_| anyhow!("desktop worker channel closed"))?;
        rx.await.context("desktop worker dropped read_clipboard reply")?
    }

    async fn read_file(&self, path: String) -> Result<String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(WorkerCmd::ReadFile { path, reply })
            .map_err(|_| anyhow!("desktop worker channel closed"))?;
        rx.await.context("desktop worker dropped read_file reply")?
    }

    async fn bg_open(&self, url: String, show: bool) -> Result<Option<ExecTarget>> {
        if show {
            self.browser.show_for_login(&url).await.map(|()| None)
        } else {
            self.browser.open(&url).await.map(|tab| Some(ExecTarget::Tab { tab }))
        }
    }

    async fn bg_observe(&self, target: ExecTarget, screenshot: bool) -> Result<ScreenObservation> {
        match target {
            ExecTarget::Tab { tab } => self.browser.observe(&tab, screenshot).await,
            // Native windows have no background pixels: GDI capture would show the user's windows.
            ExecTarget::Window { hwnd } => {
                self.on_bg_uia(move |uia| uia.observe(hwnd, next_bg_seq())).await?
            }
        }
    }

    async fn bg_execute(&self, target: ExecTarget, batch: ActionBatch, cancel: Arc<AtomicBool>) -> Result<BatchReport> {
        match target {
            ExecTarget::Tab { tab } => Ok(self.browser.execute(&tab, &batch, cancel).await),
            ExecTarget::Window { hwnd } => {
                self.on_bg_uia(move |uia| {
                    let mut report = uia.execute(hwnd, &batch, &cancel);
                    // Same contract as the foreground worker: a fresh observation saves a round trip.
                    if batch.observe_after && !matches!(report.status, BatchStatus::Done | BatchStatus::Interrupted) {
                        report.observation = uia.observe(hwnd, next_bg_seq()).ok();
                    }
                    report
                })
                .await
            }
        }
    }

    async fn bg_read_page(&self, target: ExecTarget) -> Result<String> {
        match target {
            ExecTarget::Tab { tab } => self.browser.read_page(&tab).await,
            ExecTarget::Window { hwnd } => self.on_bg_uia(move |uia| uia.read_page(hwnd)).await?,
        }
    }

    async fn bg_screenshot(&self, target: ExecTarget) -> Result<Screenshot> {
        match target {
            ExecTarget::Tab { tab } => self.browser.screenshot(&tab).await,
            ExecTarget::Window { .. } => {
                Err(anyhow!("{NEEDS_FOREGROUND}: native windows have no background screenshot, use opal_read_page or opal_observe"))
            }
        }
    }

    async fn bg_shutdown(&self) {
        self.browser.shutdown().await;
    }
}

fn next_bg_seq() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn spawn_bg_uia() -> Result<mpsc::Sender<BgUiaJob>> {
    let (tx, rx) = mpsc::channel::<BgUiaJob>();
    std::thread::Builder::new()
        .name("opal-background-uia".into())
        .spawn(move || {
            opal_desktop::ensure_dpi_awareness();
            // A failed init closes the channel, so every native background call errs cleanly.
            match BackgroundUia::new() {
                Ok(mut uia) => rx.iter().for_each(|job| job(&mut uia)),
                Err(e) => tracing::warn!(error = %e, "background UIA unavailable"),
            }
        })
        .context("spawn background UIA thread")?;
    Ok(tx)
}

impl Drop for DesktopWorker {
    fn drop(&mut self) {
        self.latest.lock().unwrap_or_else(|e| e.into_inner()).store(true, Ordering::SeqCst);
        let _ = self.tx.send(WorkerCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn run_worker(
    rx: mpsc::Receiver<WorkerCmd>,
    ready_tx: mpsc::Sender<Result<()>>,
    on_click: Option<Box<dyn Fn(i32, i32) + Send>>,
) {
    opal_desktop::ensure_dpi_awareness();
    let scanner = match UiaScanner::new(ScanOptions::default()) {
        Ok(s) => {
            let _ = ready_tx.send(Ok(()));
            s
        }
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };

    let mut executor = Executor::new(Arc::default());
    executor.on_click = on_click;

    let mut next_seq: u64 = 1;
    let mut history: VecDeque<ScreenObservation> = VecDeque::with_capacity(MAX_OBS_HISTORY);

    let push_obs = |history: &mut VecDeque<ScreenObservation>, obs: ScreenObservation| {
        if history.len() >= MAX_OBS_HISTORY {
            history.pop_front();
        }
        history.push_back(obs);
    };

    while let Ok(cmd) = rx.recv() {
        match cmd {
            WorkerCmd::Observe { screenshot, reply } => {
                let seq = next_seq;
                next_seq += 1;
                let res = opal_desktop::observe(&scanner, seq, screenshot);
                if let Ok(ref obs) = res {
                    push_obs(&mut history, obs.clone());
                }
                let _ = reply.send(res);
            }
            WorkerCmd::ExecuteBatch {
                cancel,
                batch,
                explicit_obs,
                reply,
            } => {
                executor.cancel = cancel;
                let uses_targets = batch.actions.iter().any(|a| {
                    matches!(
                        a,
                        Action::Click { .. }
                            | Action::DoubleClick { .. }
                            | Action::Scroll { target: Some(_), .. }
                    )
                });
                let resolved_obs = explicit_obs
                    .map(|b| *b)
                    .or_else(|| history.iter().rev().find(|o| o.seq == batch.observation_seq).cloned())
                    .or_else(|| history.back().cloned());

                let obs = match resolved_obs {
                    Some(o) => o,
                    None if !uses_targets => ScreenObservation {
                        seq: batch.observation_seq,
                        window: None,
                        url: None,
                        elements: Vec::new(),
                        visible_text: Vec::new(),
                        screenshot: None,
                        blocked: None,
                        scan_ms: 0,
                    },
                    None => {
                        let _ = reply.send(Ok(BatchReport {
                            executed: 0,
                            status: BatchStatus::Failed,
                            error: Some("no observation yet; call observe first".into()),
                            observation: None,
                            read_output: None,
                        }));
                        continue;
                    }
                };

                let mut schedule = ScanSchedule::new(&obs);
                let mut report = executor.run_guarded_with_action(&batch, &obs, || reply.is_closed(), |action| {
                    let idx = batch.actions.iter().position(|a| std::ptr::eq(a, action)).unwrap_or(0);
                    let live = live_foreground()?;
                    if !schedule.before(&batch.actions, idx, &live)? {
                        return Ok(None);
                    }
                    let scanned = opal_desktop::observe(&scanner, 0, false)?;
                    let window = scanned.window.context("no foreground window")?;
                    // Re-read once the scan is done: input only goes to the window that was scanned.
                    let after = live_foreground()?;
                    anyhow::ensure!(
                        window.hwnd == live.0 && after.0 == live.0,
                        "foreground changed during safety check"
                    );
                    schedule.scanned(after);
                    Ok(scanned.blocked)
                });

                let should_observe_after = batch.observe_after
                    && !matches!(report.status, BatchStatus::Done | BatchStatus::Interrupted);
                if should_observe_after {
                    let seq = next_seq;
                    next_seq += 1;
                    match opal_desktop::observe(&scanner, seq, false) {
                        Ok(fresh) => {
                            push_obs(&mut history, fresh.clone());
                            report.observation = Some(fresh);
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "observe_after failed");
                        }
                    }
                }
                let _ = reply.send(Ok(report));
            }
            WorkerCmd::Screenshot { reply } => {
                let rect = opal_desktop::windows_mgr::foreground().map_or_else(
                    opal_desktop::capture::primary_monitor_rect,
                    opal_desktop::windows_mgr::capture_rect,
                );
                let _ = reply.send(opal_desktop::capture::capture_rect(
                    rect,
                    opal_desktop::capture::MAX_WIDTH,
                ));
            }
            WorkerCmd::Open { cancel, target, reply } => {
                let res = if safety::is_banking_url(&target) {
                    Ok(OpenResult::Blocked(BlockReason::Banking))
                } else {
                    executor.cancel = cancel;
                    switch_window(&mut executor, Action::OpenTarget { target }, || reply.is_closed())
                };
                let _ = reply.send(res);
            }
            WorkerCmd::ListWindows { reply } => {
                let _ = reply.send(Ok(opal_desktop::windows_mgr::list_windows()));
            }
            WorkerCmd::FocusWindow { cancel, query, reply } => {
                executor.cancel = cancel;
                let res = switch_window(&mut executor, Action::FocusWindow { query }, || reply.is_closed())
                    .and_then(|r| match r {
                        OpenResult::Ok => Ok(()),
                        OpenResult::Blocked(reason) => Err(anyhow!("blocked: {reason:?}")),
                    });
                let _ = reply.send(res);
            }
            WorkerCmd::ReadPage { reply } => {
                let _ = reply.send(opal_desktop::read_foreground_page(&scanner));
            }
            WorkerCmd::ReadClipboard { reply } => {
                let _ = reply.send(opal_desktop::read_channel::read_clipboard_text());
            }
            WorkerCmd::ReadFile { path, reply } => {
                let _ = reply.send(opal_desktop::read_channel::read_local_file(&path));
            }
            WorkerCmd::Shutdown => break,
        }
    }
}

fn live_foreground() -> Result<(u64, String)> {
    let (hwnd, title) = opal_desktop::windows_mgr::foreground_hwnd_and_title().context("no foreground window")?;
    Ok((hwnd as usize as u64, title))
}

/// Which input actions of a batch need a full UIA safety scan of the live foreground first.
struct ScanSchedule {
    planned_hwnd: u64,
    /// Window and title of the last scan in this batch. A cached or historical observation never
    /// counts, so the first input always gets a fresh scan.
    last_safe: Option<(u64, String)>,
    dom_changed: bool,
    next: usize,
}

impl ScanSchedule {
    fn new(obs: &ScreenObservation) -> Self {
        Self { planned_hwnd: obs.window.as_ref().map_or(0, |w| w.hwnd), last_safe: None, dom_changed: false, next: 0 }
    }

    /// `Ok(true)` when `actions[idx]` needs a scan first. Errs when input would land elsewhere than planned.
    fn before(&mut self, actions: &[Action], idx: usize, live: &(u64, String)) -> Result<bool> {
        // A captcha can load during a wait without any title or HWND change.
        let waited = actions.get(self.next..idx).unwrap_or_default().iter().any(|a| matches!(a, Action::WaitMs { .. }));
        self.next = idx + 1;
        // After a launch or focus, the executor binds input to the window that switch confirmed.
        let planned = if actions[..idx].iter().any(switches_window) { 0 } else { self.planned_hwnd };
        let due = needs_safety_scan(planned, self.last_safe.as_ref(), live, self.dom_changed || waited)?;
        self.dom_changed = changes_dom(&actions[idx]);
        Ok(due)
    }

    fn scanned(&mut self, live: (u64, String)) {
        self.last_safe = Some(live);
    }
}

/// Clicks and navigation or submit keys can load a captcha or banking page without a title change.
fn changes_dom(action: &Action) -> bool {
    match action {
        Action::Click { .. } | Action::DoubleClick { .. } => true,
        Action::PressKeys { keys } => keys.iter().any(|k| {
            matches!(k.to_ascii_lowercase().as_str(), "enter" | "return" | "tab" | "esc" | "escape" | "f5" | "alt" | "backspace")
        }),
        _ => false,
    }
}

/// Per-step foreground guard from a ~0.05 ms HWND and title read. Errs when input would land in
/// another window than the observation was planned on; `Ok(true)` when a full UIA safety scan is due.
fn needs_safety_scan(
    planned_hwnd: u64,
    last_safe: Option<&(u64, String)>,
    live: &(u64, String),
    dom_changed: bool,
) -> Result<bool> {
    anyhow::ensure!(
        planned_hwnd == 0 || live.0 == planned_hwnd,
        "foreground changed since the observation; observe again"
    );
    Ok(dom_changed || last_safe != Some(live))
}

/// Launch or focus as a one-action batch, so `opal_stop`, `Escape` and a replacing task interrupt it.
fn switch_window(executor: &mut Executor, action: Action, abandoned: impl Fn() -> bool) -> Result<OpenResult> {
    let batch = ActionBatch { observation_seq: 0, actions: vec![action], observe_after: false, memory: None, plan: None };
    let obs = ScreenObservation {
        seq: 0, window: None, url: None, elements: Vec::new(), visible_text: Vec::new(), screenshot: None, blocked: None, scan_ms: 0,
    };
    let report = executor.run_guarded(&batch, &obs, abandoned, || Ok(None));
    match report.status {
        BatchStatus::Completed | BatchStatus::Done => Ok(OpenResult::Ok),
        BatchStatus::Blocked(reason) => Ok(OpenResult::Blocked(reason)),
        BatchStatus::Interrupted => Err(anyhow!("interrupted")),
        BatchStatus::Failed | BatchStatus::NeedsUser => {
            Err(anyhow!(report.error.unwrap_or_else(|| "window action failed".into())))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreground_guard_rescans_only_on_window_or_dom_change() {
        let chrome = (7, "LinkedIn".to_string());
        // Fresh observation, same window: no UIA rescan before action 0 or between typing steps.
        assert!(!needs_safety_scan(7, Some(&chrome), &chrome, false).unwrap());
        // A click before this step, or a new title, needs the full scan.
        assert!(needs_safety_scan(7, Some(&chrome), &chrome, true).unwrap());
        assert!(needs_safety_scan(7, Some(&chrome), &(7, "Captcha".into()), false).unwrap());
        // A different foreground than planned never receives input from a cached observation.
        assert!(needs_safety_scan(7, Some(&chrome), &(9, "LinkedIn".into()), false).is_err());
        // Unknown plan window or a launch earlier in the batch: only the scan guards it.
        assert!(needs_safety_scan(0, None, &(9, "Edge".into()), false).unwrap());

        assert!(changes_dom(&Action::Click { target: opal_core::Target::Element { element: 1 } }));
        assert!(changes_dom(&Action::PressKeys { keys: vec!["Enter".into()] }));
        assert!(!changes_dom(&Action::PressKeys { keys: vec!["down".into()] }));
        assert!(!changes_dom(&Action::TypeText { text: "abc".into() }));
        assert!(!changes_dom(&Action::Scroll { target: None, dx: 0, dy: 3 }));
    }

    #[test]
    fn cancelled_open_and_focus_never_touch_the_desktop() {
        let mut executor = Executor::new(Arc::new(AtomicBool::new(true)));
        for action in [
            Action::OpenTarget { target: "notepad".into() },
            Action::FocusWindow { query: "opal-missing-window-5d1c".into() },
        ] {
            let err = switch_window(&mut executor, action, || false).unwrap_err();
            assert_eq!(err.to_string(), "interrupted");
        }
        executor.cancel = Arc::default();
        let err = switch_window(&mut executor, Action::FocusWindow { query: "opal-missing-window-5d1c".into() }, || false);
        assert!(err.unwrap_err().to_string().contains("no window matches"));
    }

    #[test]
    fn dropping_the_worker_stops_the_latest_operation() {
        let (tx, _rx) = mpsc::channel();
        let worker = DesktopWorker { tx, latest: Mutex::default(), handle: None, browser: AgentBrowser::new(), bg_uia: mpsc::channel().0 };
        let token = worker.track(&Arc::new(AtomicBool::new(false)));
        drop(worker);
        assert!(token.load(Ordering::SeqCst));
    }

    #[test]
    fn cached_observations_and_waits_always_get_a_fresh_scan() {
        let chrome = (7, "LinkedIn".to_string());
        let obs = ScreenObservation {
            seq: 3,
            window: Some(WindowInfo { hwnd: 7, title: "LinkedIn".into(), process: "chrome.exe".into(), rect: Default::default() }),
            url: None, elements: Vec::new(), visible_text: Vec::new(), screenshot: None, blocked: None, scan_ms: 0,
        };
        let typing = || Action::TypeText { text: "a".into() };
        let actions = [typing(), typing(), Action::WaitMs { ms: 500 }, typing(), typing()];
        let mut schedule = ScanSchedule::new(&obs);
        // The plan's observation may be minutes old: the first input scans even on the same window.
        assert!(schedule.before(&actions, 0, &chrome).unwrap());
        schedule.scanned(chrome.clone());
        assert!(!schedule.before(&actions, 1, &chrome).unwrap());
        // After a wait, an async captcha may be on screen: scan again.
        assert!(schedule.before(&actions, 3, &chrome).unwrap());
        schedule.scanned(chrome.clone());
        assert!(!schedule.before(&actions, 4, &chrome).unwrap());
        // Another window than planned never receives input.
        let mut schedule = ScanSchedule::new(&obs);
        assert!(schedule.before(&actions, 0, &(9, "LinkedIn".into())).is_err());
        // After a focus, the live window may differ; the scan and the executor's destination guard it.
        let switched = [Action::FocusWindow { query: "Edge".into() }, typing()];
        let mut schedule = ScanSchedule::new(&obs);
        assert!(schedule.before(&switched, 1, &(9, "Edge".into())).unwrap());
    }
}
