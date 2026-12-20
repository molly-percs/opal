//! Complete async autonomous loop:
//! `Observe -> Safety Gate -> Optional Decision2 fast pick/speech gate -> Brain Batch Plan -> Execute -> Loop`,
//! plus mid-run voice utterance injection (`inject_voice_utterance`).

use std::collections::{HashSet, VecDeque};
use std::future::Future;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use base64::Engine;
use opal_core::safety::{self, SanitizedAuditEntry};
use opal_core::{
    Action, ActionBatch, AgentState, BatchReport, BatchStatus, BlockReason, EffortLevel, ModelId,
    QuestionPrompt, Rect, RunSession, ScreenObservation, Screenshot, Target, WindowInfo,
};
use tokio::sync::watch;

use crate::decision2::{DirectReflex, GeminiDecision2, MIN_CLICK_CONFIDENCE, is_interactive_role, looks_multi_step};
use crate::prompt::{self, MAX_HISTORY_TURNS, TurnSummary};
use crate::runner::{BrainError, BrainPlanner, CliBrainRunner, PlanRequest, T3Delegation};

/// Minimum meaningful labeled UIA controls to treat a screen as UIA-rich and skip heavy screenshots.
pub const RICH_UIA_MIN_ELEMENTS: usize = 6;

/// Bridge between the autonomous brain loop and the real Windows desktop + UI overlay.
pub trait DesktopBridge: Send + Sync + 'static {
    /// Captures the foreground window UIA tree and optional JPEG screenshot.
    fn observe(&self, screenshot: bool) -> impl Future<Output = Result<ScreenObservation>> + Send;

    /// Visible user windows in foreground order. Older bridges can omit discovery.
    fn list_windows(&self) -> impl Future<Output = Result<Vec<WindowInfo>>> + Send {
        async { Ok(Vec::new()) }
    }

    /// Raw JPEG of the unchanged foreground frame, clipped to its monitor and
    /// downscaled to at most 1280 px wide, as in opal_desktop::capture.
    fn screenshot_only(&self) -> Result<Vec<u8>> {
        anyhow::bail!("screenshot_only not implemented")
    }

    /// Async workers with native Screenshot metadata can override this directly.
    /// Return an error if the foreground changed so UIA and pixels are refreshed together.
    fn screenshot_for(&self, obs: &ScreenObservation) -> impl Future<Output = Result<Screenshot>> + Send {
        async move {
            let jpeg = self.screenshot_only()?;
            let mut frame = obs.window.as_ref().context("missing screenshot window")?.rect;
            if let Some(monitor) = self.monitor_rect(frame) {
                frame.left = frame.left.max(monitor.left);
                frame.top = frame.top.max(monitor.top);
                frame.right = frame.right.min(monitor.right);
                frame.bottom = frame.bottom.min(monitor.bottom);
            }
            anyhow::ensure!(!frame.is_empty() && !jpeg.is_empty(), "empty screenshot");
            let width = (frame.width() as u32).min(1280);
            let height = (frame.height() as u64 * u64::from(width) / frame.width() as u64).max(1) as u32;
            Ok(Screenshot {
                mime: "image/jpeg".into(),
                base64: base64::engine::general_purpose::STANDARD.encode(jpeg),
                width, height, scale: width as f32 / frame.width() as f32,
                origin_x: frame.left, origin_y: frame.top,
            })
        }
    }

    /// Executes an `ActionBatch` against `obs` (the observation matching `batch.observation_seq`).
    fn execute_batch(
        &self,
        batch: &ActionBatch,
        obs: &ScreenObservation,
    ) -> impl Future<Output = Result<BatchReport>> + Send;

    /// Displays an `AskUser` or `Handover` card and awaits the user's answer (`None` if cancelled).
    fn ask_user(
        &self,
        prompt: QuestionPrompt,
    ) -> impl Future<Output = Result<Option<String>>> + Send;

    /// Notifies the overlay/tray of state transitions (driving the screen-edge halo color).
    fn on_state_change(&self, _state: AgentState) -> impl Future<Output = ()> + Send {
        async {}
    }

    /// Receives a sanitized audit entry for each executed action (zero plaintext user data).
    fn on_audit(&self, _entry: SanitizedAuditEntry) -> impl Future<Output = ()> + Send {
        async {}
    }

    /// Emits a short human-readable live status for the floating morphing pill (`"thinking"` | `"acting"`).
    fn on_activity(&self, _phase: &'static str, _text: String) -> impl Future<Output = ()> + Send {
        async {}
    }

    /// Physical rect of the monitor showing `window`, for the `[FULLSCREEN]` / `[MAXIMIZED]` tag.
    fn monitor_rect(&self, window: Rect) -> Option<Rect> {
        live_monitor_rect(window)
    }
}

#[cfg(windows)]
fn live_monitor_rect(window: Rect) -> Option<Rect> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromRect};
    if window.is_empty() {
        return None;
    }
    let r = RECT { left: window.left, top: window.top, right: window.right, bottom: window.bottom };
    let mut mi = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
    // SAFETY: both pointers are valid locals for the duration of the calls.
    let ok = unsafe { GetMonitorInfoW(MonitorFromRect(&r, MONITOR_DEFAULTTONEAREST), &mut mi) }.as_bool();
    let m = mi.rcMonitor;
    ok.then_some(Rect { left: m.left, top: m.top, right: m.right, bottom: m.bottom })
}

#[cfg(not(windows))]
fn live_monitor_rect(_window: Rect) -> Option<Rect> {
    None
}

const INVALID_OUTPUT_NOTE: &str = "Deine letzte Antwort war kein gültiges ActionBatch-JSON. Antworte ausschließlich mit einem JSON-Objekt {\"observation_seq\": ..., \"actions\": [...]}.";
/// Shown to the planner after the loop guard swallowed a batch. At most 200 chars: the prompt truncates notes.
const LOOP_WARNING: &str = "LOOP-WARNUNG: Dein Plan hätte eine Aktion oder einen Umschalter wie F11 wiederholt und lief NICHT. \
Prüfe alle Teilziele. Nur wenn alle erfüllt sind: done. Nicht erneut umschalten.";
/// Shown once when the planner sends done while its PLAN still has open items. At most 200 chars.
const PLAN_REMINDER: &str = "PLAN-ERINNERUNG: Dein PLAN hat noch offene [ ] Punkte und done lief NICHT. \
Erledige sie oder hake sie im plan ab, dann done.";
const LOOP_QUESTION: &str = "Ich drehe mich im Kreis und habe die Wiederholung gestoppt. Wie soll ich weitermachen?";
/// Executed batches remembered for repeat detection; 4 covers A, B, A, B.
const RECENT_BATCHES: usize = 4;
/// Name fragments of caption and player buttons that flip maximize or fullscreen.
const WINDOW_TOGGLE_NAMES: &[&str] = &["maximi", "wiederherstell", "restore", "vollbild", "fullscreen", "full screen", "full-screen"];

/// Catches the planner re-sending a window toggle, or replaying a batch on a screen where it already ran.
#[derive(Default)]
struct LoopGuard {
    /// Windows that already received a fullscreen or maximize toggle this run.
    toggled: HashSet<u64>,
    /// Screen fingerprint and non-wait actions of the last executed batches.
    recent: VecDeque<(ScreenFingerprint, Vec<Action>)>,
    warned: bool,
}

impl LoopGuard {
    fn would_loop(&self, batch: &ActionBatch, obs: &ScreenObservation) -> bool {
        let toggles = batch.actions.iter().filter(|a| is_window_toggle(a, obs)).count();
        if toggles > 1 || (toggles == 1 && self.toggled.contains(&window_id(obs))) {
            return true;
        }
        let acts = core_actions(batch);
        // Waiting out a slow page, asking and finishing are never a loop.
        if acts.is_empty() || acts.iter().any(|a| matches!(a, Action::Done { .. } | Action::AskUser { .. })) {
            return false;
        }
        let fp = screen_fingerprint(obs);
        self.recent.iter().any(|(f, a)| *a == acts && f.matches(&fp))
    }

    /// Remembers an executed batch; returns whether it toggled the window.
    fn record(&mut self, batch: &ActionBatch, executed: u32, obs: &ScreenObservation) -> bool {
        let ran = &batch.actions[..(executed as usize).min(batch.actions.len())];
        let toggled = ran.iter().any(|a| is_window_toggle(a, obs));
        if toggled {
            self.toggled.insert(window_id(obs));
        }
        if self.recent.len() == RECENT_BATCHES {
            self.recent.pop_front();
        }
        self.recent.push_back((screen_fingerprint(obs), core_actions(batch)));
        toggled
    }
}

fn window_id(obs: &ScreenObservation) -> u64 {
    obs.window.as_ref().map_or(0, |w| w.hwnd)
}

fn changed_context(before: &ScreenObservation, after: &ScreenObservation) -> bool {
    let changed = |a: &str, b: &str| !a.trim().is_empty() && !b.trim().is_empty() && a != b;
    before.window.as_ref().zip(after.window.as_ref()).is_some_and(|(a, b)| {
        (a.hwnd != 0 && b.hwnd != 0 && a.hwnd != b.hwnd) || changed(&a.title, &b.title)
    }) || before.url.as_deref().zip(after.url.as_deref()).is_some_and(|(a, b)| changed(a, b))
}

fn is_read_action(action: &Action) -> bool {
    matches!(action, Action::ReadPage | Action::ReadClipboard | Action::ReadFile { .. })
}

/// Short, user-friendly German description of the next action batch for the live floating pill.
/// Never echoes typed text or sensitive paths.
fn describe_batch_activity(batch: &ActionBatch, obs: &ScreenObservation) -> Option<String> {
    let first = batch
        .actions
        .iter()
        .find(|a| !matches!(a, Action::WaitMs { .. }))?;
    let trunc = |s: &str, max: usize| -> String {
        let clean = prompt::sanitize_user_text(s);
        let mut chars = clean.chars();
        let head: String = chars.by_ref().take(max).collect();
        if chars.next().is_some() { format!("{head}…") } else { head }
    };
    let text = match first {
        Action::OpenTarget { target } => {
            let short = target
                .trim()
                .trim_start_matches("https://")
                .trim_start_matches("http://")
                .trim_start_matches("www.")
                .split('/')
                .next()
                .unwrap_or(target);
            format!("Öffne {}", trunc(short, 28))
        }
        Action::FocusWindow { query } => format!("Wechsle zu {}", trunc(query, 26)),
        Action::Click { target } | Action::DoubleClick { target } => match target {
            Target::Element { element } => obs
                .element(*element)
                .map(|e| e.name.trim())
                .filter(|n| !n.is_empty())
                .map(|n| format!("Klicke auf {}", trunc(n, 26)))
                .unwrap_or_else(|| "Klicke auf Element".into()),
            Target::Point { .. } => "Klicke auf Bildschirm".into(),
        },
        Action::TypeText { .. } => "Tippe Text ein".into(),
        Action::PressKeys { keys } => {
            let norm: Vec<String> = keys.iter().map(|k| k.trim().to_ascii_lowercase()).collect();
            let joined = norm.join("+");
            match joined.as_str() {
                "ctrl+w" => "Schließe Tab".into(),
                "ctrl+t" => "Neuer Tab".into(),
                "ctrl+l" => "Fokussiere Adresszeile".into(),
                "ctrl+c" => "Kopiere".into(),
                "ctrl+v" => "Füge ein".into(),
                "ctrl+z" => "Rückgängig".into(),
                "f5" => "Lade Seite neu".into(),
                "alt+left" => "Gehe zurück".into(),
                "alt+right" => "Gehe vorwärts".into(),
                "alt+tab" => "Wechsle Fenster".into(),
                "f11" => "Schalte Vollbild um".into(),
                _ => "Sende Tastenkürzel".into(),
            }
        }
        Action::Scroll { dy, .. } => {
            if *dy >= 0 { "Scrolle runter".into() } else { "Scrolle hoch".into() }
        }
        Action::ReadPage => "Lese Seite".into(),
        Action::ReadClipboard => "Lese Zwischenablage".into(),
        Action::ReadFile { .. } => "Lese Datei".into(),
        Action::Done { .. } | Action::AskUser { .. } | Action::WaitMs { .. } => return None,
    };
    Some(text)
}

fn core_actions(batch: &ActionBatch) -> Vec<Action> {
    batch.actions.iter().filter(|a| !matches!(a, Action::WaitMs { .. })).cloned().collect()
}

/// Compare pixels when both observations have them. Adding the first JPEG on
/// a retry does not by itself make a repeated click safe.
struct ScreenFingerprint {
    uia: u64,
    image: Option<u64>,
}

impl ScreenFingerprint {
    fn matches(&self, other: &Self) -> bool {
        self.uia == other.uia && self.image.zip(other.image).is_none_or(|(a, b)| a == b)
    }
}

fn screen_fingerprint(obs: &ScreenObservation) -> ScreenFingerprint {
    let mut h = DefaultHasher::new();
    if let Some(w) = &obs.window {
        (w.hwnd, &w.title, w.rect.left, w.rect.top, w.rect.right, w.rect.bottom).hash(&mut h);
    }
    obs.url.hash(&mut h);
    obs.visible_text.hash(&mut h);
    for e in &obs.elements {
        (&e.control_type, &e.name, &e.value, e.enabled, e.rect.left, e.rect.top, e.rect.right, e.rect.bottom).hash(&mut h);
    }
    let image = obs.screenshot.as_ref().map(|shot| {
        let mut pixels = DefaultHasher::new();
        shot.base64.hash(&mut pixels);
        pixels.finish()
    });
    ScreenFingerprint { uia: h.finish(), image }
}

/// F11, alt+enter, win+up/down or a maximize, restore or fullscreen button: a second one undoes the first.
fn is_window_toggle(action: &Action, obs: &ScreenObservation) -> bool {
    match action {
        Action::PressKeys { keys } => {
            let has = |names: &[&str]| keys.iter().any(|k| names.iter().any(|n| k.trim().eq_ignore_ascii_case(n)));
            has(&["f11"])
                || (has(&["alt"]) && has(&["enter", "return"]))
                || (has(&["win", "meta", "cmd", "super"]) && has(&["up", "down"]))
        }
        Action::Click { target: Target::Element { element } }
        | Action::DoubleClick { target: Target::Element { element } } => obs.element(*element).is_some_and(|e| {
            let name = e.name.to_lowercase();
            WINDOW_TOGGLE_NAMES.iter().any(|t| name.contains(t))
        }),
        _ => false,
    }
}

/// Done summary when the user asked for a big or fullscreen window and the screen already shows one.
fn big_window_reached(task: &str, notes: &[String], obs: &ScreenObservation, monitor: Option<Rect>) -> Option<String> {
    // Window geometry alone cannot prove a compound task or a later correction complete.
    if looks_multi_step(task) || notes.iter().any(|n| n.starts_with("USER")) {
        return None;
    }
    let mode = crate::prompt::window_mode(obs.window.as_ref()?.rect, monitor?)?;
    let asked = task.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
    let reached = match asked.as_str() {
        "vollbild" | "vollbildmodus" | "mach das fenster zum vollbild" | "mach vollbild"
        | "fullscreen" | "full screen" | "go fullscreen" | "enter fullscreen" => mode == "FULLSCREEN",
        "maximieren" | "maximiere das fenster" | "fenster maximieren" | "maximize" | "maximize window"
        | "maximize the window" => true,
        _ => false,
    };
    reached.then(|| {
        let state = if mode == "FULLSCREEN" { "im Vollbild" } else { "maximiert" };
        format!("Das Fenster ist {state}. Ich habe den Umschalter nicht noch einmal gedrückt, damit es so bleibt.")
    })
}

/// Tuning knobs for [`TaskOrchestrator`].
#[derive(Debug, Clone)]
pub struct OrchestratorConfig {
    /// Maximum observe-plan-execute iterations before ending the run.
    pub max_turns: u32,
    /// Consecutive planner or execution errors tolerated before aborting.
    pub max_consecutive_errors: u32,
    /// Always attach a screenshot on every observation instead of only when needed.
    pub always_screenshot: bool,
    /// Minimum Decision 2 confidence required for a fast single-click reflex without calling the CLI brain.
    pub decision2_pick_confidence: f32,
    /// Probability threshold on Decision 2 `needs_user` to emit a caution hint to the planner.
    pub decision2_needs_user_threshold: f32,
    /// Downgrade a user-selected `Medium` to `Low` for routine, UIA-rich turns (see [`adaptive_turn_effort`]).
    pub adaptive_effort: bool,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        Self {
            max_turns: 60,
            max_consecutive_errors: 3,
            always_screenshot: false,
            decision2_pick_confidence: MIN_CLICK_CONFIDENCE,
            decision2_needs_user_threshold: 0.80,
            adaptive_effort: true,
        }
    }
}

/// Terminal outcome of one [`TaskOrchestrator::run_task`] invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrchestratorOutcome {
    Done { summary: String, batches: u32 },
    Paused,
    Blocked(BlockReason),
    DelegatedToT3(T3Delegation),
    BrainUnavailable { model: ModelId, reason: String },
    MaxTurnsReached { batches: u32 },
    Failed(String),
}

/// Result of feeding a transcribed voice utterance into the orchestrator mid-run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceInjectionOutcome {
    /// Empty utterance or hands-free speech gated as not directed at Opal.
    Ignored,
    /// Pure stop/cancel command: the active run was cancelled immediately.
    Stopped,
    /// Accepted mid-run steering instruction or correction queued for the next cycle.
    Injected { text: String, via_decision2: bool },
}

/// Autonomous desktop task orchestrator.
///
/// Defaults to [`CliBrainRunner`] so production callers simply write `TaskOrchestrator<D>`.
pub struct TaskOrchestrator<D: DesktopBridge, B: BrainPlanner = CliBrainRunner> {
    desktop: Arc<D>,
    planner: Arc<B>,
    decision2: Arc<GeminiDecision2>,
    cfg: OrchestratorConfig,
    state: Mutex<AgentState>,
    active_task: Mutex<Option<String>>,
    pending_utterances: Mutex<Vec<String>>,
    cancel_tx: watch::Sender<bool>,
}

impl<D: DesktopBridge> TaskOrchestrator<D, CliBrainRunner> {
    pub fn new(
        desktop: Arc<D>,
        decision2: Arc<GeminiDecision2>,
        cfg: OrchestratorConfig,
    ) -> Self {
        Self::with_planner(desktop, Arc::new(CliBrainRunner::default()), decision2, cfg)
    }
}

impl<D: DesktopBridge, B: BrainPlanner> TaskOrchestrator<D, B> {
    pub fn with_planner(
        desktop: Arc<D>,
        planner: Arc<B>,
        decision2: Arc<GeminiDecision2>,
        cfg: OrchestratorConfig,
    ) -> Self {
        let (cancel_tx, _) = watch::channel(false);
        Self {
            desktop,
            planner,
            decision2,
            cfg,
            state: Mutex::new(AgentState::Idle),
            active_task: Mutex::new(None),
            pending_utterances: Mutex::new(Vec::new()),
            cancel_tx,
        }
    }

    /// Immediately cancels any running CLI planner or autonomous loop.
    pub fn stop(&self) {
        let _ = self.cancel_tx.send(true);
    }

    /// Pre-warms the planner's on-demand persistent CLI session (no-op for mock or unsupported planners).
    pub fn prewarm_planner(
        &self,
        model: ModelId,
        raw_model: Option<&str>,
        effort: opal_core::EffortLevel,
        raw_effort: Option<&str>,
    ) {
        self.planner.prewarm(model, raw_model, effort, raw_effort);
    }

    /// Shuts down any warm persistent CLI sessions so idle RAM/CPU drops to zero.
    pub async fn shutdown_planner_sessions(&self) {
        self.planner.shutdown_sessions().await;
    }

    pub fn state(&self) -> AgentState {
        *self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn active_task(&self) -> Option<String> {
        self.active_task.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Direct access to the Decision 2 fast element picker.
    pub async fn fast_pick_element(&self, obs: &ScreenObservation, intent: &str) -> Option<(u32, f32)> {
        self.decision2.pick_ui_element(obs, intent).await
    }

    /// Injects a transcribed voice utterance during or before a task run.
    ///
    /// - When `is_hands_free` is `true`, Decision 2 (with local heuristic fallback) gates whether
    ///   the utterance is actually addressed to Opal. Private conversation is ignored cleanly.
    /// - When `is_hands_free` is `false` (Push-to-Talk), the utterance is always accepted.
    /// - A pure stop command (`"Stopp"`, `"Stop"`, `"Abbrechen"`, `"Cancel"`, `"Halt"`) cancels
    ///   the active run immediately.
    /// - Any other accepted utterance is queued as a high-priority steering instruction for the
    ///   running task.
    pub async fn inject_voice_utterance(
        &self,
        text: impl Into<String>,
        is_hands_free: bool,
    ) -> VoiceInjectionOutcome {
        let trimmed = text.into().trim().to_string();
        if trimmed.is_empty() {
            return VoiceInjectionOutcome::Ignored;
        }

        let active = self.active_task();
        let via_decision2 = if is_hands_free {
            let gate = self.decision2.is_speech_for_opal(&trimmed, active.as_deref()).await;
            if !gate.for_opal {
                return VoiceInjectionOutcome::Ignored;
            }
            gate.via_model
        } else {
            false
        };

        let current = self.active_task.lock().unwrap_or_else(|e| e.into_inner());
        if *current != active {
            return VoiceInjectionOutcome::Ignored;
        }
        if is_pure_stop_command(&trimmed) {
            self.stop();
            return VoiceInjectionOutcome::Stopped;
        }

        self.pending_utterances
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(trimmed.clone());

        VoiceInjectionOutcome::Injected { text: trimmed, via_decision2 }
    }

    /// Runs a task end-to-end until completion, handover cancellation, pause, or failure.
    pub async fn run_task(&self, mut session: RunSession) -> Result<OrchestratorOutcome> {
        let raw_trimmed = session
            .raw_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let is_t3 = (T3Delegation::is_t3_model(session.model) && raw_trimmed.is_none())
            || raw_trimmed.is_some_and(|s| s.eq_ignore_ascii_case("t3_active"));
        if is_t3 {
            self.set_state(AgentState::Active).await;
            return Ok(OrchestratorOutcome::DelegatedToT3(T3Delegation::new(session.task)));
        }

        // The previous run may have dropped the last receiver after a stop.
        self.cancel_tx.send_replace(false);
        let cancel_rx = self.cancel_tx.subscribe();
        *self.active_task.lock().unwrap_or_else(|e| e.into_inner()) = Some(session.task.clone());
        let _active_guard = ActiveTaskGuard { slot: &self.active_task, pending: &self.pending_utterances };

        self.set_state(AgentState::Active).await;

        let mut history: Vec<TurnSummary> = Vec::new();
        let mut user_notes: Vec<String> = Vec::new();
        let mut working_memory: Option<String> = None;
        // Checklist and fast-read output are per run; read output reaches exactly one planner turn.
        let mut working_plan: Vec<String> = Vec::new();
        let mut last_read_data: Option<String> = None;
        let mut plan_reminded = false;
        let mut cached_obs: Option<ScreenObservation> = None;
        let mut consecutive_errors: u32 = 0;
        let mut need_screenshot_retry = false;
        let mut retried_invalid_output = false;
        let mut last_obs_sparse = false;
        let mut guard = LoopGuard::default();

        for turn in 0..self.cfg.max_turns {
            if *cancel_rx.borrow() {
                self.set_state(AgentState::Paused).await;
                return Ok(OrchestratorOutcome::Paused);
            }
            let turn_start = Instant::now();
            let mut plan_ms = 0u64;
            let mut turn_effort = "none";

            let fresh_voice = self.drain_utterances();
            if let Some(latest) = fresh_voice.last() {
                user_notes.retain(|n| !n.starts_with("USER OVERRIDE:"));
                user_notes.push(format!("USER OVERRIDE: {latest}"));
            }

            // A launch or a navigation shortcut has no observation-relative target.
            // The common action gate below still runs, and the executor inspects live input.
            let candidate = reflex_candidate(&session.task, turn, &fresh_voice);
            let screenless = candidate.and_then(|(text, _)| self.decision2.screenless_reflex(text));
            // Pixels only when the task is visual. Form, chat and position words alone stay text-only
            // while the previous screen was UIA-rich and the previous turn worked. Fresh read output
            // is text already. A sparse screen or a retry always gets pixels.
            let need = visual_need(&session.task, &user_notes);
            let prev_ok = turn > 0 && !last_obs_sparse && !need_screenshot_retry;
            let want_shot = self.cfg.always_screenshot || need_screenshot_retry
                || match need {
                    VisualNeed::Strong => !(prev_ok && last_read_data.is_some()),
                    VisualNeed::Weak => !prev_ok,
                    VisualNeed::None => false,
                };
            let mut requested_shot = false;
            let mut obs = if let Some(cached) = cached_obs.take() {
                cached
            } else if screenless.is_some() {
                ScreenObservation {
                    seq: 0, window: None, url: None, elements: Vec::new(),
                    screenshot: None, blocked: None, visible_text: vec![], scan_ms: 0,
                }
            } else {
                requested_shot = want_shot || last_obs_sparse;
                self.desktop.observe(requested_shot).await?
            };
            need_screenshot_retry = false;
            last_obs_sparse = screenless.is_none() && !has_rich_uia(&obs);
            let mut observe_ms = elapsed_ms(turn_start);

            // 2. Hard Safety Gate (CAPTCHAs and Online Banking).
            if let Some(reason) = obs.blocked.or_else(|| safety::gate_observation(&obs)) {
                match self.handle_block(reason, &mut user_notes).await? {
                    BlockResolution::Resumed => {
                        cached_obs = None;
                        need_screenshot_retry = true;
                        continue;
                    }
                    BlockResolution::Aborted => {
                        return Ok(OrchestratorOutcome::Blocked(reason));
                    }
                }
            }

            let mut monitor = obs.window.as_ref().and_then(|w| self.desktop.monitor_rect(w.rect));

            // 3. Direct Reflex Fast-Path (open URL/app, scroll/nav shortcut, single-element click)
            // executes in ~0–250 ms without spawning a multi-second CLI planner.
            let reflex = if let Some((text, is_whole_task)) = candidate {
                let decision = match screenless {
                    Some(decision) => decision,
                    None => self.decision2.classify_direct_reflex(text, &obs, self.cfg.decision2_pick_confidence).await,
                };
                reflex_action(decision, &obs).map(|(action, summary)| (action, is_whole_task.then_some(summary)))
            } else {
                None
            };
            let is_reflex = reflex.is_some();
            let mut reflex_done_summary = None;

            // 4. Brain Batch Plan (skipped when a direct reflex already synthesized the action).
            let mut batch = if let Some((action, summary)) = reflex {
                // A synthetic Done would short-circuit the executor before we could check its result.
                reflex_done_summary = summary;
                ActionBatch { observation_seq: obs.seq, actions: vec![action], memory: None, observe_after: true, plan: None }
            } else {
                // Reuse the UIA tree and sequence from the first scan or observe_after.
                // Legacy bridges and stale frames fall back to a fresh, gated observation.
                if !requested_shot && obs.screenshot.is_none() && (want_shot || last_obs_sparse) {
                    let shot_start = Instant::now();
                    match self.desktop.screenshot_for(&obs).await {
                        Ok(shot) => obs.screenshot = Some(shot),
                        Err(_) => obs = self.desktop.observe(true).await?,
                    }
                    last_obs_sparse = !has_rich_uia(&obs);
                    observe_ms += elapsed_ms(shot_start);
                    if let Some(reason) = obs.blocked.or_else(|| safety::gate_observation(&obs)) {
                        match self.handle_block(reason, &mut user_notes).await? {
                            BlockResolution::Resumed => {
                                cached_obs = None;
                                need_screenshot_retry = true;
                                continue;
                            }
                            BlockResolution::Aborted => {
                                return Ok(OrchestratorOutcome::Blocked(reason));
                            }
                        }
                    }
                    monitor = obs.window.as_ref().and_then(|w| self.desktop.monitor_rect(w.rect));
                }

                let (effort, raw_effort) = if self.cfg.adaptive_effort {
                    adaptive_turn_effort(
                        session.effective_effort(), session.raw_effort.as_deref(), &obs, turn,
                        consecutive_errors,
                        history.last().is_some_and(|h| h.status == BatchStatus::Failed),
                        need == VisualNeed::Strong, guard.warned,
                    )
                } else {
                    (session.effective_effort(), session.raw_effort.clone())
                };
                turn_effort = effort.as_str();
                // Discovery is advisory. A failed enumeration must not stall a usable foreground window.
                let open_windows = self.desktop.list_windows().await.unwrap_or_default().into_iter()
                    .filter(|w| !w.title.trim().is_empty() && !w.process.eq_ignore_ascii_case("opal.exe")
                        && !w.title.eq_ignore_ascii_case("Opal") && !w.title.starts_with("OpalOverlay"))
                    .take(prompt::MAX_OPEN_WINDOWS)
                    .collect();
                let req = PlanRequest {
                    model: session.model,
                    deep: effort.is_deep(),
                    effort,
                    raw_model: session.raw_model.clone(),
                    raw_effort,
                    task: session.task.clone(),
                    observation: obs.clone(),
                    history: history.clone(),
                    user_notes: user_notes.clone(),
                    memory: working_memory.clone(),
                    plan: working_plan.clone(),
                    read_data: last_read_data.clone(),
                    open_windows,
                    monitor,
                };
                let plan_start = Instant::now();
                let thinking_label = if turn == 0 { "Plane Schritte" } else { "Prüfe nächsten Schritt" };
                self.desktop.on_activity("thinking", thinking_label.into()).await;
                let result = self.planner.plan_batch(&req, cancel_rx.clone()).await;
                plan_ms = elapsed_ms(plan_start);
                user_notes.retain(|n| n != INVALID_OUTPUT_NOTE);
                match result {
                    Ok(mut batch) => {
                        retried_invalid_output = false;
                        // The planner saw the read output once; a failed plan keeps it for the retry.
                        last_read_data = None;
                        prompt::sanitize_action_batch(&mut batch);
                        batch
                    }
                    Err(BrainError::Cancelled) => {
                        self.set_state(AgentState::Paused).await;
                        return Ok(OrchestratorOutcome::Paused);
                    }
                    Err(BrainError::T3DelegationRequired) => {
                        return Ok(OrchestratorOutcome::DelegatedToT3(T3Delegation::new(session.task)));
                    }
                    Err(BrainError::BrainUnavailable { model, reason }) => {
                        return Ok(OrchestratorOutcome::BrainUnavailable { model, reason });
                    }
                    Err(e) => {
                        consecutive_errors += 1;
                        let invalid = matches!(e, BrainError::InvalidOutput(_));
                        if invalid {
                            user_notes.push(INVALID_OUTPUT_NOTE.into());
                        }
                        let msg = e.to_string();
                        push_history(
                            &mut history,
                            TurnSummary {
                                observation_seq: obs.seq,
                                planned: 0,
                                executed: 0,
                                status: BatchStatus::Failed,
                                note: Some(msg.clone()),
                            },
                        );
                        // Even at the error budget boundary, allow one corrected response.
                        let first_invalid = invalid && !retried_invalid_output;
                        retried_invalid_output |= invalid;
                        if consecutive_errors >= self.cfg.max_consecutive_errors && !first_invalid {
                            self.set_state(AgentState::Idle).await;
                            return Ok(OrchestratorOutcome::Failed(msg));
                        }
                        need_screenshot_retry = true;
                        continue;
                    }
                }
            };

            // A correction received while planning invalidates even a terminal Done batch.
            if !self.pending_utterances.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
                need_screenshot_retry = true;
                continue;
            }

            // Only the planner needs these notes. Never forward a transcript to the executor.
            if let Some(notes) = batch.memory.take().filter(|s| !s.trim().is_empty()) {
                working_memory = Some(notes.trim().chars().take(2500).collect());
            }
            if let Some(items) = batch.plan.take() {
                working_plan = prompt::normalize_plan(&items);
            }

            // 5. Pre-execution Action Safety Gate (blocks banking URLs before touching desktop).
            if let Some(reason) = batch.actions.iter().find_map(safety::gate_action) {
                match self.handle_block(reason, &mut user_notes).await? {
                    BlockResolution::Resumed => {
                        cached_obs = None;
                        need_screenshot_retry = true;
                        continue;
                    }
                    BlockResolution::Aborted => {
                        return Ok(OrchestratorOutcome::Blocked(reason));
                    }
                }
            }

            // Check cancellation once more before touching real input (e.g. voice "Stopp" during plan).
            if *cancel_rx.borrow() {
                self.set_state(AgentState::Paused).await;
                return Ok(OrchestratorOutcome::Paused);
            }

            // Done with open checklist items: remind once, then rule 7 decides.
            if !plan_reminded && batch.actions.iter().any(|a| matches!(a, Action::Done { .. }))
                && working_plan.iter().any(|i| prompt::is_open_plan_item(i))
            {
                plan_reminded = true;
                user_notes.push(PLAN_REMINDER.into());
                push_history(
                    &mut history,
                    TurnSummary {
                        observation_seq: obs.seq,
                        planned: batch.actions.len(),
                        executed: 0,
                        status: BatchStatus::Failed,
                        note: Some("not executed: done with open plan items".into()),
                    },
                );
                cached_obs = Some(obs);
                continue;
            }

            // 6. Loop guard: a second toggle undoes the first, and a replayed batch on the same screen
            // changes nothing. Warn once and re-plan; after that, stop instead of executing.
            if guard.would_loop(&batch, &obs) {
                if !guard.warned {
                    guard.warned = true;
                    user_notes.push(LOOP_WARNING.into());
                    push_history(
                        &mut history,
                        TurnSummary {
                            observation_seq: obs.seq,
                            planned: batch.actions.len(),
                            executed: 0,
                            status: BatchStatus::Failed,
                            note: Some("not executed: repeats a toggle or an earlier batch".into()),
                        },
                    );
                    need_screenshot_retry = true;
                    continue;
                }
                if let Some(summary) = big_window_reached(&session.task, &user_notes, &obs, monitor) {
                    self.set_state(AgentState::Idle).await;
                    return Ok(OrchestratorOutcome::Done { summary, batches: session.batches });
                }
                self.set_state(AgentState::WaitingUser).await;
                let ask = QuestionPrompt::Text { question: LOOP_QUESTION.into() };
                let Some(answer) = self.desktop.ask_user(ask).await? else {
                    self.set_state(AgentState::Paused).await;
                    return Ok(OrchestratorOutcome::Paused);
                };
                let clean = answer.trim();
                if !clean.is_empty() {
                    user_notes.push(format!("USER ANSWER: {clean}"));
                }
                // The user may want the toggle again; the warning note stays in place.
                guard = LoopGuard { warned: true, ..Default::default() };
                self.set_state(AgentState::Active).await;
                need_screenshot_retry = true;
                continue;
            }

            // 7. Execute Batch.
            if let Some(activity) = describe_batch_activity(&batch, &obs) {
                self.desktop.on_activity("acting", activity).await;
            }
            let exec_start = Instant::now();
            let exec_result = self.desktop.execute_batch(&batch, &obs).await;
            // Numbers, bools and enum labels only: never task text, notes, titles or URLs.
            tracing::info!(
                turn, observe_ms, plan_ms, exec_ms = elapsed_ms(exec_start), actions = batch.actions.len(),
                has_shot = obs.screenshot.is_some(), is_reflex, effort = turn_effort, "turn latency"
            );
            let mut report = match exec_result {
                Ok(report) => report,
                Err(_) if is_reflex => BatchReport {
                    executed: 0,
                    status: BatchStatus::Failed,
                    error: Some("Reflex outcome unknown. Check the screen before retrying.".into()),
                    observation: None, read_output: None,
                },
                Err(err) => return Err(err),
            };
            // Read output goes to the next planner turn only: never into history, notes or logs.
            let read_output = report.read_output.take().filter(|t| !t.trim().is_empty());
            let ran_read_page = batch.actions.iter().take(report.executed as usize).any(|a| matches!(a, Action::ReadPage));
            // Only empty page reads fall back automatically to a screenshot; short clean dialogs stay cheap text.
            let sparse_read_page = ran_read_page && read_output.is_none();
            let core = core_actions(&batch);
            let read_only = !core.is_empty() && core.iter().all(is_read_action);
            if read_output.is_some() {
                last_read_data = read_output;
            }
            if is_reflex && matches!(report.status, BatchStatus::Completed | BatchStatus::Done)
                && (report.status != BatchStatus::Completed || report.executed != 1 || report.error.is_some())
            {
                report.status = BatchStatus::Failed;
                report.error.get_or_insert_with(|| "Unconfirmed reflex. Check before retrying.".into());
            }
            session.batches += 1;
            if report.status == BatchStatus::Completed && report.error.is_none() && report.executed > 0 {
                user_notes.retain(|n| n != INVALID_OUTPUT_NOTE && n != LOOP_WARNING && n != PLAN_REMINDER
                    && !n.starts_with("USER HANDOVER:"));
            }
            let toggled_window = guard.record(&batch, report.executed, &obs);

            let now = now_ms();
            for action in batch.actions.iter().take(report.executed as usize) {
                self.desktop
                    .on_audit(SanitizedAuditEntry::from_action(action, now))
                    .await;
            }

            push_history(
                &mut history,
                TurnSummary {
                    observation_seq: obs.seq,
                    planned: batch.actions.len(),
                    executed: report.executed,
                    status: report.status,
                    note: action_outcome(&batch, &report, &obs, is_reflex),
                },
            );

            // Never send a just-blocked screen to post-batch verification, even on the last turn.
            if let Some(reason) = report.observation.as_ref()
                .and_then(|o| o.blocked.or_else(|| safety::gate_observation(o)))
            {
                match self.handle_block(reason, &mut user_notes).await? {
                    BlockResolution::Aborted => return Ok(OrchestratorOutcome::Blocked(reason)),
                    BlockResolution::Resumed => {
                        need_screenshot_retry = true;
                        continue;
                    }
                }
            }

            if *cancel_rx.borrow() {
                self.set_state(AgentState::Paused).await;
                return Ok(OrchestratorOutcome::Paused);
            }
            // Speech received during execution supersedes a terminal result, too.
            if (report.status == BatchStatus::Done || reflex_done_summary.is_some() && report.status == BatchStatus::Completed)
                && !self.pending_utterances.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            {
                need_screenshot_retry = true;
                continue;
            }

            match report.status {
                BatchStatus::Done => {
                    let summary = extract_done_summary(&batch, report.executed);
                    self.set_state(AgentState::Idle).await;
                    return Ok(OrchestratorOutcome::Done {
                        summary,
                        batches: session.batches,
                    });
                }
                BatchStatus::NeedsUser => {
                    let mut prompt = extract_ask_prompt(&batch, report.executed);
                    prompt::sanitize_question_prompt(&mut prompt);
                    self.set_state(AgentState::WaitingUser).await;
                    match self.desktop.ask_user(prompt).await? {
                        Some(answer) => {
                            let clean = answer.trim();
                            if !clean.is_empty() {
                                user_notes.push(format!("USER ANSWER: {clean}"));
                            }
                            self.set_state(AgentState::Active).await;
                            cached_obs = report.observation;
                        }
                        None => {
                            self.set_state(AgentState::Paused).await;
                            return Ok(OrchestratorOutcome::Paused);
                        }
                    }
                }
                BatchStatus::Blocked(reason) => {
                    match self.handle_block(reason, &mut user_notes).await? {
                        BlockResolution::Resumed => {
                            cached_obs = None;
                            need_screenshot_retry = true;
                        }
                        BlockResolution::Aborted => {
                            return Ok(OrchestratorOutcome::Blocked(reason));
                        }
                    }
                }
                BatchStatus::Interrupted => {
                    self.set_state(AgentState::Paused).await;
                    return Ok(OrchestratorOutcome::Paused);
                }
                BatchStatus::Failed => {
                    // A reflex failure must always give the full planner a chance.
                    if !is_reflex {
                        consecutive_errors += 1;
                    }
                    if !is_reflex && consecutive_errors >= self.cfg.max_consecutive_errors {
                        self.set_state(AgentState::Idle).await;
                        return Ok(OrchestratorOutcome::Failed(
                            report.error.unwrap_or_else(|| "batch execution failed".into()),
                        ));
                    }
                    cached_obs = report.observation;
                    need_screenshot_retry = true;
                }
                BatchStatus::Completed => {
                    consecutive_errors = 0;
                    // Complete only a confirmed, single-action whole-task reflex.
                    if let Some(summary) = reflex_done_summary
                        && report.executed as usize >= batch.actions.len()
                    {
                        self.set_state(AgentState::Idle).await;
                        return Ok(OrchestratorOutcome::Done {
                            summary,
                            batches: session.batches,
                        });
                    }
                    // A pure read never changes the screen, so it gets no progress hint.
                    if let Some(fresh) = report.observation.as_ref().filter(|_| !read_only) {
                        let unchanged = guard.recent.back()
                            .is_some_and(|(previous, _)| previous.matches(&screen_fingerprint(fresh)));
                        let mut hint = None;
                        if unchanged || report.executed == 0 {
                            hint = Some("no visible change");
                        } else if !changed_context(&obs, fresh) && self.decision2.is_available()
                            && let Some(assessment) = self.decision2.verify_after_batch(fresh, &session.task).await
                        {
                            if assessment.needs_user >= self.cfg.decision2_needs_user_threshold {
                                hint = Some("may need user input");
                            } else if assessment.progressed < 0.25 && !toggled_window {
                                hint = Some("little visible progress");
                            }
                        }
                        if let Some(hint) = hint {
                            need_screenshot_retry = unchanged || report.executed == 0;
                            if let Some(last) = history.last_mut() {
                                last.note = Some(format!("{hint} after {}", last.note.as_deref().unwrap_or("batch")));
                            }
                        }
                    }
                    // Little or no page text: the next turn sees the Set-of-Mark screenshot instead.
                    need_screenshot_retry |= sparse_read_page;
                    cached_obs = report.observation;
                }
            }
        }

        self.set_state(AgentState::Paused).await;
        Ok(OrchestratorOutcome::MaxTurnsReached { batches: session.batches })
    }

    async fn handle_block(
        &self,
        reason: BlockReason,
        user_notes: &mut Vec<String>,
    ) -> Result<BlockResolution> {
        self.set_state(AgentState::Blocked(reason)).await;
        let prompt = handover_prompt(reason);
        match self.desktop.ask_user(prompt).await? {
            Some(reply) => {
                let clean = reply.trim();
                if !clean.is_empty() {
                    user_notes.push(format!("USER HANDOVER: {clean}"));
                }
                self.set_state(AgentState::Active).await;
                Ok(BlockResolution::Resumed)
            }
            None => {
                self.set_state(AgentState::Paused).await;
                Ok(BlockResolution::Aborted)
            }
        }
    }

    async fn set_state(&self, new_state: AgentState) {
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = new_state;
        self.desktop.on_state_change(new_state).await;
    }

    fn drain_utterances(&self) -> Vec<String> {
        std::mem::take(&mut *self.pending_utterances.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

enum BlockResolution {
    Resumed,
    Aborted,
}

struct ActiveTaskGuard<'a> {
    slot: &'a Mutex<Option<String>>,
    pending: &'a Mutex<Vec<String>>,
}

impl Drop for ActiveTaskGuard<'_> {
    fn drop(&mut self) {
        let mut active = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *active = None;
    }
}

fn handover_prompt(reason: BlockReason) -> QuestionPrompt {
    // Plain short German text: zero parentheses, zero em dashes.
    let text = match reason {
        BlockReason::Captcha => {
            "Bitte löse die Sicherheitsprüfung auf dem Bildschirm und fahre dann fort."
        }
        BlockReason::Banking => {
            "Online Banking ist geschützt. Bitte führe diesen Schritt selbst aus und fahre dann fort."
        }
    };
    QuestionPrompt::Handover { reason: text.to_string() }
}

fn extract_done_summary(batch: &ActionBatch, executed: u32) -> String {
    let idx = executed.saturating_sub(1) as usize;
    if let Some(Action::Done { summary }) = batch.actions.get(idx) {
        return summary.clone();
    }
    batch
        .actions
        .iter()
        .rev()
        .find_map(|a| match a {
            Action::Done { summary } => Some(summary.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "Task completed.".into())
}

fn extract_ask_prompt(batch: &ActionBatch, executed: u32) -> QuestionPrompt {
    let idx = executed.saturating_sub(1) as usize;
    if let Some(Action::AskUser { prompt }) = batch.actions.get(idx) {
        return prompt.clone();
    }
    batch
        .actions
        .iter()
        .rev()
        .find_map(|a| match a {
            Action::AskUser { prompt } => Some(prompt.clone()),
            _ => None,
        })
        .unwrap_or_else(|| QuestionPrompt::Text {
            question: "Wie soll ich weitermachen?".into(),
        })
}

/// The executor counts only fully executed actions. For a failure, the next index
/// is the failed action. For progress checks, describe the last input, skipping waits.
fn action_outcome(batch: &ActionBatch, report: &BatchReport, obs: &ScreenObservation, reflex: bool) -> Option<String> {
    let count = (report.executed as usize).min(batch.actions.len());
    let failed = matches!(report.status, BatchStatus::Failed | BatchStatus::Blocked(_));
    let idx = if failed && count < batch.actions.len() {
        count
    } else {
        batch.actions[..count].iter().rposition(|a| !matches!(a, Action::WaitMs { .. }))
            .unwrap_or(count.saturating_sub(1))
    };
    let action = batch.actions.get(idx)?;
    let detail = match action {
        Action::Click { target } | Action::DoubleClick { target } | Action::Scroll { target: Some(target), .. } => {
            match target {
                Target::Element { element } => {
                    let name = obs.element(*element).map_or("", |e| e.name.trim());
                    format!(" #{element} {:?}", name.chars().take(36).collect::<String>())
                }
                Target::Point { x, y } => format!(" at {x},{y}"),
            }
        }
        Action::Scroll { dx, dy, .. } => format!(" dx={dx} dy={dy}"),
        Action::PressKeys { keys } => format!(" {}", keys.join("+")),
        // Never repeat typed contents, URLs with query strings or user answers here.
        _ => String::new(),
    };
    let prefix = if reflex { "reflex " } else { "" };
    let mut note = format!("{prefix}#{} {}{detail}", idx + 1, action.kind());
    if failed && reflex {
        note.push_str(" unconfirmed. Verify before retrying");
    }
    if let Some(error) = &report.error {
        note.push_str(": ");
        note.extend(error.chars().take(80));
    }
    Some(note)
}

fn push_history(history: &mut Vec<TurnSummary>, entry: TurnSummary) {
    history.push(entry);
    if history.len() > MAX_HISTORY_TURNS {
        let excess = history.len() - MAX_HISTORY_TURNS;
        history.drain(0..excess);
    }
}

/// Returns `true` only for pure stop/cancel utterances (not steering corrections like "Stopp, nimm das andere PDF").
pub fn is_pure_stop_command(text: &str) -> bool {
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && *w != "opal" && *w != "bitte" && *w != "please")
        .collect();
    if words.is_empty() || words.len() > 2 {
        return false;
    }
    const STOP_WORDS: &[&str] = &["stopp", "stop", "halt", "abbrechen", "cancel", "pause", "aufhören"];
    words.len() == 1 && STOP_WORDS.contains(&words[0])
        || words == ["mach", "pause"]
        || words == ["hör", "auf"]
        || words == ["hoer", "auf"]
}

/// Selects the utterance eligible for direct reflex routing and whether it represents the entire task.
fn reflex_candidate<'a>(
    task: &'a str,
    turn: u32,
    fresh_voice: &'a [String],
) -> Option<(&'a str, bool)> {
    if let [only] = fresh_voice {
        Some((only.trim(), false))
    } else if fresh_voice.is_empty() && turn == 0 {
        Some((task.trim(), true))
    } else {
        None
    }
}

fn reflex_action(reflex: DirectReflex, obs: &ScreenObservation) -> Option<(Action, String)> {
    let (action, summary) = match reflex {
        DirectReflex::OpenTarget { target, label } => (Action::OpenTarget { target }, format!("{label} geöffnet.")),
        DirectReflex::Scroll { dx, dy, summary } => (Action::Scroll { target: None, dx, dy }, summary),
        DirectReflex::PressKeys { keys, summary } => (Action::PressKeys { keys }, summary),
        DirectReflex::ClickElement { element_id, .. } => (
            Action::Click { target: Target::Element { element: element_id } },
            click_done_summary(obs, element_id),
        ),
        DirectReflex::NeedsPlanner => return None,
    };
    Some((action, prompt::sanitize_user_text(&summary)))
}

fn click_done_summary(obs: &ScreenObservation, element_id: u32) -> String {
    if let Some(el) = obs.element(element_id) {
        let name = prompt::sanitize_user_text(el.name.trim());
        if !name.is_empty() {
            return format!("Auf {name} geklickt.");
        }
    }
    "Aktion ausgeführt.".into()
}

/// True when the UIA tree already has enough meaningful labeled controls (`>= 6`) to skip a heavy screenshot.
pub fn has_rich_uia(obs: &ScreenObservation) -> bool {
    let mut labels = HashSet::with_capacity(RICH_UIA_MIN_ELEMENTS);
    for el in obs.elements.iter().take(prompt::MAX_PROMPT_ELEMENTS) {
        if !el.enabled || !is_interactive_role(&el.control_type) {
            continue;
        }
        let name = el.name.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        if name.chars().filter(|c| c.is_alphanumeric()).take(2).count() < 2
            || matches!(name.as_str(), "pane" | "document" | "group" | "custom" | "chrome legacy window"
                | "window" | "text" | "toolbar" | "unknown" | "unnamed" | "bereich" | "gruppe" | "dokument")
            || is_interactive_role(&name)
        {
            continue;
        }
        if labels.insert(name) && labels.len() >= RICH_UIA_MIN_ELEMENTS {
            return true;
        }
    }
    false
}

fn elapsed_ms(start: Instant) -> u64 {
    start.elapsed().as_millis() as u64
}

/// Routine UIA-rich `Medium` turns run at `Low`: clicks, typing and navigation skip long reasoning.
/// Any doubt (sparse UIA, pixels, errors, a failed turn, visual task, loop warning) or any other
/// requested effort, including raw ones such as `max`, keeps the user's exact choice.
/// `_turn` is reserved: the first turn is not special today.
#[allow(clippy::too_many_arguments)] // flat signature is the agreed integration contract
pub fn adaptive_turn_effort(
    requested: EffortLevel,
    raw_requested: Option<&str>,
    obs: &ScreenObservation,
    _turn: u32,
    consecutive_errors: u32,
    last_turn_failed: bool,
    has_visual_need: bool,
    loop_warned: bool,
) -> (EffortLevel, Option<String>) {
    let plain_medium = requested == EffortLevel::Medium
        && raw_requested.is_none_or(|r| r.trim().is_empty() || r.trim().eq_ignore_ascii_case("medium"));
    let routine = consecutive_errors == 0 && !last_turn_failed && !has_visual_need && !loop_warned
        && obs.screenshot.is_none() && has_rich_uia(obs);
    if plain_medium && routine {
        (EffortLevel::Low, Some("low".into()))
    } else {
        (requested, raw_requested.map(str::to_owned))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisualNeed {
    None,
    /// Form, chat, document or position words: pixels help only while the UIA tree is thin.
    Weak,
    /// Colors, images, games, layout, drawings, video: pixels always help.
    Strong,
}

/// Include pixels on reading and verification turns even if browser chrome alone looks UIA-rich.
pub fn task_needs_visual_context(task: &str, notes: &[String]) -> bool {
    visual_need(task, notes) != VisualNeed::None
}

fn visual_need(task: &str, notes: &[String]) -> VisualNeed {
    let combined = std::iter::once(task)
        .chain(notes.iter().map(String::as_str).filter(|n| n.starts_with("USER")))
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();

    const PHRASES: &[&str] = &[
        "oben links",
        "oben rechts",
        "unten links",
        "unten rechts",
        "top left",
        "top right",
        "bottom left",
        "bottom right",
        "sieht aus",
        "looks like",
        "auf dem bild",
        "im bild",
        "bildschirmfoto",
        "screenshot",
        "diagramm",
        "grafik",
        "canvas",
        "layout",
        "visuell", "visual", "position", "anordnung", "koordinat", "coordinate", "pdf",
        "spiel", "game", "bildschirm", "screen", "farb", "grau", "schwarz", "weiß",
        "weiss", "violett", "türkis", "braun", "rosafarben", "hintergrund", "background",
        "design",
        "symbol",
        "farbe",
        "farbig",
        "color",
        "colour",
        "image",
        "picture",
        "photo",
        "chart",
        "graph",
        "zeichn",
    ];
    if PHRASES.iter().any(|p| combined.contains(p)) {
        return VisualNeed::Strong;
    }
    const WEAK_PHRASES: &[&str] = &["formular", "ausfüllen", "ausfuellen", "nachricht", "whatsapp", "dokument", "document"];
    let weak_phrase = WEAK_PHRASES.iter().any(|p| combined.contains(p));

    const WORDS: &[&str] = &[
        "rot", "rote", "roten", "rotes", "grün", "grüne", "grünen", "grünes",
        "blau", "blaue", "blauen", "blaues", "gelb", "gelbe", "gelben", "gelbes",
        "orange", "lila", "schwarz", "weiß", "weiss",
        "red", "green", "blue", "yellow", "purple", "pink", "gray", "grey",
        "black", "white", "brown", "teal", "cyan", "violet", "magenta", "rosa",
        "icon", "logo", "bild", "bilder", "foto", "fotos", "karte", "map",
        "pdf", "2048", "spiel", "game", "video", "folie", "slide", "draw",
    ];
    const WEAK_WORDS: &[&str] = &[
        "left", "right", "top", "bottom", "center", "centre", "middle", "above", "below", "corner",
        "links", "rechts", "oben", "unten", "mitte", "mittig", "ecke", "daneben", "darunter", "darüber",
        "form", "forms", "fill", "filling", "chat", "chats", "message", "messages",
    ];
    let words = combined.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect::<Vec<_>>();
    if words.iter().any(|w| WORDS.contains(w)) {
        VisualNeed::Strong
    } else if weak_phrase || words.iter().any(|w| WEAK_WORDS.contains(w)) {
        VisualNeed::Weak
    } else {
        VisualNeed::None
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use opal_core::{Decision2Config, Rect, UiElement, WindowInfo};
    use std::collections::VecDeque;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    struct MockDesktop {
        observations: Mutex<VecDeque<ScreenObservation>>,
        reports: Mutex<VecDeque<BatchReport>>,
        answers: Mutex<VecDeque<Option<String>>>,
        states: Mutex<Vec<AgentState>>,
        audits: Mutex<Vec<SanitizedAuditEntry>>,
        executed_batches: Mutex<Vec<ActionBatch>>,
        asked_prompts: Mutex<Vec<QuestionPrompt>>,
        observed_screenshots: Mutex<Vec<bool>>,
        jpeg_queue: Mutex<VecDeque<Vec<u8>>>,
        windows: Vec<WindowInfo>,
    }

    impl MockDesktop {
        fn new(
            observations: Vec<ScreenObservation>,
            reports: Vec<BatchReport>,
            answers: Vec<Option<String>>,
        ) -> Self {
            Self {
                observations: Mutex::new(observations.into()),
                reports: Mutex::new(reports.into()),
                answers: Mutex::new(answers.into()),
                states: Mutex::new(Vec::new()),
                audits: Mutex::new(Vec::new()),
                executed_batches: Mutex::new(Vec::new()),
                asked_prompts: Mutex::new(Vec::new()),
                observed_screenshots: Mutex::new(Vec::new()),
                jpeg_queue: Mutex::default(),
                windows: vec![],
            }
        }
    }

    impl DesktopBridge for MockDesktop {
        async fn list_windows(&self) -> Result<Vec<WindowInfo>> {
            Ok(self.windows.clone())
        }

        fn screenshot_only(&self) -> Result<Vec<u8>> {
            self.jpeg_queue.lock().unwrap().pop_front().context("no image")
        }

        async fn observe(&self, screenshot: bool) -> Result<ScreenObservation> {
            self.observed_screenshots.lock().unwrap().push(screenshot);
            Ok(self
                .observations
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected extra observe()"))
        }

        async fn execute_batch(&self, batch: &ActionBatch, _obs: &ScreenObservation) -> Result<BatchReport> {
            self.executed_batches.lock().unwrap().push(batch.clone());
            Ok(self
                .reports
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected extra execute_batch()"))
        }

        async fn ask_user(&self, prompt: QuestionPrompt) -> Result<Option<String>> {
            self.asked_prompts.lock().unwrap().push(prompt);
            Ok(self.answers.lock().unwrap().pop_front().unwrap_or(None))
        }

        async fn on_state_change(&self, state: AgentState) {
            self.states.lock().unwrap().push(state);
        }

        async fn on_audit(&self, entry: SanitizedAuditEntry) {
            self.audits.lock().unwrap().push(entry);
        }

        fn monitor_rect(&self, _window: Rect) -> Option<Rect> {
            Some(SURFACE)
        }
    }

    /// Surface Pro physical screen; a maximized window ends above the 72 px taskbar.
    const SURFACE: Rect = Rect { left: 0, top: 0, right: 2196, bottom: 1464 };
    const WINDOWED: Rect = Rect { left: 120, top: 80, right: 1500, bottom: 1100 };
    const TASK_2048: &str = "Öffne Chrome, dann das Spiel 2048, und mach den Vollbildmodus an, also groß maximieren.";

    fn dummy_shot() -> Screenshot {
        Screenshot {
            mime: "image/jpeg".into(),
            base64: "/9j/AAAA".into(),
            width: 1280,
            height: 720,
            scale: 0.5,
            origin_x: 0,
            origin_y: 0,
        }
    }

    fn chrome_2048(seq: u64, rect: Rect) -> ScreenObservation {
        let mut o = obs(seq, "2048 - Google Chrome", Some("https://play2048.co"), vec![btn(1, "New Game")]);
        o.screenshot = Some(dummy_shot());
        if let Some(w) = o.window.as_mut() {
            w.rect = rect;
        }
        o
    }

    fn keys(k: &[&str]) -> Action {
        Action::PressKeys { keys: k.iter().map(|s| s.to_string()).collect() }
    }

    fn plan(seq: u64, actions: Vec<Action>) -> Result<ActionBatch, BrainError> {
        Ok(ActionBatch { observation_seq: seq, actions, memory: None, observe_after: true, plan: None })
    }

    fn completed(observation: ScreenObservation, executed: u32) -> BatchReport {
        BatchReport { executed, status: BatchStatus::Completed, error: None, observation: Some(observation), read_output: None }
    }

    #[tokio::test]
    async fn f11_fullscreen_oscillation_is_warned_then_ends_done_without_retoggling() {
        // Live bug: F11 went on, then the planner kept pressing F11, flipping fullscreen off and on forever.
        let desktop = Arc::new(MockDesktop::new(
            vec![chrome_2048(1, WINDOWED), chrome_2048(3, SURFACE)],
            vec![completed(chrome_2048(2, SURFACE), 2)],
            vec![],
        ));
        let planner = Arc::new(MockPlanner::new(vec![
            plan(1, vec![keys(&["f11"]), Action::WaitMs { ms: 500 }]),
            plan(2, vec![keys(&["F11"]), Action::WaitMs { ms: 500 }]),
            plan(3, vec![keys(&["f11"])]),
        ]));
        let orch = TaskOrchestrator::with_planner(
            desktop.clone(),
            planner.clone(),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );

        let outcome = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            orch.run_task(RunSession::new("Mach das Fenster zum Vollbild", ModelId::ClaudeHaiku, 50)),
        )
        .await
        .expect("loop guard must end the run")
        .unwrap();

        match &outcome {
            OrchestratorOutcome::Done { summary, batches: 1 } => assert!(summary.contains("Vollbild"), "{summary}"),
            other => panic!("expected Done after one F11, got {other:?}"),
        }
        assert_eq!(desktop.executed_batches.lock().unwrap().len(), 1, "the second F11 must never run");
        assert!(desktop.asked_prompts.lock().unwrap().is_empty());
        assert_eq!(orch.state(), AgentState::Idle);

        let seen = planner.seen_requests.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(!seen[1].user_notes.iter().any(|n| n.contains("LOOP-WARNUNG")));
        assert!(seen[2].user_notes.iter().any(|n| n == LOOP_WARNING));
        assert!(seen[2].history.last().and_then(|h| h.note.as_deref()).is_some_and(|n| n.contains("not executed")));
        assert_eq!(seen[2].monitor, Some(SURFACE));
        assert!(LOOP_WARNING.chars().count() <= 200, "the turn prompt truncates notes at 200 chars");
    }

    #[tokio::test]
    async fn toggle_loop_without_reached_goal_asks_once_and_pauses() {
        // Win+Up and Win+Down alternate while the window stays normal: never claim success, never spin.
        let desktop = Arc::new(MockDesktop::new(
            vec![chrome_2048(1, WINDOWED), chrome_2048(3, WINDOWED), chrome_2048(4, WINDOWED)],
            vec![completed(chrome_2048(2, WINDOWED), 1)],
            vec![None],
        ));
        let planner = Arc::new(MockPlanner::new(vec![
            plan(1, vec![keys(&["win", "up"])]),
            plan(3, vec![keys(&["win", "down"])]),
            plan(4, vec![keys(&["win", "up"])]),
        ]));
        let orch = TaskOrchestrator::with_planner(
            desktop.clone(),
            planner,
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let outcome = orch.run_task(RunSession::new(TASK_2048, ModelId::ClaudeHaiku, 51)).await.unwrap();
        assert_eq!(outcome, OrchestratorOutcome::Paused);
        assert_eq!(desktop.executed_batches.lock().unwrap().len(), 1);
        let asked = desktop.asked_prompts.lock().unwrap();
        match asked.as_slice() {
            [QuestionPrompt::Text { question }] => assert!(prompt::is_clean_user_text(question), "{question}"),
            other => panic!("expected one loop question, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn replaying_a_batch_on_a_screen_it_already_ran_on_is_skipped() {
        // A -> B -> A: B brought the screen back to where A ran, so A again would just oscillate.
        let home = |seq| rich_obs(seq, "Mail", Some("https://mail.example"), vec![btn(1, "Inbox"), btn(2, "Drafts")]);
        let drafts = rich_obs(2, "Mail", Some("https://mail.example/drafts"), vec![btn(1, "Inbox"), btn(2, "Drafts")]);
        let desktop = Arc::new(MockDesktop::new(
            vec![home(1), home(4)],
            vec![
                completed(drafts, 1),
                completed(home(3), 1),
                BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None },
            ],
            vec![],
        ));
        let click = |id| Action::Click { target: Target::Element { element: id } };
        let planner = Arc::new(MockPlanner::new(vec![
            plan(1, vec![click(2)]),
            plan(2, vec![click(1)]),
            plan(3, vec![click(2), Action::WaitMs { ms: 300 }]),
            plan(4, vec![Action::Done { summary: "ok".into() }]),
        ]));
        let orch = TaskOrchestrator::with_planner(
            desktop.clone(),
            planner.clone(),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let outcome = orch.run_task(RunSession::new("Open drafts", ModelId::ClaudeHaiku, 52)).await.unwrap();
        assert_eq!(outcome, OrchestratorOutcome::Done { summary: "ok".into(), batches: 3 });
        let ran = desktop.executed_batches.lock().unwrap();
        assert_eq!(ran.len(), 3);
        assert_eq!(ran[2].actions, vec![Action::Done { summary: "ok".into() }]);
        assert!(planner.seen_requests.lock().unwrap()[3].user_notes.iter().any(|n| n == LOOP_WARNING));
    }

    #[test]
    fn loop_guard_spots_window_toggles_and_ignores_waits() {
        let mut o = chrome_2048(1, WINDOWED);
        o.elements.push(btn(2, "Maximieren"));
        let chords: [&[&str]; 4] = [&["F11"], &["alt", "Enter"], &["win", "up"], &["meta", "down"]];
        for k in chords {
            assert!(is_window_toggle(&keys(k), &o), "{k:?}");
        }
        assert!(is_window_toggle(&Action::Click { target: Target::Element { element: 2 } }, &o));
        assert!(!is_window_toggle(&keys(&["ctrl", "l"]), &o));
        assert!(!is_window_toggle(&keys(&["up"]), &o), "arrow keys play 2048, they are not toggles");

        let mut guard = LoopGuard::default();
        let wait = ActionBatch { observation_seq: 1, actions: vec![Action::WaitMs { ms: 800 }], memory: None, observe_after: true, plan: None };
        guard.record(&wait, 1, &o);
        assert!(!guard.would_loop(&wait, &o), "waiting on a slow page twice is not a loop");
        let double = ActionBatch { observation_seq: 1, actions: vec![keys(&["f11"]), keys(&["f11"])], memory: None, observe_after: true, plan: None };
        assert!(guard.would_loop(&double, &o), "two toggles in one batch cancel out");
        let once = ActionBatch { observation_seq: 1, actions: vec![keys(&["f11"])], memory: None, observe_after: true, plan: None };
        assert!(!guard.would_loop(&once, &o));
        assert!(guard.record(&once, 1, &o));
        let mut other_window = o.clone();
        other_window.window.as_mut().unwrap().hwnd = 2;
        assert!(!guard.would_loop(&once, &other_window), "toggles are tracked per window");

        let click = plan(1, vec![Action::Click { target: Target::Element { element: 1 } }]).unwrap();
        let mut before = o.clone();
        before.screenshot = None;
        guard.record(&click, 1, &before);
        assert!(guard.would_loop(&click, &o), "adding a screenshot must not allow replay");
    }

    struct MockPlanner {
        plans: Mutex<VecDeque<Result<ActionBatch, BrainError>>>,
        seen_requests: Mutex<Vec<PlanRequest>>,
    }

    impl MockPlanner {
        fn new(plans: Vec<Result<ActionBatch, BrainError>>) -> Self {
            Self {
                plans: Mutex::new(plans.into()),
                seen_requests: Mutex::new(Vec::new()),
            }
        }
    }

    impl BrainPlanner for MockPlanner {
        async fn plan_batch(
            &self,
            req: &PlanRequest,
            _cancel: watch::Receiver<bool>,
        ) -> Result<ActionBatch, BrainError> {
            self.seen_requests.lock().unwrap().push(req.clone());
            self.plans
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected extra plan_batch()")
        }
    }

    fn obs(seq: u64, title: &str, url: Option<&str>, elements: Vec<UiElement>) -> ScreenObservation {
        ScreenObservation {
            seq,
            window: Some(WindowInfo {
                hwnd: 1,
                title: title.into(),
                process: "chrome.exe".into(),
                rect: SURFACE,
            }),
            url: url.map(str::to_owned),
            elements,
            screenshot: None,
            blocked: None,
            visible_text: vec![],
            scan_ms: 4,
        }
    }

    /// Observation modeling a normal Chrome/web window with rich UIA controls (`>= 6` labeled elements).
    fn rich_obs(
        seq: u64,
        title: &str,
        url: Option<&str>,
        mut elements: Vec<UiElement>,
    ) -> ScreenObservation {
        for (idx, label) in ["Zurück", "Vorwärts", "Aktualisieren", "Adressleiste", "Neuer Tab", "Menü"]
            .into_iter()
            .enumerate()
        {
            elements.push(btn(900 + idx as u32, label));
        }
        obs(seq, title, url, elements)
    }

    fn btn(id: u32, name: &str) -> UiElement {
        UiElement {
            id,
            name: name.into(),
            control_type: "Button".into(),
            rect: Rect { left: 10, top: 10, right: 80, bottom: 40 },
            value: None,
            enabled: true,
        }
    }

    #[tokio::test]
    async fn chat_to_form_memory_outlives_history_but_not_the_run() {
        let form = |seq| {
            let mut o = rich_obs(seq, "Registration - Google Forms", Some("docs.google.com/forms"), vec![]);
            o.visible_text = vec!["City?".into(), "Protected by reCAPTCHA".into()];
            o.screenshot = Some(dummy_shot());
            o
        };
        let mut chat = rich_obs(2, "Project chat", None, vec![]);
        chat.window.as_mut().unwrap().process = "Teams.exe".into();
        chat.window.as_mut().unwrap().hwnd = 2;
        chat.visible_text = vec!["City: Köln".into()];
        chat.screenshot = Some(dummy_shot());
        let mut windows = vec![
            WindowInfo { hwnd: 3, process: "Opal.exe".into(), title: "Bar".into(), rect: SURFACE },
            chat.window.clone().unwrap(), form(1).window.unwrap(),
        ];
        windows.extend((4..20).map(|hwnd| WindowInfo {
            hwnd, process: "app.exe".into(), title: format!("Window {hwnd}"), rect: SURFACE,
        }));
        let mut reports = vec![completed(chat, 1), completed(form(3), 1)];
        let mut plans = vec![
            plan(1, vec![Action::FocusWindow { query: "Project chat".into() }]),
            plan(2, vec![Action::FocusWindow { query: "Google Forms".into() }]),
        ];
        plans[1].as_mut().unwrap().memory = Some(format!("  City: Köln\n{}", "ä".repeat(2600)));
        for seq in 3..16 {
            let mut next = form(seq + 1);
            next.visible_text.push(format!("Section {seq}"));
            reports.push(completed(next, 1));
            plans.push(plan(seq, vec![Action::Scroll { target: None, dx: 0, dy: 3 }]));
        }
        plans[2].as_mut().unwrap().memory = Some("  ".into());
        plans.push(plan(16, vec![Action::TypeText { text: "Köln".into() }]));
        plans[15].as_mut().unwrap().memory = Some("  City: Köln\nFinal section  ".into());
        let mut filled = form(17);
        filled.visible_text.push("Köln".into());
        reports.extend([completed(filled, 1), done_report(), done_report()]);
        for seq in [17, 18] {
            plans.push(plan(seq, vec![Action::Done { summary: "Done".into() }]));
        }
        let mut desktop = MockDesktop::new(vec![form(1), form(18)], reports, vec![]);
        desktop.windows = windows;
        let desktop = Arc::new(desktop);
        let planner = Arc::new(MockPlanner::new(plans));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(),
            Arc::new(GeminiDecision2::disabled()), OrchestratorConfig::default());
        for task in ["Fill the form using the project chat", "Check the form"] {
            let result = orch.run_task(RunSession::new(task, ModelId::ClaudeHaiku, 1)).await.unwrap();
            assert!(matches!(result, OrchestratorOutcome::Done { .. }));
        }
        let seen = planner.seen_requests.lock().unwrap();
        assert_eq!(seen[0].open_windows.len(), 12);
        assert_eq!(seen[0].open_windows[0].title, "Project chat");
        assert_eq!(seen[1].observation.visible_text, ["City: Köln"]);
        assert!(seen[1].memory.is_none());
        assert_eq!(seen[15].history.len(), 12);
        let memory = seen[15].memory.as_deref().unwrap();
        assert!(memory.starts_with("City: Köln\n"));
        assert_eq!(memory.chars().count(), 2500);
        assert_eq!(seen[16].memory.as_deref(), Some("City: Köln\nFinal section"));
        assert!(seen[17].memory.is_none() && seen[17].history.is_empty());
        assert!(desktop.asked_prompts.lock().unwrap().is_empty());
        assert!(desktop.executed_batches.lock().unwrap().iter().all(|b| b.memory.is_none()));
        assert_eq!(*desktop.observed_screenshots.lock().unwrap(), [true, true]);
    }

    #[tokio::test]
    async fn sequential_mid_run_overrides_keep_only_the_latest() {
        struct PausingPlanner(tokio::sync::Notify, tokio::sync::Notify);
        impl BrainPlanner for PausingPlanner {
            async fn plan_batch(&self, req: &PlanRequest, _: watch::Receiver<bool>) -> Result<ActionBatch, BrainError> {
                assert_eq!(req.task, "Prepare a draft");
                match req.observation.seq {
                    1 => assert!(req.user_notes.is_empty()),
                    2 => assert_eq!(req.user_notes, ["USER OVERRIDE: Use English"]),
                    3 => assert_eq!(req.user_notes, ["USER OVERRIDE: Use German"]),
                    _ => panic!("unexpected turn"),
                }
                if req.observation.seq < 3 {
                    self.0.notify_one();
                    self.1.notified().await;
                }
                plan(req.observation.seq, vec![Action::Done { summary: "Done".into() }])
            }
        }
        let desktop = Arc::new(MockDesktop::new(
            (1..=3).map(|seq| rich_obs(seq, "Draft", None, vec![])).collect(), vec![done_report()], vec![],
        ));
        let planner = Arc::new(PausingPlanner(Default::default(), Default::default()));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(),
            Arc::new(GeminiDecision2::disabled()), OrchestratorConfig::default());
        let (result, _) = tokio::join!(
            orch.run_task(RunSession::new("Prepare a draft", ModelId::ClaudeHaiku, 1)),
            async {
                planner.0.notified().await;
                orch.inject_voice_utterance("Use English", false).await;
                planner.1.notify_one();
                planner.0.notified().await;
                orch.inject_voice_utterance("Use French", false).await;
                orch.inject_voice_utterance("Use German", false).await;
                planner.1.notify_one();
            },
        );
        assert!(matches!(result.unwrap(), OrchestratorOutcome::Done { batches: 1, .. }));
        assert!(desktop.asked_prompts.lock().unwrap().is_empty());
    }

    #[test]
    fn form_and_chat_tasks_request_visual_verification() {
        assert_eq!(OrchestratorConfig::default().max_turns, 60);
        for task in ["Form", "Forms", "Formular", "ausfüllen", "ausfuellen", "fill", "Chat", "Nachricht",
            "Message", "WhatsApp", "Dokument", "Document", "PDF"] {
            assert!(task_needs_visual_context(task, &[]), "{task}");
        }
        assert!(!task_needs_visual_context("Get information", &[]));
    }

    #[tokio::test]
    async fn successful_batches_clear_transient_notes() {
        let page = |seq| chrome_2048(seq, WINDOWED);
        let desktop = Arc::new(MockDesktop::new(
            vec![obs(1, "Just a moment...", None, vec![]), page(2), page(3), page(5)],
            vec![completed(page(4), 1), completed(page(6), 1), done_report()],
            vec![Some("Weiter".into())],
        ));
        let planner = Arc::new(MockPlanner::new(vec![
            Err(BrainError::InvalidOutput("invalid".into())),
            plan(3, vec![keys(&["f11"])]),
            plan(4, vec![keys(&["f11"])]),
            plan(5, vec![Action::WaitMs { ms: 100 }]),
            plan(6, vec![Action::Done { summary: "Done".into() }]),
        ]));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(),
            Arc::new(GeminiDecision2::disabled()), OrchestratorConfig::default());
        let result = orch.run_task(RunSession::new(TASK_2048, ModelId::ClaudeHaiku, 2)).await.unwrap();
        assert!(matches!(result, OrchestratorOutcome::Done { .. }));
        let seen = planner.seen_requests.lock().unwrap();
        assert_eq!(seen[1].user_notes, ["USER HANDOVER: Weiter", INVALID_OUTPUT_NOTE]);
        assert!(seen[2].user_notes.is_empty());
        assert_eq!(seen[3].user_notes, [LOOP_WARNING]);
        assert!(seen[4].user_notes.is_empty());
        assert_eq!(desktop.asked_prompts.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn correction_during_planning_discards_the_old_batch() {
        struct Delayed(tokio::sync::Notify, tokio::sync::Notify);
        impl BrainPlanner for Delayed {
            async fn plan_batch(&self, req: &PlanRequest, _: watch::Receiver<bool>) -> Result<ActionBatch, BrainError> {
                if req.observation.seq == 1 {
                    self.0.notify_one();
                    self.1.notified().await;
                } else {
                    assert!(req.user_notes.iter().any(|note| note.contains("instead")));
                }
                Ok(ActionBatch {
                    observation_seq: req.observation.seq,
                    actions: vec![Action::Done { summary: "ok".into() }],
                    memory: None,
                    observe_after: false, plan: None,
                })
            }
        }
        let desktop = Arc::new(MockDesktop::new(
            vec![rich_obs(1, "Start", None, vec![]), rich_obs(2, "Next", None, vec![])],
            vec![BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None }],
            vec![],
        ));
        let planner = Arc::new(Delayed(Default::default(), Default::default()));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(),
            Arc::new(GeminiDecision2::disabled()), OrchestratorConfig::default());
        let (result, _) = tokio::join!(
            orch.run_task(RunSession::new("test", ModelId::ClaudeHaiku, 1)),
            async {
                planner.0.notified().await;
                orch.inject_voice_utterance("Use this instead", false).await;
                planner.1.notify_one();
            },
        );
        assert!(matches!(result.unwrap(), OrchestratorOutcome::Done { .. }));
        assert_eq!(desktop.executed_batches.lock().unwrap()[0].observation_seq, 2);
    }

    #[tokio::test]
    async fn new_challenge_preempts_verification_and_turn_limit() {
        let start = rich_obs(1, "Start", None, vec![]);
        let challenge = obs(2, "Just a moment", None, vec![]);
        let desktop = Arc::new(MockDesktop::new(vec![start], vec![BatchReport {
            executed: 1, status: BatchStatus::Completed, error: None, observation: Some(challenge), read_output: None,
        }], vec![None]));
        let planner = Arc::new(MockPlanner::new(vec![Ok(ActionBatch {
            observation_seq: 1, actions: vec![Action::WaitMs { ms: 1 }], memory: None, observe_after: true, plan: None,
        })]));
        let orch = TaskOrchestrator::with_planner(
            desktop.clone(), planner, Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig { max_turns: 1, ..Default::default() },
        );
        let result = orch.run_task(RunSession::new("test", ModelId::ClaudeHaiku, 1)).await.unwrap();
        assert_eq!(result, OrchestratorOutcome::Blocked(BlockReason::Captcha));
        assert_eq!(desktop.asked_prompts.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn full_loop_with_ask_user_and_sanitized_audit() {
        let obs1 = rich_obs(1, "LinkedIn - Chrome", Some("https://linkedin.com/jobs"), vec![btn(1, "Bewerben")]);
        let obs2 = rich_obs(2, "LinkedIn - Chrome", Some("https://linkedin.com/jobs/apply"), vec![btn(2, "Absenden")]);

        let desktop = Arc::new(MockDesktop::new(
            vec![obs1],
            vec![
                BatchReport {
                    executed: 2,
                    status: BatchStatus::NeedsUser,
                    error: None,
                    observation: Some(obs2), read_output: None,
                },
                BatchReport {
                    executed: 2,
                    status: BatchStatus::Done,
                    error: None,
                    observation: None, read_output: None,
                },
            ],
            vec![Some("Englischer Lebenslauf".into())],
        ));

        let planner = Arc::new(MockPlanner::new(vec![
            Ok(ActionBatch {
                observation_seq: 1,
                actions: vec![
                    Action::TypeText { text: "TopSecretValue".into() },
                    Action::AskUser {
                        prompt: QuestionPrompt::Choice {
                            question: "Welcher CV (PDF) — jetzt wählen?".into(),
                            options: vec!["Deutsch (2026)".into(), "Englisch".into()],
                        },
                    },
                ],
                memory: None,
                observe_after: true, plan: None,
            }),
            Ok(ActionBatch {
                observation_seq: 2,
                actions: vec![
                    Action::Click { target: Target::Element { element: 2 } },
                    Action::Done { summary: "Bewerbung abgeschickt.".into() },
                ],
                memory: None,
                observe_after: true, plan: None,
            }),
        ]));

        let orch = TaskOrchestrator::with_planner(
            desktop.clone(),
            planner.clone(),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );

        let session = RunSession::new("Bewirb dich auf die Stelle", ModelId::ClaudeHaiku, 100);
        let outcome = orch.run_task(session).await.unwrap();
        assert_eq!(
            outcome,
            OrchestratorOutcome::Done {
                summary: "Bewerbung abgeschickt.".into(),
                batches: 2,
            }
        );

        // Verify AskUser prompt was sanitized before showing to user.
        let asked = desktop.asked_prompts.lock().unwrap();
        assert_eq!(asked.len(), 1);
        match &asked[0] {
            QuestionPrompt::Choice { question, options } => {
                assert!(prompt::is_clean_user_text(question), "{question}");
                assert!(options.iter().all(|o| prompt::is_clean_user_text(o)), "{options:?}");
            }
            other => panic!("unexpected {other:?}"),
        }

        // Verify user answer was forwarded into turn 2 planner context.
        let seen = planner.seen_requests.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(seen[1].user_notes.iter().any(|n| n.contains("Englischer Lebenslauf")));

        // Verify audit entries never contain plaintext typed text.
        let audits = desktop.audits.lock().unwrap();
        assert_eq!(audits.len(), 4);
        let audit_json = serde_json::to_string(&*audits).unwrap();
        assert!(!audit_json.contains("TopSecretValue"));
        assert_eq!(orch.state(), AgentState::Idle);
    }

    #[tokio::test]
    async fn safety_gate_stops_captcha_and_banking_without_calling_planner() {
        // 1. Captcha on observation -> handover; user cancels -> Blocked(Captcha), planner never called.
        let captcha_obs = obs(1, "Just a moment...", Some("https://example.com"), vec![btn(1, "Verify you are human")]);
        let desktop = Arc::new(MockDesktop::new(vec![captcha_obs], vec![], vec![None]));
        let planner = Arc::new(MockPlanner::new(vec![]));
        let orch = TaskOrchestrator::with_planner(
            desktop.clone(),
            planner.clone(),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );

        let res = orch
            .run_task(RunSession::new("Open site", ModelId::ClaudeHaiku, 1))
            .await
            .unwrap();
        assert_eq!(res, OrchestratorOutcome::Blocked(BlockReason::Captcha));
        assert!(planner.seen_requests.lock().unwrap().is_empty());
        assert!(desktop.executed_batches.lock().unwrap().is_empty());

        // 2. Planner tries to open a banking URL -> pre-execution gate blocks it before execute_batch!
        let normal_obs = rich_obs(1, "Chrome", Some("https://google.com"), vec![btn(1, "Search")]);
        let desktop2 = Arc::new(MockDesktop::new(vec![normal_obs], vec![], vec![None]));
        let planner2 = Arc::new(MockPlanner::new(vec![Ok(ActionBatch {
            observation_seq: 1,
            actions: vec![Action::OpenTarget { target: "https://banking.dkb.de/login".into() }],
            memory: None,
            observe_after: true, plan: None,
        })]));
        let orch2 = TaskOrchestrator::with_planner(
            desktop2.clone(),
            planner2,
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let res2 = orch2
            .run_task(RunSession::new("Check balance", ModelId::ClaudeOpus, 2))
            .await
            .unwrap();
        assert_eq!(res2, OrchestratorOutcome::Blocked(BlockReason::Banking));
        assert!(desktop2.executed_batches.lock().unwrap().is_empty(), "banking action must NEVER execute");
    }

    #[tokio::test]
    async fn mid_run_voice_injection_gates_private_talk_steers_and_stops() {
        let obs1 = obs(1, "Chrome", Some("https://linkedin.com"), vec![btn(1, "Weiter")]);
        let desktop = Arc::new(MockDesktop::new(
            vec![obs1],
            vec![BatchReport {
                executed: 1,
                status: BatchStatus::Done,
                error: None,
                observation: None, read_output: None,
            }],
            vec![],
        ));
        let planner = Arc::new(MockPlanner::new(vec![Ok(ActionBatch {
            observation_seq: 1,
            actions: vec![Action::Done { summary: "Erledigt".into() }],
            memory: None,
            observe_after: true, plan: None,
        })]));
        let orch = TaskOrchestrator::with_planner(
            desktop,
            planner.clone(),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );

        // Simulate a previously cancelled run whose last receiver has gone away.
        let previous = orch.cancel_tx.subscribe();
        orch.stop();
        assert!(*previous.borrow());
        drop(previous);

        // Hands-free private talk without active task -> ignored.
        assert_eq!(
            orch.inject_voice_utterance("Hast du heute schon gegessen?", true).await,
            VoiceInjectionOutcome::Ignored
        );

        // Hands-free wake word steering correction -> injected!
        assert_eq!(
            orch.inject_voice_utterance("Opal, nimm die englische Version", true).await,
            VoiceInjectionOutcome::Injected {
                text: "Opal, nimm die englische Version".into(),
                via_decision2: false,
            }
        );

        // Push-to-talk always accepted even without wake word.
        assert_eq!(
            orch.inject_voice_utterance("Bitte PDF anhängen", false).await,
            VoiceInjectionOutcome::Injected {
                text: "Bitte PDF anhängen".into(),
                via_decision2: false,
            }
        );

        let res = orch
            .run_task(RunSession::new("Bewerbung", ModelId::GeminiNeon, 5))
            .await
            .unwrap();
        assert!(matches!(res, OrchestratorOutcome::Done { .. }));
        {
            let seen = planner.seen_requests.lock().unwrap();
            assert_eq!(seen[0].user_notes, ["USER OVERRIDE: Bitte PDF anhängen"]);
        }

        // Pure stop command cancels immediately.
        assert_eq!(
            orch.inject_voice_utterance("Opal stopp", true).await,
            VoiceInjectionOutcome::Stopped
        );
        assert!(is_pure_stop_command("Stopp"));
        assert!(is_pure_stop_command("Opal, abbrechen!"));
        assert!(!is_pure_stop_command("Stopp, nimm das andere PDF"));
    }

    #[tokio::test]
    async fn t3_active_and_brain_unavailable_outcomes() {
        let desktop = Arc::new(MockDesktop::new(vec![], vec![], vec![]));
        let planner = Arc::new(MockPlanner::new(vec![]));
        let orch = TaskOrchestrator::with_planner(
            desktop,
            planner,
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let res = orch
            .run_task(RunSession::new("Open Notion", ModelId::T3Active, 10))
            .await
            .unwrap();
        assert!(matches!(res, OrchestratorOutcome::DelegatedToT3(ref d) if d.task == "Open Notion"));

        // Rate limit from Codex maps cleanly to OrchestratorOutcome::BrainUnavailable.
        let desktop2 = Arc::new(MockDesktop::new(
            vec![rich_obs(1, "Chrome", None, vec![btn(1, "OK")])],
            vec![],
            vec![],
        ));
        let planner2 = Arc::new(MockPlanner::new(vec![Err(BrainError::BrainUnavailable {
            model: ModelId::CodexAstra,
            reason: "429 rate limit".into(),
        })]));
        let orch2 = TaskOrchestrator::with_planner(
            desktop2,
            planner2,
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let res2 = orch2
            .run_task(RunSession::new("Do task", ModelId::CodexAstra, 11))
            .await
            .unwrap();
        assert_eq!(
            res2,
            OrchestratorOutcome::BrainUnavailable {
                model: ModelId::CodexAstra,
                reason: "429 rate limit".into(),
            }
        );
    }

    #[tokio::test]
    async fn decision2_fast_pick_bypasses_cli_planner_only_on_success() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let var = format!("OPAL_ORCH_D2_KEY_{}", std::process::id());
        // SAFETY: unique env var scoped to this test.
        unsafe { std::env::set_var(&var, "mock-key") };
        let d2 = Arc::new(GeminiDecision2::new(Decision2Config {
            enabled: true,
            model: "gemini-decision-2".into(),
            endpoint: format!("http://{addr}/v1beta/decisions"),
            api_key_env: var.clone(),
        }));
        unsafe { std::env::remove_var(&var) };

        let obs1 = obs(1, "LinkedIn", Some("https://linkedin.com"), vec![btn(1, "Abbrechen"), btn(2, "Bewerben")]);
        let desktop = Arc::new(MockDesktop::new(
            vec![obs1.clone()],
            vec![BatchReport {
                executed: 1,
                status: BatchStatus::Completed,
                error: None,
                observation: None, read_output: None,
            }],
            vec![],
        ));
        // Empty planner queue: if the CLI planner were invoked, MockPlanner would panic!
        let planner = Arc::new(MockPlanner::new(vec![]));
        let orch = TaskOrchestrator::with_planner(
            desktop.clone(),
            planner,
            d2.clone(),
            OrchestratorConfig::default(),
        );

        let res = orch
            .run_task(RunSession::new("Klick auf Bewerben", ModelId::ClaudeHaiku, 20))
            .await
            .unwrap();
        assert!(matches!(res, OrchestratorOutcome::Done { batches: 1, .. }));

        {
            let ran = desktop.executed_batches.lock().unwrap();
            assert_eq!(ran.len(), 1);
            assert_eq!(ran[0].actions, vec![Action::Click { target: Target::Element { element: 2 } }]);
        }

        // A failed click must go to the planner, even when the model was confident.
        let mut fresh = obs1.clone();
        fresh.seq = 2;
        fresh.screenshot = Some(dummy_shot());
        let desktop = Arc::new(MockDesktop::new(vec![obs1, fresh], vec![
            BatchReport {
                executed: 0, status: BatchStatus::Failed,
                error: Some("element moved".into()), observation: None, read_output: None,
            },
            done_report(),
        ], vec![]));
        let planner = Arc::new(MockPlanner::new(vec![plan(2, vec![Action::Done { summary: "Checked".into() }])]));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(), d2, OrchestratorConfig::default());
        let res = orch.run_task(RunSession::new("Klick auf Bewerben", ModelId::ClaudeHaiku, 21)).await.unwrap();
        assert_eq!(res, OrchestratorOutcome::Done { summary: "Checked".into(), batches: 2 });
        assert_eq!(*desktop.observed_screenshots.lock().unwrap(), [false, true]);
        let request = planner.seen_requests.lock().unwrap()[0].clone();
        let note = request.history[0].note.as_deref().unwrap();
        assert!(note.contains("reflex #1 click #2") && note.contains("Bewerben") && note.contains("moved"));
        assert!(tokio::time::timeout(std::time::Duration::from_millis(20), listener.accept()).await.is_err());
    }

    #[tokio::test]
    async fn captcha_handover_resume_and_mid_plan_voice_stop() {
        // Part A: User solves Captcha during handover and resumes -> task completes cleanly.
        let captcha_obs = obs(1, "Just a moment...", Some("https://portal.example"), vec![btn(1, "reCAPTCHA")]);
        let clean_obs = rich_obs(2, "Portal", Some("https://portal.example/form"), vec![btn(2, "Submit")]);
        let desktop = Arc::new(MockDesktop::new(
            vec![captcha_obs, clean_obs],
            vec![BatchReport {
                executed: 1,
                status: BatchStatus::Done,
                error: None,
                observation: None, read_output: None,
            }],
            vec![Some("fertig".into())],
        ));
        let planner = Arc::new(MockPlanner::new(vec![Ok(ActionBatch {
            observation_seq: 2,
            actions: vec![Action::Done { summary: "Formular gesendet".into() }],
            memory: None,
            observe_after: true, plan: None,
        })]));
        let orch = TaskOrchestrator::with_planner(
            desktop.clone(),
            planner,
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let outcome = orch
            .run_task(RunSession::new("Formular absenden", ModelId::ClaudeHaiku, 30))
            .await
            .unwrap();
        assert_eq!(
            outcome,
            OrchestratorOutcome::Done {
                summary: "Formular gesendet".into(),
                batches: 1,
            }
        );
        {
            let states = desktop.states.lock().unwrap();
            assert!(states.contains(&AgentState::Blocked(BlockReason::Captcha)));
            assert_eq!(states.last(), Some(&AgentState::Idle));
        }

        // Part B: Voice "Stopp" cancels an in-flight slow planner immediately.
        struct SlowPlanner;
        impl BrainPlanner for SlowPlanner {
            async fn plan_batch(
                &self,
                _req: &PlanRequest,
                mut cancel: watch::Receiver<bool>,
            ) -> Result<ActionBatch, BrainError> {
                while !*cancel.borrow() {
                    if cancel.changed().await.is_err() {
                        break;
                    }
                }
                Err(BrainError::Cancelled)
            }
        }

        let desktop2 = Arc::new(MockDesktop::new(
            vec![rich_obs(1, "Chrome", Some("https://linkedin.com"), vec![btn(1, "OK")])],
            vec![],
            vec![],
        ));
        let orch2 = Arc::new(TaskOrchestrator::with_planner(
            desktop2.clone(),
            Arc::new(SlowPlanner),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        ));
        let run_handle = tokio::spawn({
            let orch2 = orch2.clone();
            async move {
                orch2
                    .run_task(RunSession::new("Lange Aufgabe", ModelId::ClaudeOpus, 31))
                    .await
                    .unwrap()
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        assert_eq!(
            orch2.inject_voice_utterance("Stopp", true).await,
            VoiceInjectionOutcome::Stopped
        );
        let stopped_outcome = tokio::time::timeout(std::time::Duration::from_secs(2), run_handle)
            .await
            .expect("voice stop must end run immediately")
            .unwrap();
        assert_eq!(stopped_outcome, OrchestratorOutcome::Paused);
        assert!(desktop2.executed_batches.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn effort_level_propagates_from_run_session_to_planner() {
        let obs1 = rich_obs(1, "Chrome", Some("https://linkedin.com"), vec![btn(1, "Bewerben")]);
        let desktop = Arc::new(MockDesktop::new(
            vec![obs1],
            vec![BatchReport {
                executed: 1,
                status: BatchStatus::Done,
                error: None,
                observation: None, read_output: None,
            }],
            vec![],
        ));
        let planner = Arc::new(MockPlanner::new(vec![Ok(ActionBatch {
            observation_seq: 1,
            actions: vec![Action::Done { summary: "Fertig".into() }],
            memory: None,
            observe_after: true, plan: None,
        })]));
        let orch = TaskOrchestrator::with_planner(
            desktop,
            planner.clone(),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let session = RunSession::with_effort(
            "Komplexe Analyse",
            ModelId::GeminiNeon,
            opal_core::EffortLevel::XHigh,
            42,
        );
        let outcome = orch.run_task(session).await.unwrap();
        assert!(matches!(outcome, OrchestratorOutcome::Done { .. }));
        let seen = planner.seen_requests.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].effort, opal_core::EffortLevel::XHigh);
        assert!(seen[0].deep);
        assert_eq!(seen[0].raw_model, None);
        assert_eq!(seen[0].raw_effort, None);
    }

    #[tokio::test]
    async fn dynamic_raw_model_and_effort_propagate_from_run_session_to_planner() {
        let obs1 = rich_obs(1, "Chrome", Some("https://linkedin.com"), vec![btn(1, "Bewerben")]);
        let desktop = Arc::new(MockDesktop::new(
            vec![obs1],
            vec![BatchReport {
                executed: 1,
                status: BatchStatus::Done,
                error: None,
                observation: None, read_output: None,
            }],
            vec![],
        ));
        let planner = Arc::new(MockPlanner::new(vec![Ok(ActionBatch {
            observation_seq: 1,
            actions: vec![Action::Done { summary: "Fertig".into() }],
            memory: None,
            observe_after: true, plan: None,
        })]));
        let orch = TaskOrchestrator::with_planner(
            desktop,
            planner.clone(),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let session = RunSession::with_effort(
            "Dynamisches Modell",
            ModelId::ClaudeOpus,
            opal_core::EffortLevel::XHigh,
            43,
        )
        .with_raw_model(Some("claude-sonnet-5-5".into()), Some("max".into()));

        let outcome = orch.run_task(session).await.unwrap();
        assert!(matches!(outcome, OrchestratorOutcome::Done { .. }));
        let seen = planner.seen_requests.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].raw_model.as_deref(), Some("claude-sonnet-5-5"));
        assert_eq!(seen[0].raw_effort.as_deref(), Some("max"));
        assert_eq!(seen[0].effective_effort_str(), "max");
    }

    #[tokio::test]
    async fn direct_reflex_open_and_nav_bypass_planner_while_multistep_routes_to_planner() {
        // Offline-enabled Decision 2 (enabled=true, no API key): local 0ms open & nav reflexes fire cleanly.
        let offline_enabled = || {
            Arc::new(GeminiDecision2::new(Decision2Config {
                enabled: true,
                api_key_env: "OPAL_TEST_OFFLINE_REFLEX_NO_KEY".into(),
                ..Default::default()
            }))
        };

        // 1. Simple open executes only OpenTarget. The executor confirms completion.
        let desktop_open = Arc::new(MockDesktop::new(
            vec![rich_obs(1, "Desktop", None, vec![])],
            vec![BatchReport { executed: 1, status: BatchStatus::Completed, error: None, observation: None, read_output: None }],
            vec![],
        ));
        let orch_open = TaskOrchestrator::with_planner(
            desktop_open.clone(),
            Arc::new(MockPlanner::new(vec![])),
            offline_enabled(),
            OrchestratorConfig::default(),
        );
        let outcome = orch_open
            .run_task(RunSession::new("Geh auf play2048.co", ModelId::ClaudeHaiku, 60))
            .await
            .unwrap();
        assert!(matches!(outcome, OrchestratorOutcome::Done { batches: 1, .. }), "{outcome:?}");
        {
            let ran = desktop_open.executed_batches.lock().unwrap();
            assert_eq!(ran.len(), 1);
            assert!(ran[0].observe_after);
            assert_eq!(
                ran[0].actions[0],
                Action::OpenTarget { target: "https://play2048.co".into() }
            );
            assert_eq!(ran[0].actions.len(), 1);
        }

        // 2. Simple scroll ("scroll runter") and shortcut ("geh zurück") execute directly without planner.
        for (cmd, expected_action) in [
            ("Öffne Chrome", Action::OpenTarget { target: "chrome.exe".into() }),
            ("Öffne 2048", Action::OpenTarget { target: "https://play2048.co".into() }),
            ("Zurück", keys(&["alt", "left"])),
            ("scroll runter", Action::Scroll { target: None, dx: 0, dy: 5 }),
            ("geh zurück", keys(&["alt", "left"])),
            ("neuer Tab", keys(&["ctrl", "t"])),
            ("Tab schließen", keys(&["ctrl", "w"])),
            ("aktualisieren", keys(&["f5"])),
        ] {
            let d = Arc::new(MockDesktop::new(
                vec![rich_obs(1, "Chrome", Some("https://example.com"), vec![])],
                vec![BatchReport { executed: 1, status: BatchStatus::Completed, error: None, observation: None, read_output: None }],
                vec![],
            ));
            let orch = TaskOrchestrator::with_planner(
                d.clone(),
                Arc::new(MockPlanner::new(vec![])),
                offline_enabled(),
                OrchestratorConfig::default(),
            );
            let res = orch.run_task(RunSession::new(cmd, ModelId::ClaudeHaiku, 61)).await.unwrap();
            assert!(matches!(res, OrchestratorOutcome::Done { batches: 1, .. }), "{cmd}: {res:?}");
            let ran = d.executed_batches.lock().unwrap();
            assert_eq!(ran[0].actions[0], expected_action, "{cmd}");
            assert!(d.observed_screenshots.lock().unwrap().is_empty(), "{cmd} must skip observation");
        }

        // 3. Banking URL via direct open reflex is STILL blocked before execution!
        let d_bank = Arc::new(MockDesktop::new(
            vec![rich_obs(1, "Chrome", Some("https://google.com"), vec![])],
            vec![],
            vec![None],
        ));
        let orch_bank = TaskOrchestrator::with_planner(
            d_bank.clone(),
            Arc::new(MockPlanner::new(vec![])),
            offline_enabled(),
            OrchestratorConfig::default(),
        );
        let bank_res = orch_bank
            .run_task(RunSession::new("Öffne banking.dkb.de", ModelId::ClaudeHaiku, 62))
            .await
            .unwrap();
        assert!(d_bank.observed_screenshots.lock().unwrap().is_empty());
        assert_eq!(bank_res, OrchestratorOutcome::Blocked(BlockReason::Banking));
        assert!(d_bank.executed_batches.lock().unwrap().is_empty());

        // 4. Complex multi-step task MUST still route to BrainPlanner!
        let d_multi = Arc::new(MockDesktop::new(
            vec![rich_obs(1, "Chrome", Some("https://google.com"), vec![])],
            vec![BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None }],
            vec![],
        ));
        let planner_multi = Arc::new(MockPlanner::new(vec![plan(
            1,
            vec![Action::Done { summary: "Bewerbungen gestartet.".into() }],
        )]));
        let orch_multi = TaskOrchestrator::with_planner(
            d_multi,
            planner_multi.clone(),
            offline_enabled(),
            OrchestratorConfig::default(),
        );
        let multi_res = orch_multi
            .run_task(RunSession::new(
                "Öffne LinkedIn und bewirb dich auf 3 Stellen",
                ModelId::ClaudeHaiku,
                63,
            ))
            .await
            .unwrap();
        assert!(matches!(multi_res, OrchestratorOutcome::Done { batches: 1, .. }));
        assert_eq!(planner_multi.seen_requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn direct_single_click_reflex_finishes_in_one_turn_and_respects_loop_guard() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Only the ambiguous geometry change after F11 needs HTTP verification.
            let mut buf = [0u8; 4096];
            let (mut s2, _) = listener.accept().await.unwrap();
            let _ = s2.read(&mut buf).await.unwrap();
            let body2 = r#"{"answers":{"progressed":{"type":"noul","noul":0.95,"confidence":0.95},"needs_user":{"type":"noul","noul":0.02,"confidence":0.98}}}"#;
            let resp2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body2}",
                body2.len()
            );
            s2.write_all(resp2.as_bytes()).await.unwrap();
            s2.flush().await.unwrap();

            assert!(tokio::time::timeout(std::time::Duration::from_millis(50), listener.accept()).await.is_err());
        });

        let var = format!("OPAL_ORCH_REFLEX_KEY_{}", std::process::id());
        // SAFETY: unique env var scoped to this test.
        unsafe { std::env::set_var(&var, "mock-key") };
        let d2 = Arc::new(GeminiDecision2::new(Decision2Config {
            enabled: true,
            model: "gemini-decision-2".into(),
            endpoint: format!("http://{addr}/v1beta/decisions"),
            api_key_env: var.clone(),
        }));
        unsafe { std::env::remove_var(&var) };

        // Part A: Real desktop returns BatchStatus::Completed (not Done) for a single Click.
        // Single-shot reflex ("Drück Senden") must finish cleanly in 1 fast turn without calling BrainPlanner!
        let obs_a = rich_obs(1, "Mail", Some("https://mail.google.com"), vec![btn(1, "Verwerfen"), btn(2, "Senden")]);
        let desktop_a = Arc::new(MockDesktop::new(
            vec![obs_a.clone()],
            vec![completed(obs_a, 1)],
            vec![],
        ));
        let orch_a = TaskOrchestrator::with_planner(
            desktop_a.clone(),
            Arc::new(MockPlanner::new(vec![])),
            d2.clone(),
            OrchestratorConfig::default(),
        );
        let outcome_a = orch_a
            .run_task(RunSession::new("Drück Senden", ModelId::ClaudeHaiku, 70))
            .await
            .unwrap();
        match outcome_a {
            OrchestratorOutcome::Done { summary, batches: 1 } => {
                assert!(summary.contains("Senden"), "{summary}");
                assert!(prompt::is_clean_user_text(&summary), "{summary}");
            }
            other => panic!("expected 1-turn Done for direct click reflex, got {other:?}"),
        }
        assert_eq!(desktop_a.observed_screenshots.lock().unwrap().as_slice(), &[false]);

        // Part B: Window already toggled by F11 -> mid-run voice "Klick auf Maximieren" must NOT re-toggle!
        let obs_b1 = chrome_2048(1, WINDOWED);
        let mut obs_b2 = chrome_2048(2, SURFACE);
        obs_b2.elements.push(btn(2, "Maximieren"));

        struct InjectAfterFirstExec {
            inner: MockDesktop,
            pending_target: Mutex<Option<Arc<TaskOrchestrator<InjectAfterFirstExec, MockPlanner>>>>,
            injected: Mutex<bool>,
        }
        impl DesktopBridge for InjectAfterFirstExec {
            async fn observe(&self, screenshot: bool) -> Result<ScreenObservation> {
                self.inner.observe(screenshot).await
            }
            async fn execute_batch(&self, batch: &ActionBatch, obs: &ScreenObservation) -> Result<BatchReport> {
                let report = self.inner.execute_batch(batch, obs).await?;
                let mut done = self.injected.lock().unwrap();
                if !*done {
                    *done = true;
                    if let Some(orch) = self.pending_target.lock().unwrap().clone() {
                        orch.pending_utterances.lock().unwrap().push("Klick auf Maximieren".into());
                    }
                }
                Ok(report)
            }
            async fn ask_user(&self, prompt: QuestionPrompt) -> Result<Option<String>> {
                self.inner.ask_user(prompt).await
            }
            fn monitor_rect(&self, window: Rect) -> Option<Rect> {
                self.inner.monitor_rect(window)
            }
        }

        let desktop_b = Arc::new(InjectAfterFirstExec {
            inner: MockDesktop::new(
                vec![obs_b1, chrome_2048(3, SURFACE)],
                vec![
                    completed(obs_b2, 1),
                    BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None },
                ],
                vec![],
            ),
            pending_target: Mutex::new(None),
            injected: Mutex::new(false),
        });
        let planner_b = Arc::new(MockPlanner::new(vec![
            plan(1, vec![keys(&["f11"])]),
            plan(3, vec![Action::Done { summary: "Vollbild bleibt aktiv.".into() }]),
        ]));
        let orch_b = Arc::new(TaskOrchestrator::with_planner(
            desktop_b.clone(),
            planner_b.clone(),
            d2,
            OrchestratorConfig::default(),
        ));
        *desktop_b.pending_target.lock().unwrap() = Some(orch_b.clone());

        let outcome_b = orch_b
            .run_task(RunSession::new(TASK_2048, ModelId::ClaudeHaiku, 71))
            .await
            .unwrap();
        assert!(matches!(outcome_b, OrchestratorOutcome::Done { batches: 2, .. }), "{outcome_b:?}");
        // Only F11 and Done ran; the Maximieren click reflex was swallowed by LoopGuard!
        {
            let ran_b = desktop_b.inner.executed_batches.lock().unwrap();
            assert_eq!(ran_b.len(), 2);
            assert_eq!(ran_b[0].actions, vec![keys(&["f11"])]);
            assert!(matches!(ran_b[1].actions[0], Action::Done { .. }));
            let seen_b = planner_b.seen_requests.lock().unwrap();
            assert_eq!(seen_b.len(), 2);
            assert!(
                seen_b[1].user_notes.iter().any(|n| n == LOOP_WARNING),
                "LoopGuard must emit LOOP_WARNING when click reflex tries to re-toggle: {:?}",
                seen_b[1].user_notes
            );
        }

        server.await.unwrap();
    }

    #[test]
    fn fullscreen_does_not_prove_a_compound_task_or_correction_complete() {
        let full = chrome_2048(3, SURFACE);
        assert!(big_window_reached(TASK_2048, &[], &full, Some(SURFACE)).is_none());
        assert!(big_window_reached("Vollbild und spiel weiter", &[], &full, Some(SURFACE)).is_none());
        assert!(big_window_reached("Vollbild", &["USER OVERRIDE: Such nach Beispiel".into()], &full, Some(SURFACE)).is_none());
        assert!(reflex_candidate("task", 1, &["Öffne Chrome".into(), "scroll runter".into()]).is_none());
    }

    fn done_report() -> BatchReport {
        BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None }
    }

    #[tokio::test]
    async fn invalid_output_retries_with_fresh_image_and_corrective_note() {
        let first = rich_obs(1, "Mail", None, vec![]);
        let mut fresh = rich_obs(2, "Inbox", None, vec![]);
        fresh.screenshot = Some(dummy_shot());
        let desktop = Arc::new(MockDesktop::new(vec![first, fresh], vec![done_report()], vec![]));
        let planner = Arc::new(MockPlanner::new(vec![
            crate::runner::extract_action_batch("not JSON", Some(1)),
            plan(2, vec![Action::Done { summary: "OK".into() }]),
        ]));
        let orch = TaskOrchestrator::with_planner(
            desktop.clone(), planner.clone(), Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig { max_consecutive_errors: 1, ..Default::default() },
        );
        let result = orch.run_task(RunSession::new("Check mail", ModelId::ClaudeHaiku, 90)).await.unwrap();
        assert!(matches!(result, OrchestratorOutcome::Done { batches: 1, .. }));
        assert_eq!(*desktop.observed_screenshots.lock().unwrap(), [false, true]);
        let seen = planner.seen_requests.lock().unwrap();
        assert_eq!(seen[1].observation.seq, 2);
        assert_eq!(seen[1].observation.screenshot, Some(dummy_shot()));
        assert!(seen[1].user_notes.iter().any(|note| note == INVALID_OUTPUT_NOTE));
        assert_eq!(seen[1].history[0].executed, 0);
        assert_eq!(desktop.executed_batches.lock().unwrap()[0].observation_seq, 2);
    }

    #[tokio::test]
    async fn unconfirmed_open_always_falls_back_to_planner() {
        for status in [BatchStatus::Failed, BatchStatus::Completed, BatchStatus::Done] {
            let mut fresh = rich_obs(2, "Desktop", None, vec![]);
            fresh.screenshot = Some(dummy_shot());
            let desktop = Arc::new(MockDesktop::new(vec![fresh], vec![
                BatchReport { executed: 0, status, error: None, observation: None, read_output: None },
                done_report(),
            ], vec![]));
            let planner = Arc::new(MockPlanner::new(vec![plan(2, vec![Action::Done { summary: "checked".into() }])]));
            let d2 = GeminiDecision2::new(Decision2Config {
                enabled: true, api_key_env: "OPAL_TEST_OFFLINE_REFLEX_NO_KEY".into(), ..Default::default()
            });
            let orch = TaskOrchestrator::with_planner(
                desktop.clone(), planner.clone(), Arc::new(d2),
                OrchestratorConfig { max_consecutive_errors: 1, ..Default::default() },
            );
            let result = orch.run_task(RunSession::new("Öffne LinkedIn", ModelId::ClaudeHaiku, 91)).await.unwrap();
            assert_eq!(result, OrchestratorOutcome::Done { summary: "checked".into(), batches: 2 });
            assert_eq!(*desktop.observed_screenshots.lock().unwrap(), [true]);
            let seen = planner.seen_requests.lock().unwrap();
            let failed = &seen[0].history[0];
            assert_eq!(failed.status, BatchStatus::Failed);
            assert!(failed.note.as_deref().unwrap().contains("reflex #1 open_target"));
        }
    }

    #[tokio::test]
    async fn unchanged_screen_names_last_input_and_forces_new_screenshot_offline() {
        let screen = |seq| rich_obs(seq, "Portal", None, vec![btn(1, "Weiter")]);
        let mut fresh = screen(3);
        fresh.screenshot = Some(dummy_shot());
        let desktop = Arc::new(MockDesktop::new(vec![screen(1), fresh],
            vec![completed(screen(2), 2), done_report()], vec![]));
        let planner = Arc::new(MockPlanner::new(vec![
            plan(1, vec![Action::Click { target: Target::Element { element: 1 } }, Action::WaitMs { ms: 100 }]),
            plan(3, vec![Action::Done { summary: "OK".into() }]),
        ]));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(),
            Arc::new(GeminiDecision2::disabled()), OrchestratorConfig::default());
        orch.run_task(RunSession::new("Check the portal", ModelId::ClaudeHaiku, 92)).await.unwrap();
        assert_eq!(*desktop.observed_screenshots.lock().unwrap(), [false, true]);
        let seen = planner.seen_requests.lock().unwrap();
        let note = seen[1].history[0].note.as_deref().unwrap();
        assert!(note.contains("no visible change") && note.contains("click #1") && note.contains("Weiter"), "{note}");
        assert_eq!(seen[1].observation.screenshot, Some(dummy_shot()));
    }

    #[tokio::test]
    async fn sparse_initial_and_cached_observations_keep_their_uia_and_coordinates() {
        let mut first = obs(1, "Editor", None, vec![btn(1, "Next")]);
        first.window.as_mut().unwrap().rect = WINDOWED;
        let mut second = obs(2, "Review", None, vec![btn(2, "Finish")]);
        second.window.as_mut().unwrap().rect = Rect { left: -100, top: 50, right: 900, bottom: 650 };
        let desktop = Arc::new(MockDesktop::new(vec![first], vec![completed(second, 1), done_report()], vec![]));
        desktop.jpeg_queue.lock().unwrap().extend([vec![255, 216, 1], vec![255, 216, 2]]);
        let planner = Arc::new(MockPlanner::new(vec![
            plan(1, vec![keys(&["enter"])]),
            plan(2, vec![Action::Done { summary: "OK".into() }]),
        ]));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(),
            Arc::new(GeminiDecision2::disabled()), OrchestratorConfig::default());
        orch.run_task(RunSession::new("Check the editor", ModelId::ClaudeHaiku, 94)).await.unwrap();
        assert_eq!(*desktop.observed_screenshots.lock().unwrap(), [false]);
        let seen = planner.seen_requests.lock().unwrap();
        let a = &seen[0].observation;
        let b = &seen[1].observation;
        assert_eq!((a.seq, a.elements[0].id, b.seq, b.elements[0].id), (1, 1, 2, 2));
        let a = a.screenshot.as_ref().unwrap();
        let b = b.screenshot.as_ref().unwrap();
        assert_eq!((a.width, a.origin_x, a.origin_y), (1280, 120, 80));
        assert_eq!(a.scale, 1280.0 / 1380.0);
        assert_eq!((b.width, b.height, b.origin_x, b.origin_y), (900, 600, 0, 50));
        assert_eq!((&*a.base64, &*b.base64), ("/9gB", "/9gC"));
    }

    #[tokio::test]
    async fn clear_context_changes_skip_model_verification_and_screenshot_retry() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let var = format!("OPAL_CONTEXT_TEST_KEY_{}", std::process::id());
        // SAFETY: this mock key is unique to this test.
        unsafe { std::env::set_var(&var, "mock-key") };
        let client = Arc::new(GeminiDecision2::new(Decision2Config {
            enabled: true, api_key_env: var.clone(),
            endpoint: format!("http://{}/v1beta/decisions", listener.local_addr().unwrap()),
            ..Default::default()
        }));
        unsafe { std::env::remove_var(&var) };
        assert!(client.is_available());
        let first = rich_obs(1, "Portal", Some("https://example.com"), vec![]);
        for field in ["title", "url", "hwnd"] {
            let mut next = first.clone();
            next.seq = 2;
            match field {
                "title" => next.window.as_mut().unwrap().title = "Overview".into(),
                "url" => next.url = Some("https://example.com/overview".into()),
                _ => next.window.as_mut().unwrap().hwnd = 42,
            }
            let desktop = Arc::new(MockDesktop::new(vec![first.clone()], vec![completed(next, 1), done_report()], vec![]));
            let planner = Arc::new(MockPlanner::new(vec![
                plan(1, vec![keys(&["enter"])]),
                plan(2, vec![Action::Done { summary: "OK".into() }]),
            ]));
            let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(), client.clone(), OrchestratorConfig::default());
            orch.run_task(RunSession::new("Check the portal", ModelId::ClaudeHaiku, 95)).await.unwrap();
            assert_eq!(*desktop.observed_screenshots.lock().unwrap(), [false]);
            assert!(planner.seen_requests.lock().unwrap()[1].observation.screenshot.is_none());
        }
        assert!(tokio::time::timeout(std::time::Duration::from_millis(20), listener.accept()).await.is_err());
    }

    #[tokio::test]
    async fn generic_duplicate_or_inactive_uia_forces_screenshot() {
        let mut elements: Vec<_> = ["Pane", "Document", "Group", "Custom", "Chrome Legacy Window",
            "Window", "Weiter", " WEITER ", "Weiter", "Zurück", "OK", "Abbrechen", "Neu"]
            .iter().enumerate().map(|(i, name)| btn(i as u32, name)).collect();
        elements.push(UiElement { enabled: false, ..btn(14, "Disabled") });
        elements.push(UiElement { control_type: "Text".into(), ..btn(15, "Static") });
        let generic = obs(1, "Editor", None, elements);
        assert!(!has_rich_uia(&generic));
        let mut fresh = generic.clone();
        fresh.seq = 2;
        fresh.screenshot = Some(dummy_shot());
        let desktop = Arc::new(MockDesktop::new(vec![generic, fresh], vec![done_report()], vec![]));
        let planner = Arc::new(MockPlanner::new(vec![plan(2, vec![Action::Done { summary: "OK".into() }])]));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(),
            Arc::new(GeminiDecision2::disabled()), OrchestratorConfig::default());
        orch.run_task(RunSession::new("Check editor", ModelId::ClaudeHaiku, 93)).await.unwrap();
        assert_eq!(*desktop.observed_screenshots.lock().unwrap(), [false, true]);
        assert!(planner.seen_requests.lock().unwrap()[0].observation.screenshot.is_some());
        for task in ["Check position", "oben", "use the left side", "Spiele 2048", "PDF-Datei", "canvas", "visuell"] {
            assert!(task_needs_visual_context(task, &[]), "{task}");
        }
    }

    #[tokio::test]
    async fn smarter_screenshot_policy_skips_rich_uia_and_enables_for_sparse_visual_and_retry() {
        // 1. Helper predicates: unlabeled/1-char controls do not count toward rich UIA.
        let unlabeled = obs(
            1,
            "Canvas",
            None,
            vec![btn(1, ""), btn(2, " "), btn(3, "?"), btn(4, "X"), btn(5, "OK"), btn(6, "Go")],
        );
        assert!(!has_rich_uia(&unlabeled), "only 2 meaningful elements >= 2 alnum chars");
        assert!(has_rich_uia(&rich_obs(1, "LinkedIn", None, vec![])));
        assert!(task_needs_visual_context("Klick auf das rote Symbol oben links", &[]));
        assert!(task_needs_visual_context("Lies die Zahlen im PDF", &[]));
        assert!(!task_needs_visual_context("Bewirb dich auf die Stelle bei ACME", &[]));

        // 2. Rich UIA across 2 normal turns -> observe(false) ONCE, zero screenshots!
        let d_rich = Arc::new(MockDesktop::new(
            vec![rich_obs(1, "LinkedIn", Some("https://linkedin.com"), vec![btn(1, "Weiter")])],
            vec![
                completed(rich_obs(2, "LinkedIn", Some("https://linkedin.com/step2"), vec![btn(2, "Absenden")]), 1),
                BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None },
            ],
            vec![],
        ));
        let p_rich = Arc::new(MockPlanner::new(vec![
            plan(1, vec![Action::Click { target: Target::Element { element: 1 } }]),
            plan(2, vec![Action::Done { summary: "Fertig.".into() }]),
        ]));
        let orch_rich = TaskOrchestrator::with_planner(
            d_rich.clone(),
            p_rich,
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let res = orch_rich
            .run_task(RunSession::new("Bewirb dich auf die Stelle", ModelId::ClaudeHaiku, 80))
            .await
            .unwrap();
        assert!(matches!(res, OrchestratorOutcome::Done { batches: 2, .. }));
        assert_eq!(d_rich.observed_screenshots.lock().unwrap().as_slice(), &[false]);

        // 3. Low-UIA page (< 6 labeled controls) automatically upgrades to observe(true) before planning!
        let sparse1 = obs(1, "PDF Viewer", None, vec![btn(1, "Zoom")]);
        let mut sparse_shot = sparse1.clone();
        sparse_shot.seq = 2;
        sparse_shot.screenshot = Some(dummy_shot());
        let d_sparse = Arc::new(MockDesktop::new(
            vec![sparse1, sparse_shot],
            vec![BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None }],
            vec![],
        ));
        let p_sparse = Arc::new(MockPlanner::new(vec![plan(2, vec![Action::Done { summary: "Ok.".into() }])]));
        let orch_sparse = TaskOrchestrator::with_planner(
            d_sparse.clone(),
            p_sparse.clone(),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let _ = orch_sparse
            .run_task(RunSession::new("Unterschreibe den Vertrag", ModelId::ClaudeHaiku, 81))
            .await
            .unwrap();
        assert_eq!(d_sparse.observed_screenshots.lock().unwrap().as_slice(), &[false, true]);
        assert!(p_sparse.seen_requests.lock().unwrap()[0].observation.screenshot.is_some());

        // 4. Visual task captures screenshot immediately on turn 0 without double-observing!
        let d_vis = Arc::new(MockDesktop::new(
            vec![rich_obs(1, "Figma", None, vec![])],
            vec![BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None }],
            vec![],
        ));
        let p_vis = Arc::new(MockPlanner::new(vec![plan(1, vec![Action::Done { summary: "Ok.".into() }])]));
        let orch_vis = TaskOrchestrator::with_planner(
            d_vis.clone(),
            p_vis,
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let _ = orch_vis
            .run_task(RunSession::new("Klick auf das grüne Icon", ModelId::ClaudeHaiku, 82))
            .await
            .unwrap();
        assert_eq!(d_vis.observed_screenshots.lock().unwrap().as_slice(), &[true]);

        // 5. Failed batch retry automatically enables screenshot on the next turn!
        let d_retry = Arc::new(MockDesktop::new(
            vec![
                rich_obs(1, "LinkedIn", None, vec![btn(1, "Weiter")]),
                rich_obs(2, "LinkedIn", None, vec![btn(1, "Weiter")]),
            ],
            vec![
                BatchReport {
                    executed: 0,
                    status: BatchStatus::Failed,
                    error: Some("element not clickable".into()),
                    observation: None, read_output: None,
                },
                BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None },
            ],
            vec![],
        ));
        let p_retry = Arc::new(MockPlanner::new(vec![
            plan(1, vec![Action::Click { target: Target::Element { element: 1 } }]),
            plan(2, vec![Action::Done { summary: "Nach Retry erledigt.".into() }]),
        ]));
        let orch_retry = TaskOrchestrator::with_planner(
            d_retry.clone(),
            p_retry.clone(),
            Arc::new(GeminiDecision2::disabled()),
            OrchestratorConfig::default(),
        );
        let _ = orch_retry
            .run_task(RunSession::new("Bewirb dich auf die Stelle", ModelId::ClaudeHaiku, 83))
            .await
            .unwrap();
        assert_eq!(d_retry.observed_screenshots.lock().unwrap().as_slice(), &[false, true]);
        let seen = p_retry.seen_requests.lock().unwrap();
        let note = seen[1].history[0].note.as_deref().unwrap();
        assert!(note.contains("click #1") && note.contains("Weiter") && note.contains("not clickable"));
    }

    fn with_plan(seq: u64, actions: Vec<Action>, items: &[&str]) -> Result<ActionBatch, BrainError> {
        let mut batch = plan(seq, actions)?;
        batch.plan = Some(items.iter().map(|s| s.to_string()).collect());
        Ok(batch)
    }

    #[tokio::test]
    async fn checklist_persists_reminds_once_before_done_and_resets_per_run() {
        let page = |seq| ScreenObservation { visible_text: vec![format!("Step {seq}")], ..rich_obs(seq, "Signup", Some("https://example.com/signup"), vec![btn(1, "Next")]) };
        let click = Action::Click { target: Target::Element { element: 1 } };
        let done = || Action::Done { summary: "Fertig".into() };
        let mut long: Vec<String> = (0..30).map(|i| format!("[ ] step {i}")).collect();
        long[0] = format!("[x] {}", "a".repeat(400));
        let mut first = plan(1, vec![click.clone()]).unwrap();
        first.plan = Some(long);
        let desktop = Arc::new(MockDesktop::new(
            vec![page(1), page(10)],
            vec![completed(page(2), 1), completed(page(3), 1), done_report(), completed(page(11), 1), done_report()],
            vec![],
        ));
        let planner = Arc::new(MockPlanner::new(vec![
            Ok(first),
            // No plan update: the previous plan still counts.
            plan(2, vec![click.clone()]),
            // Done with open items: reminded once, not executed.
            with_plan(3, vec![done()], &["[x] Read", "[ ] Fill section 2"]),
            // Second Done with an open item: rule 7 decides, no second reminder.
            plan(3, vec![done()]),
            // Second run starts without a plan and finishes once everything is checked.
            with_plan(10, vec![click.clone()], &["[ ] Confirm"]),
            with_plan(11, vec![done()], &["[x] Confirm"]),
        ]));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(),
            Arc::new(GeminiDecision2::disabled()), OrchestratorConfig::default());
        for task in ["Complete the signup", "Confirm the signup"] {
            let result = orch.run_task(RunSession::new(task, ModelId::ClaudeHaiku, 1)).await.unwrap();
            assert!(matches!(result, OrchestratorOutcome::Done { .. }), "{result:?}");
        }
        let seen = planner.seen_requests.lock().unwrap();
        assert!(seen[0].plan.is_empty());
        assert_eq!(seen[1].plan.len(), prompt::MAX_PLAN_ITEMS);
        assert!(seen[1].plan.iter().all(|i| i.chars().count() <= prompt::MAX_PLAN_ITEM_CHARS));
        assert!(seen[1].plan[0].starts_with("[x] aaa") && seen[1].plan[1] == "[ ] step 1");
        assert_eq!(seen[2].plan, seen[1].plan);
        assert!(!seen[2].user_notes.iter().any(|n| n == PLAN_REMINDER));
        assert_eq!(seen[3].plan, ["[x] Read", "[ ] Fill section 2"]);
        assert_eq!(seen[3].user_notes, [PLAN_REMINDER]);
        assert_eq!(seen[3].history.last().unwrap().note.as_deref(), Some("not executed: done with open plan items"));
        assert!(PLAN_REMINDER.chars().count() <= 200 && prompt::is_clean_user_text(PLAN_REMINDER));
        assert!(seen[4].plan.is_empty() && seen[4].user_notes.is_empty(), "plan must not leak across runs");
        assert_eq!(seen.len(), 6);
        let ran = desktop.executed_batches.lock().unwrap();
        assert_eq!(ran.len(), 5);
        assert!(ran.iter().all(|b| b.plan.is_none()), "the checklist is planner-only");
    }

    #[tokio::test]
    async fn read_data_reaches_exactly_one_turn_and_sparse_read_page_adds_a_screenshot() {
        let page = |seq| ScreenObservation { visible_text: vec![format!("Part {seq}")], ..rich_obs(seq, "Terms", Some("https://example.com/terms"), vec![btn(1, "Accept")]) };
        let read = |text: Option<&str>, seq| BatchReport { read_output: text.map(str::to_owned), ..completed(page(seq), 1) };
        let secret = format!("Kundennummer 4711\n{}", "Lorem ipsum ".repeat(30));
        let mut desktop = MockDesktop::new(
            vec![page(1)],
            vec![
                // Reads leave the screen unchanged and must not earn a "no visible change" hint.
                read(Some(&secret), 2),
                completed(page(3), 1),
                read(Some("E-Mail\nPasswort\nAnmelden"), 4),
                read(Some(" \n "), 5),
                done_report(),
            ],
            vec![],
        );
        desktop.jpeg_queue = Mutex::new(VecDeque::from([vec![0xFF, 0xD8, 0xFF, 0xD9]]));
        let desktop = Arc::new(desktop);
        let planner = Arc::new(MockPlanner::new(vec![
            plan(1, vec![Action::ReadPage]),
            plan(2, vec![Action::ReadClipboard]),
            plan(3, vec![Action::ReadPage]),
            plan(4, vec![Action::ReadPage]),
            plan(5, vec![Action::Done { summary: "Gelesen".into() }]),
        ]));
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(),
            Arc::new(GeminiDecision2::disabled()), OrchestratorConfig::default());
        let result = orch.run_task(RunSession::new("Read the terms", ModelId::ClaudeHaiku, 1)).await.unwrap();
        assert!(matches!(result, OrchestratorOutcome::Done { .. }), "{result:?}");
        let seen = planner.seen_requests.lock().unwrap();
        assert!(seen[0].read_data.is_none());
        assert_eq!(seen[1].read_data.as_deref(), Some(secret.as_str()));
        assert!(seen[1].observation.screenshot.is_none(), "a rich read needs no screenshot");
        assert!(seen[2].read_data.is_none(), "read data is cleared after one planner turn");
        assert_eq!(seen[3].read_data.as_deref(), Some("E-Mail\nPasswort\nAnmelden"));
        assert!(seen[3].observation.screenshot.is_none(), "a short valid dialog stays pure text");
        assert!(seen[4].read_data.is_none(), "blank read output is dropped");
        assert!(seen[4].observation.screenshot.is_some(), "empty read_page falls back to a screenshot");
        assert!(!seen[1].user_notes.iter().any(|n| n.contains("LOOP")), "a first read is never a loop");
        for req in seen.iter() {
            assert!(req.history.iter().all(|h| !h.note.as_deref().unwrap_or("").contains("4711")));
            assert!(req.history.iter().all(|h| !h.note.as_deref().unwrap_or("").contains("no visible change")));
        }
    }

    #[test]
    fn reads_are_not_window_toggles_and_visual_words_want_screenshots() {
        let o = obs(1, "Docs", None, vec![]);
        for a in [Action::ReadPage, Action::ReadClipboard, Action::ReadFile { path: "a.txt".into() }] {
            assert!(!is_window_toggle(&a, &o) && is_read_action(&a));
        }
        for word in ["bild", "bilder", "foto", "grafik", "diagramm", "canvas", "icon", "symbol", "karte",
            "image", "picture", "photo", "chart", "map"] {
            assert!(task_needs_visual_context(&format!("klick auf das {word}"), &[]), "{word}");
        }
    }

    #[test]
    fn adaptive_effort_downgrades_only_routine_rich_medium_turns() {
        use opal_core::EffortLevel::{High, Low, Medium, XHigh};
        let rich = rich_obs(1, "Docs", None, vec![]);
        let sparse = obs(1, "Docs", None, vec![]);
        let mut shot = rich_obs(1, "Docs", None, vec![]);
        shot.screenshot = Some(Screenshot {
            mime: "image/jpeg".into(), base64: "x".into(), width: 1, height: 1, scale: 1.0, origin_x: 0, origin_y: 0,
        });
        let low = Some("low".to_string());
        let run = |e, raw: Option<&str>, o: &ScreenObservation, errs, failed, visual, warned| {
            adaptive_turn_effort(e, raw, o, 3, errs, failed, visual, warned)
        };
        assert_eq!(run(Medium, None, &rich, 0, false, false, false), (Low, low.clone()));
        assert_eq!(run(Medium, Some("medium"), &rich, 0, false, false, false), (Low, low));
        // Any doubt keeps the user's exact choice.
        let keep = |o: &ScreenObservation, errs, failed, visual, warned| {
            assert_eq!(run(Medium, None, o, errs, failed, visual, warned), (Medium, None));
        };
        keep(&sparse, 0, false, false, false);
        keep(&shot, 0, false, false, false);
        keep(&rich, 1, false, false, false);
        keep(&rich, 0, true, false, false);
        keep(&rich, 0, false, true, false);
        keep(&rich, 0, false, false, true);
        // Other efforts and raw values are never touched.
        assert_eq!(run(High, None, &rich, 0, false, false, false), (High, None));
        assert_eq!(run(XHigh, Some("max"), &rich, 0, false, false, false), (XHigh, Some("max".into())));
        assert_eq!(run(Medium, Some("ultra"), &rich, 0, false, false, false), (Medium, Some("ultra".into())));
        assert_eq!(run(Low, None, &rich, 0, false, false, false), (Low, None));
    }

    #[test]
    fn visual_need_keeps_games_and_images_strong_and_forms_weak() {
        assert!(visual_need("Spiele 2048", &[]) == VisualNeed::Strong);
        assert!(visual_need("Welche Farbe hat das Logo", &[]) == VisualNeed::Strong);
        assert!(visual_need("Fülle das Formular aus", &[]) == VisualNeed::Weak);
        assert!(visual_need("Klick auf den linken Button im chat", &[]) == VisualNeed::Weak);
        assert!(visual_need("Öffne die Einstellungen", &[]) == VisualNeed::None);
        assert!(task_needs_visual_context("fill the form", &[]));
    }

    #[tokio::test]
    async fn routine_rich_medium_turn_runs_low_and_text_only() {
        let rich = || rich_obs(1, "Docs", None, vec![]);
        let desktop = Arc::new(MockDesktop::new(vec![rich(), rich()], vec![
            BatchReport { executed: 1, status: BatchStatus::Completed, error: None, observation: Some(rich_obs(2, "Docs", None, vec![])), read_output: None },
            BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None },
        ], vec![]));
        let click = |seq| ActionBatch { observation_seq: seq, actions: vec![Action::PressKeys { keys: vec!["tab".into()] }], memory: None, observe_after: true, plan: None };
        let done = ActionBatch { observation_seq: 2, actions: vec![Action::Done { summary: "ok".into() }], memory: None, observe_after: true, plan: None };
        let planner = Arc::new(MockPlanner::new(vec![Ok(click(1)), Ok(done)]));
        let mut cfg = OrchestratorConfig::default();
        let orch = TaskOrchestrator::with_planner(desktop.clone(), planner.clone(), Arc::new(GeminiDecision2::disabled()), cfg.clone());
        let session = RunSession::with_effort("Mach etwas Unauffälliges und gehe weiter", ModelId::ClaudeOpus, opal_core::EffortLevel::Medium, 1);
        orch.run_task(session).await.unwrap();
        {
            let seen = planner.seen_requests.lock().unwrap();
            assert!(seen.iter().all(|r| r.effort == opal_core::EffortLevel::Low && r.raw_effort.as_deref() == Some("low")));
        }
        // Opt-out keeps Medium.
        cfg.adaptive_effort = false;
        let desktop = Arc::new(MockDesktop::new(vec![rich()], vec![
            BatchReport { executed: 1, status: BatchStatus::Done, error: None, observation: None, read_output: None },
        ], vec![]));
        let planner = Arc::new(MockPlanner::new(vec![Ok(ActionBatch { observation_seq: 1, actions: vec![Action::Done { summary: "ok".into() }], memory: None, observe_after: true, plan: None })]));
        let orch = TaskOrchestrator::with_planner(desktop, planner.clone(), Arc::new(GeminiDecision2::disabled()), cfg);
        let session = RunSession::with_effort("Mach etwas Unauffälliges und gehe weiter", ModelId::ClaudeOpus, opal_core::EffortLevel::Medium, 1);
        orch.run_task(session).await.unwrap();
        let seen = planner.seen_requests.lock().unwrap();
        assert_eq!(seen[0].effort, opal_core::EffortLevel::Medium);
        assert_eq!(seen[0].raw_effort, None);
    }
}
