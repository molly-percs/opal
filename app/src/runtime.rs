//! Core Opal desktop runtime coordinating:
//! - Shared `DesktopBackend` (dedicated UIA COM thread + `Executor`)
//! - Native Win32 `OverlayBackend` (`Halo`, `PrismCursor`, `Ripple`)
//! - `TaskOrchestrator` + `GeminiDecision2` + CLI brain runners
//! - `OpalDaemonHandler` for the single-instance named pipe (`opal-mcp.exe` / T3 Code)
//! - `VoiceController` (30 Hz RMS/bars, Always-On Voice Mode, mute, first-run Parakeet download)
//! - Global `HotkeyEvent` routing: tap toggles Voice Mode or pauses, hold opens the command bar,
//!   `Escape` exits to Idle, `Ctrl+Win` (Wispr Flow) mutes Opal's ears

use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use opal_brain::prompt::{sanitize_question_prompt, sanitize_user_text};
use opal_brain::{
    BrainPlanner, CliBrainRunner, DesktopBridge, DirectReflex, GeminiDecision2,
    OrchestratorConfig, OrchestratorOutcome, SpokenQuestionDecision, TaskOrchestrator,
    VoiceInjectionOutcome, is_pure_stop_command, speculative_head_start,
};
use opal_core::safety::{self, SanitizedAuditEntry};
use opal_core::{
    Action, ActionBatch, AgentState, BatchReport, BatchStatus, BlockReason, EffortLevel, ExecTarget,
    Glow, IpcRequest, IpcResponse, ModelId, QuestionPrompt, RunSession, ScreenObservation,
    Screenshot, StatusInfo, VoiceStatus,
};
use opal_mcp::DaemonHandler;
use opal_overlay::HotkeyEvent;
use opal_voice::{
    ModelManager, ModelStatus, ParakeetEngine, Transcriber, VoiceController, VoiceEvent,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::desktop_worker::{DesktopBackend, DesktopWorker, OpenResult};
use crate::overlay_rig::OverlayBackend;

/// Floating UI display modes matching `ui/src/tauri_bridge.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiMode {
    #[default]
    Hidden,
    Command,
    Listening,
    Choice,
    Text,
    Handover,
}

impl UiMode {
    pub fn from_prompt(prompt: &QuestionPrompt) -> Self {
        match prompt {
            QuestionPrompt::Choice { .. } => UiMode::Choice,
            QuestionPrompt::Text { .. } => UiMode::Text,
            QuestionPrompt::Handover { .. } => UiMode::Handover,
        }
    }
}

/// Event payload for `opal:ui_mode`, matching `UiModePayload` in `ui/src/tauri_bridge.ts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiModeEvent {
    pub mode: UiMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<QuestionPrompt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open_picker: Option<bool>,
}

impl UiModeEvent {
    pub fn hidden() -> Self {
        Self {
            mode: UiMode::Hidden,
            prompt: None,
            model: None,
            effort: None,
            open_picker: None,
        }
    }

    pub fn command(model: impl Into<String>, effort: impl Into<String>) -> Self {
        Self {
            mode: UiMode::Command,
            prompt: None,
            model: Some(model.into()),
            effort: Some(effort.into()),
            open_picker: None,
        }
    }

    pub fn command_with_picker(model: impl Into<String>, effort: impl Into<String>) -> Self {
        Self {
            mode: UiMode::Command,
            prompt: None,
            model: Some(model.into()),
            effort: Some(effort.into()),
            open_picker: Some(true),
        }
    }

    pub fn listening() -> Self {
        Self {
            mode: UiMode::Listening,
            prompt: None,
            model: None,
            effort: None,
            open_picker: None,
        }
    }

    pub fn question(
        prompt: QuestionPrompt,
        model: impl Into<String>,
        effort: impl Into<String>,
    ) -> Self {
        Self {
            mode: UiMode::from_prompt(&prompt),
            prompt: Some(prompt),
            model: Some(model.into()),
            effort: Some(effort.into()),
            open_picker: None,
        }
    }
}

/// Event payload for `opal:state`, matching `StatePayload` in `ui/src/tauri_bridge.ts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateEvent {
    pub state: AgentState,
    pub model: String,
    pub effort: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
}

/// Event payload for `opal:activity`, driving the morphing live status pill and short virtual-chat reply bubble.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityEvent {
    /// `"listening"` | `"thinking"` | `"acting"` | `"reply"` | `"idle"`
    pub phase: String,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply: Option<String>,
}

/// Maps a legacy [`ModelId`] enum value to its canonical raw CLI model ID string.
pub fn canonical_raw_model(model: ModelId) -> &'static str {
    match model {
        ModelId::ClaudeHaiku => "claude-haiku-5-5",
        ModelId::ClaudeOpus => "claude-opus-5-5",
        ModelId::GeminiNeon => "gemini-4-neon",
        ModelId::CodexTerra => "gpt-6.1-terra",
        ModelId::CodexAstra => "gpt-6.3-astra",
        ModelId::T3Active => "t3_active",
    }
}

/// Parses any dynamic discovered model ID (e.g. `"claude-sonnet-5-5"`, `"gemini-4-carbon"`,
/// `"gpt-6.3-astra"`) or legacy enum wire string (`"claude_haiku"`, `"gemini_neon"`, `"codex_astra"`,
/// `"t3_active"`) into `(mapped_model, canonical_raw_model)`.
pub fn parse_model_selection(raw: &str) -> (ModelId, String) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (ModelId::ClaudeHaiku, "claude-haiku-5-5".to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "claude_haiku" => return (ModelId::ClaudeHaiku, "claude-haiku-5-5".to_string()),
        "claude_sonnet" => return (ModelId::ClaudeOpus, "claude-sonnet-5-5".to_string()),
        "claude_opus" => return (ModelId::ClaudeOpus, "claude-opus-5-5".to_string()),
        "gemini_neon" => return (ModelId::GeminiNeon, "gemini-4-neon".to_string()),
        "codex_terra" => return (ModelId::CodexTerra, "gpt-6.1-terra".to_string()),
        "codex_astra" => return (ModelId::CodexAstra, "gpt-6.3-astra".to_string()),
        "t3_active" | "t3" => return (ModelId::T3Active, "t3_active".to_string()),
        _ => {}
    }

    let mapped = match opal_brain::ProviderId::infer_from_model_id(&lower) {
        Some(opal_brain::ProviderId::Claude) => {
            if lower.contains("haiku") {
                ModelId::ClaudeHaiku
            } else {
                ModelId::ClaudeOpus
            }
        }
        Some(opal_brain::ProviderId::Gemini) => ModelId::GeminiNeon,
        Some(opal_brain::ProviderId::Codex) => {
            if lower.contains("terra") {
                ModelId::CodexTerra
            } else {
                ModelId::CodexAstra
            }
        }
        None => ModelId::ClaudeHaiku,
    };

    (mapped, trimmed.to_string())
}

/// Parses any dynamic reasoning effort string (`"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`,
/// `"ultra"`, `"persistent"`) into `(mapped_effort, canonical_raw_effort)`.
pub fn parse_effort_selection(raw: &str) -> (EffortLevel, String) {
    let norm = raw.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return (EffortLevel::Low, "low".to_string());
    }
    match norm.as_str() {
        "none" | "minimal" | "low" => (EffortLevel::Low, norm),
        "med" => (EffortLevel::Medium, "medium".to_string()),
        "medium" => (EffortLevel::Medium, norm),
        "high" => (EffortLevel::High, norm),
        "xhigh" | "x_high" => (EffortLevel::XHigh, "xhigh".to_string()),
        "max" | "ultra" | "persistent" => (EffortLevel::XHigh, norm),
        _ => (EffortLevel::Medium, norm),
    }
}

/// Sink for pushing events and window visibility updates to the Tauri frontend.
pub trait UiSink: Send + Sync + 'static {
    fn emit_ui_mode(&self, payload: UiModeEvent);
    fn emit_state(&self, payload: StateEvent);
    fn emit_voice_status(&self, status: VoiceStatus);
    /// Streams live speech dictation into the open command bar input box.
    fn emit_dictation_text(&self, _text: String, _is_final: bool) {}
    /// Updates the click-through morphing live status pill and short reply bubble.
    fn emit_activity(&self, _event: ActivityEvent) {}
    fn show_window(&self, focus: bool);
    /// Shows a clickable card without activating it, so the user's foreground keeps its focus.
    fn show_window_no_activate(&self) {
        self.show_window(false);
    }
    fn hide_window(&self);
    /// Whether Opal's window holds keyboard focus, so the webview itself sees `Escape`.
    fn owns_foreground(&self) -> bool;
}

#[derive(Debug, Clone)]
enum QuestionSlot {
    Idle,
    Open(QuestionPrompt),
    Answered(String),
    Cancelled,
}

/// Race-free question/answer coordinator shared by `DesktopBridge::ask_user` (internal brain)
/// and `IpcRequest::AskUser` / `WaitAnswer` (external T3 Code MCP clients).
pub struct QuestionBroker {
    slot: Mutex<QuestionSlot>,
    generation: AtomicU64,
    notify: Notify,
}

impl Default for QuestionBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl QuestionBroker {
    pub fn new() -> Self {
        Self {
            slot: Mutex::new(QuestionSlot::Idle),
            generation: AtomicU64::new(0),
            notify: Notify::new(),
        }
    }

    pub fn is_open(&self) -> bool {
        matches!(*self.slot.lock().unwrap_or_else(|e| e.into_inner()), QuestionSlot::Open(_))
    }

    /// Bumped by every `open`, so a settle can tell its own question from a newer one.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    pub fn current_prompt(&self) -> Option<QuestionPrompt> {
        self.current().map(|(_, prompt)| prompt)
    }

    /// The open question with its generation, read together under the slot lock.
    pub fn current(&self) -> Option<(u64, QuestionPrompt)> {
        match &*self.slot.lock().unwrap_or_else(|e| e.into_inner()) {
            QuestionSlot::Open(p) => Some((self.generation(), p.clone())),
            _ => None,
        }
    }

    /// Opens a fresh question prompt, replacing any stale state.
    pub fn open(&self, prompt: QuestionPrompt) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        self.generation.fetch_add(1, Ordering::SeqCst);
        *slot = QuestionSlot::Open(prompt);
        drop(slot);
        self.notify.notify_waiters();
    }

    /// Submits a user answer if a question is currently open. Returns `true` if accepted.
    pub fn submit_answer(&self, answer: String) -> bool {
        self.settle(None, QuestionSlot::Answered(answer))
    }

    /// Cancels an open question (e.g. `Esc` or `Stop`). Returns `true` if one was open.
    pub fn cancel(&self) -> bool {
        self.settle(None, QuestionSlot::Cancelled)
    }

    /// Answers only the question of `generation`, never a replacement, even one with the same text.
    pub fn submit_answer_if_generation(&self, generation: u64, answer: String) -> bool {
        self.settle(Some(generation), QuestionSlot::Answered(answer))
    }

    /// Cancels only the question of `generation`, never a replacement.
    pub fn cancel_if_generation(&self, generation: u64) -> bool {
        self.settle(Some(generation), QuestionSlot::Cancelled)
    }

    /// Checked under the slot lock `open` bumps the generation under, so check and settle are one step.
    fn settle(&self, generation: Option<u64>, outcome: QuestionSlot) -> bool {
        let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if !matches!(*guard, QuestionSlot::Open(_)) || generation.is_some_and(|g| g != self.generation()) {
            return false;
        }
        *guard = outcome;
        drop(guard);
        self.notify.notify_waiters();
        true
    }

    /// Awaits the answer for an open question until answered or cancelled.
    pub async fn wait_indefinitely(&self) -> Option<String> {
        let generation = self.generation.load(Ordering::SeqCst);
        loop {
            let notified = self.notify.notified();
            {
                let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                if self.generation.load(Ordering::SeqCst) != generation {
                    return None;
                }
                match std::mem::replace(&mut *guard, QuestionSlot::Idle) {
                    QuestionSlot::Answered(ans) => return Some(ans),
                    QuestionSlot::Cancelled | QuestionSlot::Idle => return None,
                    open @ QuestionSlot::Open(_) => {
                        *guard = open;
                    }
                }
            }
            notified.await;
        }
    }

    /// Long-polls for an answer up to `timeout`: `None` on timeout, leaving an open question intact
    /// for the next poll, `Some(None)` when it was cancelled, replaced or never opened.
    pub async fn wait_timeout(&self, timeout: Duration) -> Option<Option<String>> {
        tokio::time::timeout(timeout, self.wait_indefinitely()).await.ok()
    }
}

#[derive(Debug, Clone)]
struct PausedTask {
    task: String,
    raw_model: String,
    raw_effort: String,
}

#[derive(Debug)]
struct RuntimeMeta {
    state: AgentState,
    model: ModelId,
    effort: EffortLevel,
    selected_raw_model: String,
    selected_raw_effort: String,
    active_task: Option<String>,
    paused_task: Option<PausedTask>,
    ui_mode: UiMode,
    dismissed_by_user: bool,
    /// Right after a tap turned Voice Mode on, the first sentence is meant for Opal: no relevance gate.
    hands_free_armed: bool,
    /// Always-On Voice Mode is on, so the halo stays lit even while Opal waits for a command.
    voice_mode: bool,
    /// Short virtual-chat reply bubble is currently visible underneath the top pill.
    reply_active: bool,
    /// A background batch or open runs, so the halo stays lit while the user keeps working.
    background_lit: bool,
}

impl Default for RuntimeMeta {
    fn default() -> Self {
        Self {
            state: AgentState::Idle,
            model: ModelId::CodexTerra,
            effort: EffortLevel::Medium,
            selected_raw_model: canonical_raw_model(ModelId::CodexTerra).to_string(),
            selected_raw_effort: EffortLevel::Medium.as_str().to_string(),
            active_task: None,
            paused_task: None,
            ui_mode: UiMode::Hidden,
            dismissed_by_user: false,
            hands_free_armed: false,
            voice_mode: false,
            reply_active: false,
            background_lit: false,
        }
    }
}

impl RuntimeMeta {
    fn state_event(&self) -> StateEvent {
        StateEvent {
            state: self.state,
            model: self.selected_raw_model.clone(),
            effort: self.selected_raw_effort.clone(),
            task: self.active_task.clone(),
        }
    }

    fn glow(&self) -> Glow {
        halo_glow(self.state, self.voice_mode, self.background_lit)
    }
}

/// Background operations in flight. Separate from the foreground run generation and token, so
/// `Escape` never reaches them and they never wait for `desktop_turn`.
#[derive(Default)]
struct Background {
    /// Bumped by every full stop: results of operations admitted before it touch no halo or card.
    generation: u64,
    /// Bumped by every admission, so the idle reaper knows nothing ran since it was scheduled.
    epoch: u64,
    next_id: u64,
    ops: Vec<BackgroundOp>,
}

struct BackgroundOp {
    id: u64,
    /// `None` for `BgOpen`, which creates its target.
    target: Option<ExecTarget>,
    /// Mutating operations light the halo; reads do not, like foreground `opal_observe`.
    lit: bool,
    cancel: Arc<AtomicBool>,
}

/// One admitted background operation; dropping it releases its target.
struct BackgroundTurn<'a, D: DesktopBackend> {
    core: &'a CoreServices<D>,
    id: u64,
    generation: u64,
    cancel: Arc<AtomicBool>,
}

impl<D: DesktopBackend> Drop for BackgroundTurn<'_, D> {
    fn drop(&mut self) {
        let mut bg = self.core.background_lock();
        if bg.generation == self.generation {
            bg.ops.retain(|op| op.id != self.id);
            self.core.relight_background(&bg);
        }
    }
}

/// The agent browser closes after this long without a background operation, to free its RAM.
const AGENT_BROWSER_IDLE: Duration = Duration::from_secs(600);

/// An MCP run left Active or Paused ends after this long without a desktop request from its client.
const MCP_IDLE: Duration = if cfg!(test) { Duration::from_millis(150) } else { Duration::from_secs(20) };

/// How long the reply bubble with a finished task's summary stays before the pill hides.
const REPLY_LINGER: Duration =
    if cfg!(test) { Duration::from_millis(250) } else { Duration::from_millis(6500) };

/// Screen-edge halo: the user always sees whether Opal is on. Rose while it works or listens in
/// Voice Mode, Orange when it needs the user, Off only when Opal is fully off (0% idle CPU).
pub fn halo_glow(state: AgentState, voice_mode: bool, background: bool) -> Glow {
    if state == AgentState::Idle && (voice_mode || background) {
        Glow::Rose
    } else {
        state.glow()
    }
}

/// Shared services owned by both `AppRuntime` and `OpalDesktopBridge` (acyclic `Arc` graph).
pub struct CoreServices<D: DesktopBackend> {
    pub desktop: Arc<D>,
    pub overlays: Arc<dyn OverlayBackend>,
    pub ui: Arc<dyn UiSink>,
    pub questions: Arc<QuestionBroker>,
    meta: Mutex<RuntimeMeta>,
    last_mode: Mutex<UiModeEvent>,
    /// Bumped under `last_mode` whenever a question or handover card is shown.
    card_gen: AtomicU64,
    /// Bumped whenever the short virtual-chat reply bubble changes or clears.
    reply_gen: AtomicU64,
    /// Cancellation token of the operation that owns the desktop. Replaced only by an admission
    /// under this lock and flipped by every stop under it, so no reset can undo a stop.
    op_cancel: Mutex<Arc<AtomicBool>>,
    /// Taken before `meta`, never after it.
    background: Mutex<Background>,
    audit_path: Option<PathBuf>,
}

impl<D: DesktopBackend> CoreServices<D> {
    pub fn new(
        desktop: Arc<D>,
        overlays: Arc<dyn OverlayBackend>,
        ui: Arc<dyn UiSink>,
        audit_path: Option<PathBuf>,
    ) -> Self {
        Self {
            desktop,
            overlays,
            ui,
            questions: Arc::new(QuestionBroker::new()),
            meta: Mutex::new(RuntimeMeta::default()),
            last_mode: Mutex::new(UiModeEvent::hidden()),
            card_gen: AtomicU64::new(0),
            reply_gen: AtomicU64::new(0),
            op_cancel: Mutex::default(),
            background: Mutex::default(),
            audit_path,
        }
    }

    fn op_cancel_lock(&self) -> std::sync::MutexGuard<'_, Arc<AtomicBool>> {
        self.op_cancel.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Stops the batch, launch or focus that currently drives the desktop.
    pub fn cancel_desktop(&self) {
        self.op_cancel_lock().store(true, Ordering::SeqCst);
    }

    fn background_lock(&self) -> std::sync::MutexGuard<'_, Background> {
        self.background.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Admits one background operation, `None` while another one runs on the same target.
    fn admit_background(&self, target: Option<&ExecTarget>, lit: bool) -> Option<BackgroundTurn<'_, D>> {
        let mut bg = self.background_lock();
        if target.is_some() && bg.ops.iter().any(|op| op.target.as_ref() == target) {
            return None;
        }
        bg.epoch += 1;
        bg.next_id += 1;
        let (id, generation, cancel) = (bg.next_id, bg.generation, Arc::<AtomicBool>::default());
        bg.ops.push(BackgroundOp { id, target: target.cloned(), lit, cancel: cancel.clone() });
        self.relight_background(&bg);
        Some(BackgroundTurn { core: self, id, generation, cancel })
    }

    /// Cancels every background operation at once; their late results are dropped.
    fn cancel_background(&self) {
        let mut bg = self.background_lock();
        bg.generation += 1;
        bg.epoch += 1;
        for op in bg.ops.drain(..) {
            op.cancel.store(true, Ordering::SeqCst);
        }
        self.relight_background(&bg);
    }

    /// `true` when no background operation ran or runs since `epoch`.
    fn background_idle_since(&self, epoch: u64) -> bool {
        let bg = self.background_lock();
        bg.epoch == epoch && bg.ops.is_empty()
    }

    fn relight_background(&self, bg: &Background) {
        let lit = bg.ops.iter().any(|op| op.lit);
        let mut m = self.meta_lock();
        if m.background_lit != lit {
            m.background_lit = lit;
            self.overlays.set_glow(m.glow());
        }
    }

    pub fn default_audit_path() -> Option<PathBuf> {
        std::env::var_os("LOCALAPPDATA")
            .map(|d| PathBuf::from(d).join("Opal").join("audit.jsonl"))
    }

    fn meta_lock(&self) -> std::sync::MutexGuard<'_, RuntimeMeta> {
        self.meta.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn selected_model_and_effort(&self) -> (ModelId, EffortLevel) {
        let m = self.meta_lock();
        (m.model, m.effort)
    }

    pub fn selected_raw_model_and_effort(&self) -> (String, String) {
        let m = self.meta_lock();
        (m.selected_raw_model.clone(), m.selected_raw_effort.clone())
    }

    pub fn set_model_and_effort(&self, model: ModelId, effort: EffortLevel) {
        self.set_raw_model_and_effort(canonical_raw_model(model), effort.as_str());
    }

    pub fn set_raw_model_and_effort(&self, raw_model: &str, raw_effort: &str) {
        let (model, canonical_model) = parse_model_selection(raw_model);
        let (effort, canonical_effort) = parse_effort_selection(raw_effort);
        let state_event = {
            let mut m = self.meta_lock();
            m.model = model;
            m.effort = effort;
            m.selected_raw_model = canonical_model;
            m.selected_raw_effort = canonical_effort;
            m.state_event()
        };
        self.ui.emit_state(state_event);
    }

    /// Re-sends `opal:state` for a webview that subscribed after the last change.
    pub fn replay_state(&self) {
        let event = self.meta_lock().state_event();
        self.ui.emit_state(event);
    }

    pub fn status_info(&self) -> StatusInfo {
        let m = self.meta_lock();
        StatusInfo {
            state: m.state,
            model: m.model,
            task: m.active_task.clone(),
            pending_question: self.questions.is_open(),
        }
    }

    pub fn current_ui_mode(&self) -> UiMode {
        self.meta_lock().ui_mode
    }

    /// Coordinates `AgentState` transitions across `Halo`, `PrismCursor`, and the Tauri window:
    /// - `Active` -> `Glow::Rose`, show `PrismCursor`, hide command bar
    /// - `Paused` / `WaitingUser` / `Blocked(_)` -> `Glow::Orange`, hide `PrismCursor`, show card
    /// - `Idle` -> hide `PrismCursor` and UI window; `Glow::Rose` while Voice Mode is on, else
    ///   `Glow::Off` (0% idle CPU), see [`halo_glow`]
    pub fn apply_state(&self, next: AgentState) {
        let (state_event, ui_action) = {
            let mut m = self.meta_lock();
            // If the user explicitly pressed Esc to dismiss a handover/question, settle cleanly into Idle.
            let effective = if next == AgentState::Paused && m.dismissed_by_user {
                m.dismissed_by_user = false;
                AgentState::Idle
            } else {
                next
            };

            m.state = effective;
            if effective == AgentState::Active {
                m.dismissed_by_user = false;
            } else if effective == AgentState::Idle {
                m.active_task = None;
            }

            let action = match effective {
                // The click-through badge stays while the user is still speaking over a head start.
                AgentState::Active => {
                    if !matches!(m.ui_mode, UiMode::Hidden | UiMode::Listening) {
                        m.ui_mode = UiMode::Hidden;
                        Some(UiAction::Hide)
                    } else {
                        None
                    }
                }
                AgentState::Paused => {
                    if !self.questions.is_open() {
                        let prompt = QuestionPrompt::Handover { reason: String::new() };
                        m.ui_mode = UiMode::Handover;
                        Some(UiAction::Show(
                            UiModeEvent::question(
                                prompt,
                                m.selected_raw_model.clone(),
                                m.selected_raw_effort.clone(),
                            ),
                            true,
                        ))
                    } else {
                        None
                    }
                }
                AgentState::WaitingUser | AgentState::Blocked(_) => None,
                AgentState::Idle => {
                    if !matches!(m.ui_mode, UiMode::Command | UiMode::Listening) {
                        m.ui_mode = UiMode::Hidden;
                        Some(UiAction::Hide)
                    } else {
                        None
                    }
                }
            };

            // Halo and PrismCursor under the lock, so concurrent transitions never reorder or split them.
            let glow = m.glow();
            tracing::info!(state = ?effective, ?glow, "agent state");
            self.overlays.set_glow(glow);
            if effective == AgentState::Active {
                let (x, y) = opal_desktop::input::cursor_pos();
                self.overlays.show_cursor(x, y);
            } else {
                self.overlays.hide_cursor();
            }
            (m.state_event(), action)
        };

        self.ui.emit_state(state_event);
        if let Some(act) = ui_action {
            self.run_ui_action(act);
        }
    }

    /// Records whether Always-On Voice Mode is on and relights the halo when that changes.
    pub fn set_voice_mode(&self, on: bool) {
        let mut m = self.meta_lock();
        if m.voice_mode != on {
            m.voice_mode = on;
            self.overlays.set_glow(m.glow());
        }
    }

    /// The handover card on screen without a question waiter, e.g. a paused task or an
    /// unavailable model, with its card generation.
    fn shown_handover(&self) -> Option<(u64, QuestionPrompt)> {
        if self.questions.is_open() {
            return None;
        }
        let last = self.last_mode.lock().unwrap_or_else(|e| e.into_inner());
        let generation = self.card_gen.load(Ordering::SeqCst);
        (last.mode == UiMode::Handover).then(|| last.prompt.clone().map(|p| (generation, p))).flatten()
    }

    /// Sanitizes and opens a floating `Choice`, `Text`, or `Handover` card on the Tauri window.
    pub fn open_question(&self, prompt: QuestionPrompt) {
        self.show_question(prompt, true);
    }

    /// `focus` false: a background operation asks, and the user's foreground keeps its focus.
    fn show_question(&self, mut prompt: QuestionPrompt, focus: bool) {
        sanitize_question_prompt(&mut prompt);
        self.questions.open(prompt.clone());
        let event = {
            let mut m = self.meta_lock();
            m.dismissed_by_user = false;
            m.ui_mode = UiMode::from_prompt(&prompt);
            self.overlays.hide_cursor();
            UiModeEvent::question(
                prompt,
                m.selected_raw_model.clone(),
                m.selected_raw_effort.clone(),
            )
        };
        self.run_ui_action(if focus { UiAction::Show(event, true) } else { UiAction::ShowNoActivate(event) });
    }

    fn show_handover(&self, reason: String) {
        let event = {
            let mut m = self.meta_lock();
            m.ui_mode = UiMode::Handover;
            UiModeEvent::question(QuestionPrompt::Handover { reason },
                m.selected_raw_model.clone(), m.selected_raw_effort.clone())
        };
        self.run_ui_action(UiAction::Show(event, true));
    }

    pub fn show_command_bar(&self) {
        let event = {
            let mut m = self.meta_lock();
            m.ui_mode = UiMode::Command;
            UiModeEvent::command(
                m.selected_raw_model.clone(),
                m.selected_raw_effort.clone(),
            )
        };
        self.run_ui_action(UiAction::Show(event, true));
    }

    /// Opens the focused command bar with the model & effort dropdown expanded immediately.
    pub fn show_model_picker(&self) {
        let event = {
            let mut m = self.meta_lock();
            m.ui_mode = UiMode::Command;
            m.reply_active = false;
            UiModeEvent::command_with_picker(
                m.selected_raw_model.clone(),
                m.selected_raw_effort.clone(),
            )
        };
        self.run_ui_action(UiAction::Show(event, true));
    }

    /// Shows or updates the non-focusing, click-through live status pill (`thinking`, `acting`, `reply`).
    /// Never interrupts an open command bar or interactive question/handover card.
    pub fn show_live_activity(&self, phase: &str, text: String, reply: Option<String>) {
        let can_show = {
            let mut m = self.meta_lock();
            if matches!(m.ui_mode, UiMode::Hidden | UiMode::Listening) {
                let was_hidden = m.ui_mode == UiMode::Hidden;
                m.ui_mode = UiMode::Listening;
                m.reply_active = phase == "reply" && reply.as_deref().is_some_and(|r| !r.trim().is_empty());
                Some(was_hidden)
            } else {
                None
            }
        };
        let Some(was_hidden) = can_show else {
            return;
        };
        self.reply_gen.fetch_add(1, Ordering::SeqCst);
        if was_hidden {
            self.run_ui_action(UiAction::Show(UiModeEvent::listening(), false));
        }
        self.ui.emit_activity(ActivityEvent {
            phase: phase.to_string(),
            text: sanitize_user_text(&text),
            reply: reply.map(|r| sanitize_user_text(&r)).filter(|r| !r.is_empty()),
        });
    }

    pub fn clear_live_activity(&self) {
        self.reply_gen.fetch_add(1, Ordering::SeqCst);
        self.meta_lock().reply_active = false;
        self.ui.emit_activity(ActivityEvent {
            phase: "idle".into(),
            text: String::new(),
            reply: None,
        });
    }

    pub fn show_listening_badge(&self) {
        let should_show = {
            let mut m = self.meta_lock();
            m.reply_active = false;
            if m.ui_mode == UiMode::Hidden {
                m.ui_mode = UiMode::Listening;
                true
            } else {
                false
            }
        };
        if should_show {
            self.run_ui_action(UiAction::Show(UiModeEvent::listening(), false));
        }
        self.ui.emit_activity(ActivityEvent {
            phase: "listening".into(),
            text: String::new(),
            reply: None,
        });
    }

    pub fn hide_listening_badge_if_showing(&self) {
        let should_hide = {
            let mut m = self.meta_lock();
            if m.ui_mode == UiMode::Listening {
                m.ui_mode = UiMode::Hidden;
                true
            } else {
                false
            }
        };
        if should_hide {
            self.run_ui_action(UiAction::Hide);
        }
    }

    pub fn hide_ui(&self) {
        let mut m = self.meta_lock();
        m.ui_mode = UiMode::Hidden;
        m.reply_active = false;
        drop(m);
        self.run_ui_action(UiAction::Hide);
    }

    /// Generation of the question or handover card on screen, `None` when no card shows.
    pub fn open_card_gen(&self) -> Option<u64> {
        let last = self.last_mode.lock().unwrap_or_else(|e| e.into_inner());
        matches!(last.mode, UiMode::Choice | UiMode::Text | UiMode::Handover)
            .then(|| self.card_gen.load(Ordering::SeqCst))
    }

    // The global hook can open a card before WebView2 has subscribed to Tauri events.
    pub fn replay_ui_mode(&self) {
        let last = self.last_mode.lock().unwrap_or_else(|e| e.into_inner());
        if last.mode != UiMode::Hidden {
            self.ui.emit_ui_mode(last.clone());
        }
    }

    fn run_ui_action(&self, action: UiAction) {
        let mut last = self.last_mode.lock().unwrap_or_else(|e| e.into_inner());
        let next = match &action {
            UiAction::Show(event, _) | UiAction::ShowNoActivate(event) => event.clone(),
            UiAction::Hide => UiModeEvent::hidden(),
        };
        if self.current_ui_mode() != next.mode {
            return;
        }
        tracing::info!(mode = ?next.mode, show = !matches!(action, UiAction::Hide), "ui mode");
        if matches!(next.mode, UiMode::Choice | UiMode::Text | UiMode::Handover) {
            self.card_gen.fetch_add(1, Ordering::SeqCst);
        }
        *last = next;
        match action {
            // Visible first, so `@starting-style` and `#task.focus()` run on a shown window.
            UiAction::Show(ev, focus) => {
                self.ui.show_window(focus);
                self.ui.emit_ui_mode(ev);
            }
            UiAction::ShowNoActivate(ev) => {
                self.ui.show_window_no_activate();
                self.ui.emit_ui_mode(ev);
            }
            UiAction::Hide => {
                self.ui.emit_ui_mode(UiModeEvent::hidden());
                self.ui.hide_window();
            }
        }
    }

    /// Writes a sanitized audit entry (SHA-256 + length, never plaintext user text) as JSONL.
    pub fn write_audit_entry(&self, entry: &SanitizedAuditEntry) {
        let Some(path) = &self.audit_path else { return };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(line) = serde_json::to_string(entry)
            && let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path)
        {
            let _ = writeln!(file, "{line}");
        }
    }
}

enum UiAction {
    Show(UiModeEvent, bool),
    ShowNoActivate(UiModeEvent),
    Hide,
}

/// Bridges `opal_brain::TaskOrchestrator` onto `CoreServices` (`DesktopWorker` + `OverlayBackend` + UI).
pub struct OpalDesktopBridge<D: DesktopBackend = DesktopWorker> {
    core: Arc<CoreServices<D>>,
}

impl<D: DesktopBackend> OpalDesktopBridge<D> {
    pub fn new(core: Arc<CoreServices<D>>) -> Self {
        Self { core }
    }
}

/// JPEG of the foreground frame clipped to its monitor, with zero UIA scan. With `planned`, errs
/// when another window took the foreground, so UIA and pixels are refreshed together.
fn capture_foreground(planned: Option<u64>, elements: &[opal_core::UiElement]) -> Result<Screenshot> {
    use opal_desktop::{capture, windows_mgr};
    let hwnd = windows_mgr::foreground().ok_or_else(|| anyhow::anyhow!("no foreground window"))?;
    anyhow::ensure!(
        planned.is_none_or(|p| p == hwnd.0 as usize as u64),
        "foreground changed since the observation"
    );
    capture::capture_rect_annotated(windows_mgr::capture_rect(hwnd), capture::MAX_WIDTH, elements)
}

impl<D: DesktopBackend> DesktopBridge for OpalDesktopBridge<D> {
    async fn observe(&self, screenshot: bool) -> Result<ScreenObservation> {
        self.core.desktop.observe(screenshot).await
    }

    async fn list_windows(&self) -> Result<Vec<opal_core::WindowInfo>> {
        self.core.desktop.list_windows().await
    }

    fn screenshot_only(&self) -> Result<Vec<u8>> {
        use base64::Engine as _;
        let shot = capture_foreground(None, &[])?;
        Ok(base64::engine::general_purpose::STANDARD.decode(shot.base64)?)
    }

    /// Sparse turn 0 and cached `observe_after` scans get pixels without a second UIA scan.
    async fn screenshot_for(&self, obs: &ScreenObservation) -> Result<Screenshot> {
        let planned = obs.window.as_ref().map(|w| w.hwnd);
        anyhow::ensure!(planned.is_some(), "missing screenshot window");
        capture_foreground(planned, &obs.elements)
    }

    async fn execute_batch(
        &self,
        batch: &ActionBatch,
        obs: &ScreenObservation,
    ) -> Result<BatchReport> {
        // The run holds `desktop_turn`, so the token admitted at its start is still the active one.
        let cancel = self.core.op_cancel_lock().clone();
        self.core
            .desktop
            .execute_batch(batch.clone(), Some(obs.clone()), cancel)
            .await
    }

    async fn ask_user(&self, prompt: QuestionPrompt) -> Result<Option<String>> {
        self.core.open_question(prompt);
        let answer = self.core.questions.wait_indefinitely().await;
        self.core.hide_ui();
        Ok(answer)
    }

    async fn on_state_change(&self, state: AgentState) {
        self.core.apply_state(state);
    }

    async fn on_audit(&self, entry: SanitizedAuditEntry) {
        self.core.write_audit_entry(&entry);
    }

    async fn on_activity(&self, phase: &'static str, text: String) {
        self.core.show_live_activity(phase, text, None);
    }
}

/// What Opal already did while a sentence was still being spoken.
#[derive(Debug)]
struct SpeculativeStart {
    utterance_id: u64,
    /// The opening words acted on, e.g. `"Öffne Chrome"` or `"Stopp"`. Empty when nothing ran.
    prefix_text: String,
    /// The head start that ran, as a note for the planner when the sentence goes on.
    action_desc: Option<String>,
    /// Decision 2 already judged this utterance as meant for Opal: the final skips a second gate.
    gate_passed: bool,
}

/// What was true when an utterance began to be spoken.
#[derive(Debug, Clone, Copy)]
struct Onset {
    utterance_id: u64,
    run: u64,
    voice: u64,
    /// Card generation on screen, `None` when no card showed.
    card: Option<u64>,
}

const HANDOVER_CONTINUE: &str = "Weiter";
const HANDOVER_CANCEL: &str = "Abbrechen";

/// Complete Opal runtime backing Tauri commands, hotkeys, voice, and the `opal-mcp` named-pipe daemon.
pub struct AppRuntime<
    D: DesktopBackend = DesktopWorker,
    B: BrainPlanner = CliBrainRunner,
    T: Transcriber = ParakeetEngine,
> {
    pub core: Arc<CoreServices<D>>,
    pub decision2: Arc<GeminiDecision2>,
    pub orchestrator: Arc<TaskOrchestrator<OpalDesktopBridge<D>, B>>,
    pub voice: Arc<VoiceController<T>>,
    model_manager: Option<ModelManager>,
    downloading_parakeet: Arc<AtomicBool>,
    active_run_id: AtomicU64,
    task_handle: tokio::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// Mid-speech action of the utterance being spoken; its final transcript takes it.
    speculative: Mutex<Option<SpeculativeStart>>,
    /// One owner of mouse, keyboard and windows at a time: a task run, a head start or one MCP
    /// operation. `opal_stop` and `Escape` never take it, they cancel the holder instead.
    desktop_turn: Arc<tokio::sync::Mutex<()>>,
    /// Bumped by mute, pause, `Escape`, `opal_stop` and external dictation, so speech begun or
    /// judged before it never acts.
    voice_gen: AtomicU64,
    /// Utterances still being spoken, with the generations current when speech began.
    onsets: Mutex<Vec<Onset>>,
    /// Discrete voice flags last sent while the window was hidden.
    last_voice_flags: Mutex<Option<[bool; 6]>>,
    /// Question generation opened by an MCP client, settled back to idle once it resolves.
    mcp_question_gen: AtomicU64,
    /// Bumped by every MCP desktop request, so the idle timer of an older one turns nothing off.
    mcp_epoch: AtomicU64,
    /// Per-provider cooldown deadlines after `BrainUnavailable` (quota/rate-limit/auth), so Opal
    /// automatically jumps straight to the next healthy provider without retrying a dead limit.
    provider_cooldowns: Mutex<std::collections::HashMap<opal_brain::ProviderId, std::time::Instant>>,
}

impl<D, B, T> AppRuntime<D, B, T>
where
    D: DesktopBackend,
    B: BrainPlanner + 'static,
    T: Transcriber + 'static,
{
    pub fn new(
        core: Arc<CoreServices<D>>,
        planner: Arc<B>,
        decision2: Arc<GeminiDecision2>,
        voice: Arc<VoiceController<T>>,
        model_manager: Option<ModelManager>,
    ) -> Arc<Self> {
        let bridge = Arc::new(OpalDesktopBridge::new(core.clone()));
        let orchestrator = Arc::new(TaskOrchestrator::with_planner(
            bridge,
            planner,
            decision2.clone(),
            OrchestratorConfig::default(),
        ));
        Arc::new(Self {
            core,
            decision2,
            orchestrator,
            voice,
            model_manager,
            downloading_parakeet: Arc::new(AtomicBool::new(false)),
            active_run_id: AtomicU64::new(0),
            task_handle: tokio::sync::Mutex::new(None),
            speculative: Mutex::new(None),
            desktop_turn: Arc::default(),
            voice_gen: AtomicU64::new(0),
            onsets: Mutex::new(Vec::new()),
            last_voice_flags: Mutex::new(None),
            mcp_question_gen: AtomicU64::new(0),
            mcp_epoch: AtomicU64::new(0),
            provider_cooldowns: Mutex::new(std::collections::HashMap::new()),
        })
    }

    fn speculative_lock(&self) -> std::sync::MutexGuard<'_, Option<SpeculativeStart>> {
        self.speculative.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn onsets_lock(&self) -> std::sync::MutexGuard<'_, Vec<Onset>> {
        self.onsets.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Holds off every stop while an update of run generation `run` publishes; `None` once it ended.
    fn current_run(&self, run: u64) -> Option<std::sync::MutexGuard<'_, Arc<AtomicBool>>> {
        let token = self.core.op_cancel_lock();
        (self.active_run_id.load(Ordering::SeqCst) == run).then_some(token)
    }

    /// Admits one desktop operation of run generation `run` and shows it Active, atomically with
    /// every stop: `None` once `opal_stop`, `Escape` or a newer task ended that generation, else
    /// the operation's own token, which those stops flip.
    fn admit_desktop_op(&self, run: u64) -> Option<Arc<AtomicBool>> {
        let mut token = self.current_run(run)?;
        *token = Arc::default();
        self.core.apply_state(AgentState::Active);
        Some(token.clone())
    }

    /// Starts the next run generation with a fresh desktop token.
    fn start_run(&self) -> u64 {
        let mut token = self.core.op_cancel_lock();
        *token = Arc::default();
        self.active_run_id.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Ends the run generation and cancels its desktop operation in one step, so no operation
    /// admitted for it can start afterwards. Returns the new generation.
    fn cancel_run(&self) -> u64 {
        let token = self.core.op_cancel_lock();
        token.store(true, Ordering::SeqCst);
        self.active_run_id.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Mirrors the voice controller into the halo after Voice Mode turned on or off.
    fn sync_voice_mode(&self) {
        let status = self.voice.status();
        self.core.set_voice_mode(status.hands_free);
        if !status.hands_free || status.muted {
            // The final transcript of a half-spoken sentence is dropped, so nothing will take it.
            self.drop_pending_speech();
        }
        self.core.ui.emit_voice_status(status);
    }

    /// Mute, pause, `Escape`, `opal_stop` or external dictation: speech begun before it, and a
    /// partial or final still being judged, never acts.
    fn drop_pending_speech(&self) {
        self.voice_gen.fetch_add(1, Ordering::SeqCst);
        self.onsets_lock().clear();
        self.speculative_lock().take();
    }

    /// Speech onset, handled inline: records the run, voice and card generations, so a stop or a
    /// card that pops up mid-sentence is never overtaken by that sentence.
    pub fn note_speech_started(&self, utterance_id: u64) {
        let onset = Onset {
            utterance_id,
            run: self.active_run_id.load(Ordering::SeqCst),
            voice: self.voice_gen.load(Ordering::SeqCst),
            card: self.core.open_card_gen(),
        };
        let mut onsets = self.onsets_lock();
        if !onsets.iter().any(|o| o.utterance_id == utterance_id) {
            if onsets.len() >= 16 {
                onsets.remove(0);
            }
            onsets.push(onset);
        }
    }

    /// The controller dropped this utterance: no final transcript will claim its head start.
    pub fn discard_utterance(&self, utterance_id: u64) {
        self.onsets_lock().retain(|o| o.utterance_id != utterance_id);
        let mut slot = self.speculative_lock();
        if slot.as_ref().is_some_and(|s| s.utterance_id == utterance_id) {
            *slot = None;
        }
    }

    /// Onset of an utterance still being spoken, unless a stop, `Escape`, pause, mute or dictation came since.
    fn live_onset(&self, utterance_id: u64) -> Option<Onset> {
        let onset = *self.onsets_lock().iter().find(|o| o.utterance_id == utterance_id)?;
        self.onset_valid(&onset).then_some(onset)
    }

    fn onset_valid(&self, onset: &Onset) -> bool {
        onset.voice == self.voice_gen.load(Ordering::SeqCst)
    }

    /// `None` when no onset was recorded.
    fn take_onset(&self, utterance_id: u64) -> Option<Onset> {
        let mut onsets = self.onsets_lock();
        let idx = onsets.iter().position(|o| o.utterance_id == utterance_id)?;
        Some(onsets.remove(idx))
    }

    /// A question opened for an MCP client: the halo settles once it resolves.
    fn open_mcp_question(&self, prompt: QuestionPrompt) {
        self.open_mcp_question_as(prompt, true);
    }

    fn open_mcp_question_as(&self, prompt: QuestionPrompt, focus: bool) {
        self.core.show_question(prompt, focus);
        self.mcp_question_gen.store(self.core.questions.generation(), Ordering::SeqCst);
    }

    /// Settles an answered or cancelled MCP question back to the rose or dark halo, only for the
    /// generation that opened it, so a newer card is never touched.
    fn settle_mcp_question(&self, generation: u64) {
        if generation == 0
            || self.mcp_question_gen.compare_exchange(generation, 0, Ordering::SeqCst, Ordering::SeqCst).is_err()
            || self.core.questions.is_open()
        {
            return;
        }
        if matches!(self.core.status_info().state, AgentState::WaitingUser | AgentState::Blocked(_)) {
            self.core.apply_state(AgentState::Idle);
        }
    }

    /// A captcha or banking page seen by `opal_observe`. Observe stays read-only while a task, a
    /// head start or another MCP operation owns the desktop; otherwise it takes ownership and
    /// opens the handover only if no stop or newer run ended generation `run` meanwhile.
    fn publish_observed_block(&self, run: u64, reason: BlockReason) {
        let Ok(_turn) = self.desktop_turn.try_lock() else {
            return;
        };
        let no_task = self.task_handle.try_lock().is_ok_and(|slot| slot.as_ref().is_none_or(|t| t.is_finished()));
        if !no_task || self.core.questions.is_open() {
            return;
        }
        let Some(_current) = self.current_run(run) else {
            return;
        };
        self.core.apply_state(AgentState::Blocked(reason));
        self.open_mcp_question(handover_for_block(reason));
    }

    /// Starts a new autonomous task with a typed legacy `ModelId` and `EffortLevel`.
    pub async fn submit_command(
        self: &Arc<Self>,
        task: String,
        model: ModelId,
        effort: EffortLevel,
    ) {
        self.submit_command_raw(
            task,
            canonical_raw_model(model).to_string(),
            effort.as_str().to_string(),
        )
        .await;
    }

    /// Starts a new autonomous task with any dynamic discovered model ID (or legacy enum string)
    /// and any reasoning effort string (`"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`, `"ultra"`, `"persistent"`).
    pub async fn submit_command_raw(
        self: &Arc<Self>,
        task: String,
        model: String,
        effort: String,
    ) {
        self.submit_command_if(task, model, effort, || true).await;
    }

    /// `submit_command_raw` that admits the task only while `still_current` holds under the task
    /// lock every stop takes, so speech judged before a stop never starts a task after it.
    async fn submit_command_if(
        self: &Arc<Self>,
        task: String,
        model: String,
        effort: String,
        still_current: impl Fn() -> bool,
    ) {
        let task = task.trim().to_string();
        if task.is_empty() {
            return;
        }

        let (mut mapped_model, mut canonical_model) = parse_model_selection(&model);
        let (mut mapped_effort, mut canonical_effort) = parse_effort_selection(&effort);

        // If the selected provider is already known to be in quota/auth cooldown, proactively pick
        // the next healthy provider so the user doesn't wait on a dead limit.
        if !matches!(mapped_model, ModelId::T3Active)
            && let Some(cur_provider) = opal_brain::ProviderId::infer_from_model_id(&canonical_model)
            && self.is_provider_cooled_down(cur_provider)
            && let Some((_, next_model, next_effort, next_label)) = self.pick_next_fallback(&[cur_provider]).await
        {
            tracing::info!(from = %canonical_model, to = %next_model, "dynamic model choosing skipped cooled-down provider");
            let (m2, cm2) = parse_model_selection(&next_model);
            let (e2, ce2) = parse_effort_selection(&next_effort);
            mapped_model = m2;
            canonical_model = cm2;
            mapped_effort = e2;
            canonical_effort = ce2;
            self.core.set_raw_model_and_effort(&canonical_model, &canonical_effort);
            self.core.show_live_activity("thinking", format!("Wechsle zu {next_label}"), None);
        }

        // Serialize the entire replacement, including publishing the new handle.
        let mut slot = self.task_handle.lock().await;
        if !still_current() {
            tracing::info!("task dropped: stopped before admission");
            return;
        }
        self.stop_active_task_internal(&mut slot).await;
        // The stop above cancelled any MCP operation or head start; wait for it to let go.
        let turn = self.desktop_turn.clone().lock_owned().await;

        let run_id = self.start_run();
        tracing::info!(run_id, model = %canonical_model, effort = %canonical_effort, chars = task.chars().count(), "task start");
        {
            let mut m = self.core.meta_lock();
            m.model = mapped_model;
            m.effort = mapped_effort;
            m.selected_raw_model = canonical_model.clone();
            m.selected_raw_effort = canonical_effort.clone();
            m.active_task = Some(task.clone());
            m.paused_task = Some(PausedTask {
                task: task.clone(),
                raw_model: canonical_model.clone(),
                raw_effort: canonical_effort.clone(),
            });
            m.dismissed_by_user = false;
        }

        self.core.hide_ui();
        // Enter active computer mode immediately so the iridescent screen-edge halo appears at 0 ms,
        // and morph the click-through top pill into live "Verstanden" feedback.
        self.core.apply_state(AgentState::Active);
        self.core.show_live_activity("thinking", "Verstanden".into(), None);

        let rt = self.clone();
        let handle = tokio::spawn(async move {
            let _turn = turn;
            let mut cur_model = mapped_model;
            let mut cur_raw_model = canonical_model;
            let mut cur_effort = mapped_effort;
            let mut cur_raw_effort = canonical_effort;
            let mut tried_providers: Vec<opal_brain::ProviderId> = Vec::new();

            let outcome = loop {
                let raw_model_opt = if matches!(cur_model, ModelId::T3Active) {
                    None
                } else {
                    Some(cur_raw_model.clone())
                };
                let session = RunSession::with_effort(task.clone(), cur_model, cur_effort, now_ms())
                    .with_raw_model(raw_model_opt, Some(cur_raw_effort.clone()));
                let res = rt.orchestrator.run_task(session).await;
                if rt.active_run_id.load(Ordering::SeqCst) != run_id {
                    return;
                }
                if matches!(res, Ok(OrchestratorOutcome::BrainUnavailable { .. }))
                    && !matches!(cur_model, ModelId::T3Active)
                {
                    if let Some(failed_prov) = opal_brain::ProviderId::infer_from_model_id(&cur_raw_model) {
                        rt.mark_provider_unavailable(failed_prov);
                        if !tried_providers.contains(&failed_prov) {
                            tried_providers.push(failed_prov);
                        }
                    }
                    if let Some((_, next_id, next_eff, next_label)) = rt.pick_next_fallback(&tried_providers).await {
                        let (m2, cm2) = parse_model_selection(&next_id);
                        let (e2, ce2) = parse_effort_selection(&next_eff);
                        tracing::info!(from = %cur_raw_model, to = %cm2, effort = %ce2, "auto-switching model after unavailable");
                        cur_model = m2;
                        cur_raw_model = cm2;
                        cur_effort = e2;
                        cur_raw_effort = ce2;
                        rt.core.set_raw_model_and_effort(&cur_raw_model, &cur_raw_effort);
                        {
                            let mut m = rt.core.meta_lock();
                            m.paused_task = Some(PausedTask {
                                task: task.clone(),
                                raw_model: cur_raw_model.clone(),
                                raw_effort: cur_raw_effort.clone(),
                            });
                        }
                        rt.core.apply_state(AgentState::Active);
                        rt.core.show_live_activity("thinking", format!("Wechsle zu {next_label}"), None);
                        continue;
                    }
                }
                break res;
            };
            if rt.active_run_id.load(Ordering::SeqCst) != run_id {
                return;
            }
            rt.finish_task_outcome(outcome);
        });
        *slot = Some(handle);
    }

    fn is_provider_cooled_down(&self, provider: opal_brain::ProviderId) -> bool {
        let now = std::time::Instant::now();
        let mut map = self.provider_cooldowns.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, until| *until > now);
        map.contains_key(&provider)
    }

    fn mark_provider_unavailable(&self, provider: opal_brain::ProviderId) {
        const PROVIDER_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(10 * 60);
        self.provider_cooldowns
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(provider, std::time::Instant::now() + PROVIDER_COOLDOWN);
    }

    fn clear_provider_cooldown(&self, raw_model: &str) {
        if let Some(p) = opal_brain::ProviderId::infer_from_model_id(raw_model) {
            self.provider_cooldowns
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&p);
        }
    }

    async fn pick_next_fallback(
        &self,
        already_tried: &[opal_brain::ProviderId],
    ) -> Option<(opal_brain::ProviderId, String, String, String)> {
        let mut excluded: Vec<opal_brain::ProviderId> = already_tried.to_vec();
        {
            let now = std::time::Instant::now();
            let mut map = self.provider_cooldowns.lock().unwrap_or_else(|e| e.into_inner());
            map.retain(|_, until| *until > now);
            for &p in map.keys() {
                if !excluded.contains(&p) {
                    excluded.push(p);
                }
            }
        }
        let cat = match opal_brain::peek_cached_catalog() {
            Some(c) => Some(c),
            None => Some(opal_brain::cached_catalog().await),
        };
        opal_brain::preferred_fallback_candidates(cat.as_ref(), &excluded)
            .into_iter()
            .next()
    }

    fn finish_task_outcome(&self, outcome: Result<OrchestratorOutcome>) {
        // Kind only: failure reasons can quote CLI output about the task.
        let kind = match &outcome {
            Ok(OrchestratorOutcome::Done { .. }) => "done",
            Ok(OrchestratorOutcome::Paused) => "paused",
            Ok(OrchestratorOutcome::Blocked(_)) => "blocked",
            Ok(OrchestratorOutcome::DelegatedToT3(_)) => "delegated_to_t3",
            Ok(OrchestratorOutcome::BrainUnavailable { .. }) => "brain_unavailable",
            Ok(OrchestratorOutcome::MaxTurnsReached { .. }) => "max_turns",
            Ok(OrchestratorOutcome::Failed(_)) => "failed",
            Err(_) => "error",
        };
        tracing::info!(outcome = kind, "task end");
        match outcome {
            Ok(OrchestratorOutcome::Done { summary, .. }) => {
                self.core.meta_lock().paused_task = None;
                self.core.apply_state(AgentState::Idle);
                let clean = sanitize_user_text(&summary);
                if !clean.is_empty() {
                    self.core.show_live_activity("reply", "Opal".into(), Some(clean));
                    let core = self.core.clone();
                    let gen_at_done = self.core.reply_gen.load(Ordering::SeqCst);
                    if tokio::runtime::Handle::try_current().is_ok() {
                        tokio::spawn(async move {
                            tokio::time::sleep(REPLY_LINGER).await;
                            if core.reply_gen.load(Ordering::SeqCst) == gen_at_done
                                && core.status_info().state == AgentState::Idle
                            {
                                core.clear_live_activity();
                                core.hide_listening_badge_if_showing();
                            }
                        });
                    }
                } else {
                    self.core.clear_live_activity();
                    self.core.hide_listening_badge_if_showing();
                }
            }
            // Already emitted by the orchestrator. Reapplying would reopen an Esc-dismissed card.
            Ok(OrchestratorOutcome::Paused) => {}
            Ok(OrchestratorOutcome::Blocked(_)) => {
                // User cancelled the handover card; settle back to Idle cleanly.
                self.core.apply_state(AgentState::Idle);
            }
            Ok(OrchestratorOutcome::DelegatedToT3(_)) => {
                // T3 Code takes over via opal-mcp over the named pipe.
                self.core.apply_state(AgentState::Active);
            }
            Ok(OrchestratorOutcome::BrainUnavailable { model, .. }) => {
                tracing::warn!(?model, "all models unavailable");
                let msg = sanitize_user_text("Alle Modelle aktuell am Limit oder nicht angemeldet. Bitte anderes Modell anmelden oder später probieren.");
                // The run has ended. There is no question waiter to consume a reply.
                self.core.apply_state(AgentState::WaitingUser);
                self.core.show_handover(msg);
            }
            Ok(OrchestratorOutcome::MaxTurnsReached { .. }) => {
                self.core.apply_state(AgentState::Paused);
            }
            Ok(OrchestratorOutcome::Failed(_)) | Err(_) => {
                // Return cleanly to Idle instead of popping up a blank orange Paused card that
                // steals focus and blocks the user's next spoken instruction.
                tracing::warn!(outcome = kind, "task failed; settling back to idle");
                self.core.apply_state(AgentState::Idle);
            }
        }
    }

    /// Delivers the user's choice/text answer to the currently open question card.
    pub fn answer_question(&self, answer: String) {
        self.answer_question_if(self.core.questions.generation(), answer);
    }

    /// Answers the question of `generation` only, never a newer card. `true` when it took the answer.
    fn answer_question_if(&self, generation: u64, answer: String) -> bool {
        if !self.core.questions.submit_answer_if_generation(generation, answer) {
            return false;
        }
        self.core.hide_ui();
        self.settle_mcp_question(generation);
        true
    }

    /// Pre-warms the currently selected CLI brain session asynchronously while the user speaks or types.
    /// Does nothing when Opal is idle (called only on Voice Mode activation, command bar open, or model switch).
    fn prewarm_selected_planner(&self) {
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let (model, raw_model, effort, raw_effort) = {
            let m = self.core.meta_lock();
            (
                m.model,
                m.selected_raw_model.clone(),
                m.effort,
                m.selected_raw_effort.clone(),
            )
        };
        let raw_opt = (!raw_model.trim().is_empty()).then_some(raw_model.as_str());
        let eff_opt = (!raw_effort.trim().is_empty()).then_some(raw_effort.as_str());
        self.orchestrator.prewarm_planner(model, raw_opt, effort, eff_opt);
    }

    /// Updates the preferred model + effort level shown in the floating picker.
    pub fn set_model(&self, model: ModelId, effort: EffortLevel) {
        self.clear_provider_cooldown(canonical_raw_model(model));
        self.core.set_model_and_effort(model, effort);
        if self.is_engaged() {
            self.prewarm_selected_planner();
        }
    }

    /// Updates the preferred dynamic model ID + effort string shown in the floating picker.
    pub fn set_model_raw(&self, model: String, effort: String) {
        self.clear_provider_cooldown(&model);
        self.core.set_raw_model_and_effort(&model, &effort);
        if self.is_engaged() {
            self.prewarm_selected_planner();
        }
    }

    /// Toggles microphone mute and immediately pushes updated `VoiceStatus`.
    pub fn toggle_mute(&self) {
        if let Err(e) = self.voice.toggle_mute() {
            tracing::warn!(error = %e, "toggle_mute failed");
        }
        self.sync_voice_mode();
        if self.voice.status().muted {
            self.core.hide_listening_badge_if_showing();
        }
    }

    /// Short tap of `LCtrl+LAlt`: enters Always-On Voice Mode, or pauses Opal when it is already
    /// listening or running a task.
    pub async fn toggle_voice_mode(self: &Arc<Self>) {
        if self.voice.status().hands_free || self.core.meta_lock().state == AgentState::Active {
            self.pause().await;
        } else {
            self.start_voice_mode();
        }
    }

    /// Unmuted, continuous listening, downloading Parakeet in background if missing. The rose halo
    /// is the only cue: the listening badge waits until the user actually speaks.
    fn start_voice_mode(&self) {
        self.ensure_parakeet_background();
        // Halo first: opening the mic takes up to a second on a Surface.
        self.core.set_voice_mode(true);
        let leaving_pause = {
            let mut m = self.core.meta_lock();
            let paused = m.state == AgentState::Paused;
            if paused {
                // The halo replaces the paused card; whatever is said next is the new task.
                m.paused_task = None;
            }
            paused
        };
        if leaving_pause {
            self.core.hide_ui();
            self.core.apply_state(AgentState::Idle);
        }
        // Decision 2's TLS pool warms while the mic opens, which warms resident Parakeet.
        // Also pre-warm the active CLI planner on demand so turn 1 has zero process cold start.
        let d2 = self.decision2.clone();
        tokio::spawn(async move { d2.warm_up().await });
        self.prewarm_selected_planner();
        // One non-blocking state update: the tap returns before the mic has opened.
        if let Err(e) = self.voice.enable_hands_free_unmuted() {
            tracing::warn!(error = %e, "starting voice mode failed");
        }
        // The user tapped to talk to Opal: the next sentence skips the relevance gate.
        self.core.meta_lock().hands_free_armed = true;
        self.sync_voice_mode();
        let status = self.voice.status();
        tracing::info!(on = status.hands_free, listening = status.listening, "voice mode");
    }

    /// Stops listening (dropping any half-heard sentence) and parks a running task in the
    /// warm orange `Paused` card, from where it can resume.
    pub async fn pause(&self) {
        if let Err(e) = self.voice.set_hands_free(false) {
            tracing::warn!(error = %e, "leaving voice mode failed");
        }
        tracing::info!("voice mode paused");
        self.sync_voice_mode();
        self.core.hide_listening_badge_if_showing();
        if self.core.meta_lock().state == AgentState::Active {
            let mut slot = self.task_handle.lock().await;
            self.stop_active_task_internal(&mut slot).await;
            drop(slot);
            self.core.apply_state(AgentState::Paused);
        }
    }

    /// `Escape`: leaves Voice Mode, cancels any task or card and returns to a fully idle Opal.
    pub async fn exit_opal(&self) {
        if let Err(e) = self.voice.set_hands_free(false) {
            tracing::warn!(error = %e, "leaving voice mode failed");
        }
        tracing::info!("opal exited to idle");
        self.sync_voice_mode();
        self.stop_all().await;
        self.voice.cool_down();
        self.orchestrator.shutdown_planner_sessions().await;
    }

    /// Voice "Stopp Opal", `opal_stop` and tray quit: `exit_opal` plus every background
    /// operation and the agent browser. `Escape` alone leaves background work running.
    pub async fn stop_everything(&self) {
        self.stop_background().await;
        self.exit_opal().await;
    }

    async fn stop_background(&self) {
        self.core.cancel_background();
        self.core.desktop.bg_shutdown().await;
    }

    /// Anything for `Escape` to exit: Voice Mode, a task, a card or the command bar.
    fn is_engaged(&self) -> bool {
        let info = self.core.status_info();
        self.voice.status().hands_free
            || info.state != AgentState::Idle
            || info.pending_question
            || self.core.current_ui_mode() != UiMode::Hidden
    }

    /// Resumes from a Handover card (Captcha/Banking/MCP) or restarts a paused task.
    pub async fn resume_task(self: &Arc<Self>) {
        self.resume_task_if(|| true).await;
    }

    async fn resume_task_if(self: &Arc<Self>, still_current: impl Fn() -> bool) {
        if self.core.questions.is_open() {
            self.answer_question("weiter".to_string());
            return;
        }
        if self.core.status_info().state == AgentState::WaitingUser {
            // The unavailable-model card needs a new model, not an identical retry.
            self.core.apply_state(AgentState::Idle);
            self.core.show_command_bar();
            return;
        }
        let paused = self.core.meta_lock().paused_task.clone();
        if let Some(p) = paused {
            self.submit_command_if(p.task, p.raw_model, p.raw_effort, still_current).await;
        } else {
            self.core.hide_ui();
            self.core.apply_state(AgentState::Idle);
        }
    }

    /// Dismisses the floating overlay (`Esc` or command bar toggle).
    pub fn dismiss_overlay(&self) {
        let had_question = self.core.questions.is_open();
        let state = self.core.meta_lock().state;
        if had_question {
            self.core.meta_lock().dismissed_by_user = true;
            self.core.questions.cancel();
        }
        self.settle_dismissed(state);
    }

    fn settle_dismissed(&self, state: AgentState) {
        self.core.hide_ui();
        if matches!(
            state,
            AgentState::Paused | AgentState::WaitingUser | AgentState::Blocked(_)
        )
        {
            self.core.apply_state(AgentState::Idle);
        }
    }

    /// Cancels the card of `generation` only, a question with a waiter or a handover without
    /// one: a newer card stays open. `true` when that card was closed.
    fn dismiss_card(&self, has_waiter: bool, generation: u64) -> bool {
        let state = self.core.meta_lock().state;
        if has_waiter {
            let previous = std::mem::replace(&mut self.core.meta_lock().dismissed_by_user, true);
            if !self.core.questions.cancel_if_generation(generation) {
                self.core.meta_lock().dismissed_by_user = previous;
                return false;
            }
        } else if self.core.shown_handover().is_none_or(|(g, _)| g != generation) {
            return false;
        }
        self.settle_dismissed(state);
        true
    }

    /// Spoken "Stopp", partial or final: cancels a running task, an MCP operation or a head start
    /// and closes an open card. Voice Mode keeps listening. `false` when nothing was running.
    fn stop_by_voice(&self) -> bool {
        let task = self.orchestrator.active_task().is_some();
        let active = self.core.meta_lock().state == AgentState::Active;
        let card = self.core.questions.is_open() || self.core.shown_handover().is_some();
        tracing::info!(task, active, card, "voice -> stop");
        if card {
            self.dismiss_overlay();
        }
        if task {
            // The orchestrator parks its run in the paused card it can resume from.
            self.orchestrator.stop();
            self.core.cancel_desktop();
        } else if active {
            // An MCP operation or head start has nothing to resume: its generation ends and the
            // halo settles back to the listening rose.
            let run = self.cancel_run();
            if let Some(_current) = self.current_run(run) {
                self.core.apply_state(AgentState::Idle);
            }
        }
        task || active || card
    }

    /// Enables or disables Gemini Decision 2 at runtime.
    pub fn set_decision2_enabled(&self, enabled: bool) {
        self.decision2.set_enabled(enabled);
    }

    /// Toggles the floating command bar open or closed (tray icon).
    pub fn toggle_command_bar(&self) {
        if !self.core.questions.is_open() && self.core.current_ui_mode() == UiMode::Command {
            self.dismiss_overlay();
        } else {
            self.open_command_bar();
        }
    }

    /// Hold of `LCtrl+LAlt`: opens, never closes, the focused command bar for typing.
    /// An open question card keeps priority and is only refocused.
    pub fn open_command_bar(&self) {
        if self.core.questions.is_open() {
            self.core.ui.show_window(true);
        } else {
            self.core.show_command_bar();
            self.core.ui.emit_voice_status(self.voice.status());
            self.prewarm_selected_planner();
        }
    }

    /// The hook has already recorded the physical input tick.
    pub async fn handle_hotkey(self: &Arc<Self>, event: HotkeyEvent) {
        tracing::info!(?event, ui = ?self.core.current_ui_mode(), "hotkey handled");
        match event {
            HotkeyEvent::Tap => self.toggle_voice_mode().await,
            HotkeyEvent::Hold => self.open_command_bar(),
            HotkeyEvent::Escape => {
                // A focused command bar handles Esc itself, so an open model dropdown closes first.
                // Unfocused, the webview never sees the key and the global Esc exits.
                let webview_has_it =
                    self.core.current_ui_mode() == UiMode::Command && self.core.ui.owns_foreground();
                if !webview_has_it && self.is_engaged() {
                    self.exit_opal().await;
                }
            }
            HotkeyEvent::ExternalDictation(active) => {
                if active {
                    self.drop_pending_speech();
                }
                if let Err(e) = self.voice.set_external_dictation(active) {
                    tracing::warn!(error = %e, "external dictation suppression failed");
                }
            }
        }
    }

    /// Voice controller router: status and speech boundaries are handled inline at once, so the
    /// 30 Hz bars never wait on Decision 2 or the desktop; transcripts go in order to `worker`.
    pub fn route_voice_event(&self, event: VoiceEvent, worker: &tokio::sync::mpsc::UnboundedSender<VoiceEvent>) {
        match event {
            VoiceEvent::Status(status) => self.handle_voice_status(status),
            VoiceEvent::SpeechStarted { utterance_id } => self.note_speech_started(utterance_id),
            VoiceEvent::UtteranceDiscarded { utterance_id } => self.discard_utterance(utterance_id),
            transcript => {
                let _ = worker.send(transcript);
            }
        }
    }

    /// Handles every voice event in place; the ordered transcript worker of [`Self::route_voice_event`].
    pub async fn handle_voice_event(self: &Arc<Self>, event: VoiceEvent) {
        match event {
            VoiceEvent::Status(status) => self.handle_voice_status(status),
            VoiceEvent::SpeechStarted { utterance_id } => self.note_speech_started(utterance_id),
            VoiceEvent::UtteranceDiscarded { utterance_id } => self.discard_utterance(utterance_id),
            VoiceEvent::PartialUtterance { utterance_id, text } => {
                self.handle_partial(utterance_id, text.trim().to_string()).await;
            }
            VoiceEvent::Utterance { utterance_id, text, is_hands_free } => {
                self.handle_utterance(utterance_id, text, is_hands_free).await;
            }
        }
    }

    /// Live 30 Hz status, never awaiting anything.
    pub fn handle_voice_status(&self, status: VoiceStatus) {
        // Queued before an `Escape`, a pause or a mute: never relight the halo or badge.
        let live = self.voice.status();
        if (status.hands_free, status.muted) != (live.hands_free, live.muted) {
            return;
        }
        self.core.set_voice_mode(status.hands_free);
        // Silence shows nothing unless a task is actively running (so the morphing live status pill
        // stays visible) or a short reply bubble is currently showing.
        if status.hands_free && !status.muted && (status.speaking || status.transcribing) {
            self.core.show_listening_badge();
        } else {
            let keep_visible = {
                let m = self.core.meta_lock();
                m.state == AgentState::Active || m.reply_active
            };
            if !keep_visible {
                self.core.hide_listening_badge_if_showing();
            }
        }
        // A hidden WebView2 gets discrete changes only, not 30 wakeups a second for bars nobody sees.
        let flags = [status.hands_free, status.muted, status.listening, status.speaking, status.transcribing, status.model_ready];
        let changed = self.last_voice_flags.lock().unwrap_or_else(|e| e.into_inner()).replace(flags) != Some(flags);
        if changed || self.core.current_ui_mode() != UiMode::Hidden {
            self.core.ui.emit_voice_status(status);
        }
    }

    /// Mid-speech transcript. "Stopp" halts a running task at once. While Opal is idle, a safe
    /// opening clause ("Öffne Chrome und dann ...") already runs before the sentence ends.
    /// Everything else waits for the final transcript, so half-formed words never steer a task.
    async fn handle_partial(self: &Arc<Self>, utterance_id: u64, text: String) {
        let status = self.voice.status();
        // A discarded utterance, or one begun before a stop, Escape, pause or mute, never acts.
        let Some(onset) = self.live_onset(utterance_id) else {
            return;
        };
        if !status.hands_free || status.muted {
            return;
        }
        // When the command bar is open, live speech previews right inside the text input field.
        if self.core.current_ui_mode() == UiMode::Command {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                self.core.ui.emit_dictation_text(trimmed.to_string(), false);
            }
            return;
        }
        {
            let mut slot = self.speculative_lock();
            if slot.as_ref().is_some_and(|s| s.utterance_id == utterance_id) {
                return; // one mid-speech action per utterance
            }
            // A newer utterance: the old one's final transcript has come or was dropped.
            *slot = None;
        }
        let busy = self.orchestrator.active_task().is_some()
            || self.core.meta_lock().state == AgentState::Active;
        // Full hands-free exit ("Stopp Opal", "Stopp Computer Use", "Beende Opal", ...).
        if is_exit_opal_voice_command(&text) {
            tracing::info!(utterance_id, "partial -> exit opal");
            self.stop_everything().await;
            return;
        }
        if is_pure_stop_command(&text) {
            // An open card closes at once instead of waiting for the final transcript.
            if self.stop_by_voice() {
                tracing::info!(utterance_id, "partial -> stop");
                *self.speculative_lock() = Some(SpeculativeStart {
                    utterance_id, prefix_text: text, action_desc: None, gate_passed: true,
                });
            }
            return;
        }
        // A running task or an open card takes the final sentence instead.
        if busy
            || self.core.questions.is_open()
            || !matches!(self.core.current_ui_mode(), UiMode::Hidden | UiMode::Listening)
        {
            return;
        }
        let Some((reflex, clause)) = speculative_head_start(&text) else {
            return;
        };
        let (action, summary) = match reflex {
            DirectReflex::OpenTarget { target, label } => {
                (Action::OpenTarget { target }, format!("{label} geöffnet."))
            }
            DirectReflex::Scroll { dx, dy, summary } => (Action::Scroll { target: None, dx, dy }, summary),
            _ => return,
        };
        // Claimed before any await: a failed gate or start is not retried on the next partial.
        *self.speculative_lock() = Some(SpeculativeStart {
            utterance_id, prefix_text: String::new(), action_desc: None, gate_passed: false,
        });
        if safety::gate_action(&action).is_some() {
            return;
        }
        // Captured at speech onset: mute, dictation, Esc, opal_stop, a task switch or a discard
        // since then makes the head start stale.
        let run = onset.run;
        let still_current = || {
            let status = self.voice.status();
            run == self.active_run_id.load(Ordering::SeqCst)
                && status.hands_free && !status.muted
                && self.live_onset(utterance_id).is_some()
        };
        // Same relevance gate as the final sentence, so side talk never opens anything.
        let armed = self.core.meta_lock().hands_free_armed;
        if !armed
            && self.decision2.is_available()
            && !self.decision2.is_speech_for_opal(&text, None).await.for_opal
        {
            return;
        }
        if !still_current() {
            return;
        }
        if let Some(s) = self.speculative_lock().as_mut().filter(|s| s.utterance_id == utterance_id) {
            s.gate_passed = true;
        }
        // An MCP operation owns the desktop: no head start, the final sentence still runs.
        let Ok(_turn) = self.desktop_turn.try_lock() else {
            return;
        };
        if !still_current() || self.core.meta_lock().state != AgentState::Idle {
            return;
        }
        let Some(cancel) = self.admit_desktop_op(run) else {
            return;
        };
        tracing::info!(utterance_id, "partial -> head start");
        let batch = ActionBatch { observation_seq: 0, actions: vec![action.clone()], observe_after: false, memory: None, plan: None };
        let report = self.core.desktop.execute_batch(batch, None, cancel).await;
        let done = matches!(
            report,
            Ok(BatchReport { status: BatchStatus::Completed | BatchStatus::Done, .. })
        );
        if done {
            self.core.write_audit_entry(&SanitizedAuditEntry::from_action(&action, now_ms()));
        }
        // Esc, a pause tap, "Stopp" or a new task meanwhile owns the halo and the slot.
        {
            let Some(_current) = self.current_run(run) else {
                return;
            };
            self.core.apply_state(AgentState::Idle);
        }
        if done && self.live_onset(utterance_id).is_some() {
            *self.speculative_lock() = Some(SpeculativeStart {
                utterance_id,
                prefix_text: clause,
                action_desc: Some(summary),
                gate_passed: true,
            });
        }
    }

    async fn handle_utterance(self: &Arc<Self>, utterance_id: u64, text: String, is_hands_free: bool) {
        // The final transcript supersedes its partials and takes what they already did.
        let head_start = self.speculative_lock().take().filter(|s| s.utterance_id == utterance_id);
        let onset = self.take_onset(utterance_id);
        let trimmed = text.trim().to_string();
        let run = self.active_run_id.load(Ordering::SeqCst);
        // Speech begun before a pause tap, Esc, opal_stop, mute or dictation is stale even when its
        // final comes later, and so is speech finished after a task switch. Checked again after
        // every Decision 2 call and under the task lock right before a task starts.
        let still_current = || {
            let status = self.voice.status();
            run == self.active_run_id.load(Ordering::SeqCst)
                && onset.is_some_and(|o| self.onset_valid(&o))
                && (!is_hands_free || (status.hands_free && !status.muted))
        };
        if trimmed.is_empty() || !still_current() {
            tracing::info!(is_hands_free, "utterance dropped: stale or empty");
            return;
        }
        // When the command bar is open, speech dictates straight into the input box so the user
        // can review, edit or press Enter instead of launching blindly behind the bar.
        if self.core.current_ui_mode() == UiMode::Command {
            tracing::info!("utterance -> command bar dictation");
            self.core.ui.emit_dictation_text(trimmed, true);
            return;
        }
        // The first sentence after the tap is for Opal and runs at once. Later ones pass Gemini's
        // relevance gate when it is configured, so side talk never misfires; without a key they are
        // accepted directly instead of waiting for the "Opal" wake word of the offline heuristic.
        let armed = is_hands_free && std::mem::take(&mut self.core.meta_lock().hands_free_armed);
        // A partial of this utterance already passed Decision 2: no second relevance call.
        let gate_passed = head_start.as_ref().is_some_and(|s| s.gate_passed);
        let gated = is_hands_free && !armed && !gate_passed && self.decision2.is_available();
        tracing::info!(is_hands_free, armed, gated, head_start = head_start.is_some(), "utterance");

        // 0. "Öffne Chrome." already ran mid-speech, or "Stopp" already stopped: nothing is left.
        if let Some(s) = &head_start
            && !s.prefix_text.is_empty()
            && spoken_words(&s.prefix_text) == spoken_words(&trimmed)
        {
            tracing::info!("utterance already done mid-speech");
            return;
        }

        // Full hands-free exit ("Stopp Opal", "Stopp Computer Use", "Beende Opal", ...): exact
        // voice equivalent of pressing Escape (shuts down Voice Mode, Parakeet, app-server, halo).
        if is_exit_opal_voice_command(&trimmed) {
            tracing::info!("utterance -> exit opal");
            self.stop_everything().await;
            return;
        }

        // "Modell wählen" / "Modell wechseln": immediately opens the command bar with the model picker expanded.
        if is_open_model_picker_command(&trimmed) {
            tracing::info!("utterance -> open model picker");
            self.core.show_model_picker();
            self.core.ui.emit_voice_status(self.voice.status());
            return;
        }

        // "Stopp" or "Abbrechen": the same stop as mid-speech, also of an MCP operation, before any
        // card, relevance gate or idle handling. Voice Mode keeps listening.
        if is_pure_stop_command(&trimmed) {
            let stopped = self.stop_by_voice();
            tracing::info!(stopped, "utterance -> stop");
            return;
        }

        // "Stopp, öffne Edge": the stop took effect mid-speech or stops the running task now.
        // submit_command_raw joins the cancelled run's teardown before the continuation starts.
        let stopped_mid_speech = head_start
            .as_ref()
            .is_some_and(|s| s.action_desc.is_none() && is_pure_stop_command(&s.prefix_text));
        let card = self.open_card();
        if let Some(next) = stop_then_instruction(&trimmed)
            && (stopped_mid_speech || (card.is_none() && self.orchestrator.active_task().is_some()))
        {
            tracing::info!("utterance -> stop, then a new task");
            self.submit_voice_task(next, &still_current).await;
            return;
        }

        // 1. An open card takes the answer hands-free, matched to its options by Decision 2: a
        // question from Opal or T3 Code (`opal_ask_user`), or a handover without a waiter.
        if let Some((has_waiter, generation, prompt)) = card {
            // Speech that began before an interactive card popped up was meant for something else.
            // On a waiterless Paused card, let that sentence continue to start a new task instead
            // of throwing it away.
            let began_before_card = onset.is_none_or(|o| o.card != self.core.open_card_gen());
            if began_before_card {
                if has_waiter {
                    tracing::info!("utterance ignored: began before the card opened");
                    return;
                }
                tracing::info!("utterance began before waiterless card; continuing as fresh command");
            } else {
                // A handover's two buttons would swallow the new instruction of "Stopp, öffne Edge".
                if matches!(prompt, QuestionPrompt::Handover { .. })
                    && let Some(next) = stop_then_instruction(&trimmed)
                {
                    tracing::info!("utterance -> handover closed, then a new task");
                    if self.dismiss_card(has_waiter, generation) {
                        self.submit_voice_task(next, &still_current).await;
                    }
                    return;
                }
                let ignored = self
                    .answer_card_by_voice(prompt, has_waiter, generation, trimmed.clone(), &still_current)
                    .await;
                // A paused card no task waits for: a fresh command passes the idle gate below instead.
                if !(ignored && !has_waiter && carries_new_instruction(&trimmed)) {
                    return;
                }
            }
        }

        // 2. A running task is steered or stopped live; the orchestrator gates it when `gated`.
        if self.orchestrator.active_task().is_some() {
            let outcome = self.orchestrator.inject_voice_utterance(trimmed, gated).await;
            // Kind only: the injected text is a transcript.
            let kind = match &outcome {
                VoiceInjectionOutcome::Ignored => "ignored",
                VoiceInjectionOutcome::Stopped => "stopped",
                VoiceInjectionOutcome::Injected { .. } => "injected",
            };
            tracing::info!(outcome = kind, "utterance -> running task");
            if outcome == VoiceInjectionOutcome::Stopped {
                self.core.cancel_desktop();
            }
            return;
        }

        // 3. Idle: start a fresh task.
        if gated {
            let gate = self.decision2.is_speech_for_opal(&trimmed, None).await;
            tracing::info!(for_opal = gate.for_opal, via_model = gate.via_model, "speech gate");
            if !gate.for_opal || !still_current() || self.core.questions.is_open() {
                tracing::info!("utterance ignored: not for opal");
                return;
            }
        }
        // The sentence went on after a head start: the planner continues in the window already open.
        let task = match head_start.and_then(|s| s.action_desc) {
            Some(done) => format!(
                "{trimmed}\n\nSchon erledigt, während der Nutzer sprach: {done} \
                 Nutze dieses Fenster weiter und öffne es nicht noch einmal."
            ),
            None => trimmed,
        };
        self.submit_voice_task(task, &still_current).await;
    }

    /// The card a spoken sentence would answer: `(has_waiter, generation, prompt)`, the question's
    /// generation when a waiter blocks on it, else the handover card's.
    fn open_card(&self) -> Option<(bool, u64, QuestionPrompt)> {
        if let Some((generation, prompt)) = self.core.questions.current() {
            return Some((true, generation, prompt));
        }
        self.core.shown_handover().map(|(generation, prompt)| (false, generation, prompt))
    }

    async fn submit_voice_task(self: &Arc<Self>, task: String, still_current: impl Fn() -> bool) {
        let (raw_model, raw_effort) = self.core.selected_raw_model_and_effort();
        self.submit_command_if(task, raw_model, raw_effort, still_current).await;
    }

    /// Resolves a spoken sentence against the open card without any click: picks the option,
    /// answers, continues, cancels, or cancels into a brand-new task. `true` when Decision 2
    /// ignored the sentence on a card still current.
    async fn answer_card_by_voice(
        self: &Arc<Self>,
        prompt: QuestionPrompt,
        has_waiter: bool,
        generation: u64,
        trimmed: String,
        still_current: impl Fn() -> bool,
    ) -> bool {
        let (question, options) = spoken_question_context(&prompt);
        let decision = self.decision2.resolve_spoken_question(&trimmed, &question, &options).await;
        // A click, Esc or a newer card while Decision 2 was thinking wins, even one with the same text.
        let same_card = self.open_card().is_some_and(|(waiter, g, _)| (waiter, g) == (has_waiter, generation));
        // Kind only: the decision quotes the transcript.
        let kind = match &decision {
            SpokenQuestionDecision::Answer(_) => "answer",
            SpokenQuestionDecision::CancelOrNewTask(_) => "cancel_or_new_task",
            SpokenQuestionDecision::Ignore => "ignore",
        };
        tracing::info!(decision = kind, has_waiter, same_card, "utterance -> open card");
        if !same_card || !still_current() {
            return false;
        }
        let handover = matches!(prompt, QuestionPrompt::Handover { .. });
        match decision {
            SpokenQuestionDecision::Ignore => return true,
            // Settled only if the card is still the one judged: the generation check and the
            // answer or cancel are one step under the question lock.
            SpokenQuestionDecision::Answer(ans) if handover && ans == HANDOVER_CANCEL => {
                self.dismiss_card(has_waiter, generation);
            }
            SpokenQuestionDecision::Answer(ans) if has_waiter => {
                self.answer_question_if(generation, ans);
            }
            SpokenQuestionDecision::Answer(ans) if ans == HANDOVER_CONTINUE => self.resume_task_if(&still_current).await,
            // A cancel, or anything but "Weiter" on a card no task waits for.
            SpokenQuestionDecision::Answer(text) | SpokenQuestionDecision::CancelOrNewTask(text) => {
                if self.dismiss_card(has_waiter, generation) && carries_new_instruction(&text) {
                    self.submit_voice_task(text, &still_current).await;
                }
            }
        }
        false
    }

    /// Stops any active task and clears the pending question, returning to Idle. Speech begun
    /// before it never starts a task after it.
    pub async fn stop_all(&self) {
        self.drop_pending_speech();
        let mut slot = self.task_handle.lock().await;
        self.stop_active_task_internal(&mut slot).await;
        self.core.meta_lock().paused_task = None;
        self.core.hide_ui();
        self.core.apply_state(AgentState::Idle);
    }

    async fn stop_active_task_internal(&self, slot: &mut Option<tokio::task::JoinHandle<()>>) {
        self.cancel_run();
        self.orchestrator.stop();
        self.core.questions.cancel();
        if let Some(handle) = slot.as_mut()
            && tokio::time::timeout(Duration::from_millis(400), &mut *handle).await.is_err()
        {
            // Dropping a JoinHandle detaches the old run, including its UI callbacks.
            handle.abort();
            let _ = handle.await;
        }
        *slot = None;
        self.core.questions.cancel();
    }

    /// Background requests never take `desktop_turn`, `task_handle` or the foreground token: they
    /// run beside a voice task and beside each other on different targets.
    async fn handle_background(self: &Arc<Self>, req: IpcRequest) -> IpcResponse {
        let (target, lit) = match &req {
            IpcRequest::BgActBatch { target, .. } => (Some(target), true),
            IpcRequest::BgObserve { target, .. } | IpcRequest::BgReadPage { target } | IpcRequest::BgScreenshot { target } => {
                (Some(target), false)
            }
            _ => (None, true),
        };
        // The reaper must not close a visible login window the user may still be typing in.
        let browser = match &req {
            IpcRequest::BgOpen { show, .. } => !show,
            _ => target.is_some_and(|t| matches!(t, ExecTarget::Tab { .. })),
        };
        let Some(turn) = self.core.admit_background(target, lit) else {
            return IpcResponse::Error(format!("busy: another background operation runs on {target:?}"));
        };
        let desktop = &self.core.desktop;
        let error = |e: anyhow::Error| IpcResponse::Error(format!("{e:#}"));
        let resp = match req {
            IpcRequest::BgOpen { url, show } => {
                if safety::is_banking_url(&url) {
                    return IpcResponse::Blocked(BlockReason::Banking);
                }
                match desktop.bg_open(url, show).await {
                    Ok(Some(target)) => IpcResponse::Target(target),
                    Ok(None) => IpcResponse::Ok,
                    Err(e) => error(e),
                }
            }
            IpcRequest::BgObserve { target, screenshot } => match desktop.bg_observe(target.clone(), screenshot).await {
                Ok(obs) => {
                    if let Some(reason) = obs.blocked {
                        self.publish_background_question(&turn, AgentState::Blocked(reason), background_handover(reason, &target));
                    }
                    IpcResponse::Observation(obs)
                }
                Err(e) => error(e),
            },
            IpcRequest::BgActBatch { target, batch } => self.background_batch(&turn, target, batch).await,
            IpcRequest::BgReadPage { target } => desktop.bg_read_page(target).await.map_or_else(error, IpcResponse::Text),
            IpcRequest::BgScreenshot { target } => desktop.bg_screenshot(target).await.map_or_else(error, IpcResponse::Screenshot),
            _ => IpcResponse::Error("not a background request".into()),
        };
        drop(turn);
        if browser {
            self.schedule_browser_reaper();
        }
        resp
    }

    async fn background_batch(&self, turn: &BackgroundTurn<'_, D>, target: ExecTarget, batch: ActionBatch) -> IpcResponse {
        if let Some(reason) = batch.actions.iter().find_map(safety::gate_action) {
            self.publish_background_question(turn, AgentState::Blocked(reason), background_handover(reason, &target));
            return IpcResponse::Report(BatchReport {
                executed: 0,
                status: BatchStatus::Blocked(reason),
                error: None,
                observation: None,
                read_output: None,
            });
        }
        let result = self.core.desktop.bg_execute(target.clone(), batch.clone(), turn.cancel.clone()).await;
        if turn.generation != self.core.background_lock().generation {
            return IpcResponse::Error("interrupted".into());
        }
        let report = match result {
            Ok(report) => report,
            Err(e) => return IpcResponse::Error(format!("{e:#}")),
        };
        let now = now_ms();
        for action in batch.actions.iter().take(report.executed as usize) {
            self.core.write_audit_entry(&SanitizedAuditEntry::from_action(action, now));
        }
        let blocked = match report.status {
            BatchStatus::Blocked(reason) => Some(reason),
            BatchStatus::Completed | BatchStatus::Failed => report.observation.as_ref().and_then(|o| o.blocked),
            _ => None,
        };
        if let Some(reason) = blocked {
            self.publish_background_question(turn, AgentState::Blocked(reason), background_handover(reason, &target));
        } else if report.status == BatchStatus::NeedsUser {
            self.publish_background_question(turn, AgentState::WaitingUser, extract_ask_prompt(&batch, report.executed));
        }
        IpcResponse::Report(report)
    }

    /// Opens a background question as a card that never takes focus, only while the foreground is
    /// idle and no other card shows, and only if no full stop came since `turn` was admitted.
    fn publish_background_question(&self, turn: &BackgroundTurn<'_, D>, state: AgentState, prompt: QuestionPrompt) {
        // Held while publishing, so a concurrent stop cannot slip between check and card.
        let bg = self.core.background_lock();
        if bg.generation != turn.generation || self.core.status_info().state != AgentState::Idle || self.core.questions.is_open() {
            return;
        }
        self.core.apply_state(state);
        self.open_mcp_question_as(prompt, false);
    }

    /// MCP clients rarely send a Done action, so a batch that just completes leaves the run
    /// Active. Once no MCP desktop request arrived for [`MCP_IDLE`], the halo goes out on its own.
    fn schedule_mcp_idle(self: &Arc<Self>, run: u64) {
        let epoch = self.mcp_epoch.load(Ordering::SeqCst);
        let rt = Arc::downgrade(self);
        tokio::spawn(async move {
            tokio::time::sleep(MCP_IDLE).await;
            let Some(rt) = rt.upgrade() else { return };
            if rt.mcp_epoch.load(Ordering::SeqCst) != epoch {
                return;
            }
            // A running MCP operation or voice task still owns the halo.
            let Ok(_turn) = rt.desktop_turn.try_lock() else { return };
            let Ok(task) = rt.task_handle.try_lock() else { return };
            if task.as_ref().is_some_and(|t| !t.is_finished()) {
                return;
            }
            // A newer task or a stop owns the state from here.
            let Some(_current) = rt.current_run(run) else { return };
            if matches!(rt.core.status_info().state, AgentState::Active | AgentState::Paused) {
                tracing::info!("MCP client went quiet, ending its run");
                rt.core.apply_state(AgentState::Idle);
            }
        });
    }

    /// Closes the agent browser once no background operation ran for [`AGENT_BROWSER_IDLE`].
    fn schedule_browser_reaper(self: &Arc<Self>) {
        let epoch = self.core.background_lock().epoch;
        let rt = Arc::downgrade(self);
        tokio::spawn(async move {
            tokio::time::sleep(AGENT_BROWSER_IDLE).await;
            // shortcut: an op admitted between this check and the shutdown fails once; add a lease if that shows up.
            if let Some(rt) = rt.upgrade()
                && rt.core.background_idle_since(epoch)
            {
                tracing::info!("agent browser idle, closing it");
                rt.core.desktop.bg_shutdown().await;
            }
        });
    }

    /// Kicks off a non-blocking background download of the Parakeet INT8 model + sherpa-onnx runtime
    /// on first voice trigger if not yet present on disk. Never crashes or nags.
    pub fn ensure_parakeet_background(&self) {
        let Some(models) = self.model_manager.clone() else {
            return;
        };
        if models.status() == ModelStatus::Ready {
            return;
        }
        if self
            .downloading_parakeet
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        let flag = self.downloading_parakeet.clone();
        let voice = self.voice.clone();
        let ui = self.core.ui.clone();
        // Tray callbacks can run outside Tokio's thread-local context.
        tauri::async_runtime::spawn(async move {
            tracing::info!("Parakeet model missing; starting silent background download");
            let res = models
                .download_model_and_runtime(|p| {
                    if p.extracting || p.downloaded % (50 << 20) < (1 << 20) {
                        tracing::info!(
                            item = p.item,
                            downloaded = p.downloaded,
                            total = ?p.total,
                            extracting = p.extracting,
                            "Parakeet download progress"
                        );
                    }
                })
                .await;
            match res {
                Ok(()) => {
                    tracing::info!("Parakeet model ready");
                    let _ = voice.refresh_status();
                    ui.emit_voice_status(voice.status());
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Parakeet background download failed");
                }
            }
            flag.store(false, Ordering::SeqCst);
        });
    }
}

/// Named-pipe daemon handler allowing T3 Code (`opal-mcp.exe`) to share the exact same
/// desktop worker, `Halo`, `PrismCursor`, `Ripple`, and floating question cards.
pub struct OpalDaemonHandler<
    D: DesktopBackend = DesktopWorker,
    B: BrainPlanner = CliBrainRunner,
    T: Transcriber = ParakeetEngine,
> {
    runtime: Arc<AppRuntime<D, B, T>>,
}

impl<D, B, T> OpalDaemonHandler<D, B, T>
where
    D: DesktopBackend,
    B: BrainPlanner + 'static,
    T: Transcriber + 'static,
{
    pub fn new(runtime: Arc<AppRuntime<D, B, T>>) -> Self {
        Self { runtime }
    }
}

impl<D, B, T> DaemonHandler for OpalDaemonHandler<D, B, T>
where
    D: DesktopBackend,
    B: BrainPlanner + 'static,
    T: Transcriber + 'static,
{
    async fn handle(&self, req: IpcRequest) -> IpcResponse {
        if matches!(req, IpcRequest::Status) {
            return self.dispatch(req).await;
        }
        self.runtime.mcp_epoch.fetch_add(1, Ordering::SeqCst);
        let run = self.runtime.active_run_id.load(Ordering::SeqCst);
        let response = self.dispatch(req).await;
        self.runtime.schedule_mcp_idle(run);
        response
    }
}

impl<D, B, T> OpalDaemonHandler<D, B, T>
where
    D: DesktopBackend,
    B: BrainPlanner + 'static,
    T: Transcriber + 'static,
{
    async fn dispatch(&self, req: IpcRequest) -> IpcResponse {
        let run = self.runtime.active_run_id.load(Ordering::SeqCst);
        let owns_desktop = req.takes_task_lock() || matches!(req, IpcRequest::AskUser(_) | IpcRequest::WaitAnswer { .. });
        if req.takes_task_lock() && self.runtime.core.questions.is_open() {
            return IpcResponse::Error("waiting for user".into());
        }
        // Held for the whole operation, so no task or head start starts under it. `opal_stop`
        // and `Escape` never wait for it: they cancel the operation and the run generation.
        let _turn = if req.takes_task_lock() || matches!(req, IpcRequest::AskUser(_)) {
            let Ok(turn) = self.runtime.desktop_turn.try_lock() else {
                return IpcResponse::Error("busy".into());
            };
            Some(turn)
        } else {
            None
        };
        if owns_desktop {
            let Ok(slot) = self.runtime.task_handle.try_lock() else {
                return IpcResponse::Error("busy".into());
            };
            if slot.as_ref().is_some_and(|task| !task.is_finished()) {
                return IpcResponse::Error("busy".into());
            }
        }
        let interrupted = || IpcResponse::Error("interrupted".into());
        match req {
            IpcRequest::Observe { screenshot } => {
                match self.runtime.core.desktop.observe(screenshot).await {
                    Ok(obs) => {
                        if let Some(reason) = obs.blocked {
                            self.runtime.publish_observed_block(run, reason);
                        }
                        IpcResponse::Observation(obs)
                    }
                    Err(e) => IpcResponse::Error(format!("{e:#}")),
                }
            }
            IpcRequest::ActBatch(batch) => {
                if let Some(reason) = batch.actions.iter().find_map(safety::gate_action) {
                    if let Some(_current) = self.runtime.current_run(run) {
                        self.runtime.core.apply_state(AgentState::Blocked(reason));
                        self.runtime.open_mcp_question(handover_for_block(reason));
                    }
                    return IpcResponse::Report(BatchReport {
                        executed: 0,
                        status: BatchStatus::Blocked(reason),
                        error: None,
                        observation: None,
                        read_output: None,
                    });
                }

                let Some(cancel) = self.runtime.admit_desktop_op(run) else {
                    return interrupted();
                };
                let result = self.runtime.core.desktop.execute_batch(batch.clone(), None, cancel).await;
                // A stop or replacement while the worker was busy owns all subsequent UI state.
                let Some(_current) = self.runtime.current_run(run) else {
                    return interrupted();
                };
                match result {
                    Ok(report) => {
                        let now = now_ms();
                        for action in batch.actions.iter().take(report.executed as usize) {
                            let entry = SanitizedAuditEntry::from_action(action, now);
                            self.runtime.core.write_audit_entry(&entry);
                        }

                        match report.status {
                            BatchStatus::Done => {
                                self.runtime.core.apply_state(AgentState::Idle);
                            }
                            BatchStatus::Interrupted => {
                                self.runtime.core.apply_state(AgentState::Paused);
                            }
                            BatchStatus::Blocked(reason) => {
                                self.runtime.core.apply_state(AgentState::Blocked(reason));
                                self.runtime.open_mcp_question(handover_for_block(reason));
                            }
                            BatchStatus::NeedsUser => {
                                let prompt = extract_ask_prompt(&batch, report.executed);
                                self.runtime.core.apply_state(AgentState::WaitingUser);
                                self.runtime.open_mcp_question(prompt);
                            }
                            BatchStatus::Completed | BatchStatus::Failed => {
                                if let Some(reason) =
                                    report.observation.as_ref().and_then(|o| o.blocked)
                                {
                                    self.runtime.core.apply_state(AgentState::Blocked(reason));
                                    self.runtime.open_mcp_question(handover_for_block(reason));
                                } else if report.status == BatchStatus::Failed {
                                    self.runtime.core.apply_state(AgentState::Idle);
                                }
                            }
                        }
                        IpcResponse::Report(report)
                    }
                    Err(e) => {
                        self.runtime.core.apply_state(AgentState::Idle);
                        IpcResponse::Error(format!("{e:#}"))
                    }
                }
            }
            IpcRequest::Screenshot => match self.runtime.core.desktop.screenshot().await {
                Ok(shot) => IpcResponse::Screenshot(shot),
                Err(e) => IpcResponse::Error(format!("{e:#}")),
            },
            IpcRequest::Open { target } => {
                // Rose halo and PrismCursor while T3 Code drives the desktop, like opal_act_batch.
                let Some(cancel) = self.runtime.admit_desktop_op(run) else {
                    return interrupted();
                };
                let result = self.runtime.core.desktop.open(target, cancel).await;
                let Some(_current) = self.runtime.current_run(run) else {
                    return interrupted();
                };
                match result {
                    Ok(OpenResult::Ok) => {
                        self.runtime.core.apply_state(AgentState::Idle);
                        IpcResponse::Ok
                    }
                    Ok(OpenResult::Blocked(reason)) => {
                        self.runtime.core.apply_state(AgentState::Blocked(reason));
                        self.runtime.open_mcp_question(handover_for_block(reason));
                        IpcResponse::Blocked(reason)
                    }
                    Err(e) => {
                        self.runtime.core.apply_state(AgentState::Idle);
                        IpcResponse::Error(format!("{e:#}"))
                    }
                }
            }
            IpcRequest::ListWindows => match self.runtime.core.desktop.list_windows().await {
                Ok(windows) => IpcResponse::Windows(windows),
                Err(e) => IpcResponse::Error(format!("{e:#}")),
            },
            IpcRequest::FocusWindow { query } => {
                let Some(cancel) = self.runtime.admit_desktop_op(run) else {
                    return interrupted();
                };
                let result = self.runtime.core.desktop.focus_window(query, cancel).await;
                let Some(_current) = self.runtime.current_run(run) else {
                    return interrupted();
                };
                self.runtime.core.apply_state(AgentState::Idle);
                match result {
                    Ok(()) => IpcResponse::Ok,
                    Err(e) => IpcResponse::Error(format!("{e:#}")),
                }
            }
            IpcRequest::ReadPage => match self.runtime.core.desktop.read_page().await {
                Ok(text) => IpcResponse::Text(text),
                Err(e) => IpcResponse::Error(format!("{e:#}")),
            },
            IpcRequest::ReadClipboard => match self.runtime.core.desktop.read_clipboard().await {
                Ok(text) => IpcResponse::Text(text),
                Err(e) => IpcResponse::Error(format!("{e:#}")),
            },
            IpcRequest::ReadFile { path } => match self.runtime.core.desktop.read_file(path).await {
                Ok(text) => IpcResponse::Text(text),
                Err(e) => IpcResponse::Error(format!("{e:#}")),
            },
            IpcRequest::AskUser(prompt) => {
                let Some(_current) = self.runtime.current_run(run) else {
                    return interrupted();
                };
                self.runtime.core.apply_state(AgentState::WaitingUser);
                self.runtime.open_mcp_question(prompt);
                IpcResponse::Ok
            }
            IpcRequest::WaitAnswer { timeout_ms } => {
                let questions = &self.runtime.core.questions;
                let generation = questions.generation();
                // The answer handler already hid its own card. A later poll must not hide a new one.
                match questions.wait_timeout(Duration::from_millis(timeout_ms)).await {
                    None => IpcResponse::Answer(None),
                    Some(answer) => {
                        self.runtime.settle_mcp_question(generation);
                        match answer {
                            Some(answer) => IpcResponse::Answer(Some(answer)),
                            None => IpcResponse::Error(opal_mcp::ANSWER_CANCELLED.into()),
                        }
                    }
                }
            }
            req @ (IpcRequest::BgOpen { .. }
            | IpcRequest::BgObserve { .. }
            | IpcRequest::BgActBatch { .. }
            | IpcRequest::BgReadPage { .. }
            | IpcRequest::BgScreenshot { .. }) => self.runtime.handle_background(req).await,
            IpcRequest::Status => IpcResponse::Status(self.runtime.core.status_info()),
            IpcRequest::Stop => {
                self.runtime.stop_background().await;
                self.runtime.stop_all().await;
                IpcResponse::Ok
            }
        }
    }
}

fn handover_for_block(reason: BlockReason) -> QuestionPrompt {
    let text = match reason {
        BlockReason::Captcha => {
            "Bitte löse die Sicherheitsprüfung auf dem Bildschirm und fahre dann fort."
        }
        BlockReason::Banking => {
            "Online Banking ist geschützt. Bitte führe diesen Schritt selbst aus und fahre dann fort."
        }
    };
    QuestionPrompt::Handover {
        reason: text.to_string(),
    }
}

/// A captcha or login in the invisible agent browser cannot be solved where it is: the agent
/// reopens the page visibly with `opal_open show:true`. Native windows are on screen already.
fn background_handover(reason: BlockReason, target: &ExecTarget) -> QuestionPrompt {
    match (reason, target) {
        (BlockReason::Captcha, ExecTarget::Tab { .. }) => QuestionPrompt::Handover {
            reason: "Der unsichtbare Browser braucht dich für eine Sicherheitsprüfung. Die Seite öffnet sich dafür sichtbar.".into(),
        },
        _ => handover_for_block(reason),
    }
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

fn prompt_context(prompt: &QuestionPrompt) -> String {
    match prompt {
        QuestionPrompt::Choice { question, .. } | QuestionPrompt::Text { question } => {
            question.clone()
        }
        QuestionPrompt::Handover { reason } => {
            if reason.is_empty() {
                "Pausiert".into()
            } else {
                reason.clone()
            }
        }
    }
}

/// The question and options a spoken answer is matched against. A handover offers its buttons.
fn spoken_question_context(prompt: &QuestionPrompt) -> (String, Vec<String>) {
    match prompt {
        QuestionPrompt::Choice { question, options } => (question.clone(), options.clone()),
        QuestionPrompt::Text { question } => (question.clone(), Vec::new()),
        QuestionPrompt::Handover { .. } => (
            prompt_context(prompt),
            vec![HANDOVER_CONTINUE.to_string(), HANDOVER_CANCEL.to_string()],
        ),
    }
}

/// Lowercase words of a transcript without punctuation, the wake word or "bitte".
fn spoken_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && !matches!(*w, "opal" | "bitte" | "please"))
        .map(str::to_string)
        .collect()
}

/// Whether a cancelling sentence also carries a new command, e.g. "Abbrechen, öffne lieber Chrome"
/// but not "Vergiss es" or "Nein, lass gut sein".
// shortcut: a word list, not a parser; misses one-word commands such as "Chrome", upgrade if users say those.
fn carries_new_instruction(text: &str) -> bool {
    const CANCEL_WORDS: &[&str] = &[
        "stopp", "stop", "halt", "abbrechen", "abbruch", "cancel", "abort", "aufhören", "aufhoeren",
        "hör", "hoer", "auf", "brich", "ab", "vergiss", "lass", "gut", "sein", "es", "das", "never",
        "mind", "nevermind", "forget", "it", "nein", "no", "nee", "danke", "thanks", "okay", "ok",
        "weiter", "pause", "mal", "doch", "lieber",
    ];
    !is_pure_stop_command(text)
        && spoken_words(text).iter().filter(|w| !CANCEL_WORDS.contains(&w.as_str())).count() >= 2
}

/// The new instruction after a leading stop, e.g. "öffne Edge" from "Stopp, öffne Edge", but
/// nothing for "Stopp das Video" or a bare "Stopp".
fn stop_then_instruction(text: &str) -> Option<String> {
    let text = text.trim();
    let (head, rest) = text
        .split_once([',', '.', '!', ';', ':'])
        .filter(|(head, _)| is_pure_stop_command(head))
        .or_else(|| text.split_once(char::is_whitespace))?;
    let rest = rest.trim().trim_start_matches([',', '.', '!', ';', ':']).trim();
    (is_pure_stop_command(head) && carries_new_instruction(rest)).then(|| rest.to_string())
}

/// Recognizes explicit voice exit commands that turn off Opal / Computer Use completely
/// (equivalent to pressing `Escape`: stops tasks, leaves Voice Mode, unloads Parakeet and app-server).
/// Requires an explicit Opal / Computer-Use / Voice-Mode target so commands like "Beende Chrome"
/// or bare "Stopp" never shut down Voice Mode by mistake.
fn is_exit_opal_voice_command(text: &str) -> bool {
    const FILLERS: &[&str] = &["bitte", "please", "mal", "jetzt", "dann", "den", "die", "das", "mach", "schalt", "schalte", "geh", "selbst", "komplett", "ganz"];
    const EXIT_VERBS: &[&str] = &[
        "stopp", "stop", "stoppe", "stoppen",
        "beende", "beenden", "ende",
        "schließ", "schließe", "schließen", "schliess", "schliesse", "schliessen",
        "aus", "ausschalten", "ausmachen", "abschalten",
        "deaktiviere", "deaktivieren", "exit", "quit", "abbrechen", "cancel", "zu",
    ];
    let raw_words: Vec<String> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();
    if raw_words.is_empty() || raw_words.len() > 6 {
        return false;
    }
    let has_computer_use = raw_words.windows(2).any(|w| w[0] == "computer" && w[1] == "use")
        || raw_words.iter().any(|w| w == "computeruse");
    let has_voice_mode = raw_words.windows(2).any(|w| w[0] == "voice" && w[1] == "mode")
        || raw_words.iter().any(|w| matches!(w.as_str(), "sprachmodus" | "voicemode"));
    let has_opal_target = raw_words.iter().any(|w| matches!(w.as_str(), "opal" | "dich"));
    if !(has_computer_use || has_voice_mode || has_opal_target) {
        return false;
    }
    let mut has_verb = false;
    for w in &raw_words {
        if matches!(w.as_str(), "opal" | "dich" | "computer" | "use" | "computeruse" | "voice" | "mode" | "voicemode" | "sprachmodus")
            || FILLERS.contains(&w.as_str())
        {
            continue;
        }
        if EXIT_VERBS.contains(&w.as_str()) {
            has_verb = true;
        } else {
            // Extra non-exit words (e.g. "Opal, beende Chrome") must NOT trigger full Opal exit.
            return false;
        }
    }
    has_verb
}

/// Recognizes direct voice requests to open the model & effort picker ("Modell wählen",
/// "Modell wechseln", "Modell ändern", "Modelle zeigen", "Choose model", "Switch model").
fn is_open_model_picker_command(text: &str) -> bool {
    const FILLERS: &[&str] = &["opal", "bitte", "please", "mal", "jetzt", "ein", "das", "die", "anderes", "neues", "ich", "möchte", "will", "kann"];
    const MODEL_WORDS: &[&str] = &["modell", "modelle", "model", "models"];
    const ACTION_WORDS: &[&str] = &[
        "wählen", "waehlen", "auswählen", "auswaehlen", "wechseln", "ändern", "aendern",
        "zeigen", "anzeigen", "öffnen", "oeffnen", "umstellen", "choose", "select", "switch", "change", "pick", "open",
    ];
    let words: Vec<String> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();
    if words.is_empty() || words.len() > 6 {
        return false;
    }
    let mut has_model = false;
    let mut has_action = false;
    for w in &words {
        if MODEL_WORDS.contains(&w.as_str()) {
            has_model = true;
        } else if ACTION_WORDS.contains(&w.as_str()) {
            has_action = true;
        } else if !FILLERS.contains(&w.as_str()) {
            return false;
        }
    }
    has_model && has_action
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use opal_brain::PlanRequest;
    use opal_core::{Glow, Rect, Screenshot, Target, UiElement, WindowInfo};
    use opal_mcp::{PipeClient, PipeServer};
    use opal_voice::MockTranscriber;
    use std::collections::VecDeque;
    use tokio::sync::mpsc::unbounded_channel;
    use tokio::sync::watch;

    struct FakeDesktop {
        observations: Mutex<VecDeque<ScreenObservation>>,
        reports: Mutex<VecDeque<BatchReport>>,
        /// Cancellation token each operation got, in order.
        tokens: Mutex<Vec<Arc<AtomicBool>>>,
        batches: Mutex<Vec<ActionBatch>>,
        /// Token and target of each background batch, in order.
        bg_tokens: Mutex<Vec<(ExecTarget, Arc<AtomicBool>)>>,
        bg_shutdowns: std::sync::atomic::AtomicUsize,
    }

    impl FakeDesktop {
        fn new(observations: Vec<ScreenObservation>, reports: Vec<BatchReport>) -> Self {
            Self {
                observations: Mutex::new(observations.into()),
                reports: Mutex::new(reports.into()),
                tokens: Mutex::new(Vec::new()),
                batches: Mutex::new(Vec::new()),
                bg_tokens: Mutex::new(Vec::new()),
                bg_shutdowns: Default::default(),
            }
        }

        fn opened(&self) -> Vec<String> {
            self.batches.lock().unwrap().iter().flat_map(|b| &b.actions).filter_map(|a| match a {
                Action::OpenTarget { target } => Some(target.clone()),
                _ => None,
            }).collect()
        }
    }

    impl DesktopBackend for FakeDesktop {
        async fn observe(&self, _screenshot: bool) -> Result<ScreenObservation> {
            Ok(self
                .observations
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| ScreenObservation {
                    seq: 1,
                    window: None,
                    url: None,
                    elements: vec![],
                    visible_text: vec![],
                    screenshot: None,
                    blocked: None,
                    scan_ms: 1,
                }))
        }

        async fn execute_batch(
            &self,
            batch: ActionBatch,
            _explicit_obs: Option<ScreenObservation>,
            cancel: Arc<AtomicBool>,
        ) -> Result<BatchReport> {
            self.tokens.lock().unwrap().push(cancel);
            self.batches.lock().unwrap().push(batch);
            Ok(self
                .reports
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(BatchReport {
                    executed: 1,
                    status: BatchStatus::Done,
                    error: None,
                    observation: None,
                    read_output: None,
                }))
        }

        async fn screenshot(&self) -> Result<Screenshot> {
            Ok(Screenshot {
                mime: "image/jpeg".into(),
                base64: "/9j/TEST".into(),
                width: 100,
                height: 60,
                scale: 1.0,
                origin_x: 0,
                origin_y: 0,
            })
        }

        async fn open(&self, target: String, cancel: Arc<AtomicBool>) -> Result<OpenResult> {
            self.tokens.lock().unwrap().push(cancel);
            if safety::is_banking_url(&target) {
                Ok(OpenResult::Blocked(BlockReason::Banking))
            } else {
                Ok(OpenResult::Ok)
            }
        }

        async fn list_windows(&self) -> Result<Vec<WindowInfo>> {
            Ok(vec![])
        }

        async fn focus_window(&self, _query: String, cancel: Arc<AtomicBool>) -> Result<()> {
            self.tokens.lock().unwrap().push(cancel);
            Ok(())
        }

        async fn read_page(&self) -> Result<String> {
            Ok("Form page".into())
        }

        async fn read_clipboard(&self) -> Result<String> {
            Ok("Clipboard".into())
        }

        async fn read_file(&self, _path: String) -> Result<String> {
            Ok("File".into())
        }

        async fn bg_open(&self, _url: String, show: bool) -> Result<Option<ExecTarget>> {
            Ok((!show).then(|| ExecTarget::Tab { tab: "T1".into() }))
        }

        async fn bg_observe(&self, target: ExecTarget, _screenshot: bool) -> Result<ScreenObservation> {
            let blocked = (target == ExecTarget::Tab { tab: "captcha".into() }).then_some(BlockReason::Captcha);
            Ok(ScreenObservation { blocked, ..self.observe(false).await? })
        }

        /// A `wait_ms` batch runs until its token flips or the wait ends, like a long real batch.
        async fn bg_execute(&self, target: ExecTarget, batch: ActionBatch, cancel: Arc<AtomicBool>) -> Result<BatchReport> {
            self.bg_tokens.lock().unwrap().push((target, cancel.clone()));
            if let Some(Action::WaitMs { ms }) = batch.actions.first() {
                let end = tokio::time::Instant::now() + Duration::from_millis(u64::from(*ms));
                while !cancel.load(Ordering::SeqCst) && tokio::time::Instant::now() < end {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
            let status = match batch.actions.last() {
                Some(Action::AskUser { .. }) => BatchStatus::NeedsUser,
                _ if cancel.load(Ordering::SeqCst) => BatchStatus::Interrupted,
                _ => BatchStatus::Completed,
            };
            Ok(BatchReport { executed: batch.actions.len() as u32, status, error: None, observation: None, read_output: None })
        }

        async fn bg_read_page(&self, _target: ExecTarget) -> Result<String> {
            Ok("Background page".into())
        }

        async fn bg_screenshot(&self, _target: ExecTarget) -> Result<Screenshot> {
            self.screenshot().await
        }

        async fn bg_shutdown(&self) {
            self.bg_shutdowns.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[derive(Default)]
    struct MockOverlay {
        glows: Mutex<Vec<Glow>>,
        cursor_shown: AtomicBool,
        ripples: Mutex<Vec<(i32, i32, Glow)>>,
    }

    impl OverlayBackend for MockOverlay {
        fn set_glow(&self, glow: Glow) {
            self.glows.lock().unwrap().push(glow);
        }

        fn show_cursor(&self, _x: i32, _y: i32) {
            self.cursor_shown.store(true, Ordering::SeqCst);
        }

        fn move_cursor(&self, _x: i32, _y: i32) {}

        fn hide_cursor(&self) {
            self.cursor_shown.store(false, Ordering::SeqCst);
        }

        fn flash_ripple(&self, x: i32, y: i32, glow: Glow) {
            self.ripples.lock().unwrap().push((x, y, glow));
        }
    }

    #[derive(Default)]
    struct MockUi {
        modes: Mutex<Vec<UiModeEvent>>,
        /// Whether the window was already visible when each `opal:ui_mode` went out.
        visible_at_emit: Mutex<Vec<bool>>,
        states: Mutex<Vec<StateEvent>>,
        voice: Mutex<Vec<VoiceStatus>>,
        visible: AtomicBool,
        last_focus: AtomicBool,
    }

    impl UiSink for MockUi {
        fn emit_ui_mode(&self, payload: UiModeEvent) {
            self.visible_at_emit.lock().unwrap().push(self.visible.load(Ordering::SeqCst));
            self.modes.lock().unwrap().push(payload);
        }

        fn emit_state(&self, payload: StateEvent) {
            self.states.lock().unwrap().push(payload);
        }

        fn emit_voice_status(&self, status: VoiceStatus) {
            self.voice.lock().unwrap().push(status);
        }

        fn show_window(&self, focus: bool) {
            self.visible.store(true, Ordering::SeqCst);
            self.last_focus.store(focus, Ordering::SeqCst);
        }

        fn hide_window(&self) {
            self.visible.store(false, Ordering::SeqCst);
        }

        fn owns_foreground(&self) -> bool {
            self.visible.load(Ordering::SeqCst) && self.last_focus.load(Ordering::SeqCst)
        }
    }

    struct StubPlanner {
        seen: Mutex<Vec<PlanRequest>>,
        plans: Mutex<VecDeque<ActionBatch>>,
        /// Keeps the next plan in flight, like a thinking model, until `release` or a stop.
        hold_first: AtomicBool,
        release: Notify,
    }

    impl StubPlanner {
        fn new(plans: Vec<ActionBatch>) -> Self {
            Self {
                seen: Mutex::new(Vec::new()),
                plans: Mutex::new(plans.into()),
                hold_first: AtomicBool::new(false),
                release: Notify::new(),
            }
        }
    }

    impl BrainPlanner for StubPlanner {
        async fn plan_batch(
            &self,
            req: &PlanRequest,
            mut cancel: watch::Receiver<bool>,
        ) -> Result<ActionBatch, opal_brain::BrainError> {
            self.seen.lock().unwrap().push(req.clone());
            if self.hold_first.swap(false, Ordering::SeqCst) {
                tokio::select! {
                    _ = self.release.notified() => {}
                    _ = cancel.wait_for(|stop| *stop) => return Err(opal_brain::BrainError::Cancelled),
                }
            }
            Ok(self.plans.lock().unwrap().pop_front().unwrap_or(ActionBatch {
                observation_seq: req.observation.seq,
                actions: vec![Action::Done {
                    summary: "Erledigt".into(),
                }],
                observe_after: false,
                memory: None,
                plan: None,
            }))
        }
    }

    type TestRuntime = AppRuntime<FakeDesktop, StubPlanner, MockTranscriber>;
    type TestRuntimeBundle = (
        Arc<TestRuntime>,
        Arc<FakeDesktop>,
        Arc<MockOverlay>,
        Arc<MockUi>,
        Arc<StubPlanner>,
    );

    fn build_test_runtime(
        observations: Vec<ScreenObservation>,
        reports: Vec<BatchReport>,
        plans: Vec<ActionBatch>,
    ) -> TestRuntimeBundle {
        let desktop = Arc::new(FakeDesktop::new(observations, reports));
        let overlays = Arc::new(MockOverlay::default());
        let ui = Arc::new(MockUi::default());
        let core = Arc::new(CoreServices::new(
            desktop.clone(),
            overlays.clone(),
            ui.clone(),
            None,
        ));
        let planner = Arc::new(StubPlanner::new(plans));
        let decision2 = Arc::new(GeminiDecision2::disabled());
        let (vtx, _vrx) = unbounded_channel();
        let voice = Arc::new(VoiceController::new_without_mic(
            Arc::new(MockTranscriber::new("Opal öffne LinkedIn")),
            vtx,
        ));
        let runtime = AppRuntime::new(core, planner.clone(), decision2, voice, None);
        (runtime, desktop, overlays, ui, planner)
    }

    #[tokio::test]
    async fn old_waiter_cannot_consume_replacement_answer() {
        let q = QuestionBroker::new();
        q.open(QuestionPrompt::Text { question: "First".into() });
        let mut old = std::pin::pin!(q.wait_timeout(Duration::from_secs(5)));
        tokio::select! {
            biased;
            _ = &mut old => panic!("question is still open"),
            _ = tokio::task::yield_now() => {}
        }
        q.open(QuestionPrompt::Text { question: "Next".into() });
        assert!(q.submit_answer("second".into()));
        assert_eq!(old.await, Some(None), "replaced, never the new answer");
        assert_eq!(q.wait_timeout(Duration::ZERO).await.flatten().as_deref(), Some("second"));
        // Nothing open: a wait reports cancelled at once, not a timeout to poll again.
        assert_eq!(q.wait_timeout(Duration::from_secs(5)).await, Some(None));
        q.open(QuestionPrompt::Text { question: "Third".into() });
        assert_eq!(q.wait_timeout(Duration::from_millis(5)).await, None, "timeout keeps it open");
        assert!(q.cancel());
        assert_eq!(q.wait_timeout(Duration::from_secs(5)).await, Some(None));
    }

    #[tokio::test]
    async fn stop_joins_an_unresponsive_task_and_esc_does_not_reopen_question() {
        let (rt, _, _, ui, _) = build_test_runtime(vec![], vec![], vec![]);
        let handle = tokio::spawn(std::future::pending::<()>());
        let observer = handle.abort_handle();
        *rt.task_handle.lock().await = Some(handle);
        rt.stop_all().await;
        assert!(observer.is_finished());

        rt.core.apply_state(AgentState::WaitingUser);
        rt.core.open_question(QuestionPrompt::Text { question: "Test".into() });
        ui.modes.lock().unwrap().clear();
        rt.core.replay_ui_mode();
        assert_eq!(ui.modes.lock().unwrap().last().unwrap().mode, UiMode::Text);
        rt.toggle_command_bar();
        assert_eq!(rt.core.current_ui_mode(), UiMode::Text);
        rt.dismiss_overlay();
        rt.core.apply_state(AgentState::Paused);
        rt.finish_task_outcome(Ok(OrchestratorOutcome::Paused));
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert!(!ui.visible.load(Ordering::SeqCst));
        rt.toggle_command_bar();
        rt.answer_question("late".into());
        assert_eq!(rt.core.current_ui_mode(), UiMode::Command);
    }

    #[tokio::test]
    async fn state_overlay_coordination_and_effort_forwarding() {
        let obs = ScreenObservation {
            seq: 1,
            window: None,
            url: Some("https://linkedin.com".into()),
            elements: vec![UiElement {
                id: 1,
                name: "Bewerben".into(),
                control_type: "Button".into(),
                rect: Rect { left: 10, top: 10, right: 90, bottom: 40 },
                value: None,
                enabled: true,
            }],
            visible_text: vec![],
            screenshot: None,
            blocked: None,
            scan_ms: 2,
        };
        let (rt, _desktop, overlays, ui, planner) = build_test_runtime(
            vec![obs],
            vec![BatchReport {
                executed: 2,
                status: BatchStatus::Done,
                error: None,
                observation: None,
                read_output: None,
            }],
            vec![ActionBatch {
                observation_seq: 1,
                actions: vec![
                    Action::Click { target: Target::Element { element: 1 } },
                    Action::Done { summary: "Fertig".into() },
                ],
                observe_after: false,
                memory: None,
                plan: None,
            }],
        );

        rt.submit_command("Bewerbung senden".into(), ModelId::GeminiNeon, EffortLevel::XHigh)
            .await;

        // Wait for spawned orchestrator task to finish.
        tokio::time::sleep(Duration::from_millis(60)).await;

        {
            let seen = planner.seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].model, ModelId::GeminiNeon);
            assert_eq!(seen[0].effort, EffortLevel::XHigh);
            assert!(seen[0].deep);
        }

        let glows = overlays.glows.lock().unwrap().clone();
        assert!(glows.contains(&Glow::Rose), "Active must set Glow::Rose: {glows:?}");
        assert_eq!(glows.last(), Some(&Glow::Off), "Idle must turn Halo Off: {glows:?}");
        assert!(!overlays.cursor_shown.load(Ordering::SeqCst));
        // The summary lingers in the reply bubble, then the pill hides.
        assert!(ui.visible.load(Ordering::SeqCst), "reply bubble shows the summary");
        tokio::time::sleep(REPLY_LINGER + Duration::from_millis(100)).await;
        assert!(!ui.visible.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn mcp_run_without_done_turns_the_halo_off_once_the_client_goes_quiet() {
        let completed = BatchReport {
            executed: 1,
            status: BatchStatus::Completed,
            error: None,
            observation: None,
            read_output: None,
        };
        let (rt, _desktop, overlays, _ui, _) = build_test_runtime(vec![], vec![completed], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        let click = ActionBatch {
            observation_seq: 1,
            actions: vec![Action::Click { target: Target::Element { element: 1 } }],
            observe_after: false,
            memory: None,
            plan: None,
        };
        handler.handle(IpcRequest::ActBatch(click)).await;
        assert_eq!(rt.core.status_info().state, AgentState::Active);

        // Any request from the client restarts the countdown.
        tokio::time::sleep(MCP_IDLE / 2).await;
        handler.handle(IpcRequest::ListWindows).await;
        tokio::time::sleep(MCP_IDLE / 2 + Duration::from_millis(30)).await;
        assert_eq!(rt.core.status_info().state, AgentState::Active);

        tokio::time::sleep(MCP_IDLE).await;
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Off));
    }

    #[tokio::test]
    async fn three_gestures_drive_voice_mode_command_bar_and_exit() {
        let (rt, _, overlays, ui, _) = build_test_runtime(vec![], vec![], vec![]);

        // Tap while Off: unmuted Always-On Voice Mode. Only the rose halo shows, no badge, no window.
        rt.voice.set_muted(true).unwrap();
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        let v = rt.voice.status();
        assert!(v.hands_free && !v.muted && v.listening, "{v:?}");
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert!(!ui.visible.load(Ordering::SeqCst));
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Rose));
        assert!(!overlays.cursor_shown.load(Ordering::SeqCst));
        assert!(ui.voice.lock().unwrap().last().unwrap().hands_free);

        // Tap while listening: pause. Nothing was running, so Opal just goes quiet and dark.
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        assert!(!rt.voice.status().hands_free);
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert!(!ui.visible.load(Ordering::SeqCst));
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Off));

        // Hold opens the focused command bar; a second hold never closes it.
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        rt.handle_hotkey(HotkeyEvent::Hold).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Command);
        assert!(ui.visible.load(Ordering::SeqCst) && ui.last_focus.load(Ordering::SeqCst));
        rt.handle_hotkey(HotkeyEvent::Hold).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Command);

        // Global Esc leaves the focused command bar to the webview, which closes an open dropdown first.
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Command);
        assert!(rt.voice.status().hands_free);
        // The webview's Esc then exits completely.
        rt.exit_opal().await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert!(!ui.visible.load(Ordering::SeqCst));
        assert!(!rt.voice.status().hands_free);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Off));

        // Esc while fully Idle does nothing at all.
        let before = (ui.modes.lock().unwrap().len(), ui.states.lock().unwrap().len(), ui.voice.lock().unwrap().len());
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        let after = (ui.modes.lock().unwrap().len(), ui.states.lock().unwrap().len(), ui.voice.lock().unwrap().len());
        assert_eq!(before, after);

        // Esc while listening exits Voice Mode.
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        assert!(!rt.voice.status().hands_free);
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert_eq!(rt.core.status_info().state, AgentState::Idle);

        // Esc on a question card cancels it and settles to Idle.
        rt.core.apply_state(AgentState::WaitingUser);
        rt.core.open_question(QuestionPrompt::Text { question: "Welche Stadt?".into() });
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        assert!(!rt.core.questions.is_open());
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert!(!ui.visible.load(Ordering::SeqCst));

        // Wispr Flow Ctrl+Win routes to the mic suppression without leaving Voice Mode.
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        rt.handle_hotkey(HotkeyEvent::ExternalDictation(true)).await;
        rt.handle_hotkey(HotkeyEvent::ExternalDictation(false)).await;
        assert!(rt.voice.status().hands_free);
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Rose));
    }

    #[tokio::test]
    async fn tap_pauses_a_running_task_and_tap_again_reactivates_voice_mode() {
        let (rt, _, overlays, ui, planner) = build_test_runtime(vec![], vec![], vec![]);
        planner.hold_first.store(true, Ordering::SeqCst);

        rt.handle_hotkey(HotkeyEvent::Tap).await;
        say(&rt, "Öffne LinkedIn").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(rt.core.status_info().state, AgentState::Active);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Rose));
        assert!(rt.voice.status().hands_free, "Voice Mode keeps listening while the task runs");

        // Tap while the task runs: stop listening and park the task in the orange Pausiert card.
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        assert!(!rt.voice.status().hands_free);
        assert_eq!(rt.core.status_info().state, AgentState::Paused);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Orange));
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        assert!(ui.visible.load(Ordering::SeqCst));
        assert!(rt.core.meta_lock().paused_task.is_some());

        // Tap again: back to listening, the rose halo replaces the card.
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        assert!(rt.voice.status().hands_free);
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert!(!ui.visible.load(Ordering::SeqCst));
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Rose));
        assert!(rt.core.meta_lock().paused_task.is_none());

        // Esc mid-task exits everything.
        planner.hold_first.store(true, Ordering::SeqCst);
        say(&rt, "Suche Jobs").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(rt.core.status_info().state, AgentState::Active);
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        assert!(!rt.voice.status().hands_free);
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Off));
        assert!(!overlays.cursor_shown.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn first_sentence_after_tap_runs_at_once_and_without_a_gemini_key_later_ones_too() {
        let (rt, _, _, ui, planner) = build_test_runtime(vec![], vec![], vec![]);
        assert!(!rt.decision2.is_available());

        // Tap: a silent 30 Hz status while waiting for the command shows no badge.
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        assert!(rt.core.meta_lock().hands_free_armed);
        rt.handle_voice_event(VoiceEvent::Status(rt.voice.status())).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert!(!ui.visible.load(Ordering::SeqCst));

        // The first sentence after the tap skips every gate.
        say(&rt, "Öffne Chrome und 2048").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(!rt.core.meta_lock().hands_free_armed);
        assert_eq!(planner.seen.lock().unwrap()[0].task, "Öffne Chrome und 2048");

        // Without a Gemini key the next command runs directly too, no "Opal" wake word needed.
        say(&rt, "Öffne LinkedIn").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(planner.seen.lock().unwrap().len(), 2);
        assert_eq!(planner.seen.lock().unwrap()[1].task, "Öffne LinkedIn");
    }

    #[tokio::test]
    async fn named_pipe_daemon_shares_question_card_and_blocks_banking() {
        let (rt, _desktop, overlays, ui, _planner) = build_test_runtime(vec![], vec![], vec![]);
        let pipe = format!(
            r"\\.\pipe\opal-app-test-{}-{}",
            std::process::id(),
            now_ms()
        );
        let server = PipeServer::bind(pipe.clone(), OpalDaemonHandler::new(rt.clone())).unwrap();
        let server_task = tokio::spawn(server.run());

        // 1. Banking URL blocked immediately with Orange halo.
        let banked = PipeClient::call(
            &pipe,
            &IpcRequest::Open {
                target: "https://banking.dkb.de/login".into(),
            },
        )
        .await
        .unwrap();
        assert_eq!(banked, IpcResponse::Blocked(BlockReason::Banking));
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Orange));

        // 2. AskUser opens sanitized card; user answers BEFORE WaitAnswer arrives -> zero race!
        let ask_res = PipeClient::call(
            &pipe,
            &IpcRequest::AskUser(QuestionPrompt::Choice {
                question: "Welcher CV (PDF) — jetzt wählen?".into(),
                options: vec!["Deutsch".into(), "Englisch".into()],
            }),
        )
        .await
        .unwrap();
        assert_eq!(ask_res, IpcResponse::Ok);
        assert!(ui.visible.load(Ordering::SeqCst));

        rt.answer_question("Englisch".into());
        assert!(!ui.visible.load(Ordering::SeqCst));

        let ans = PipeClient::call(&pipe, &IpcRequest::WaitAnswer { timeout_ms: 500 })
            .await
            .unwrap();
        assert_eq!(ans, IpcResponse::Answer(Some("Englisch".into())));

        // 3. Stop returns Ok and turns Halo Off.
        let stop = PipeClient::call(&pipe, &IpcRequest::Stop).await.unwrap();
        assert_eq!(stop, IpcResponse::Ok);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Off));

        server_task.abort();
    }

    #[tokio::test]
    async fn voice_mode_starts_and_steers_tasks_without_a_wake_word() {
        let (rt, _desktop, overlays, ui, planner) = build_test_runtime(vec![], vec![], vec![]);

        // Speech that finishes after Voice Mode was left is stale.
        say(&rt, "Öffne LinkedIn").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(planner.seen.lock().unwrap().is_empty());

        // First command in Voice Mode: executes at once, no wake word or relevance gate.
        planner.hold_first.store(true, Ordering::SeqCst);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        say(&rt, "Öffne LinkedIn").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(rt.core.status_info().state, AgentState::Active);
        assert_eq!(rt.orchestrator.active_task().as_deref(), Some("Öffne LinkedIn"));

        // A mid-run correction steers the running task live.
        say(&rt, "Öffne lieber Xing").await;
        planner.release.notify_one();
        tokio::time::sleep(Duration::from_millis(60)).await;
        {
            let seen = planner.seen.lock().unwrap();
            assert_eq!(seen.len(), 2);
            assert_eq!(seen[0].task, "Öffne LinkedIn");
            assert_eq!(seen[1].user_notes, ["USER OVERRIDE: Öffne lieber Xing"]);
        }

        // Done: back to Idle, still listening under the rose halo. Silence keeps the reply
        // bubble up until it lingers out, then no badge shows.
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert!(rt.voice.status().hands_free);
        rt.handle_voice_event(VoiceEvent::Status(rt.voice.status())).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Listening, "reply bubble survives silence");
        tokio::time::sleep(REPLY_LINGER + Duration::from_millis(100)).await;
        rt.handle_voice_event(VoiceEvent::Status(rt.voice.status())).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert!(!ui.visible.load(Ordering::SeqCst));
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Rose));

        // A bare stop word while idle starts nothing.
        say(&rt, "Stopp").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(planner.seen.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn paused_task_shows_handover_card_and_resume_restarts_with_same_effort() {
        let obs1 = ScreenObservation {
            seq: 1,
            window: None,
            url: None,
            elements: vec![],
            visible_text: vec![],
            screenshot: None,
            blocked: None,
            scan_ms: 1,
        };
        let obs2 = ScreenObservation { seq: 2, ..obs1.clone() };
        let (rt, _desktop, overlays, ui, planner) = build_test_runtime(
            vec![obs1, obs2],
            vec![
                BatchReport {
                    executed: 0,
                    status: BatchStatus::Interrupted,
                    error: None,
                    observation: None,
                    read_output: None,
                },
                BatchReport {
                    executed: 1,
                    status: BatchStatus::Done,
                    error: None,
                    observation: None,
                    read_output: None,
                },
            ],
            vec![
                ActionBatch {
                    observation_seq: 1,
                    actions: vec![Action::WaitMs { ms: 10 }],
                    observe_after: false,
                    memory: None,
                    plan: None,
                },
                ActionBatch {
                    observation_seq: 2,
                    actions: vec![Action::Done { summary: "Fertig".into() }],
                    observe_after: false,
                    memory: None,
                    plan: None,
                },
            ],
        );

        rt.submit_command("Formular ausfüllen".into(), ModelId::ClaudeOpus, EffortLevel::High)
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;

        assert_eq!(rt.core.status_info().state, AgentState::Paused);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Orange));
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        assert!(ui.visible.load(Ordering::SeqCst));

        // Clicking "Weiter" resumes the paused task with the exact same model & effort.
        rt.resume_task().await;
        tokio::time::sleep(Duration::from_millis(60)).await;

        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Off));
        let seen = planner.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1].model, ModelId::ClaudeOpus);
        assert_eq!(seen[1].effort, EffortLevel::High);
    }

    #[tokio::test]
    async fn set_model_decision2_toggle_and_dismiss_overlay_settle_to_idle() {
        let (rt, _desktop, overlays, ui, _planner) = build_test_runtime(vec![], vec![], vec![]);

        rt.set_model(ModelId::CodexAstra, EffortLevel::Medium);
        assert_eq!(
            rt.core.selected_model_and_effort(),
            (ModelId::CodexAstra, EffortLevel::Medium)
        );
        assert_eq!(
            rt.core.selected_raw_model_and_effort(),
            ("gpt-6.3-astra".to_string(), "medium".to_string())
        );
        let last_state = ui.states.lock().unwrap().last().cloned().unwrap();
        assert_eq!(last_state.model, "gpt-6.3-astra");
        assert_eq!(last_state.effort, "medium");

        rt.set_decision2_enabled(false);
        assert!(!rt.decision2.is_enabled());
        rt.set_decision2_enabled(true);
        assert!(rt.decision2.is_enabled());

        // Paused state dismissed via Esc settles cleanly back to Idle (Glow::Off, 0% CPU).
        rt.core.apply_state(AgentState::Paused);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Orange));
        rt.dismiss_overlay();
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Off));
        assert!(!ui.visible.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn mcp_observation_opens_handover_and_cannot_steal_an_internal_answer() {
        let blocked = ScreenObservation {
            seq: 1, window: None, url: None, elements: vec![], visible_text: vec![], screenshot: None,
            blocked: Some(BlockReason::Captcha), scan_ms: 0,
        };
        let (rt, _, overlays, ui, _) = build_test_runtime(vec![blocked], vec![], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        handler.handle(IpcRequest::Observe { screenshot: false }).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        assert!(ui.visible.load(Ordering::SeqCst));
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Orange));
        rt.dismiss_overlay();
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        let task = tokio::spawn(std::future::pending());
        let abort = task.abort_handle();
        *rt.task_handle.lock().await = Some(task);
        rt.core.open_question(QuestionPrompt::Text { question: "Test".into() });
        rt.answer_question("answer".into());
        assert_eq!(handler.handle(IpcRequest::WaitAnswer { timeout_ms: 1 }).await, IpcResponse::Error("busy".into()));
        assert_eq!(rt.core.questions.wait_indefinitely().await.as_deref(), Some("answer"));
        abort.abort();
    }

    #[tokio::test]
    async fn mcp_act_batch_drives_halo_and_opens_needs_user_card() {
        let (rt, _desktop, overlays, ui, _planner) = build_test_runtime(
            vec![],
            vec![
                BatchReport {
                    executed: 1,
                    status: BatchStatus::NeedsUser,
                    error: None,
                    observation: None,
                    read_output: None,
                },
                BatchReport {
                    executed: 1,
                    status: BatchStatus::Done,
                    error: None,
                    observation: None,
                    read_output: None,
                },
            ],
            vec![],
        );
        let handler = OpalDaemonHandler::new(rt.clone());

        let resp = handler
            .handle(IpcRequest::ActBatch(ActionBatch {
                observation_seq: 1,
                actions: vec![Action::AskUser {
                    prompt: QuestionPrompt::Text {
                        question: "Welches Gehalt (EUR) — grob?".into(),
                    },
                }],
                observe_after: false,
                memory: None,
                plan: None,
            }))
            .await;
        assert!(matches!(
            resp,
            IpcResponse::Report(BatchReport { status: BatchStatus::NeedsUser, .. })
        ));
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Orange));
        assert_eq!(rt.core.current_ui_mode(), UiMode::Text);
        assert!(ui.visible.load(Ordering::SeqCst));

        // Answer before WaitAnswer -> WaitAnswer receives it immediately.
        rt.answer_question("75000".into());
        let waited = handler.handle(IpcRequest::WaitAnswer { timeout_ms: 100 }).await;
        assert_eq!(waited, IpcResponse::Answer(Some("75000".into())));

        // Done batch transitions cleanly back to Idle (Glow::Off).
        let done = handler
            .handle(IpcRequest::ActBatch(ActionBatch {
                observation_seq: 2,
                actions: vec![Action::Done { summary: "Fertig".into() }],
                observe_after: false,
                memory: None,
                plan: None,
            }))
            .await;
        assert!(matches!(
            done,
            IpcResponse::Report(BatchReport { status: BatchStatus::Done, .. })
        ));
        assert_eq!(overlays.glows.lock().unwrap().last(), Some(&Glow::Off));
    }

    #[tokio::test]
    async fn dynamic_model_and_effort_propagate_across_events_tasks_and_resume() {
        let obs1 = ScreenObservation {
            seq: 1,
            window: None,
            url: None,
            elements: vec![],
            visible_text: vec![],
            screenshot: None,
            blocked: None,
            scan_ms: 1,
        };
        let obs2 = ScreenObservation { seq: 2, ..obs1.clone() };
        let (rt, _desktop, _overlays, ui, planner) = build_test_runtime(
            vec![obs1, obs2],
            vec![
                BatchReport {
                    executed: 0,
                    status: BatchStatus::Interrupted,
                    error: None,
                    observation: None,
                    read_output: None,
                },
                BatchReport {
                    executed: 1,
                    status: BatchStatus::Done,
                    error: None,
                    observation: None,
                    read_output: None,
                },
            ],
            vec![
                ActionBatch {
                    observation_seq: 1,
                    actions: vec![Action::WaitMs { ms: 10 }],
                    observe_after: false,
                    memory: None,
                    plan: None,
                },
                ActionBatch {
                    observation_seq: 2,
                    actions: vec![Action::Done { summary: "Fertig".into() }],
                    observe_after: false,
                    memory: None,
                    plan: None,
                },
            ],
        );

        // 1. set_model_raw stores exact dynamic strings and emits them in StateEvent + UiModeEvent.
        rt.set_model_raw("claude-sonnet-5-5".into(), "max".into());
        assert_eq!(
            rt.core.selected_raw_model_and_effort(),
            ("claude-sonnet-5-5".to_string(), "max".to_string())
        );
        assert_eq!(
            rt.core.selected_model_and_effort(),
            (ModelId::ClaudeOpus, EffortLevel::XHigh)
        );
        let last_state = ui.states.lock().unwrap().last().cloned().unwrap();
        assert_eq!(last_state.model, "claude-sonnet-5-5");
        assert_eq!(last_state.effort, "max");

        rt.core.show_command_bar();
        let last_mode = ui.modes.lock().unwrap().last().cloned().unwrap();
        assert_eq!(last_mode.model.as_deref(), Some("claude-sonnet-5-5"));
        assert_eq!(last_mode.effort.as_deref(), Some("max"));

        // 2. submit_command_raw propagates dynamic model/effort into PlanRequest and preserves across resume.
        rt.submit_command_raw(
            "Komplexe Recherche".into(),
            "gpt-6.3-astra".into(),
            "persistent".into(),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(60)).await;

        assert_eq!(rt.core.status_info().state, AgentState::Paused);
        {
            let seen = planner.seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].model, ModelId::CodexAstra);
            assert_eq!(seen[0].effort, EffortLevel::XHigh);
            assert_eq!(seen[0].raw_model.as_deref(), Some("gpt-6.3-astra"));
            assert_eq!(seen[0].raw_effort.as_deref(), Some("persistent"));
        }

        rt.resume_task().await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        {
            let seen = planner.seen.lock().unwrap();
            assert_eq!(seen.len(), 2);
            assert_eq!(seen[1].raw_model.as_deref(), Some("gpt-6.3-astra"));
            assert_eq!(seen[1].raw_effort.as_deref(), Some("persistent"));
        }

        // 3. Legacy enum strings and future models normalize cleanly.
        assert_eq!(
            parse_model_selection("claude_haiku"),
            (ModelId::ClaudeHaiku, "claude-haiku-5-5".to_string())
        );
        assert_eq!(
            parse_model_selection("gemini_neon"),
            (ModelId::GeminiNeon, "gemini-4-neon".to_string())
        );
        assert_eq!(
            parse_model_selection("gemini-4-carbon"),
            (ModelId::GeminiNeon, "gemini-4-carbon".to_string())
        );
        assert_eq!(
            parse_model_selection("codex_astra"),
            (ModelId::CodexAstra, "gpt-6.3-astra".to_string())
        );
        assert_eq!(
            parse_model_selection("t3_active"),
            (ModelId::T3Active, "t3_active".to_string())
        );
        assert_eq!(
            parse_effort_selection("ultra"),
            (EffortLevel::XHigh, "ultra".to_string())
        );
        assert_eq!(
            parse_effort_selection("max"),
            (EffortLevel::XHigh, "max".to_string())
        );
    }

    static NEXT_UTTERANCE: AtomicU64 = AtomicU64::new(1000);

    /// One whole sentence: speech onset, then its final transcript.
    async fn say(rt: &Arc<TestRuntime>, text: &str) {
        say_final(rt, NEXT_UTTERANCE.fetch_add(1, Ordering::SeqCst), text).await;
    }

    async fn say_final(rt: &Arc<TestRuntime>, utterance_id: u64, text: &str) {
        rt.handle_voice_event(VoiceEvent::SpeechStarted { utterance_id }).await;
        rt.handle_voice_event(VoiceEvent::Utterance { utterance_id, text: text.into(), is_hands_free: true }).await;
    }

    async fn say_partial(rt: &Arc<TestRuntime>, utterance_id: u64, text: &str) {
        rt.handle_voice_event(VoiceEvent::SpeechStarted { utterance_id }).await;
        rt.handle_voice_event(VoiceEvent::PartialUtterance { utterance_id, text: text.into() }).await;
    }

    fn last_glow(overlays: &MockOverlay) -> Glow {
        *overlays.glows.lock().unwrap().last().unwrap()
    }

    fn report(status: BatchStatus) -> BatchReport {
        BatchReport { executed: 1, status, error: None, observation: None, read_output: None }
    }

    fn plan(action: Action) -> ActionBatch {
        ActionBatch { observation_seq: 1, actions: vec![action], observe_after: false, memory: None, plan: None }
    }

    #[tokio::test]
    async fn halo_stays_rose_whenever_voice_mode_or_t3_code_is_on() {
        for (state, voice, glow) in [
            (AgentState::Idle, false, Glow::Off),
            (AgentState::Idle, true, Glow::Rose),
            (AgentState::Active, false, Glow::Rose),
            (AgentState::Active, true, Glow::Rose),
            (AgentState::Paused, true, Glow::Orange),
            (AgentState::WaitingUser, true, Glow::Orange),
            (AgentState::Blocked(BlockReason::Captcha), true, Glow::Orange),
        ] {
            assert_eq!(halo_glow(state, voice, false), glow, "{state:?} voice={voice}");
        }

        let (rt, _, overlays, ui, _) = build_test_runtime(vec![], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        assert_eq!(last_glow(&overlays), Glow::Rose);
        assert!(!overlays.cursor_shown.load(Ordering::SeqCst), "PrismCursor only while Opal acts");
        // A paused card turns orange; closing it returns to the listening rose.
        rt.core.apply_state(AgentState::Paused);
        assert_eq!(last_glow(&overlays), Glow::Orange);
        rt.dismiss_overlay();
        assert_eq!(last_glow(&overlays), Glow::Rose);

        // T3 Code's opal_open and opal_focus_window run Active and settle back to the rose halo.
        let handler = OpalDaemonHandler::new(rt.clone());
        let (glows_before, states_before) = (overlays.glows.lock().unwrap().len(), ui.states.lock().unwrap().len());
        assert_eq!(handler.handle(IpcRequest::Open { target: "chrome".into() }).await, IpcResponse::Ok);
        assert_eq!(handler.handle(IpcRequest::FocusWindow { query: "Chrome".into() }).await, IpcResponse::Ok);
        assert!(overlays.glows.lock().unwrap()[glows_before..].iter().all(|g| *g == Glow::Rose));
        let states: Vec<AgentState> = ui.states.lock().unwrap()[states_before..].iter().map(|s| s.state).collect();
        assert_eq!(states, [AgentState::Active, AgentState::Idle, AgentState::Active, AgentState::Idle]);

        // Esc turns Opal off: dark halo, lit only while T3 Code works.
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        assert_eq!(last_glow(&overlays), Glow::Off);
        handler.handle(IpcRequest::Open { target: "chrome".into() }).await;
        let glows = overlays.glows.lock().unwrap();
        assert_eq!(glows[glows.len() - 2..], [Glow::Rose, Glow::Off]);
    }

    #[tokio::test]
    async fn listening_badge_shows_only_while_the_user_speaks() {
        let (rt, _, _, ui, _) = build_test_runtime(vec![], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        let silent = rt.voice.status();
        let status = |speaking, transcribing, muted| {
            VoiceEvent::Status(VoiceStatus { speaking, transcribing, muted, ..silent.clone() })
        };
        let mode = || rt.core.current_ui_mode();

        rt.handle_voice_event(status(false, false, false)).await;
        assert_eq!(mode(), UiMode::Hidden);
        assert!(!ui.visible.load(Ordering::SeqCst));
        rt.handle_voice_event(status(true, false, false)).await;
        assert_eq!(mode(), UiMode::Listening);
        assert!(ui.visible.load(Ordering::SeqCst) && !ui.last_focus.load(Ordering::SeqCst));
        rt.handle_voice_event(status(false, true, false)).await;
        assert_eq!(mode(), UiMode::Listening, "stays while Parakeet transcribes");
        rt.handle_voice_event(status(false, false, false)).await;
        assert_eq!(mode(), UiMode::Hidden);
        assert!(!ui.visible.load(Ordering::SeqCst));

        // Speech never covers an open card, and muted speech shows nothing.
        rt.core.open_question(QuestionPrompt::Text { question: "Welche Stadt?".into() });
        rt.handle_voice_event(status(true, false, false)).await;
        rt.handle_voice_event(status(false, false, false)).await;
        assert_eq!(mode(), UiMode::Text);
        rt.dismiss_overlay();
        rt.handle_voice_event(status(true, false, true)).await;
        assert_eq!(mode(), UiMode::Hidden);
    }

    #[tokio::test]
    async fn voice_answers_a_choice_card_and_cancels_into_a_new_task_hands_free() {
        let ask = plan(Action::AskUser {
            prompt: QuestionPrompt::Choice {
                question: "Welcher Standort?".into(),
                options: vec!["München".into(), "Frankfurt".into()],
            },
        });
        let (rt, _, overlays, _, planner) = build_test_runtime(
            vec![],
            vec![report(BatchStatus::NeedsUser), report(BatchStatus::Done), report(BatchStatus::NeedsUser)],
            vec![ask.clone(), plan(Action::Done { summary: "Fertig".into() }), ask],
        );
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        say(&rt, "Bewirb dich auf die Stelle").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Choice);
        assert_eq!(last_glow(&overlays), Glow::Orange);
        let v = rt.voice.status();
        assert!(v.hands_free && !v.muted, "a card never pauses Voice Mode");

        // Spoken, never clicked: the matched option reaches the internal orchestrator.
        say(&rt, "Nimm München bitte").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(planner.seen.lock().unwrap()[1].user_notes.contains(&"USER ANSWER: München".to_string()));
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(last_glow(&overlays), Glow::Rose);

        // A cancel that carries a new command closes the card and starts that command.
        say(&rt, "Bewirb dich nochmal").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Choice);
        say(&rt, "Abbrechen, öffne lieber LinkedIn").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(!rt.core.questions.is_open());
        assert_eq!(planner.seen.lock().unwrap().last().unwrap().task, "Abbrechen, öffne lieber LinkedIn");
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert!(rt.voice.status().hands_free);
    }

    #[tokio::test]
    async fn voice_continues_or_cancels_handover_cards_with_and_without_a_waiter() {
        let captcha = ScreenObservation {
            seq: 1, window: None, url: None, elements: vec![], visible_text: vec![], screenshot: None,
            blocked: Some(BlockReason::Captcha), scan_ms: 0,
        };
        let clear = ScreenObservation { blocked: None, ..captcha.clone() };

        // Captcha handover from a running task: "mach weiter" resumes it.
        let (rt, _, overlays, _, planner) = build_test_runtime(vec![captcha.clone(), clear], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        say(&rt, "Melde dich an").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        assert_eq!(last_glow(&overlays), Glow::Orange);
        say(&rt, "Erledigt, mach weiter").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(planner.seen.lock().unwrap()[0].user_notes.contains(&"USER HANDOVER: Weiter".to_string()));
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(last_glow(&overlays), Glow::Rose);

        // A paused card no task waits for: "weiter" resumes, a new sentence starts that task instead.
        rt.core.meta_lock().paused_task = Some(PausedTask {
            task: "Formular ausfüllen".into(),
            raw_model: "claude-opus-5-5".into(),
            raw_effort: "high".into(),
        });
        rt.core.apply_state(AgentState::Paused);
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        assert!(!rt.core.questions.is_open());
        say(&rt, "weiter").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        {
            let seen = planner.seen.lock().unwrap();
            assert_eq!(seen.last().unwrap().task, "Formular ausfüllen");
            assert_eq!(seen.last().unwrap().effort, EffortLevel::High);
        }
        rt.core.apply_state(AgentState::Paused);
        say(&rt, "Öffne Xing").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(planner.seen.lock().unwrap().last().unwrap().task, "Öffne Xing");

        // "Abbrechen" on a captcha card ends the task and keeps listening under the rose halo.
        let (rt, _, overlays, _, planner) = build_test_runtime(vec![captcha], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        say(&rt, "Melde dich an").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        say(&rt, "Abbrechen").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(!rt.core.questions.is_open());
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(last_glow(&overlays), Glow::Rose);
        assert!(planner.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn t3_code_question_gets_a_spoken_answer_hands_free() {
        let (rt, _, _, ui, _) = build_test_runtime(vec![], vec![], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        let ask = IpcRequest::AskUser(QuestionPrompt::Choice {
            question: "Welchen Lebenslauf?".into(),
            options: vec!["Deutsch".into(), "Englisch".into()],
        });
        assert_eq!(handler.handle(ask).await, IpcResponse::Ok);
        assert!(ui.visible.load(Ordering::SeqCst));
        assert!(rt.voice.status().hands_free);

        say(&rt, "Den englischen bitte").await;
        let answer = handler.handle(IpcRequest::WaitAnswer { timeout_ms: 500 }).await;
        assert_eq!(answer, IpcResponse::Answer(Some("Englisch".into())));
        assert!(!ui.visible.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn partial_transcript_opens_chrome_before_the_sentence_ends() {
        let (rt, desktop, overlays, ui, planner) = build_test_runtime(vec![], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;

        // Still talking: Chrome opens at once under the rose halo and PrismCursor, once per utterance.
        say_partial(&rt, 1, "Öffne Chrome und dann").await;
        assert_eq!(desktop.opened(), ["chrome.exe"]);
        let states: Vec<AgentState> = ui.states.lock().unwrap().iter().map(|s| s.state).collect();
        assert!(states.ends_with(&[AgentState::Active, AgentState::Idle]), "{states:?}");
        assert_eq!(last_glow(&overlays), Glow::Rose);
        assert!(!overlays.cursor_shown.load(Ordering::SeqCst));
        say_partial(&rt, 1, "Öffne Chrome und dann das Spiel 2048").await;
        assert_eq!(desktop.opened().len(), 1);
        assert!(planner.seen.lock().unwrap().is_empty(), "the planner waits for the whole sentence");

        // The sentence goes on: the planner continues in the Chrome window already open.
        say_final(&rt, 1, "Öffne Chrome und dann das Spiel 2048 und mach Vollbild").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        {
            let seen = planner.seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert!(seen[0].task.starts_with("Öffne Chrome und dann das Spiel 2048 und mach Vollbild\n"));
            assert!(seen[0].task.contains("Chrome geöffnet."), "{}", seen[0].task);
        }
        assert_eq!(desktop.opened().len(), 1);

        // "Öffne Chrome." alone was already done mid-speech: no repeat, no planner.
        say_partial(&rt, 2, "Öffne Chrome").await;
        say_final(&rt, 2, "Öffne Chrome.").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(desktop.opened().len(), 2);
        assert_eq!(planner.seen.lock().unwrap().len(), 1);
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(last_glow(&overlays), Glow::Rose);

        // Closing, deleting or hedged commands never run mid-speech.
        let before = desktop.batches.lock().unwrap().len();
        for (id, text) in [(3, "Schließ den Tab und"), (4, "Öffne Chrome nicht"), (5, "Lösche die Datei und")] {
            say_partial(&rt, id, text).await;
        }
        assert_eq!(desktop.batches.lock().unwrap().len(), before);
    }

    #[tokio::test]
    async fn partial_stopp_halts_a_running_task_mid_speech() {
        let (rt, desktop, _, _, planner) = build_test_runtime(vec![], vec![], vec![]);
        planner.hold_first.store(true, Ordering::SeqCst);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        say(&rt, "Suche Jobs auf LinkedIn").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(rt.core.status_info().state, AgentState::Active);

        say_partial(&rt, 7, "Stopp").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(rt.core.op_cancel_lock().load(Ordering::SeqCst), "the run's desktop token is flipped");
        assert!(desktop.tokens.lock().unwrap().is_empty());
        assert!(rt.orchestrator.active_task().is_none());
        assert_eq!(rt.core.status_info().state, AgentState::Paused);
        assert_eq!(planner.seen.lock().unwrap().len(), 1);

        // The final "Stopp." was already handled: the paused card stays, Voice Mode keeps listening.
        say_final(&rt, 7, "Stopp.").await;
        assert_eq!(rt.core.status_info().state, AgentState::Paused);
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        assert!(rt.voice.status().hands_free);
    }

    #[tokio::test]
    async fn window_shows_before_its_mode_replays_state_and_esc_respects_focus() {
        let (rt, _, _, ui, _) = build_test_runtime(vec![], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Hold).await;
        assert_eq!(ui.visible_at_emit.lock().unwrap().last(), Some(&true), "shown before opal:ui_mode");

        let states = ui.states.lock().unwrap().len();
        rt.core.replay_state();
        assert_eq!(ui.states.lock().unwrap().len(), states + 1);

        // Focused command bar: the webview handles Esc. Unfocused, the global Esc exits.
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Command);
        ui.last_focus.store(false, Ordering::SeqCst);
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
    }

    #[tokio::test]
    async fn hidden_window_gets_discrete_voice_changes_and_stale_status_is_dropped() {
        let (rt, _, overlays, ui, _) = build_test_runtime(vec![], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        let silent = rt.voice.status();
        let sent = || ui.voice.lock().unwrap().len();

        let before = sent();
        for rms in [0.1, 0.2, 0.3] {
            rt.handle_voice_event(VoiceEvent::Status(VoiceStatus { rms, ..silent.clone() })).await;
        }
        assert!(sent() <= before + 1, "30 Hz bars never wake a hidden webview");
        let speaking = VoiceStatus { speaking: true, ..silent.clone() };
        let before = sent();
        rt.handle_voice_event(VoiceEvent::Status(speaking.clone())).await;
        rt.handle_voice_event(VoiceEvent::Status(VoiceStatus { rms: 0.4, ..speaking.clone() })).await;
        assert_eq!(sent(), before + 2, "the visible badge animates every frame");
        assert_eq!(rt.core.current_ui_mode(), UiMode::Listening);

        // A speaking status queued before Esc never relights the badge or the rose halo.
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        rt.handle_voice_event(VoiceEvent::Status(speaking)).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        assert_eq!(last_glow(&overlays), Glow::Off);
    }

    #[tokio::test]
    async fn card_popping_up_mid_sentence_never_takes_that_sentence() {
        let (rt, _, _, _, _) = build_test_runtime(vec![], vec![], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        rt.handle_voice_event(VoiceEvent::SpeechStarted { utterance_id: 50 }).await;
        let ask = IpcRequest::AskUser(QuestionPrompt::Choice {
            question: "Welchen Lebenslauf?".into(),
            options: vec!["Deutsch".into(), "Englisch".into()],
        });
        assert_eq!(handler.handle(ask).await, IpcResponse::Ok);
        let late = VoiceEvent::Utterance { utterance_id: 50, text: "Englisch".into(), is_hands_free: true };
        rt.handle_voice_event(late).await;
        assert!(rt.core.questions.is_open(), "speech began before the card");

        say(&rt, "Den englischen bitte").await;
        let answer = handler.handle(IpcRequest::WaitAnswer { timeout_ms: 500 }).await;
        assert_eq!(answer, IpcResponse::Answer(Some("Englisch".into())));
    }

    #[tokio::test]
    async fn discarded_or_muted_partials_never_act_and_the_badge_survives_a_head_start() {
        let (rt, desktop, _, _, _) = build_test_runtime(vec![], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        rt.handle_voice_event(VoiceEvent::SpeechStarted { utterance_id: 60 }).await;
        rt.handle_voice_event(VoiceEvent::UtteranceDiscarded { utterance_id: 60 }).await;
        rt.handle_voice_event(VoiceEvent::PartialUtterance { utterance_id: 60, text: "Öffne Chrome und dann".into() })
            .await;
        assert!(desktop.opened().is_empty());
        rt.toggle_mute();
        say_partial(&rt, 61, "Öffne Chrome und dann").await;
        assert!(desktop.opened().is_empty());
        rt.toggle_mute();

        // Still speaking over a head start: the click-through badge stays up, no flicker.
        let speaking = VoiceStatus { speaking: true, ..rt.voice.status() };
        rt.handle_voice_event(VoiceEvent::Status(speaking)).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Listening);
        say_partial(&rt, 62, "Öffne Chrome und dann").await;
        assert_eq!(desktop.opened(), ["chrome.exe"]);
        assert_eq!(rt.core.current_ui_mode(), UiMode::Listening);
    }

    #[tokio::test]
    async fn partial_stopp_closes_an_open_card_and_settles_the_halo() {
        let (rt, _, overlays, ui, _) = build_test_runtime(vec![], vec![], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        let ask = IpcRequest::AskUser(QuestionPrompt::Text { question: "Welche Stadt?".into() });
        assert_eq!(handler.handle(ask).await, IpcResponse::Ok);
        assert_eq!(last_glow(&overlays), Glow::Orange);

        say_partial(&rt, 70, "Stopp").await;
        assert!(!rt.core.questions.is_open());
        assert!(!ui.visible.load(Ordering::SeqCst));
        assert_eq!(last_glow(&overlays), Glow::Rose);
        let waited = handler.handle(IpcRequest::WaitAnswer { timeout_ms: 500 }).await;
        assert_eq!(waited, IpcResponse::Error(opal_mcp::ANSWER_CANCELLED.into()));
    }

    #[tokio::test]
    async fn stop_then_a_new_instruction_starts_it_after_the_old_run_ends() {
        assert_eq!(stop_then_instruction("Stopp, öffne Edge").as_deref(), Some("öffne Edge"));
        assert_eq!(stop_then_instruction("Halt öffne lieber Edge").as_deref(), Some("öffne lieber Edge"));
        assert_eq!(stop_then_instruction("Stopp das Video"), None);
        assert_eq!(stop_then_instruction("Stopp."), None);
        assert_eq!(stop_then_instruction("Öffne Edge"), None);

        // Said in one go while a task runs.
        let (rt, _, _, _, planner) = build_test_runtime(vec![], vec![], vec![]);
        planner.hold_first.store(true, Ordering::SeqCst);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        say(&rt, "Suche Jobs auf LinkedIn").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        say(&rt, "Stopp, öffne Edge").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(planner.seen.lock().unwrap().last().unwrap().task, "öffne Edge");

        // "Stopp" already stopped mid-speech and left the paused card: the rest still runs.
        let (rt, _, _, _, planner) = build_test_runtime(vec![], vec![], vec![]);
        planner.hold_first.store(true, Ordering::SeqCst);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        say(&rt, "Suche Jobs auf LinkedIn").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        say_partial(&rt, 80, "Stopp").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        say_final(&rt, 80, "Stopp, öffne Edge").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(planner.seen.lock().unwrap().last().unwrap().task, "öffne Edge");
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
    }

    #[tokio::test]
    async fn mcp_questions_settle_the_halo_and_one_owner_drives_the_desktop() {
        let (rt, _, overlays, _, _) = build_test_runtime(vec![], vec![], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        let ask = || IpcRequest::AskUser(QuestionPrompt::Text { question: "Gehalt?".into() });

        // Answered while Opal is off: dark again, not stuck orange.
        handler.handle(ask()).await;
        assert_eq!(last_glow(&overlays), Glow::Orange);
        rt.answer_question("75000".into());
        assert_eq!(last_glow(&overlays), Glow::Off);
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(handler.handle(IpcRequest::WaitAnswer { timeout_ms: 100 }).await, IpcResponse::Answer(Some("75000".into())));

        // In Voice Mode: back to the listening rose. A timeout is not a cancel.
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        handler.handle(ask()).await;
        assert_eq!(handler.handle(IpcRequest::WaitAnswer { timeout_ms: 5 }).await, IpcResponse::Answer(None));
        rt.dismiss_overlay();
        assert_eq!(last_glow(&overlays), Glow::Rose);
        assert_eq!(
            handler.handle(IpcRequest::WaitAnswer { timeout_ms: 100 }).await,
            IpcResponse::Error(opal_mcp::ANSWER_CANCELLED.into())
        );

        // Someone else owns the desktop: MCP desktop operations are refused, opal_stop never waits.
        let turn = rt.desktop_turn.clone().lock_owned().await;
        assert_eq!(handler.handle(IpcRequest::Open { target: "chrome".into() }).await, IpcResponse::Error("busy".into()));
        assert_eq!(handler.handle(ask()).await, IpcResponse::Error("busy".into()));
        assert_eq!(handler.handle(IpcRequest::Stop).await, IpcResponse::Ok);
        drop(turn);
        assert_eq!(handler.handle(IpcRequest::Open { target: "chrome".into() }).await, IpcResponse::Ok);
    }

    #[tokio::test]
    async fn each_desktop_operation_gets_its_own_token_that_every_stop_flips() {
        let (rt, desktop, _, _, _) = build_test_runtime(vec![], vec![], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        assert_eq!(handler.handle(IpcRequest::Open { target: "chrome".into() }).await, IpcResponse::Ok);
        assert_eq!(handler.handle(IpcRequest::FocusWindow { query: "Chrome".into() }).await, IpcResponse::Ok);
        {
            let tokens = desktop.tokens.lock().unwrap();
            assert_eq!(tokens.len(), 2);
            assert!(!Arc::ptr_eq(&tokens[0], &tokens[1]), "a fresh token per operation");
        }

        // opal_stop lands after an operation read its run generation: it is never admitted.
        let run = rt.active_run_id.load(Ordering::SeqCst);
        let token = rt.admit_desktop_op(run).unwrap();
        assert_eq!(rt.core.status_info().state, AgentState::Active);
        assert_eq!(handler.handle(IpcRequest::Stop).await, IpcResponse::Ok);
        assert!(token.load(Ordering::SeqCst), "the admitted operation's own token is flipped");
        assert!(rt.admit_desktop_op(run).is_none(), "a stale generation never starts");
        assert!(rt.current_run(run).is_none(), "nor publishes its UI");
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        // A later admission never revives the stopped token.
        let fresh = rt.admit_desktop_op(rt.active_run_id.load(Ordering::SeqCst)).unwrap();
        assert!(token.load(Ordering::SeqCst) && !fresh.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn speech_begun_before_a_stop_or_a_mute_never_starts_a_task() {
        let (rt, desktop, _, _, planner) = build_test_runtime(vec![], vec![], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        let final_of = |utterance_id| VoiceEvent::Utterance { utterance_id, text: "Öffne LinkedIn".into(), is_hands_free: true };

        // Begun before opal_stop, finished after it.
        rt.handle_voice_event(VoiceEvent::SpeechStarted { utterance_id: 90 }).await;
        assert_eq!(handler.handle(IpcRequest::Stop).await, IpcResponse::Ok);
        rt.handle_voice_event(final_of(90)).await;
        // Begun before a mute and unmute.
        rt.handle_voice_event(VoiceEvent::SpeechStarted { utterance_id: 91 }).await;
        rt.toggle_mute();
        rt.toggle_mute();
        rt.handle_voice_event(VoiceEvent::PartialUtterance { utterance_id: 91, text: "Öffne Chrome und dann".into() })
            .await;
        rt.handle_voice_event(final_of(91)).await;
        // No onset recorded at all.
        rt.handle_voice_event(final_of(92)).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(planner.seen.lock().unwrap().is_empty());
        assert!(desktop.opened().is_empty());
        assert!(rt.voice.status().hands_free);

        // Speech begun afterwards runs as usual.
        say(&rt, "Öffne LinkedIn").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(planner.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn final_stopp_cancels_an_mcp_batch_and_keeps_listening() {
        let (rt, _, overlays, _, _) = build_test_runtime(vec![], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        // T3 Code's batch runs: Opal is Active without an orchestrator task.
        let run = rt.active_run_id.load(Ordering::SeqCst);
        let token = rt.admit_desktop_op(run).unwrap();
        assert!(rt.orchestrator.active_task().is_none());

        say(&rt, "Stopp").await;
        assert!(token.load(Ordering::SeqCst), "the MCP batch is cancelled");
        assert!(rt.current_run(run).is_none(), "its report never touches the UI");
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(last_glow(&overlays), Glow::Rose);
        assert!(rt.voice.status().hands_free);
    }

    #[tokio::test]
    async fn observe_stays_read_only_while_another_owner_drives_the_desktop() {
        let captcha = ScreenObservation {
            seq: 1, window: None, url: None, elements: vec![], visible_text: vec![], screenshot: None,
            blocked: Some(BlockReason::Captcha), scan_ms: 0,
        };
        let (rt, _, overlays, ui, _) = build_test_runtime(vec![captcha.clone(), captcha], vec![], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        let untouched = |rt: &TestRuntime| {
            assert!(!rt.core.questions.is_open());
            assert_eq!(rt.core.status_info().state, AgentState::Idle);
            assert_eq!(rt.core.current_ui_mode(), UiMode::Hidden);
        };

        // A head start or another MCP operation owns the desktop.
        let turn = rt.desktop_turn.clone().lock_owned().await;
        let (glows, modes) = (overlays.glows.lock().unwrap().len(), ui.modes.lock().unwrap().len());
        let seen = handler.handle(IpcRequest::Observe { screenshot: false }).await;
        assert!(matches!(seen, IpcResponse::Observation(ScreenObservation { blocked: Some(_), .. })));
        untouched(&rt);
        assert_eq!((overlays.glows.lock().unwrap().len(), ui.modes.lock().unwrap().len()), (glows, modes));
        drop(turn);

        // A task run owns it.
        let task = tokio::spawn(std::future::pending::<()>());
        let abort = task.abort_handle();
        *rt.task_handle.lock().await = Some(task);
        handler.handle(IpcRequest::Observe { screenshot: false }).await;
        untouched(&rt);
        abort.abort();
    }

    #[tokio::test]
    async fn a_replacement_question_with_the_same_text_never_takes_a_stale_answer() {
        let prompt = QuestionPrompt::Text { question: "Welche Stadt?".into() };
        let q = QuestionBroker::new();
        q.open(prompt.clone());
        let (old, _) = q.current().unwrap();
        q.open(prompt.clone());
        assert!(!q.submit_answer_if_generation(old, "München".into()));
        assert!(!q.cancel_if_generation(old));
        assert!(q.is_open());

        // A spoken answer judged on the first card never lands on its identical replacement.
        let (rt, _, _, _, _) = build_test_runtime(vec![], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        rt.core.open_question(prompt.clone());
        let (stale, _) = rt.core.questions.current().unwrap();
        rt.core.open_question(prompt.clone());
        let ignored = rt.answer_card_by_voice(prompt, true, stale, "München".into(), || true).await;
        assert!(!ignored);
        assert!(rt.core.questions.is_open(), "the replacement stays open and unanswered");
        let (current, _) = rt.core.questions.current().unwrap();
        assert!(rt.answer_question_if(current, "Hamburg".into()));
        assert_eq!(rt.core.questions.wait_timeout(Duration::ZERO).await.flatten().as_deref(), Some("Hamburg"));
    }

    #[tokio::test]
    async fn stopp_plus_instruction_on_a_handover_card_starts_the_instruction() {
        // A paused card no task waits for.
        let (rt, _, _, _, planner) = build_test_runtime(vec![], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        rt.core.meta_lock().paused_task = Some(PausedTask {
            task: "Formular ausfüllen".into(),
            raw_model: "claude-opus-5-5".into(),
            raw_effort: "high".into(),
        });
        rt.core.apply_state(AgentState::Paused);
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        say(&rt, "Stopp, öffne Edge").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        {
            let seen = planner.seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].task, "öffne Edge");
        }

        // A captcha handover a running task waits on.
        let captcha = ScreenObservation {
            seq: 1, window: None, url: None, elements: vec![], visible_text: vec![], screenshot: None,
            blocked: Some(BlockReason::Captcha), scan_ms: 0,
        };
        let (rt, _, overlays, _, planner) = build_test_runtime(vec![captcha], vec![], vec![]);
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        say(&rt, "Melde dich an").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        say(&rt, "Stopp, öffne Edge").await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(planner.seen.lock().unwrap().last().unwrap().task, "öffne Edge");
        assert!(!rt.core.questions.is_open());
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(last_glow(&overlays), Glow::Rose);
    }

    fn tab(id: &str) -> ExecTarget {
        ExecTarget::Tab { tab: id.into() }
    }

    fn bg_batch(target: ExecTarget, action: Action) -> IpcRequest {
        IpcRequest::BgActBatch { target, batch: plan(action) }
    }

    #[tokio::test]
    async fn background_batches_light_only_the_halo_survive_escape_and_stop_with_opal_stop() {
        let (rt, desktop, overlays, ui, planner) = build_test_runtime(vec![], vec![], vec![]);
        let handler = Arc::new(OpalDaemonHandler::new(rt.clone()));
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        let states_before = ui.states.lock().unwrap().len();

        // Two long batches on two targets run at once; the same target again is refused.
        let long = |target| {
            let handler = handler.clone();
            tokio::spawn(async move { handler.handle(bg_batch(target, Action::WaitMs { ms: 5_000 })).await })
        };
        let (a, b) = (long(tab("A")), long(ExecTarget::Window { hwnd: 42 }));
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(desktop.bg_tokens.lock().unwrap().len(), 2);
        let again = handler.handle(bg_batch(tab("A"), Action::WaitMs { ms: 1 })).await;
        assert!(matches!(again, IpcResponse::Error(e) if e.starts_with("busy")));

        // Halo only: no PrismCursor, no Ripple, no foreground state change.
        assert_eq!(last_glow(&overlays), Glow::Rose);
        assert!(!overlays.cursor_shown.load(Ordering::SeqCst));
        assert!(overlays.ripples.lock().unwrap().is_empty());
        assert_eq!(ui.states.lock().unwrap().len(), states_before);

        // Esc turns Voice Mode off but leaves the background batches running and lit.
        rt.handle_hotkey(HotkeyEvent::Escape).await;
        assert!(!rt.voice.status().hands_free);
        assert!(desktop.bg_tokens.lock().unwrap().iter().all(|(_, t)| !t.load(Ordering::SeqCst)));
        assert_eq!(last_glow(&overlays), Glow::Rose);

        // A foreground voice task runs to its end meanwhile.
        rt.submit_command("Öffne LinkedIn".into(), ModelId::GeminiNeon, EffortLevel::Low).await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(planner.seen.lock().unwrap().len(), 1);
        assert_eq!(rt.core.status_info().state, AgentState::Idle);
        assert_eq!(last_glow(&overlays), Glow::Rose, "background work keeps the halo lit after the task");

        // opal_stop cancels every background batch, drops their results and closes the agent browser.
        assert_eq!(handler.handle(IpcRequest::Stop).await, IpcResponse::Ok);
        assert!(desktop.bg_tokens.lock().unwrap().iter().all(|(_, t)| t.load(Ordering::SeqCst)));
        for op in [a, b] {
            assert_eq!(op.await.unwrap(), IpcResponse::Error("interrupted".into()));
        }
        assert_eq!(desktop.bg_shutdowns.load(Ordering::SeqCst), 1);
        assert_eq!(last_glow(&overlays), Glow::Off);
    }

    #[tokio::test]
    async fn background_questions_open_without_focus_and_stopp_opal_ends_background_work() {
        let (rt, desktop, overlays, ui, _) = build_test_runtime(vec![], vec![], vec![]);
        let handler = OpalDaemonHandler::new(rt.clone());
        assert_eq!(handler.handle(IpcRequest::BgOpen { url: "https://example.com".into(), show: false }).await, IpcResponse::Target(tab("T1")));
        assert_eq!(handler.handle(IpcRequest::BgOpen { url: "https://banking.dkb.de".into(), show: false }).await, IpcResponse::Blocked(BlockReason::Banking));
        assert_eq!(handler.handle(IpcRequest::BgReadPage { target: tab("T1") }).await, IpcResponse::Text("Background page".into()));

        // A captcha seen in the invisible browser opens a card that never takes focus.
        let obs = handler.handle(IpcRequest::BgObserve { target: tab("captcha"), screenshot: false }).await;
        assert!(matches!(obs, IpcResponse::Observation(o) if o.blocked == Some(BlockReason::Captcha)));
        assert_eq!(rt.core.current_ui_mode(), UiMode::Handover);
        assert!(ui.visible.load(Ordering::SeqCst) && !ui.last_focus.load(Ordering::SeqCst));
        assert_eq!(last_glow(&overlays), Glow::Orange);
        rt.dismiss_overlay();

        // ask_user in a background batch: passive question card, answered through opal_wait_answer.
        let q = QuestionPrompt::Text { question: "Welche Stadt?".into() };
        let r = handler.handle(bg_batch(tab("T1"), Action::AskUser { prompt: q })).await;
        assert!(matches!(r, IpcResponse::Report(BatchReport { status: BatchStatus::NeedsUser, .. })));
        assert_eq!(rt.core.current_ui_mode(), UiMode::Text);
        assert!(!ui.last_focus.load(Ordering::SeqCst));
        rt.answer_question("Köln".into());
        assert_eq!(handler.handle(IpcRequest::WaitAnswer { timeout_ms: 100 }).await, IpcResponse::Answer(Some("Köln".into())));
        assert_eq!(last_glow(&overlays), Glow::Off);

        // Spoken "Stopp Opal" ends background work too (Voice Mode on, as in real use).
        rt.handle_hotkey(HotkeyEvent::Tap).await;
        let handler = Arc::new(handler);
        let long = tokio::spawn({
            let handler = handler.clone();
            async move { handler.handle(bg_batch(tab("T1"), Action::WaitMs { ms: 5_000 })).await }
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        say(&rt, "Stopp Opal").await;
        assert_eq!(long.await.unwrap(), IpcResponse::Error("interrupted".into()));
        assert_eq!(desktop.bg_shutdowns.load(Ordering::SeqCst), 1);
        assert_eq!(last_glow(&overlays), Glow::Off);
    }

    #[tokio::test]
    async fn list_available_models_catalog_integration() {
        let catalog = opal_brain::catalog::cached_catalog().await;
        assert_eq!(catalog.providers.len(), 3);
        let ids: Vec<&str> = catalog.providers.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, vec!["claude", "gemini", "codex"]);
        for provider in &catalog.providers {
            assert!(
                !provider.models.is_empty(),
                "provider {} must expose models",
                provider.id
            );
        }
        // Serializes cleanly for the Tauri frontend contract.
        let json = serde_json::to_value(&catalog).expect("serialize catalog");
        assert!(json["providers"].is_array());
        assert!(json["refreshed_at_ms"].is_u64());
    }
}
