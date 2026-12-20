//! Wire contracts between daemon, `opal-mcp`, brain and UI.
//! Coordinates: every `Rect` is physical pixels in virtual-screen space (per-monitor DPI aware).
//! `Target::Point` is the one exception: it is in screenshot pixels, because that is what a model sees.

use serde::{Deserialize, Serialize};

use crate::state::{AgentState, BlockReason, ModelId};

/// Local-only named pipe the daemon listens on. Newline-delimited JSON, one request per line.
pub const PIPE_NAME: &str = r"\\.\pipe\opal-ipc";
/// Upper bound for one `wait_answer` long poll; MCP clients time out around 60 s.
pub const MAX_WAIT_ANSWER_MS: u64 = 50_000;

/// Common limits for UIA collection and rendering observations from other bridges.
pub const MAX_VISIBLE_SNIPPETS: usize = 50;
pub const MAX_SNIPPET_CHARS: usize = 180;
pub const MAX_VISIBLE_CHARS: usize = 2400;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Rect {
    pub fn width(&self) -> i32 {
        self.right - self.left
    }
    pub fn height(&self) -> i32 {
        self.bottom - self.top
    }
    pub fn is_empty(&self) -> bool {
        self.width() <= 0 || self.height() <= 0
    }
    pub fn center(&self) -> (i32, i32) {
        (self.left + self.width() / 2, self.top + self.height() / 2)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiElement {
    /// Index in this observation. Actions refer to elements by this id.
    pub id: u32,
    pub name: String,
    /// UIA control type without the suffix: "Button", "Edit", "Hyperlink", ...
    pub control_type: String,
    pub rect: Rect,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Screenshot {
    pub mime: String,
    pub base64: String,
    pub width: u32,
    pub height: u32,
    /// Screenshot pixels per physical pixel (<= 1.0).
    pub scale: f32,
    /// Physical virtual-screen position of screenshot pixel (0, 0).
    pub origin_x: i32,
    pub origin_y: i32,
}

impl Screenshot {
    /// Map a screenshot pixel back to a physical screen pixel.
    pub fn to_physical(&self, x: i32, y: i32) -> (i32, i32) {
        let s = if self.scale > 0.0 { self.scale } else { 1.0 };
        (
            self.origin_x + (x as f32 / s).round() as i32,
            self.origin_y + (y as f32 / s).round() as i32,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowInfo {
    /// HWND as integer; stable for the window's lifetime.
    pub hwnd: u64,
    pub title: String,
    /// Executable file name, e.g. "chrome.exe".
    pub process: String,
    pub rect: Rect,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenObservation {
    /// Increments per observation; `ActionBatch::observation_seq` must match for element ids to be valid.
    pub seq: u64,
    pub window: Option<WindowInfo>,
    /// Address bar text when the foreground window is a browser.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    pub elements: Vec<UiElement>,
    /// On-screen static labels and messages, separate from actionable element IDs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visible_text: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot: Option<Screenshot>,
    /// Set when a safety gate fired on this screen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked: Option<BlockReason>,
    pub scan_ms: u32,
}

impl ScreenObservation {
    pub fn element(&self, id: u32) -> Option<&UiElement> {
        self.elements.iter().find(|e| e.id == id)
    }
}

/// Where a pointer action lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Target {
    /// Center of `UiElement::id` from the observation the batch refers to.
    Element { element: u32 },
    /// Screenshot pixel of that observation.
    Point { x: i32, y: i32 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Action {
    Click { target: Target },
    DoubleClick { target: Target },
    /// Types at the current focus. Unicode injection, layout independent (QWERTZ safe).
    TypeText { text: String },
    /// Chord, pressed in order and released in reverse: ["ctrl", "l"], ["enter"], ["alt", "tab"].
    PressKeys { keys: Vec<String> },
    /// Wheel notches; positive `dy` scrolls down, positive `dx` scrolls right.
    Scroll {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target: Option<Target>,
        #[serde(default)]
        dx: i32,
        #[serde(default)]
        dy: i32,
    },
    WaitMs { ms: u32 },
    /// URL (opens in the user's real Chrome) or app / path / shell URI.
    OpenTarget { target: String },
    /// Substring of window title or process name.
    FocusWindow { query: String },
    /// Read current Windows clipboard text without pasting (fast read channel).
    ReadClipboard,
    /// Read a local UTF-8 text file safely (rejects restricted/sensitive paths).
    ReadFile { path: String },
    /// Read full-page text and form fields from the foreground window, including off-screen UIA nodes.
    ReadPage,
    AskUser { prompt: QuestionPrompt },
    Done { summary: String },
}

impl Action {
    pub fn kind(&self) -> &'static str {
        match self {
            Action::Click { .. } => "click",
            Action::DoubleClick { .. } => "double_click",
            Action::TypeText { .. } => "type_text",
            Action::PressKeys { .. } => "press_keys",
            Action::Scroll { .. } => "scroll",
            Action::WaitMs { .. } => "wait_ms",
            Action::OpenTarget { .. } => "open_target",
            Action::FocusWindow { .. } => "focus_window",
            Action::ReadClipboard => "read_clipboard",
            Action::ReadFile { .. } => "read_file",
            Action::ReadPage => "read_page",
            Action::AskUser { .. } => "ask_user",
            Action::Done { .. } => "done",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionBatch {
    /// `ScreenObservation::seq` the element ids and points refer to.
    pub observation_seq: u64,
    pub actions: Vec<Action>,
    /// Return a fresh observation in the report, saving one round trip.
    #[serde(default = "yes")]
    pub observe_after: bool,
    /// Optional replacement for the planner's notes, scoped to this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<String>,
    /// Optional explicit checklist replacing the planner's task plan for this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<Vec<String>>,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status", content = "reason")]
pub enum BatchStatus {
    Completed,
    /// Stopped at `AskUser`; the question is open, call `wait_answer`.
    NeedsUser,
    Done,
    Blocked(BlockReason),
    /// User moved the mouse or typed, or pressed stop.
    Interrupted,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchReport {
    /// Actions fully executed before the batch ended.
    pub executed: u32,
    #[serde(flatten)]
    pub status: BatchStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<ScreenObservation>,
    /// Output returned by read-only actions (`ReadClipboard`, `ReadFile`, `ReadPage`), never logged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_output: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QuestionPrompt {
    Choice { question: String, options: Vec<String> },
    Text { question: String },
    /// The user does one step by hand (captcha, banking, a login only they can do), then continues.
    Handover { reason: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatusInfo {
    pub state: AgentState,
    pub model: ModelId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    pub pending_question: bool,
}

/// What a background request runs against. Background requests never touch the user's mouse,
/// keyboard focus, foreground window or clipboard; the user keeps working meanwhile.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ExecTarget {
    /// Tab of Opal's own invisible (headless) agent browser, id from `BgOpen`.
    Tab { tab: String },
    /// Native top-level window, driven only through UI Automation patterns.
    Window { hwnd: u64 },
}

/// Prefix of a background batch error when an action has no background route on that target.
pub const NEEDS_FOREGROUND: &str = "needs_foreground";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", content = "params", rename_all = "snake_case")]
pub enum IpcRequest {
    /// Open a URL in a new agent-browser tab; answers `Target`. `show`: open it in a visible
    /// agent-browser window instead (one-time logins), answers `Ok`.
    BgOpen {
        url: String,
        #[serde(default)]
        show: bool,
    },
    BgObserve {
        target: ExecTarget,
        #[serde(default)]
        screenshot: bool,
    },
    BgActBatch {
        target: ExecTarget,
        batch: ActionBatch,
    },
    BgReadPage {
        target: ExecTarget,
    },
    /// Agent-browser tabs only; a native window answers `Error`.
    BgScreenshot {
        target: ExecTarget,
    },
    Observe {
        #[serde(default)]
        screenshot: bool,
    },
    ActBatch(ActionBatch),
    Screenshot,
    Open { target: String },
    ListWindows,
    FocusWindow { query: String },
    /// Read full-page text and form fields from the foreground window (including off-screen nodes).
    ReadPage,
    /// Read current Windows clipboard text without pasting.
    ReadClipboard,
    /// Read a local UTF-8 text file safely (rejects restricted/sensitive paths).
    ReadFile { path: String },
    AskUser(QuestionPrompt),
    /// Long poll; capped at `MAX_WAIT_ANSWER_MS`.
    WaitAnswer { timeout_ms: u64 },
    Status,
    Stop,
}

impl IpcRequest {
    /// Requests that drive mouse/keyboard/windows. The daemon runs at most one at a time.
    /// Background requests do not: the runtime serializes them per target instead.
    pub fn takes_task_lock(&self) -> bool {
        matches!(
            self,
            IpcRequest::ActBatch(_) | IpcRequest::Open { .. } | IpcRequest::FocusWindow { .. }
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum IpcResponse {
    Observation(ScreenObservation),
    Report(BatchReport),
    Screenshot(Screenshot),
    Windows(Vec<WindowInfo>),
    /// Plaintext read-only payload (`ReadPage`, `ReadClipboard`, `ReadFile`), never logged.
    Text(String),
    /// `None` when the wait timed out; poll again.
    Answer(Option<String>),
    Status(StatusInfo),
    /// Background target created by `BgOpen`.
    Target(ExecTarget),
    Ok,
    Blocked(BlockReason),
    Error(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_wire_format() {
        let a: Action = serde_json::from_str(r#"{"type":"click","target":{"element":7}}"#).unwrap();
        assert_eq!(a, Action::Click { target: Target::Element { element: 7 } });
        let p: Action = serde_json::from_str(r#"{"type":"double_click","target":{"x":10,"y":20}}"#).unwrap();
        assert_eq!(p, Action::DoubleClick { target: Target::Point { x: 10, y: 20 } });
        let s: Action = serde_json::from_str(r#"{"type":"scroll","dy":3}"#).unwrap();
        assert_eq!(s, Action::Scroll { target: None, dx: 0, dy: 3 });
        let q: Action = serde_json::from_str(
            r#"{"type":"ask_user","prompt":{"kind":"choice","question":"Which CV?","options":["A","B"]}}"#,
        )
        .unwrap();
        assert_eq!(q.kind(), "ask_user");
    }

    #[test]
    fn batch_defaults_observe_after() {
        let b: ActionBatch = serde_json::from_str(r#"{"observation_seq":3,"actions":[{"type":"wait_ms","ms":50}]}"#).unwrap();
        assert!(b.observe_after);
    }

    #[test]
    fn optional_planning_fields_preserve_legacy_json() {
        let mut obs: ScreenObservation = serde_json::from_str(r#"{"seq":2,"elements":[],"scan_ms":1}"#).unwrap();
        let mut batch: ActionBatch = serde_json::from_str(r#"{"observation_seq":2,"actions":[]}"#).unwrap();
        assert!(obs.visible_text.is_empty() && batch.memory.is_none() && batch.plan.is_none());
        assert!(serde_json::to_value(&obs).unwrap().get("visible_text").is_none());
        assert!(serde_json::to_value(&batch).unwrap().get("memory").is_none());
        assert!(serde_json::to_value(&batch).unwrap().get("plan").is_none());
        obs.visible_text = vec!["City?".into()];
        batch.memory = Some("City: Köln".into());
        batch.plan = Some(vec!["[x] Read chat".into(), "[ ] Fill form".into()]);
        let json = serde_json::to_string(&(&obs, &batch)).unwrap();
        assert_eq!(serde_json::from_str::<(ScreenObservation, ActionBatch)>(&json).unwrap(), (obs, batch));
    }

    #[test]
    fn ipc_roundtrip() {
        let reqs = [
            IpcRequest::Observe { screenshot: true },
            IpcRequest::Status,
            IpcRequest::ReadPage,
            IpcRequest::ReadClipboard,
            IpcRequest::ReadFile { path: "notes.md".into() },
            IpcRequest::WaitAnswer { timeout_ms: 50_000 },
            IpcRequest::ActBatch(ActionBatch { observation_seq: 1, actions: vec![], observe_after: false, memory: None, plan: None }),
        ];
        for r in reqs {
            let line = serde_json::to_string(&r).unwrap();
            assert!(!line.contains('\n'));
            assert_eq!(serde_json::from_str::<IpcRequest>(&line).unwrap(), r);
        }
        assert_eq!(serde_json::to_string(&IpcRequest::Status).unwrap(), r#"{"method":"status"}"#);
        let rep = IpcResponse::Report(BatchReport {
            executed: 2,
            status: BatchStatus::Blocked(BlockReason::Captcha),
            error: None,
            observation: None,
            read_output: None,
        });
        let json = serde_json::to_string(&rep).unwrap();
        assert_eq!(json, r#"{"type":"report","data":{"executed":2,"status":"blocked","reason":"captcha"}}"#);
        assert_eq!(serde_json::from_str::<IpcResponse>(&json).unwrap(), rep);
    }

    #[test]
    fn background_wire_format() {
        let r: IpcRequest = serde_json::from_str(r#"{"method":"bg_observe","params":{"target":{"tab":"A1"}}}"#).unwrap();
        assert_eq!(r, IpcRequest::BgObserve { target: ExecTarget::Tab { tab: "A1".into() }, screenshot: false });
        let w: ExecTarget = serde_json::from_str(r#"{"hwnd":42}"#).unwrap();
        assert_eq!(w, ExecTarget::Window { hwnd: 42 });
        assert!(!r.takes_task_lock());
        assert_eq!(serde_json::to_string(&IpcResponse::Target(w)).unwrap(), r#"{"type":"target","data":{"hwnd":42}}"#);
    }

    #[test]
    fn lock_scope() {
        assert!(IpcRequest::Open { target: "x".into() }.takes_task_lock());
        assert!(!IpcRequest::Stop.takes_task_lock());
        assert!(!IpcRequest::Observe { screenshot: false }.takes_task_lock());
    }

    #[test]
    fn screenshot_mapping() {
        let s = Screenshot { mime: "image/jpeg".into(), base64: String::new(), width: 1280, height: 720, scale: 0.5, origin_x: -2560, origin_y: 0 };
        assert_eq!(s.to_physical(100, 50), (-2360, 100));
        assert_eq!(Rect { left: 0, top: 0, right: 10, bottom: 4 }.center(), (5, 2));
    }
}
