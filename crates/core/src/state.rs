use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Why the agent refuses to continue on its own. Only these two exist on purpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockReason {
    /// reCAPTCHA, hCaptcha, Turnstile, Arkose, "verify you are human". Never solved, never bypassed.
    Captcha,
    /// Online banking. Never logs in, never transacts.
    Banking,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "reason")]
pub enum AgentState {
    #[default]
    Idle,
    Active,
    /// User took over the mouse/keyboard or pressed stop.
    Paused,
    /// A question or handover card is open.
    WaitingUser,
    Blocked(BlockReason),
}

/// Screen edge glow. The only permanent visual while a task runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glow {
    Off,
    Rose,
    Orange,
}

impl Glow {
    pub const ROSE_RGB: u32 = 0xF2B8C6;
    pub const ORANGE_RGB: u32 = 0xF6C18B;
    pub const ICE_CYAN_RGB: u32 = 0xBFE6F0;
    pub const PEARL_RGB: u32 = 0xF4F1EC;
    /// Active halo: an iridescent blend of these around the screen edge. Paused stays solid orange.
    pub const ACTIVE_PALETTE: [u32; 3] = [Self::ROSE_RGB, Self::ICE_CYAN_RGB, Self::PEARL_RGB];

    pub fn rgb(self) -> Option<u32> {
        match self {
            Glow::Off => None,
            Glow::Rose => Some(Self::ROSE_RGB),
            Glow::Orange => Some(Self::ORANGE_RGB),
        }
    }
}

impl AgentState {
    pub fn glow(self) -> Glow {
        match self {
            AgentState::Idle => Glow::Off,
            AgentState::Active => Glow::Rose,
            AgentState::Paused | AgentState::WaitingUser | AgentState::Blocked(_) => Glow::Orange,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelId {
    /// Fast default.
    #[default]
    ClaudeHaiku,
    ClaudeOpus,
    /// `agy`; the runner picks `-low` for speed, `-high` when the session asks for depth.
    GeminiNeon,
    CodexTerra,
    CodexAstra,
    /// Hand the task to the model of the active T3 Code thread.
    T3Active,
}

impl ModelId {
    pub const ALL: [ModelId; 6] = [
        ModelId::ClaudeHaiku,
        ModelId::ClaudeOpus,
        ModelId::GeminiNeon,
        ModelId::CodexTerra,
        ModelId::CodexAstra,
        ModelId::T3Active,
    ];

    /// Short UI label. Plain words, no parentheses.
    pub fn label(self) -> &'static str {
        match self {
            ModelId::ClaudeHaiku => "Haiku",
            ModelId::ClaudeOpus => "Opus",
            ModelId::GeminiNeon => "Neon",
            ModelId::CodexTerra => "Terra",
            ModelId::CodexAstra => "Astra",
            ModelId::T3Active => "T3",
        }
    }
}

/// Reasoning effort tier shared between the floating UI picker and CLI brain runners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffortLevel {
    #[default]
    Low,
    Medium,
    High,
    #[serde(rename = "xhigh", alias = "x_high")]
    XHigh,
}

impl EffortLevel {
    pub const ALL: [EffortLevel; 4] = [
        EffortLevel::Low,
        EffortLevel::Medium,
        EffortLevel::High,
        EffortLevel::XHigh,
    ];

    /// Canonical lowercase CLI/wire value (`"low"`, `"medium"`, `"high"`, `"xhigh"`).
    pub fn as_str(self) -> &'static str {
        match self {
            EffortLevel::Low => "low",
            EffortLevel::Medium => "medium",
            EffortLevel::High => "high",
            EffortLevel::XHigh => "xhigh",
        }
    }

    /// Short UI label matching the floating picker.
    pub fn label(self) -> &'static str {
        match self {
            EffortLevel::Low => "Low",
            EffortLevel::Medium => "Med",
            EffortLevel::High => "High",
            EffortLevel::XHigh => "XHigh",
        }
    }

    /// Legacy `deep: bool` compatibility mapping (`High` and `XHigh` count as deep).
    pub fn is_deep(self) -> bool {
        matches!(self, EffortLevel::High | EffortLevel::XHigh)
    }

    /// Legacy `deep: bool` compatibility constructor.
    pub fn from_deep(deep: bool) -> Self {
        if deep { EffortLevel::High } else { EffortLevel::Low }
    }
}

/// Live voice capture & hands-free state pushed to the UI for reactive Opal ring / sound bars.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceStatus {
    pub listening: bool,
    pub hands_free: bool,
    pub muted: bool,
    pub speaking: bool,
    /// Normalized microphone RMS energy in `0.0..=1.0`.
    pub rms: f32,
    /// Five smoothed band levels in `0.0..=1.0` driving the minimal live audio bars.
    pub bars: [f32; 5],
    pub model_ready: bool,
    /// A push-to-talk recording is still being transcribed.
    #[serde(default)]
    pub transcribing: bool,
}

impl Default for VoiceStatus {
    fn default() -> Self {
        Self {
            listening: false,
            hands_free: false,
            muted: false,
            speaking: false,
            rms: 0.0,
            bars: [0.0; 5],
            model_ready: false,
            transcribing: false,
        }
    }
}

/// Optional Gemini Decision 2 (`gemini-decision-2`) fast reflex layer configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Decision2Config {
    pub enabled: bool,
    pub model: String,
    pub endpoint: String,
    /// Environment variable holding the Google AI Studio key (never logged or serialized with raw secrets).
    pub api_key_env: String,
}

impl Default for Decision2Config {
    fn default() -> Self {
        Self {
            enabled: true,
            model: "gemini-decision-2".to_string(),
            endpoint: "https://generativelanguage.googleapis.com/v1beta/decisions".to_string(),
            api_key_env: "GEMINI_API_KEY".to_string(),
        }
    }
}

/// One user task from command input to Done.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSession {
    pub id: Uuid,
    pub task: String,
    pub model: ModelId,
    /// Deeper reasoning tier where the model has one (Neon high). Kept in sync with `effort`.
    #[serde(default)]
    pub deep: bool,
    /// Explicit reasoning effort level selected by the user.
    #[serde(default)]
    pub effort: EffortLevel,
    /// Optional raw dynamic CLI model ID (e.g. `"claude-sonnet-5-5"`, `"gemini-4-carbon"`, `"gpt-6.3-astra"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_model: Option<String>,
    /// Optional raw dynamic effort tier string (e.g. `"max"`, `"ultra"`, `"persistent"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_effort: Option<String>,
    pub state: AgentState,
    pub started_at_ms: u64,
    pub batches: u32,
}

impl RunSession {
    pub fn new(task: impl Into<String>, model: ModelId, now_ms: u64) -> Self {
        Self::with_effort(task, model, EffortLevel::Low, now_ms)
    }

    pub fn with_effort(task: impl Into<String>, model: ModelId, effort: EffortLevel, now_ms: u64) -> Self {
        Self {
            id: Uuid::new_v4(),
            task: task.into(),
            model,
            deep: effort.is_deep(),
            effort,
            raw_model: None,
            raw_effort: None,
            state: AgentState::Active,
            started_at_ms: now_ms,
            batches: 0,
        }
    }

    /// Attaches optional dynamic CLI model and effort strings while keeping legacy `model` / `effort` intact.
    pub fn with_raw_model(
        mut self,
        raw_model: Option<String>,
        raw_effort: Option<String>,
    ) -> Self {
        self.raw_model = raw_model;
        self.raw_effort = raw_effort;
        self
    }

    /// Resolves the effective effort level, preserving backwards compatibility for callers that only set `deep = true`.
    pub fn effective_effort(&self) -> EffortLevel {
        if self.effort != EffortLevel::Low {
            self.effort
        } else if self.deep {
            EffortLevel::High
        } else {
            EffortLevel::Low
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glow_mapping() {
        assert_eq!(AgentState::Idle.glow(), Glow::Off);
        assert_eq!(AgentState::Active.glow(), Glow::Rose);
        assert_eq!(AgentState::WaitingUser.glow(), Glow::Orange);
        assert_eq!(AgentState::Blocked(BlockReason::Captcha).glow(), Glow::Orange);
        assert_eq!(Glow::Rose.rgb(), Some(0xF2B8C6));
    }

    #[test]
    fn state_json_shape() {
        let s = serde_json::to_string(&AgentState::Blocked(BlockReason::Banking)).unwrap();
        assert_eq!(s, r#"{"state":"blocked","reason":"banking"}"#);
        let back: AgentState = serde_json::from_str(r#"{"state":"active"}"#).unwrap();
        assert_eq!(back, AgentState::Active);
        assert_eq!(serde_json::to_string(&ModelId::GeminiNeon).unwrap(), r#""gemini_neon""#);
    }

    #[test]
    fn effort_level_wire_shape_and_deep_compat() {
        for (level, expected) in [
            (EffortLevel::Low, r#""low""#),
            (EffortLevel::Medium, r#""medium""#),
            (EffortLevel::High, r#""high""#),
            (EffortLevel::XHigh, r#""xhigh""#),
        ] {
            let json = serde_json::to_string(&level).unwrap();
            assert_eq!(json, expected);
            assert_eq!(serde_json::from_str::<EffortLevel>(&json).unwrap(), level);
        }
        assert_eq!(serde_json::from_str::<EffortLevel>(r#""x_high""#).unwrap(), EffortLevel::XHigh);

        let mut legacy = RunSession::new("task", ModelId::GeminiNeon, 1);
        assert_eq!(legacy.effective_effort(), EffortLevel::Low);
        legacy.deep = true;
        assert_eq!(legacy.effective_effort(), EffortLevel::High);

        let xhigh = RunSession::with_effort("task", ModelId::GeminiNeon, EffortLevel::XHigh, 2);
        assert!(xhigh.deep);
        assert_eq!(xhigh.effective_effort(), EffortLevel::XHigh);
        assert_eq!(xhigh.raw_model, None);
        assert_eq!(xhigh.raw_effort, None);
        let xhigh_json = serde_json::to_string(&xhigh).unwrap();
        assert!(!xhigh_json.contains("raw_model"));
        assert!(!xhigh_json.contains("raw_effort"));

        let dynamic = RunSession::with_effort("task", ModelId::ClaudeOpus, EffortLevel::XHigh, 3)
            .with_raw_model(Some("claude-sonnet-5-5".into()), Some("max".into()));
        let dyn_json = serde_json::to_string(&dynamic).unwrap();
        let dyn_back: RunSession = serde_json::from_str(&dyn_json).unwrap();
        assert_eq!(dyn_back.raw_model.as_deref(), Some("claude-sonnet-5-5"));
        assert_eq!(dyn_back.raw_effort.as_deref(), Some("max"));
    }
}
