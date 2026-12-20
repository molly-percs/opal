//! Account-authenticated CLI brain runners (zero paid frontier API keys) + robust `ActionBatch` extractor.
//!
//! Supported models:
//! - `ModelId::ClaudeHaiku` (`claude-haiku-5-5`) and `ModelId::ClaudeOpus` (`claude-opus-5-5`):
//!   fresh restricted `claude -p --output-format json --restricted --no-session-persistence --tools ""` or `--tools Read`
//!   per turn, killed cleanly on cancel/done with zero `.jsonl` session history persisted.
//! - `ModelId::GeminiNeon`: `%LOCALAPPDATA%\agy\bin\agy.exe --model gemini-4-neon-low` / `-high`,
//!   fed via a temporary prompt file that is deleted immediately on exit or cancellation.
//! - `ModelId::CodexTerra` (`gpt-6.1-terra`) and `ModelId::CodexAstra` (`gpt-6.3-astra`):
//!   `codex exec --model ...` with clean `BrainUnavailable` detection on rate limits or auth failures.
//! - `ModelId::T3Active`: clean T3 Code MCP delegation marker (no CLI subprocess spawned).

use std::fmt;
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine;
use opal_core::{Action, ActionBatch, EffortLevel, ModelId, PIPE_NAME, Rect, ScreenObservation, Target, WindowInfo};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::sync::watch;

use crate::catalog::{ProviderId, ResolvedCliModel, resolve_raw_model};
use crate::claude_session::{self, ClaudeSessionManager};
use crate::codex_session::{self, CodexSessionManager};
use crate::prompt::{self, TurnContext, TurnSummary};

/// Default per-turn CLI planning timeout.
pub const DEFAULT_PLAN_TIMEOUT: Duration = Duration::from_secs(90);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Errors emitted by brain runners and output parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrainError {
    /// CLI missing, logged out, rate-limited, over quota, or capacity unavailable.
    BrainUnavailable { model: ModelId, reason: String },
    /// `ModelId::T3Active` delegates desktop control to the active T3 Code thread via `opal-mcp`.
    T3DelegationRequired,
    /// Run was cancelled by user stop, mouse/keyboard takeover, or voice stop.
    Cancelled,
    /// CLI did not respond within the configured turn timeout.
    Timeout,
    /// Model output could not be parsed into a valid non-empty `ActionBatch`.
    InvalidOutput(String),
    /// Local OS / process execution error.
    Process(String),
}

impl fmt::Display for BrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BrainError::BrainUnavailable { model, reason } => {
                write!(f, "{} is unavailable: {reason}", model.label())
            }
            BrainError::T3DelegationRequired => {
                f.write_str("task is delegated to the active T3 Code thread over opal-mcp")
            }
            BrainError::Cancelled => f.write_str("brain planning cancelled"),
            BrainError::Timeout => f.write_str("brain planning timed out"),
            BrainError::InvalidOutput(msg) => write!(f, "invalid brain output: {msg}"),
            BrainError::Process(msg) => write!(f, "brain process error: {msg}"),
        }
    }
}

impl std::error::Error for BrainError {}

/// Marker describing a task handed to the active T3 Code thread over `opal-mcp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T3Delegation {
    pub pipe_name: String,
    pub task: String,
}

impl T3Delegation {
    pub fn new(task: impl Into<String>) -> Self {
        Self {
            pipe_name: PIPE_NAME.to_string(),
            task: task.into(),
        }
    }

    pub fn is_t3_model(model: ModelId) -> bool {
        matches!(model, ModelId::T3Active)
    }
}

/// Returns the CLI `--model` identifier for a given `ModelId` and [`EffortLevel`], or `None` for `T3Active`.
pub fn cli_model_name_for_effort(model: ModelId, effort: EffortLevel) -> Option<&'static str> {
    match model {
        ModelId::ClaudeHaiku => Some("claude-haiku-5-5"),
        ModelId::ClaudeOpus => Some("claude-opus-5-5"),
        ModelId::GeminiNeon => Some(match effort {
            EffortLevel::Low => "gemini-4-neon-low",
            EffortLevel::Medium => "gemini-4-neon-medium",
            EffortLevel::High => "gemini-4-neon-high",
            EffortLevel::XHigh => "gemini-4-neon-xhigh",
        }),
        ModelId::CodexTerra => Some("gpt-6.1-terra"),
        ModelId::CodexAstra => Some("gpt-6.3-astra"),
        ModelId::T3Active => None,
    }
}

/// Returns the CLI `--model` identifier for a given `ModelId` and legacy depth flag, or `None` for `T3Active`.
pub fn cli_model_name(model: ModelId, deep: bool) -> Option<&'static str> {
    cli_model_name_for_effort(model, EffortLevel::from_deep(deep))
}

/// Input bundle for one batch-planning turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanRequest {
    pub model: ModelId,
    pub deep: bool,
    pub effort: EffortLevel,
    /// Optional raw dynamic CLI model ID (e.g. `"claude-sonnet-5-5"`, `"gemini-4-carbon"`, `"gpt-6.3-astra"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_model: Option<String>,
    /// Optional raw dynamic effort string (e.g. `"max"`, `"ultra"`, `"persistent"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_effort: Option<String>,
    pub task: String,
    pub observation: ScreenObservation,
    pub history: Vec<TurnSummary>,
    pub user_notes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<String>,
    /// Normalized task checklist for this run, rendered as `PLAN:`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plan: Vec<String>,
    /// One-turn output of the last fast read action, rendered as `READ_DATA:`. Never logged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_data: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open_windows: Vec<WindowInfo>,
    /// Physical rect of the monitor showing the observed window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monitor: Option<Rect>,
}

impl PlanRequest {
    /// Resolves effective effort, preserving backwards compatibility when only `deep: true` is set.
    pub fn effective_effort(&self) -> EffortLevel {
        if self.effort != EffortLevel::Low {
            self.effort
        } else if self.deep {
            EffortLevel::High
        } else {
            EffortLevel::Low
        }
    }

    /// Resolves the effective effort string, preferring `raw_effort` when present and non-empty.
    pub fn effective_effort_str(&self) -> &str {
        self.raw_effort
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.effective_effort().as_str())
    }
}

/// Abstraction over batch planners so `TaskOrchestrator` can run against real CLI runners or mocks.
pub trait BrainPlanner: Send + Sync {
    fn plan_batch(
        &self,
        req: &PlanRequest,
        cancel: watch::Receiver<bool>,
    ) -> impl Future<Output = Result<ActionBatch, BrainError>> + Send;

    /// Optional on-demand pre-warming of a persistent CLI session when Voice Mode or the command bar activates.
    fn prewarm(
        &self,
        _model: ModelId,
        _raw_model: Option<&str>,
        _effort: EffortLevel,
        _raw_effort: Option<&str>,
    ) {
    }

    /// Immediately terminates any warm persistent CLI sessions (e.g. on `Escape` or app exit).
    fn shutdown_sessions(&self) -> impl Future<Output = ()> + Send {
        async {}
    }
}

/// Optional binary overrides and runtime settings for [`CliBrainRunner`].
#[derive(Debug, Clone)]
pub struct RunnerConfig {
    pub claude_bin: Option<PathBuf>,
    pub agy_bin: Option<PathBuf>,
    pub codex_bin: Option<PathBuf>,
    pub timeout: Duration,
    pub workdir: Option<PathBuf>,
    /// Keep an on-demand warm persistent `codex app-server` / `claude stream-json` process during active use.
    pub persistent_sessions: bool,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            claude_bin: None,
            agy_bin: None,
            codex_bin: None,
            timeout: DEFAULT_PLAN_TIMEOUT,
            workdir: None,
            persistent_sessions: true,
        }
    }
}

/// Describes one concrete CLI process invocation before spawning (inspected directly in unit tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env_remove: Vec<&'static str>,
    pub stdin_text: Option<String>,
    pub stdin_file: Option<PathBuf>,
    pub output_file: Option<PathBuf>,
    pub workdir: Option<PathBuf>,
}

/// RAII temporary file guard that deletes the file immediately on drop (even on cancel/error).
#[derive(Debug)]
pub struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    pub fn create(prefix: &str, ext: &str, bytes: &[u8]) -> io::Result<Self> {
        let guard = Self::reserve(prefix, ext);
        std::fs::write(guard.path(), bytes)?;
        Ok(guard)
    }

    pub fn reserve(prefix: &str, ext: &str) -> Self {
        Self { path: unique_temp_path(prefix, ext) }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    std::env::temp_dir().join(format!("{prefix}-{}-{nanos}-{n}.{ext}", std::process::id()))
}

/// Account-authenticated CLI runner dispatching `ClaudeHaiku`, `ClaudeOpus`, `GeminiNeon`,
/// `CodexTerra`, `CodexAstra`, and `T3Active`, backed by on-demand warm persistent sessions for
/// Codex (`codex app-server`) and Claude (`stream-json`) with automatic one-shot CLI fallback.
#[derive(Debug, Clone)]
pub struct CliBrainRunner {
    cfg: RunnerConfig,
    codex_sessions: CodexSessionManager,
    claude_sessions: ClaudeSessionManager,
}

impl Default for CliBrainRunner {
    fn default() -> Self {
        Self::new(RunnerConfig::default())
    }
}

impl CliBrainRunner {
    pub fn new(cfg: RunnerConfig) -> Self {
        let codex_bin = resolve_codex_bin_from(&cfg);
        let claude_bin = resolve_claude_bin_from(&cfg);
        let codex_sessions = CodexSessionManager::new(
            codex_bin,
            cfg.workdir.clone(),
            codex_session::IDLE_TIMEOUT,
        );
        let claude_sessions = ClaudeSessionManager::new(
            claude_bin,
            cfg.workdir.clone(),
            claude_session::IDLE_TIMEOUT,
        );
        Self { cfg, codex_sessions, claude_sessions }
    }

    pub fn config(&self) -> &RunnerConfig {
        &self.cfg
    }

    /// Resolves the Claude executable, preferring the native `.exe` over `.cmd` shims so kill is atomic.
    pub fn resolve_claude_bin(&self) -> PathBuf {
        resolve_claude_bin_from(&self.cfg)
    }

    /// Resolves Antigravity CLI at `%LOCALAPPDATA%\agy\bin\agy.exe` (or PATH fallback).
    pub fn resolve_agy_bin(&self) -> PathBuf {
        if let Some(p) = &self.cfg.agy_bin {
            return p.clone();
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            let candidate = PathBuf::from(local).join("agy").join("bin").join("agy.exe");
            if candidate.is_file() {
                return candidate;
            }
        }
        if let Some(p) = find_in_path(&["agy.exe", "agy"]) {
            return p;
        }
        std::env::var_os("LOCALAPPDATA")
            .map(|l| PathBuf::from(l).join("agy").join("bin").join("agy.exe"))
            .unwrap_or_else(|| PathBuf::from("agy.exe"))
    }

    /// Resolves Codex CLI (`codex.exe` / `codex.cmd`).
    pub fn resolve_codex_bin(&self) -> PathBuf {
        resolve_codex_bin_from(&self.cfg)
    }

    /// Builds the exact command specification for Claude Haiku/Opus at default (`Low`) effort.
    pub fn build_claude_spec(
        &self,
        model: ModelId,
        turn_prompt: String,
        screenshot_path: Option<&Path>,
    ) -> Result<CommandSpec, BrainError> {
        self.build_claude_spec_with_effort(model, EffortLevel::Low, turn_prompt, screenshot_path)
    }

    /// Builds the exact command specification for Claude Haiku/Opus with an explicit [`EffortLevel`].
    pub fn build_claude_spec_with_effort(
        &self,
        model: ModelId,
        effort: EffortLevel,
        turn_prompt: String,
        screenshot_path: Option<&Path>,
    ) -> Result<CommandSpec, BrainError> {
        let model_name = cli_model_name_for_effort(model, effort).ok_or(BrainError::T3DelegationRequired)?;
        let resolved = resolve_raw_model("claude", model_name, effort.as_str());
        Ok(self.build_claude_spec_for_resolved(&resolved, turn_prompt, screenshot_path))
    }

    /// Builds a restricted Claude CLI command specification from a dynamically resolved model + effort.
    pub fn build_claude_spec_for_resolved(
        &self,
        resolved: &ResolvedCliModel,
        turn_prompt: String,
        screenshot_path: Option<&Path>,
    ) -> CommandSpec {
        let mut args = vec!["-p".into(), "--model".into(), resolved.cli_model.clone()];
        args.extend(resolved.extra_args.iter().cloned());
        args.extend([
            "--output-format".into(),
            "json".into(),
            "--restricted".into(),
            "--no-session-persistence".into(),
            "--tools".into(),
            if screenshot_path.is_some() { "Read" } else { "" }.into(),
            "--disable-slash-commands".into(),
            "--permission-prompts".into(),
            "none".into(),
        ]);
        if let Some(dir) = screenshot_path.and_then(Path::parent) {
            args.push("--add-dir".into());
            args.push(dir.display().to_string());
        }
        args.push("--system-prompt".into());
        args.push(prompt::system_prompt().to_string());

        CommandSpec {
            program: self.resolve_claude_bin(),
            args,
            env_remove: crate::CLI_KEYS.to_vec(),
            stdin_text: Some(turn_prompt),
            stdin_file: None,
            output_file: None,
            workdir: self.cfg.workdir.clone(),
        }
    }

    /// Builds the exact command specification for Gemini Neon (`agy.exe`) using a temporary prompt file.
    pub fn build_neon_spec(&self, deep: bool, prompt_file: &Path) -> CommandSpec {
        self.build_neon_spec_with_effort(EffortLevel::from_deep(deep), prompt_file)
    }

    /// Builds the exact command specification for Gemini Neon (`agy.exe`) with an explicit [`EffortLevel`].
    pub fn build_neon_spec_with_effort(&self, effort: EffortLevel, prompt_file: &Path) -> CommandSpec {
        let model_name = cli_model_name_for_effort(ModelId::GeminiNeon, effort).unwrap_or("gemini-4-neon-low");
        let resolved = resolve_raw_model("gemini", model_name, effort.as_str());
        self.build_gemini_spec_for_resolved(&resolved, prompt_file)
    }

    /// Builds a Gemini / Antigravity (`agy.exe`) command specification from a dynamically resolved model + effort.
    pub fn build_gemini_spec_for_resolved(
        &self,
        resolved: &ResolvedCliModel,
        prompt_file: &Path,
    ) -> CommandSpec {
        let mut args = vec!["-p".into(), "--model".into(), resolved.cli_model.clone()];
        args.extend(resolved.extra_args.iter().cloned());
        args.extend([
            "--output-format".into(),
            "json".into(),
            "--disable-slash-commands".into(),
        ]);
        CommandSpec {
            program: self.resolve_agy_bin(),
            args,
            env_remove: crate::CLI_KEYS.to_vec(),
            stdin_text: None,
            stdin_file: Some(prompt_file.to_path_buf()),
            output_file: None,
            workdir: self.cfg.workdir.clone(),
        }
    }

    /// Builds the exact command specification for Codex Terra/Astra (`codex exec`) at default (`Low`) effort.
    pub fn build_codex_spec(
        &self,
        model: ModelId,
        combined_prompt: String,
        output_file: &Path,
        screenshot_path: Option<&Path>,
    ) -> Result<CommandSpec, BrainError> {
        self.build_codex_spec_with_effort(model, EffortLevel::Low, combined_prompt, output_file, screenshot_path)
    }

    /// Builds the exact command specification for Codex Terra/Astra (`codex exec`) with an explicit [`EffortLevel`].
    pub fn build_codex_spec_with_effort(
        &self,
        model: ModelId,
        effort: EffortLevel,
        combined_prompt: String,
        output_file: &Path,
        screenshot_path: Option<&Path>,
    ) -> Result<CommandSpec, BrainError> {
        let model_name = cli_model_name_for_effort(model, effort).ok_or(BrainError::T3DelegationRequired)?;
        let resolved = resolve_raw_model("codex", model_name, effort.as_str());
        Ok(self.build_codex_spec_for_resolved(&resolved, combined_prompt, output_file, screenshot_path))
    }

    /// Builds a read-only ephemeral Codex CLI command specification from a dynamically resolved model + effort.
    pub fn build_codex_spec_for_resolved(
        &self,
        resolved: &ResolvedCliModel,
        combined_prompt: String,
        output_file: &Path,
        screenshot_path: Option<&Path>,
    ) -> CommandSpec {
        let mut args = vec!["exec".into(), "--model".into(), resolved.cli_model.clone()];
        args.extend(resolved.extra_args.iter().cloned());
        args.extend([
            "--sandbox".into(),
            "read-only".into(),
            "--ephemeral".into(),
            "--skip-git-repo-check".into(),
            "--color".into(),
            "never".into(),
            "-o".into(),
            output_file.display().to_string(),
        ]);
        if let Some(shot) = screenshot_path {
            args.push("-i".into());
            args.push(shot.display().to_string());
        }
        // `-` reads prompt cleanly from stdin without command-line length or quoting issues.
        args.push("-".into());

        CommandSpec {
            program: self.resolve_codex_bin(),
            args,
            env_remove: crate::CLI_KEYS.to_vec(),
            stdin_text: Some(combined_prompt),
            stdin_file: None,
            output_file: Some(output_file.to_path_buf()),
            workdir: self.cfg.workdir.clone(),
        }
    }

    /// Resolves any raw dynamic model ID + effort string and builds the matching provider's [`CommandSpec`].
    #[allow(clippy::too_many_arguments)]
    pub fn build_raw_spec(
        &self,
        raw_model: &str,
        effort: &str,
        turn_prompt: String,
        combined_prompt: String,
        prompt_file: Option<&Path>,
        output_file: Option<&Path>,
        screenshot_path: Option<&Path>,
    ) -> Result<(ResolvedCliModel, CommandSpec), BrainError> {
        let trimmed = raw_model.trim();
        if trimmed.eq_ignore_ascii_case("t3_active") {
            return Err(BrainError::T3DelegationRequired);
        }
        let resolved = resolve_raw_model("", trimmed, effort);
        let spec = match resolved.provider {
            ProviderId::Claude => {
                self.build_claude_spec_for_resolved(&resolved, turn_prompt, screenshot_path)
            }
            ProviderId::Gemini => {
                let path = prompt_file.ok_or_else(|| {
                    BrainError::Process("missing temp prompt file for gemini cli".into())
                })?;
                self.build_gemini_spec_for_resolved(&resolved, path)
            }
            ProviderId::Codex => {
                let path = output_file.ok_or_else(|| {
                    BrainError::Process("missing output file path for codex cli".into())
                })?;
                self.build_codex_spec_for_resolved(&resolved, combined_prompt, path, screenshot_path)
            }
        };
        Ok((resolved, spec))
    }
}

impl BrainPlanner for CliBrainRunner {
    async fn plan_batch(
        &self,
        req: &PlanRequest,
        cancel: watch::Receiver<bool>,
    ) -> Result<ActionBatch, BrainError> {
        let raw_trimmed = req.raw_model.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let is_t3 = (matches!(req.model, ModelId::T3Active) && raw_trimmed.is_none())
            || raw_trimmed.is_some_and(|s| s.eq_ignore_ascii_case("t3_active"));
        if is_t3 {
            return Err(BrainError::T3DelegationRequired);
        }
        if *cancel.borrow() {
            return Err(BrainError::Cancelled);
        }

        // Write optional screenshot to a short-lived temp file; dropped immediately after this turn.
        let shot_guard = write_temp_screenshot(&req.observation)?;
        let shot_path = shot_guard.as_ref().map(TempFileGuard::path);

        let turn_prompt = prompt::format_turn_prompt(&TurnContext {
            task: &req.task,
            observation: &req.observation,
            history: &req.history,
            user_notes: &req.user_notes,
            memory: req.memory.as_deref(),
            plan: &req.plan,
            read_data: req.read_data.as_deref(),
            open_windows: &req.open_windows,
            screenshot_path: shot_path,
            monitor: req.monitor,
        });

        // Try warm persistent session first for Codex (`codex app-server`) and Claude (`stream-json`).
        // Any transport failure falls through cleanly to the battle-tested one-shot CLI path.
        if self.cfg.persistent_sessions {
            let effort_str = req.effective_effort_str();
            let resolved_persistent = if let Some(raw_id) = raw_trimmed {
                Some(resolve_raw_model("", raw_id, effort_str))
            } else {
                cli_model_name_for_effort(req.model, req.effective_effort()).map(|cli_name| {
                    let hint = match req.model {
                        ModelId::ClaudeHaiku | ModelId::ClaudeOpus => "claude",
                        ModelId::CodexTerra | ModelId::CodexAstra => "codex",
                        ModelId::GeminiNeon => "gemini",
                        ModelId::T3Active => "",
                    };
                    resolve_raw_model(hint, cli_name, effort_str)
                })
            };

            if let Some(resolved) = resolved_persistent {
                match resolved.provider {
                    ProviderId::Codex if !self.codex_sessions.is_temporarily_disabled() => {
                        match self
                            .codex_sessions
                            .plan_turn(
                                &resolved.cli_model,
                                effort_str,
                                &turn_prompt,
                                shot_path,
                                self.cfg.timeout,
                                cancel.clone(),
                            )
                            .await
                        {
                            Ok(out) => {
                                tracing::info!(
                                    transport = "codex_app_server",
                                    reused = out.reused_process,
                                    ttft_ms = out.ttft_ms,
                                    total_ms = out.total_ms,
                                    "plan turn"
                                );
                                return validate_plan(out.batch, &req.observation);
                            }
                            Err(e @ (BrainError::Cancelled | BrainError::BrainUnavailable { .. })) => {
                                return Err(e);
                            }
                            Err(e) => {
                                tracing::warn!(
                                    transport = "codex_app_server",
                                    error = %e,
                                    "warm codex session failed; falling back to codex exec"
                                );
                            }
                        }
                    }
                    ProviderId::Claude => {
                        match self
                            .claude_sessions
                            .plan_turn(
                                &resolved.cli_model,
                                effort_str,
                                &turn_prompt,
                                shot_path,
                                req.history.is_empty(),
                                self.cfg.timeout,
                                cancel.clone(),
                            )
                            .await
                        {
                            Ok(out) => {
                                tracing::info!(
                                    transport = "claude_stream_json",
                                    reused = out.reused_process,
                                    ttft_ms = out.ttft_ms,
                                    total_ms = out.total_ms,
                                    "plan turn"
                                );
                                return validate_plan(out.batch, &req.observation);
                            }
                            Err(e @ (BrainError::Cancelled | BrainError::BrainUnavailable { .. })) => {
                                return Err(e);
                            }
                            Err(e) => {
                                tracing::warn!(
                                    transport = "claude_stream_json",
                                    error = %e,
                                    "warm claude session failed; falling back to one-shot claude"
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let combined_prompt = format!("{}\n\n{turn_prompt}", prompt::system_prompt());

        let (spec, _prompt_guard, out_guard) = if let Some(raw_id) = raw_trimmed {
            let resolved = resolve_raw_model("", raw_id, req.effective_effort_str());
            match resolved.provider {
                ProviderId::Claude => {
                    let spec = self.build_claude_spec_for_resolved(&resolved, turn_prompt, shot_path);
                    (spec, None, None)
                }
                ProviderId::Gemini => {
                    let guard = TempFileGuard::create("opal-neon-prompt", "txt", combined_prompt.as_bytes())
                        .map_err(|e| BrainError::Process(format!("create temp prompt file: {e}")))?;
                    let spec = self.build_gemini_spec_for_resolved(&resolved, guard.path());
                    (spec, Some(guard), None)
                }
                ProviderId::Codex => {
                    let out_guard = TempFileGuard::reserve("opal-codex-out", "txt");
                    let spec = self.build_codex_spec_for_resolved(
                        &resolved,
                        combined_prompt,
                        out_guard.path(),
                        shot_path,
                    );
                    (spec, None, Some(out_guard))
                }
            }
        } else {
            let effort = req.effective_effort();
            match req.model {
                ModelId::ClaudeHaiku | ModelId::ClaudeOpus => {
                    let spec = self.build_claude_spec_with_effort(req.model, effort, turn_prompt, shot_path)?;
                    (spec, None, None)
                }
                ModelId::GeminiNeon => {
                    let guard = TempFileGuard::create("opal-neon-prompt", "txt", combined_prompt.as_bytes())
                        .map_err(|e| BrainError::Process(format!("create temp prompt file: {e}")))?;
                    let spec = self.build_neon_spec_with_effort(effort, guard.path());
                    (spec, Some(guard), None)
                }
                ModelId::CodexTerra | ModelId::CodexAstra => {
                    let out_guard = TempFileGuard::reserve("opal-codex-out", "txt");
                    let spec = self.build_codex_spec_with_effort(
                        req.model,
                        effort,
                        combined_prompt,
                        out_guard.path(),
                        shot_path,
                    )?;
                    (spec, None, Some(out_guard))
                }
                ModelId::T3Active => return Err(BrainError::T3DelegationRequired),
            }
        };

        let output = run_command_spec(req.model, &spec, self.cfg.timeout, cancel).await?;

        // Codex writes final assistant text to `-o`; prefer it if present and non-empty.
        let file_text = out_guard
            .as_ref()
            .and_then(|g| std::fs::read_to_string(g.path()).ok())
            .filter(|s| !s.trim().is_empty());

        let combined_err = format!("{}\n{}", output.stderr.trim(), output.stdout.trim());

        if !output.success {
            if is_unavailable_error(&combined_err) {
                return Err(BrainError::BrainUnavailable {
                    model: req.model,
                    reason: safe_diagnostic(&combined_err),
                });
            }
            // Never execute partial output left by a failed process.
            let detail = safe_diagnostic(&combined_err);
            let label = raw_trimmed.unwrap_or_else(|| req.model.label());
            return Err(BrainError::Process(format!(
                "{label} exited with {:?}: {detail}",
                output.exit_code
            )));
        }

        let primary = file_text.as_deref().unwrap_or(&output.stdout);
        match extract_action_batch(primary, Some(req.observation.seq)) {
            Ok(batch) => validate_plan(batch, &req.observation),
            Err(BrainError::InvalidOutput(msg)) if is_unavailable_error(&msg) || is_unavailable_error(&combined_err) => {
                Err(BrainError::BrainUnavailable {
                    model: req.model,
                    reason: safe_diagnostic(&combined_err),
                })
            }
            Err(e) => Err(e),
        }
    }

    fn prewarm(
        &self,
        model: ModelId,
        raw_model: Option<&str>,
        effort: EffortLevel,
        raw_effort: Option<&str>,
    ) {
        if !self.cfg.persistent_sessions {
            return;
        }
        let raw_trimmed = raw_model.map(str::trim).filter(|s| !s.is_empty());
        if (matches!(model, ModelId::T3Active) && raw_trimmed.is_none())
            || raw_trimmed.is_some_and(|s| s.eq_ignore_ascii_case("t3_active"))
        {
            return;
        }
        let eff_str = raw_effort
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| effort.as_str());
        let resolved = if let Some(raw_id) = raw_trimmed {
            Some(resolve_raw_model("", raw_id, eff_str))
        } else {
            cli_model_name_for_effort(model, effort).map(|cli_name| {
                let hint = match model {
                    ModelId::ClaudeHaiku | ModelId::ClaudeOpus => "claude",
                    ModelId::CodexTerra | ModelId::CodexAstra => "codex",
                    ModelId::GeminiNeon => "gemini",
                    ModelId::T3Active => "",
                };
                resolve_raw_model(hint, cli_name, eff_str)
            })
        };
        if let Some(res) = resolved {
            match res.provider {
                ProviderId::Codex => {
                    self.codex_sessions.prewarm(res.cli_model, eff_str.to_string());
                }
                ProviderId::Claude => {
                    self.claude_sessions.prewarm(res.cli_model, eff_str.to_string(), true);
                }
                ProviderId::Gemini => {}
            }
        }
    }

    async fn shutdown_sessions(&self) {
        tokio::join!(
            self.codex_sessions.shutdown(),
            self.claude_sessions.shutdown(),
        );
    }
}

fn resolve_claude_bin_from(cfg: &RunnerConfig) -> PathBuf {
    if let Some(p) = &cfg.claude_bin {
        return p.clone();
    }
    if let Some(appdata) = std::env::var_os("APPDATA") {
        let native = PathBuf::from(appdata)
            .join("npm")
            .join("node_modules")
            .join("@anthropic-ai")
            .join("claude-code")
            .join("bin")
            .join("claude.exe");
        if native.is_file() {
            return native;
        }
    }
    find_in_path(&["claude.exe", "claude.cmd", "claude"]).unwrap_or_else(|| PathBuf::from("claude"))
}

fn resolve_codex_bin_from(cfg: &RunnerConfig) -> PathBuf {
    if let Some(p) = &cfg.codex_bin {
        return p.clone();
    }
    if let Some(p) = find_in_path(&["codex.exe", "codex.cmd", "codex"]) {
        return p;
    }
    if let Some(appdata) = std::env::var_os("APPDATA") {
        let shim = PathBuf::from(appdata).join("npm").join("codex.cmd");
        if shim.is_file() {
            return shim;
        }
    }
    PathBuf::from("codex")
}

#[derive(Debug)]
struct CommandOutput {
    success: bool,
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
}

async fn run_command_spec(
    model: ModelId,
    spec: &CommandSpec,
    timeout: Duration,
    mut cancel: watch::Receiver<bool>,
) -> Result<CommandOutput, BrainError> {
    let mut cmd = crate::subscription_command(&spec.program);
    cmd.args(&spec.args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    for var in &spec.env_remove {
        cmd.env_remove(var);
    }
    if let Some(dir) = &spec.workdir {
        cmd.current_dir(dir);
    }

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    if let Some(path) = &spec.stdin_file {
        let file = std::fs::File::open(path)
            .map_err(|e| BrainError::Process(format!("open prompt file {}: {e}", path.display())))?;
        cmd.stdin(Stdio::from(file));
    } else if spec.stdin_text.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }

    let mut child = cmd.spawn().map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            BrainError::BrainUnavailable {
                model,
                reason: format!("CLI not found: {}", spec.program.display()),
            }
        } else {
            BrainError::Process(format!("spawn {}: {e}", spec.program.display()))
        }
    })?;

    // Include all pipe I/O in the deadline. A CLI shim may exit while its child
    // still holds the pipes. Dropping the future also drops the kill-on-drop child.
    let stdin = child.stdin.take();
    let collect = async move {
        let write = async {
            if let (Some(mut pipe), Some(text)) = (stdin, &spec.stdin_text) {
                let _ = pipe.write_all(text.as_bytes()).await;
                let _ = pipe.shutdown().await;
            }
        };
        let (_, output) = tokio::join!(write, child.wait_with_output());
        output.map_err(|e| BrainError::Process(format!("wait child: {e}")))
    };
    let output = tokio::select! {
        biased;
        _ = wait_cancelled(&mut cancel) => return Err(BrainError::Cancelled),
        _ = tokio::time::sleep(timeout) => return Err(BrainError::Timeout),
        result = collect => result?,
    };

    Ok(CommandOutput {
        success: output.status.success(),
        exit_code: output.status.code(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    })
}

async fn wait_cancelled(cancel: &mut watch::Receiver<bool>) {
    if *cancel.borrow() {
        return;
    }
    while cancel.changed().await.is_ok() {
        if *cancel.borrow() {
            return;
        }
    }
    // Sender dropped: never fire spurious cancel on drop.
    std::future::pending::<()>().await;
}

fn write_temp_screenshot(obs: &ScreenObservation) -> Result<Option<TempFileGuard>, BrainError> {
    let Some(shot) = &obs.screenshot else { return Ok(None) };
    let bytes = base64::engine::general_purpose::STANDARD.decode(&shot.base64)
        .ok().filter(|data| !data.is_empty())
        .ok_or_else(|| BrainError::Process("invalid screenshot data".into()))?;
    let ext = if shot.mime.contains("png") { "png" } else { "jpg" };
    TempFileGuard::create("opal-shot", ext, &bytes)
        .map(Some)
        .map_err(|e| BrainError::Process(format!("create screenshot file: {e}")))
}

/// Validate the entire plan before executing its first action. A stale ID or an
/// ungrounded coordinate must not cause a partially executed batch.
fn validate_plan(batch: ActionBatch, obs: &ScreenObservation) -> Result<ActionBatch, BrainError> {
    if batch.observation_seq != obs.seq {
        return Err(BrainError::InvalidOutput("stale observation_seq".into()));
    }
    for (i, action) in batch.actions.iter().enumerate() {
        let target = match action {
            Action::Click { target } | Action::DoubleClick { target }
            | Action::Scroll { target: Some(target), .. } => target,
            Action::Done { .. } if batch.actions.len() != 1 => {
                return Err(BrainError::InvalidOutput("verify the result on a fresh screen before done".into()));
            }
            Action::AskUser { .. } if i + 1 != batch.actions.len() => {
                return Err(BrainError::InvalidOutput("ask_user must be last".into()));
            }
            _ => continue,
        };
        let grounded = match *target {
            Target::Element { element } => obs.element(element).is_some_and(|el| el.enabled),
            Target::Point { x, y } => obs.screenshot.as_ref().is_some_and(|shot| {
                x >= 0 && y >= 0 && (x as u32) < shot.width && (y as u32) < shot.height
            }),
        };
        if !grounded {
            return Err(BrainError::InvalidOutput(format!("action #{} has no valid target on this screen", i + 1)));
        }
    }
    Ok(batch)
}

fn find_in_path(names: &[&str]) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Detects rate limits, quota exhaustion, capacity issues, or missing login from CLI errors.
pub fn is_unavailable_error(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "rate limit",
        "rate_limit",
        "ratelimit",
        "too many requests",
        "429",
        "usage limit",
        "hit your limit",
        "5-hour",
        "limit reached",
        "quota exceeded",
        "out of quota",
        "overloaded",
        "529",
        "service unavailable",
        "temporarily unavailable",
        "insufficient capacity",
        "not logged in",
        "please log in",
        "please login",
        "login required",
        "authentication required",
        "unauthorized",
        "session expired",
        "sign in",
        "not signed in",
        "sign-in",
        "signin",
        "model not found",
        "does not have access",
        "unsupported model",
    ];
    lower == "provider unavailable" || PATTERNS.iter().any(|p| lower.contains(p))
}

fn safe_diagnostic(text: &str) -> String {
    // CLI diagnostics can contain prompts, tokens or environment values.
    if text.contains("429") {
        "HTTP 429".into()
    } else if is_unavailable_error(text) {
        "provider unavailable".into()
    } else {
        "no usable response".into()
    }
}

/// Extracts and validates an `opal_core::ActionBatch` from raw CLI output.
///
/// Handles:
/// - Bare JSON `ActionBatch`
/// - CLI JSON envelopes (`claude --output-format json`, `agy --output-format json`, `codex --json` JSONL)
/// - Markdown fenced code blocks (` ```json ... ``` `)
/// - Prose surrounding a balanced JSON object (safe against braces inside JSON string literals)
/// - Optional `fallback_seq` backfill when `observation_seq` was omitted
/// - Automatic `AskUser` typography sanitization (zero parentheses, zero em dashes)
pub fn extract_action_batch(raw: &str, fallback_seq: Option<u64>) -> Result<ActionBatch, BrainError> {
    extract_inner(raw, fallback_seq, 0)
}

fn extract_inner(raw: &str, fallback_seq: Option<u64>, depth: u8) -> Result<ActionBatch, BrainError> {
    if depth > 4 {
        return Err(BrainError::InvalidOutput("nested envelope too deep".into()));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(BrainError::InvalidOutput("empty model output".into()));
    }

    // 1. Direct JSON object or CLI JSON envelope.
    if let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && let Some(res) = extract_from_value(&val, fallback_seq, depth)
    {
        return res;
    }

    // 2. JSONL / NDJSON stream (e.g. `codex exec --json` or `stream-json`).
    if trimmed.contains('\n') {
        for line in trimmed.lines().rev() {
            let line = line.trim();
            if !line.starts_with('{') || !line.ends_with('}') {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<Value>(line)
                && let Some(Ok(batch)) = extract_from_value(&val, fallback_seq, depth)
            {
                return Ok(batch);
            }
        }
    }

    // 3. Markdown fenced code blocks (prefer last valid block).
    for block in extract_fenced_blocks(trimmed).into_iter().rev() {
        if let Ok(batch) = extract_inner(block, fallback_seq, depth + 1) {
            return Ok(batch);
        }
    }

    // 4. Balanced `{ ... }` JSON object candidates in prose (prefer last valid candidate).
    for candidate in find_balanced_json_objects(trimmed).into_iter().rev() {
        if !candidate.contains("actions") {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(candidate)
            && let Some(Ok(batch)) = extract_from_value(&val, fallback_seq, depth)
        {
            return Ok(batch);
        }
    }

    Err(BrainError::InvalidOutput(format!(
        "no valid ActionBatch found in output: {}",
        safe_diagnostic(trimmed)
    )))
}

fn extract_from_value(
    val: &Value,
    fallback_seq: Option<u64>,
    depth: u8,
) -> Option<Result<ActionBatch, BrainError>> {
    let obj = val.as_object()?;

    // CLI error envelope (e.g. Claude `--output-format json` with `is_error: true`).
    if obj.get("is_error").and_then(Value::as_bool) == Some(true) {
        let msg = obj
            .get("result")
            .and_then(Value::as_str)
            .or_else(|| obj.get("error").and_then(Value::as_str))
            .or_else(|| obj.get("message").and_then(Value::as_str))
            .unwrap_or("CLI reported error");
        return Some(Err(BrainError::InvalidOutput(safe_diagnostic(msg))));
    }

    // Direct ActionBatch object.
    if obj.contains_key("actions") {
        return Some(parse_action_batch_value(val, fallback_seq));
    }

    // Common CLI JSON wrapper keys (`claude`, `agy`, `codex`).
    for key in ["result", "response", "text", "output", "message", "item", "data", "content"] {
        let Some(inner) = obj.get(key) else { continue };
        match inner {
            Value::String(s) => {
                if let Ok(batch) = extract_inner(s, fallback_seq, depth + 1) {
                    return Some(Ok(batch));
                }
            }
            Value::Object(_) => {
                if let Some(Ok(batch)) = extract_from_value(inner, fallback_seq, depth + 1) {
                    return Some(Ok(batch));
                }
            }
            Value::Array(items) => {
                let mut joined = String::new();
                for item in items {
                    if let Some(t) = item.get("text").and_then(Value::as_str) {
                        joined.push_str(t);
                        joined.push('\n');
                    }
                }
                if !joined.trim().is_empty()
                    && let Ok(batch) = extract_inner(&joined, fallback_seq, depth + 1)
                {
                    return Some(Ok(batch));
                }
            }
            _ => {}
        }
    }

    None
}

fn parse_action_batch_value(val: &Value, fallback_seq: Option<u64>) -> Result<ActionBatch, BrainError> {
    let mut owned = val.clone();
    if let Some(obj) = owned.as_object_mut()
        && !obj.contains_key("observation_seq")
        && let Some(seq) = fallback_seq
    {
        obj.insert("observation_seq".into(), Value::from(seq));
    }
    let mut batch: ActionBatch = serde_json::from_value(owned)
        .map_err(|_| BrainError::InvalidOutput("ActionBatch schema mismatch".into()))?;
    if batch.actions.is_empty() {
        return Err(BrainError::InvalidOutput("ActionBatch contains zero actions".into()));
    }
    prompt::sanitize_action_batch(&mut batch);
    Ok(batch)
}

fn extract_fenced_blocks(text: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        let after_open = &rest[start + 3..];
        let Some(nl) = after_open.find('\n') else { break };
        let body = &after_open[nl + 1..];
        let Some(end) = body.find("```") else { break };
        blocks.push(body[..end].trim());
        rest = &body[end + 3..];
    }
    blocks
}

fn find_balanced_json_objects(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut results = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i;
            let mut depth = 0usize;
            let mut in_string = false;
            let mut escaped = false;
            while i < bytes.len() {
                let b = bytes[i];
                if in_string {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        in_string = false;
                    }
                } else {
                    match b {
                        b'"' => in_string = true,
                        b'{' => depth += 1,
                        b'}' => {
                            depth -= 1;
                            if depth == 0 {
                                results.push(&text[start..=i]);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
        }
        i += 1;
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use opal_core::{Action, QuestionPrompt, Target};

    #[test]
    fn model_name_mapping_and_t3_marker() {
        assert_eq!(cli_model_name(ModelId::ClaudeHaiku, false), Some("claude-haiku-5-5"));
        assert_eq!(cli_model_name(ModelId::ClaudeOpus, false), Some("claude-opus-5-5"));
        assert_eq!(cli_model_name(ModelId::GeminiNeon, false), Some("gemini-4-neon-low"));
        assert_eq!(cli_model_name(ModelId::GeminiNeon, true), Some("gemini-4-neon-high"));
        assert_eq!(cli_model_name(ModelId::CodexTerra, false), Some("gpt-6.1-terra"));
        assert_eq!(cli_model_name(ModelId::CodexAstra, false), Some("gpt-6.3-astra"));
        assert_eq!(cli_model_name(ModelId::T3Active, false), None);

        assert!(T3Delegation::is_t3_model(ModelId::T3Active));
        assert!(!T3Delegation::is_t3_model(ModelId::ClaudeHaiku));
        let marker = T3Delegation::new("Open LinkedIn");
        assert_eq!(marker.pipe_name, PIPE_NAME);
        assert_eq!(marker.task, "Open LinkedIn");
    }

    #[test]
    fn provider_commands_never_resume_prior_conversations() {
        let runner = CliBrainRunner::default();
        let claude = runner.build_claude_spec(ModelId::ClaudeHaiku, "turn".into(), None).unwrap();
        let gemini = runner.build_neon_spec(false, Path::new("prompt.txt"));
        let codex = runner.build_codex_spec(ModelId::CodexAstra, "turn".into(), Path::new("out.txt"), None).unwrap();
        assert!(claude.args.iter().any(|arg| arg == "--no-session-persistence"));
        assert!(codex.args.iter().any(|arg| arg == "--ephemeral"));
        assert!(gemini.args.iter().any(|arg| arg == "-p"));
        for spec in [&claude, &gemini, &codex] {
            assert!(!spec.args.iter().any(|arg| matches!(arg.as_str(),
                "resume" | "--continue" | "--conversation" | "--resume" | "--session-id" | "-r")));
        }
        // Codex uses -c for configuration, Claude and agy use it for continuation.
        assert!(!claude.args.iter().chain(&gemini.args).any(|arg| arg == "-c"));
    }

    #[test]
    fn command_specs_enforce_restricted_flags_and_strip_api_keys() {
        let runner = CliBrainRunner::new(RunnerConfig {
            claude_bin: Some(PathBuf::from("C:\\bin\\claude.exe")),
            agy_bin: Some(PathBuf::from("C:\\bin\\agy.exe")),
            codex_bin: Some(PathBuf::from("C:\\bin\\codex.cmd")),
            ..Default::default()
        });

        let claude = runner
            .build_claude_spec(ModelId::ClaudeHaiku, "turn".into(), None)
            .unwrap();
        assert_eq!(claude.program, PathBuf::from("C:\\bin\\claude.exe"));
        assert!(claude.args.contains(&"-p".to_string()));
        assert!(claude.args.contains(&"claude-haiku-5-5".to_string()));
        assert!(claude.args.contains(&"--restricted".to_string()));
        assert!(claude.args.contains(&"--no-session-persistence".to_string()));
        assert!(claude.args.windows(2).any(|args| args == ["--tools", ""]));
        assert!(claude.args.contains(&"json".to_string()));
        assert_eq!(claude.env_remove, crate::CLI_KEYS.to_vec());
        assert_eq!(claude.stdin_text.as_deref(), Some("turn"));

        let opus = runner
            .build_claude_spec(ModelId::ClaudeOpus, "turn".into(), None)
            .unwrap();
        assert!(opus.args.contains(&"claude-opus-5-5".to_string()));

        let neon_low = runner.build_neon_spec(false, Path::new("C:\\temp\\p.txt"));
        assert_eq!(neon_low.program, PathBuf::from("C:\\bin\\agy.exe"));
        assert!(neon_low.args.contains(&"gemini-4-neon-low".to_string()));
        assert_eq!(neon_low.stdin_file.as_deref(), Some(Path::new("C:\\temp\\p.txt")));
        assert_eq!(neon_low.env_remove, crate::CLI_KEYS.to_vec());

        let neon_high = runner.build_neon_spec(true, Path::new("C:\\temp\\p.txt"));
        assert!(neon_high.args.contains(&"gemini-4-neon-high".to_string()));

        let codex = runner
            .build_codex_spec(
                ModelId::CodexTerra,
                "prompt".into(),
                Path::new("C:\\temp\\out.txt"),
                Some(Path::new("C:\\temp\\shot.jpg")),
            )
            .unwrap();
        assert_eq!(codex.args[0], "exec");
        assert!(codex.args.contains(&"gpt-6.1-terra".to_string()));
        assert!(codex.args.contains(&"--ephemeral".to_string()));
        assert!(codex.args.contains(&"read-only".to_string()));
        assert!(codex.args.contains(&"C:\\temp\\shot.jpg".to_string()));
        assert_eq!(codex.args.last().map(String::as_str), Some("-"));
        assert_eq!(codex.env_remove, crate::CLI_KEYS.to_vec());

        let astra = runner
            .build_codex_spec(ModelId::CodexAstra, "p".into(), Path::new("C:\\temp\\out.txt"), None)
            .unwrap();
        assert!(astra.args.contains(&"gpt-6.3-astra".to_string()));
    }

    #[test]
    fn effort_levels_map_across_claude_neon_and_codex() {
        let runner = CliBrainRunner::new(RunnerConfig {
            claude_bin: Some(PathBuf::from("C:\\bin\\claude.exe")),
            agy_bin: Some(PathBuf::from("C:\\bin\\agy.exe")),
            codex_bin: Some(PathBuf::from("C:\\bin\\codex.cmd")),
            ..Default::default()
        });

        for (effort, expected_str, expected_neon) in [
            (EffortLevel::Low, "low", "gemini-4-neon-low"),
            (EffortLevel::Medium, "medium", "gemini-4-neon-medium"),
            (EffortLevel::High, "high", "gemini-4-neon-high"),
            (EffortLevel::XHigh, "xhigh", "gemini-4-neon-xhigh"),
        ] {
            assert_eq!(cli_model_name_for_effort(ModelId::GeminiNeon, effort), Some(expected_neon));

            let claude = runner
                .build_claude_spec_with_effort(ModelId::ClaudeOpus, effort, "turn".into(), None)
                .unwrap();
            let pos = claude.args.iter().position(|a| a == "--effort").expect("--effort flag");
            assert_eq!(claude.args[pos + 1], expected_str);

            let neon = runner.build_neon_spec_with_effort(effort, Path::new("C:\\temp\\p.txt"));
            assert!(neon.args.contains(&expected_neon.to_string()), "{:?}", neon.args);

            let codex = runner
                .build_codex_spec_with_effort(
                    ModelId::CodexAstra,
                    effort,
                    "prompt".into(),
                    Path::new("C:\\temp\\out.txt"),
                    None,
                )
                .unwrap();
            let cpos = codex.args.iter().position(|a| a == "-c").expect("-c flag");
            assert_eq!(codex.args[cpos + 1], format!("model_reasoning_effort={expected_str}"));
        }
    }

    #[test]
    fn extract_action_batch_handles_all_formats() {
        // 1. Bare JSON
        let bare = r#"{"observation_seq":5,"actions":[{"type":"click","target":{"element":3}},{"type":"type_text","text":"{hello}"}]}"#;
        let b = extract_action_batch(bare, None).unwrap();
        assert_eq!(b.observation_seq, 5);
        assert!(b.observe_after);
        assert_eq!(b.actions.len(), 2);

        // 2. Claude `--output-format json` envelope wrapping markdown fenced JSON
        let claude_env = r#"{
            "type": "result",
            "subtype": "success",
            "is_error": false,
            "result": "Plan:\n```json\n{\"observation_seq\":9,\"actions\":[{\"type\":\"press_keys\",\"keys\":[\"ctrl\",\"l\"]},{\"type\":\"type_text\",\"text\":\"https://linkedin.com\"}]}\n```"
        }"#;
        let b = extract_action_batch(claude_env, None).unwrap();
        assert_eq!(b.observation_seq, 9);
        assert_eq!(b.actions.len(), 2);

        // 3. Prose surrounding JSON with braces inside string values + missing observation_seq backfill
        let prose = r#"I will type a curly brace and finish. {"actions":[{"type":"type_text","text":"a {b} c"},{"type":"done","summary":"All set"}]} Done."#;
        let b = extract_action_batch(prose, Some(42)).unwrap();
        assert_eq!(b.observation_seq, 42);
        assert_eq!(b.actions[0], Action::TypeText { text: "a {b} c".into() });

        // 4. JSONL / Codex event stream
        let jsonl = concat!(
            r#"{"type":"thread.started","thread_id":"t1"}"#, "\n",
            r#"{"type":"item.completed","item":{"type":"agent_message","text":"{\"observation_seq\":3,\"actions\":[{\"type\":\"click\",\"target\":{\"x\":100,\"y\":200}}]}"}}"#
        );
        let b = extract_action_batch(jsonl, None).unwrap();
        assert_eq!(b.observation_seq, 3);
        assert_eq!(b.actions[0], Action::Click { target: Target::Point { x: 100, y: 200 } });

        // 5. Sanitizes AskUser parentheses and em dashes automatically
        let ask_raw = r#"{"observation_seq":2,"actions":[{"type":"ask_user","prompt":{"kind":"text","question":"Welches Gehalt (EUR) — grob?"}}]}"#;
        let b = extract_action_batch(ask_raw, None).unwrap();
        match &b.actions[0] {
            Action::AskUser { prompt: QuestionPrompt::Text { question } } => {
                assert!(prompt::is_clean_user_text(question), "{question}");
                assert_eq!(question, "Welches Gehalt EUR, grob?");
            }
            other => panic!("unexpected {other:?}"),
        }

        // 6. Rejects empty action list and CLI error envelope
        assert!(extract_action_batch(r#"{"observation_seq":1,"actions":[]}"#, None).is_err());
        let err = extract_action_batch(r#"{"is_error":true,"result":"You have hit your 5-hour usage limit"}"#, None).unwrap_err();
        assert!(matches!(err, BrainError::InvalidOutput(ref m) if is_unavailable_error(m)));
    }

    #[test]
    fn cli_rejects_stale_ungrounded_and_premature_plans_before_any_action() {
        let mut obs = ScreenObservation {
            seq: 5, window: None, url: None, elements: vec![], screenshot: None, blocked: None, visible_text: vec![], scan_ms: 0,
        };
        let click = |target| Action::Click { target };
        let plan = |seq, actions| ActionBatch { observation_seq: seq, actions, memory: None, observe_after: true, plan: None };
        let done = Action::Done { summary: "OK".into() };
        let wait = Action::WaitMs { ms: 100 };
        for batch in [
            plan(4, vec![done.clone()]),
            plan(5, vec![wait.clone(), click(Target::Element { element: 7 })]),
            plan(5, vec![click(Target::Point { x: 1, y: 1 })]),
            plan(5, vec![wait, done.clone()]),
        ] {
            assert!(matches!(validate_plan(batch, &obs), Err(BrainError::InvalidOutput(_))));
        }
        obs.screenshot = Some(opal_core::Screenshot {
            width: 100, height: 100, mime: "image/jpeg".into(), base64: "invalid!".into(),
            origin_x: 0, origin_y: 0, scale: 1.0,
        });
        assert!(write_temp_screenshot(&obs).is_err());
        let at = |x| plan(5, vec![click(Target::Point { x, y: 0 })]);
        assert!(validate_plan(at(-1), &obs).is_err());
        assert!(validate_plan(at(100), &obs).is_err());
        assert!(validate_plan(at(99), &obs).is_ok());
        assert!(validate_plan(plan(5, vec![done]), &obs).is_ok());
    }

    #[test]
    fn cli_diagnostics_never_echo_provider_output() {
        for line in ["opaque-sentinel", "429 opaque-sentinel", "quota opaque-sentinel"] {
            assert!(!safe_diagnostic(line).contains("opaque-sentinel"));
        }
    }

    #[test]
    fn unavailable_error_detection() {
        assert!(is_unavailable_error("Error 429: Rate limit exceeded"));
        assert!(is_unavailable_error("You've hit your 5-hour limit"));
        assert!(is_unavailable_error("Please login with `codex login`"));
        assert!(is_unavailable_error("Quota exceeded for gpt-6.3-astra"));
        assert!(!is_unavailable_error("syntax error on line 4"));
        for agy in ["Please sign in to continue.", "You are not signed in.", "Error: sign-in required", "Login required",
            "not logged in", "Authentication required for gemini-4-hydrogen"] {
            assert!(is_unavailable_error(agy), "{agy}");
            assert_eq!(safe_diagnostic(agy), "provider unavailable");
        }
    }

    #[test]
    fn temp_file_guard_cleans_up_on_drop() {
        let path = {
            let guard = TempFileGuard::create("opal-test-guard", "txt", b"hello").unwrap();
            assert!(guard.path().is_file());
            guard.path().to_path_buf()
        };
        assert!(!path.exists(), "temp file must be deleted on drop");
    }

    #[tokio::test]
    async fn t3_active_returns_delegation_marker_without_spawning() {
        let runner = CliBrainRunner::default();
        let (_tx, rx) = watch::channel(false);
        let req = PlanRequest {
            model: ModelId::T3Active,
            deep: false,
            effort: EffortLevel::Low,
            raw_model: None,
            raw_effort: None,
            task: "Check mail".into(),
            observation: ScreenObservation {
                seq: 1,
                window: None,
                url: None,
                elements: vec![],
                screenshot: None,
                blocked: None,
                visible_text: vec![],
                scan_ms: 0,
            },
            history: vec![],
            user_notes: vec![],
            memory: None,
            plan: Vec::new(),
            read_data: None,
            open_windows: vec![],
            monitor: None,
        };
        assert_eq!(runner.plan_batch(&req, rx).await, Err(BrainError::T3DelegationRequired));
    }

    #[tokio::test]
    async fn missing_binary_returns_brain_unavailable() {
        let runner = CliBrainRunner::new(RunnerConfig {
            codex_bin: Some(PathBuf::from("C:\\nonexistent\\opal_no_such_codex_bin.exe")),
            ..Default::default()
        });
        let (_tx, rx) = watch::channel(false);
        let req = PlanRequest {
            model: ModelId::CodexTerra,
            deep: false,
            effort: EffortLevel::Low,
            raw_model: None,
            raw_effort: None,
            task: "Open browser".into(),
            observation: ScreenObservation {
                seq: 1,
                window: None,
                url: None,
                elements: vec![],
                screenshot: None,
                blocked: None,
                visible_text: vec![],
                scan_ms: 0,
            },
            history: vec![],
            user_notes: vec![],
            memory: None,
            plan: Vec::new(),
            read_data: None,
            open_windows: vec![],
            monitor: None,
        };
        let err = runner.plan_batch(&req, rx).await.unwrap_err();
        assert!(matches!(err, BrainError::BrainUnavailable { model: ModelId::CodexTerra, .. }), "{err:?}");
    }

    #[tokio::test]
    async fn subprocess_cancel_kills_process_and_cleans_temp_file() {
        let (tx, rx) = watch::channel(false);
        let guard = TempFileGuard::create("opal-cancel-prompt", "txt", b"test prompt").unwrap();
        let prompt_path = guard.path().to_path_buf();

        let spec = CommandSpec {
            program: PathBuf::from("ping.exe"),
            args: vec!["-n".into(), "20".into(), "127.0.0.1".into()],
            env_remove: vec![],
            stdin_text: None,
            stdin_file: Some(prompt_path.clone()),
            output_file: None,
            workdir: None,
        };

        let handle = tokio::spawn(async move {
            let res = run_command_spec(ModelId::GeminiNeon, &spec, Duration::from_secs(10), rx).await;
            drop(guard);
            res
        });

        tokio::time::sleep(Duration::from_millis(120)).await;
        tx.send(true).unwrap();
        let res = tokio::time::timeout(Duration::from_secs(3), handle)
            .await
            .expect("cancel must terminate subprocess promptly")
            .unwrap();
        assert_eq!(res.unwrap_err(), BrainError::Cancelled);
        assert!(!prompt_path.exists(), "temp prompt file must be cleaned up immediately");
    }

    #[tokio::test]
    async fn subprocess_timeout_kills_process_and_rate_limit_maps_unavailable() {
        // Timeout kills long-running child cleanly.
        let (_tx, rx) = watch::channel(false);
        let spec = CommandSpec {
            program: PathBuf::from("ping.exe"),
            args: vec!["-n".into(), "20".into(), "127.0.0.1".into()],
            env_remove: vec![],
            stdin_text: None,
            stdin_file: None,
            output_file: None,
            workdir: None,
        };
        let err = run_command_spec(ModelId::ClaudeHaiku, &spec, Duration::from_millis(120), rx)
            .await
            .unwrap_err();
        assert_eq!(err, BrainError::Timeout);

        // Simulated Codex CLI exiting non-zero with rate-limit stderr -> BrainUnavailable.
        let script = TempFileGuard::create(
            "opal-fake-codex",
            "cmd",
            b"@echo off\r\necho Error 429: Rate limit exceeded for gpt-6.3-astra 1>&2\r\nexit /b 1\r\n",
        )
        .unwrap();
        let runner = CliBrainRunner::new(RunnerConfig {
            codex_bin: Some(script.path().to_path_buf()),
            timeout: Duration::from_secs(5),
            ..Default::default()
        });
        let (_tx2, rx2) = watch::channel(false);
        let req = PlanRequest {
            model: ModelId::CodexAstra,
            deep: false,
            effort: EffortLevel::Low,
            raw_model: None,
            raw_effort: None,
            task: "Open app".into(),
            observation: ScreenObservation {
                seq: 1,
                window: None,
                url: None,
                elements: vec![],
                screenshot: None,
                blocked: None,
                visible_text: vec![],
                scan_ms: 0,
            },
            history: vec![],
            user_notes: vec![],
            memory: None,
            plan: Vec::new(),
            read_data: None,
            open_windows: vec![],
            monitor: None,
        };
        let err = runner.plan_batch(&req, rx2).await.unwrap_err();
        assert!(
            matches!(err, BrainError::BrainUnavailable { model: ModelId::CodexAstra, ref reason } if reason.contains("429")),
            "{err:?}"
        );
        std::fs::write(script.path(), b"@echo off\r\necho {\"actions\":[{\"type\":\"done\",\"summary\":\"partial\"}]}\r\nexit /b 1\r\n").unwrap();
        let (_tx, rx) = watch::channel(false);
        assert!(matches!(runner.plan_batch(&req, rx).await, Err(BrainError::Process(_))));
    }

    #[test]
    fn dynamic_raw_models_dispatch_across_all_three_providers_with_security_flags() {
        let runner = CliBrainRunner::new(RunnerConfig {
            claude_bin: Some(PathBuf::from("C:\\bin\\claude.exe")),
            agy_bin: Some(PathBuf::from("C:\\bin\\agy.exe")),
            codex_bin: Some(PathBuf::from("C:\\bin\\codex.cmd")),
            ..Default::default()
        });

        // 1. Claude dynamic model (claude-sonnet-5-5 + max)
        let (c_res, c_spec) = runner
            .build_raw_spec(
                "claude-sonnet-5-5",
                "max",
                "turn prompt".into(),
                "combined".into(),
                None,
                None,
                Some(Path::new("C:\\temp\\shot.jpg")),
            )
            .unwrap();
        assert_eq!(c_res.provider, ProviderId::Claude);
        assert_eq!(c_spec.program, PathBuf::from("C:\\bin\\claude.exe"));
        let mpos = c_spec.args.iter().position(|a| a == "--model").unwrap();
        assert_eq!(c_spec.args[mpos + 1], "claude-sonnet-5-5");
        let epos = c_spec.args.iter().position(|a| a == "--effort").unwrap();
        assert_eq!(c_spec.args[epos + 1], "max");
        assert!(c_spec.args.contains(&"--restricted".to_string()));
        assert!(c_spec.args.contains(&"--no-session-persistence".to_string()));
        assert!(c_spec.args.windows(2).any(|args| args == ["--tools", "Read"]));
        assert_eq!(c_spec.env_remove, crate::CLI_KEYS.to_vec());
        assert_eq!(c_spec.stdin_text.as_deref(), Some("turn prompt"));

        // 2. Gemini dynamic model (gemini-4-carbon + high)
        let (g_res, g_spec) = runner
            .build_raw_spec(
                "gemini-4-carbon",
                "high",
                "turn".into(),
                "combined".into(),
                Some(Path::new("C:\\temp\\prompt.txt")),
                None,
                None,
            )
            .unwrap();
        assert_eq!(g_res.provider, ProviderId::Gemini);
        assert_eq!(g_spec.program, PathBuf::from("C:\\bin\\agy.exe"));
        let gmpos = g_spec.args.iter().position(|a| a == "--model").unwrap();
        assert_eq!(g_spec.args[gmpos + 1], "gemini-4-carbon-high");
        assert!(g_spec.args.contains(&"--disable-slash-commands".to_string()));
        assert_eq!(g_spec.env_remove, crate::CLI_KEYS.to_vec());
        assert_eq!(g_spec.stdin_file.as_deref(), Some(Path::new("C:\\temp\\prompt.txt")));

        // 3. Codex dynamic model (gpt-6.3-astra + ultra)
        let (x_res, x_spec) = runner
            .build_raw_spec(
                "gpt-6.3-astra",
                "ultra",
                "turn".into(),
                "combined prompt".into(),
                None,
                Some(Path::new("C:\\temp\\codex-out.txt")),
                Some(Path::new("C:\\temp\\shot.jpg")),
            )
            .unwrap();
        assert_eq!(x_res.provider, ProviderId::Codex);
        assert_eq!(x_spec.program, PathBuf::from("C:\\bin\\codex.cmd"));
        assert_eq!(x_spec.args[0], "exec");
        let xmpos = x_spec.args.iter().position(|a| a == "--model").unwrap();
        assert_eq!(x_spec.args[xmpos + 1], "gpt-6.3-astra");
        let cpos = x_spec.args.iter().position(|a| a == "-c").unwrap();
        assert_eq!(x_spec.args[cpos + 1], "model_reasoning_effort=ultra");
        assert!(x_spec.args.contains(&"--sandbox".to_string()));
        assert!(x_spec.args.contains(&"read-only".to_string()));
        assert!(x_spec.args.contains(&"--ephemeral".to_string()));
        assert_eq!(x_spec.env_remove, crate::CLI_KEYS.to_vec());
        assert_eq!(x_spec.stdin_text.as_deref(), Some("combined prompt"));
        assert_eq!(x_spec.args.last().map(String::as_str), Some("-"));
    }

    #[tokio::test]
    async fn plan_batch_dispatches_dynamic_raw_models_to_matching_provider_cli() {
        let args_log = TempFileGuard::reserve("opal-dyn-args", "txt");
        let log_path = args_log.path().display().to_string();

        // Fake CLI script that logs its received arguments and prints a valid ActionBatch JSON.
        let make_fake_cli = |prefix: &str, tag: &str| {
            let body = format!(
                "@echo off\r\necho {tag} %* >> \"{log_path}\"\r\necho {{\"observation_seq\":7,\"actions\":[{{\"type\":\"done\",\"summary\":\"{tag}\"}}]}}\r\n"
            );
            TempFileGuard::create(prefix, "cmd", body.as_bytes()).unwrap()
        };

        let agy_cli = make_fake_cli("opal-fake-agy", "GEMINI");
        let codex_cli = make_fake_cli("opal-fake-codex", "CODEX");
        let claude_sentinel = PathBuf::from("C:\\nonexistent\\opal_dynamic_claude_sentinel.exe");

        let runner = CliBrainRunner::new(RunnerConfig {
            claude_bin: Some(claude_sentinel.clone()),
            agy_bin: Some(agy_cli.path().to_path_buf()),
            codex_bin: Some(codex_cli.path().to_path_buf()),
            timeout: Duration::from_secs(10),
            ..Default::default()
        });

        let base_obs = ScreenObservation {
            seq: 7,
            window: None,
            url: None,
            elements: vec![],
            screenshot: None,
            blocked: None,
            visible_text: vec![],
            scan_ms: 1,
        };

        // 1. Gemini dynamic raw model (gemini-4-carbon + high) dispatches to agy with suffixed --model.
        let (_tx1, rx1) = watch::channel(false);
        let gemini_req = PlanRequest {
            model: ModelId::GeminiNeon,
            deep: true,
            effort: EffortLevel::High,
            raw_model: Some("gemini-4-carbon".into()),
            raw_effort: Some("high".into()),
            task: "Test dynamic gemini".into(),
            observation: base_obs.clone(),
            history: vec![],
            user_notes: vec![],
            memory: None,
            plan: Vec::new(),
            read_data: None,
            open_windows: vec![],
            monitor: None,
        };
        let g_batch = runner.plan_batch(&gemini_req, rx1).await.expect("gemini dynamic plan_batch");
        assert_eq!(g_batch.observation_seq, 7);
        assert_eq!(g_batch.actions, vec![Action::Done { summary: "GEMINI".into() }]);

        // 2. Codex dynamic raw model (gpt-6.3-astra + ultra) dispatches to codex with -c model_reasoning_effort=ultra.
        let (_tx2, rx2) = watch::channel(false);
        let codex_req = PlanRequest {
            model: ModelId::CodexAstra,
            deep: true,
            effort: EffortLevel::XHigh,
            raw_model: Some("gpt-6.3-astra".into()),
            raw_effort: Some("ultra".into()),
            task: "Test dynamic codex".into(),
            observation: base_obs.clone(),
            history: vec![],
            user_notes: vec![],
            memory: None,
            plan: Vec::new(),
            read_data: None,
            open_windows: vec![],
            monitor: None,
        };
        let x_batch = runner.plan_batch(&codex_req, rx2).await.expect("codex dynamic plan_batch");
        assert_eq!(x_batch.observation_seq, 7);
        assert_eq!(x_batch.actions, vec![Action::Done { summary: "CODEX".into() }]);

        let logged = std::fs::read_to_string(args_log.path()).expect("args log written");
        assert!(logged.contains("GEMINI") && logged.contains("--model gemini-4-carbon-high"), "{logged}");
        assert!(
            logged.contains("CODEX")
                && logged.contains("--model gpt-6.3-astra")
                && logged.contains("model_reasoning_effort=ultra"),
            "{logged}"
        );

        // 3. Claude dynamic raw model (claude-sonnet-5-5 + max) routes to claude_bin even if legacy model differs.
        let (_tx3, rx3) = watch::channel(false);
        let claude_req = PlanRequest {
            model: ModelId::ClaudeOpus,
            deep: true,
            effort: EffortLevel::XHigh,
            raw_model: Some("claude-sonnet-5-5".into()),
            raw_effort: Some("max".into()),
            task: "Test dynamic claude".into(),
            observation: base_obs,
            history: vec![],
            user_notes: vec![],
            memory: None,
            plan: Vec::new(),
            read_data: None,
            open_windows: vec![],
            monitor: None,
        };
        let err = runner.plan_batch(&claude_req, rx3).await.unwrap_err();
        assert!(
            matches!(
                err,
                BrainError::BrainUnavailable { ref reason, .. }
                    if reason.contains("opal_dynamic_claude_sentinel.exe")
            ),
            "{err:?}"
        );
    }
}
