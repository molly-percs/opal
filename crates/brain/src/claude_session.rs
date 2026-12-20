//! On-demand persistent `claude --input-format stream-json` session with idle reaper and Windows Job Object.
//!
//! Lifecycle: no child runs until [`ClaudeSessionManager::prewarm`] or the first
//! [`ClaudeSessionManager::plan_turn`]. The child dies on [`ClaudeSessionManager::shutdown`], after
//! `idle_timeout` without turns, on cancel or timeout, when the manager is dropped (`kill_on_drop`) and
//! when Opal's process ends by any path (kill-on-close job object). Idle Opal therefore runs no `claude.exe`.
//!
//! Context: every turn prompt from [`crate::prompt::format_turn_prompt`] is self-contained (task, history,
//! fresh observation), so the conversation the CLI keeps adds nothing but stale screens. Turns of one task
//! share the process anyway for a warm process and prompt cache. A new task never sees an old one:
//! `prewarm` and `plan_turn(.., fresh_session: true, ..)` recycle a process that already served a turn,
//! and [`MAX_TURNS_PER_PROCESS`] bounds growth inside a long task.
//!
//! Wire format, verified against `claude.exe` 2.1.337 with `-p --input-format stream-json
//! --output-format stream-json --verbose --include-partial-messages`: stdin takes one
//! `{"type":"user","message":{"role":"user","content":[{"type":"text","text":".."}]}}` per line; stdout
//! emits `system` (init, status), `rate_limit_event`, `stream_event` (API SSE events, text in
//! `content_block_delta` / `text_delta`), `assistant`, `user` (tool results) and one `result` per turn
//! (`subtype`, `is_error`, `api_error_status`, `result`). The process stays up for the next line.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use opal_core::{ActionBatch, ModelId};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::{Mutex, watch};

use crate::catalog::resolve_raw_model;
use crate::runner::{BrainError, extract_action_batch, is_unavailable_error};

/// Inactivity after which the warm `claude.exe` is killed.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(5 * 60);
/// A process that served this many turns is replaced before the next one.
pub const MAX_TURNS_PER_PROCESS: u32 = 20;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// One planned turn plus timings (milliseconds from the `plan_turn` call, cold start included).
#[derive(Debug, Clone, PartialEq)]
pub struct ClaudeTurnOutput {
    pub batch: ActionBatch,
    pub ttft_ms: u64,
    pub total_ms: u64,
    /// `true` when the turn ran on a process that was already up (prewarmed or from an earlier turn).
    pub reused_process: bool,
}

/// Owns at most one warm `claude.exe`. Clones share it.
#[derive(Clone)]
pub struct ClaudeSessionManager {
    inner: Arc<Inner>,
}

struct Inner {
    claude_bin: PathBuf,
    workdir: Option<PathBuf>,
    idle_timeout: Duration,
    slot: Mutex<Option<Session>>,
    /// Bumped by `shutdown`: aborts the turn in flight and stale prewarms.
    epoch: watch::Sender<u64>,
    #[cfg(test)]
    fake_args: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SessionKey {
    model: String,
    effort: String,
    allow_read_tool: bool,
}

struct Session {
    key: SessionKey,
    /// `kill_on_drop`, and tied to Opal's job object.
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    /// Recent stderr, only to classify an early exit; never logged.
    stderr_tail: Arc<std::sync::Mutex<String>>,
    turns_used: u32,
    last_used: Instant,
}

impl fmt::Debug for ClaudeSessionManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClaudeSessionManager").field("claude_bin", &self.inner.claude_bin).finish_non_exhaustive()
    }
}

impl SessionKey {
    fn new(model: &str, effort: &str, allow_read_tool: bool) -> Self {
        let resolved = resolve_raw_model("claude", model, effort);
        Self { model: resolved.cli_model, effort: resolved.effort, allow_read_tool }
    }

    /// A Read-enabled session also serves text-only turns.
    fn serves(&self, want: &SessionKey) -> bool {
        self.model == want.model && self.effort == want.effort && (self.allow_read_tool || !want.allow_read_tool)
    }

    fn args(&self) -> Vec<String> {
        let mut args: Vec<String> = [
            "-p", "--model", &self.model, "--input-format", "stream-json", "--output-format", "stream-json",
            "--verbose", "--include-partial-messages", "--restricted", "--no-session-persistence",
            "--permission-prompts", "none", "--disable-slash-commands",
        ]
        .map(String::from)
        .into();
        if !self.effort.is_empty() {
            args.extend(["--effort".into(), self.effort.clone()]);
        }
        args.extend(["--tools".into(), if self.allow_read_tool { "Read" } else { "" }.into()]);
        if self.allow_read_tool {
            // Screenshots are written to the temp dir, so one session reads every turn's screenshot.
            args.extend(["--add-dir".into(), std::env::temp_dir().display().to_string()]);
        }
        args.extend(["--system-prompt".into(), crate::prompt::system_prompt().to_string()]);
        args
    }
}

impl Session {
    async fn kill(mut self) {
        let _ = self.child.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await;
    }

    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Sends one user message and reads events up to its `result`. Returns that event and the ttft.
    async fn exchange(&mut self, model: ModelId, prompt: &str, started: Instant) -> Result<(Value, Option<u64>), BrainError> {
        let io_err = |e: io::Error| BrainError::Process(format!("claude stream-json pipe: {}", e.kind()));
        self.stdin.write_all(user_message(prompt).as_bytes()).await.map_err(io_err)?;
        self.stdin.flush().await.map_err(io_err)?;
        let mut ttft = None;
        loop {
            let Some(line) = self.stdout.next_line().await.map_err(io_err)? else {
                // Exited mid-turn: give stderr a moment to arrive, then classify without exposing it.
                let _ = tokio::time::timeout(Duration::from_millis(500), self.child.wait()).await;
                let tail = self.stderr_tail.lock().map(|t| t.clone()).unwrap_or_default();
                return Err(if is_unavailable_error(&tail) {
                    BrainError::BrainUnavailable { model, reason: "provider unavailable".into() }
                } else {
                    BrainError::Process("claude exited before its result".into())
                });
            };
            let Ok(event) = serde_json::from_str::<Value>(&line) else { continue };
            if event["type"] == "result" {
                return Ok((event, ttft));
            }
            if ttft.is_none() && is_text_chunk(&event) {
                ttft = Some(started.elapsed().as_millis() as u64);
            }
        }
    }
}

impl Inner {
    /// With the slot locked: keeps a session that serves `want`, else replaces it. Returns whether it was kept.
    /// `recycle_used_by`: also replace a session that served a turn at or before this instant.
    async fn ensure(self: &Arc<Self>, slot: &mut Option<Session>, want: &SessionKey, spawn_key: &SessionKey, recycle_used_by: Option<Instant>) -> Result<bool, BrainError> {
        let keep = slot.as_mut().is_some_and(|s| {
            let used = s.turns_used > 0 && recycle_used_by.is_some_and(|t| s.last_used <= t);
            s.key.serves(want) && s.turns_used < MAX_TURNS_PER_PROCESS && !used && s.alive()
        });
        if !keep {
            if let Some(old) = slot.take() {
                old.kill().await;
            }
            *slot = Some(self.spawn(spawn_key.clone())?);
        }
        Ok(keep)
    }

    fn spawn(self: &Arc<Self>, key: SessionKey) -> Result<Session, BrainError> {
        #[cfg(test)]
        let args = self.fake_args.clone().unwrap_or_else(|| key.args());
        #[cfg(not(test))]
        let args = key.args();
        let mut cmd = crate::subscription_command(&self.claude_bin);
        cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        if let Some(dir) = &self.workdir {
            cmd.current_dir(dir);
        }
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let mut child = cmd.spawn().map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => BrainError::BrainUnavailable {
                model: model_id(&key.model),
                reason: format!("CLI not found: {}", self.claude_bin.display()),
            },
            kind => BrainError::Process(format!("spawn claude: {kind}")),
        })?;
        #[cfg(windows)]
        kill_with_opal(&child);
        let (Some(stdin), Some(stdout), Some(stderr)) = (child.stdin.take(), child.stdout.take(), child.stderr.take()) else {
            return Err(BrainError::Process("claude pipes missing".into()));
        };
        let stderr_tail = Arc::new(std::sync::Mutex::new(String::new()));
        let tail = stderr_tail.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(mut tail) = tail.lock() else { return };
                if tail.len() > 4096 {
                    tail.clear();
                }
                tail.push_str(&line);
                tail.push('\n');
            }
        });
        self.reap_when_idle(child.id());
        tracing::debug!(read_tool = key.allow_read_tool, "claude stream-json session started");
        Ok(Session { key, child, stdin, stdout: BufReader::new(stdout).lines(), stderr_tail, turns_used: 0, last_used: Instant::now() })
    }

    /// Kills session `pid` after `idle_timeout` without turns; ends early once it is gone or replaced.
    fn reap_when_idle(self: &Arc<Self>, pid: Option<u32>) {
        let (weak, idle) = (Arc::downgrade(self), self.idle_timeout);
        tokio::spawn(async move {
            let mut wait = idle;
            loop {
                tokio::time::sleep(wait).await;
                let Some(inner) = weak.upgrade() else { return };
                let mut slot = inner.slot.lock().await;
                let Some(session) = slot.as_ref().filter(|s| s.child.id() == pid) else { return };
                let idle_for = session.last_used.elapsed();
                if idle_for < idle {
                    wait = idle - idle_for;
                    continue;
                }
                let session = slot.take();
                drop(slot);
                if let Some(session) = session {
                    session.kill().await;
                }
                tracing::info!(idle_s = idle.as_secs(), "claude stream-json session idle; stopped");
                return;
            }
        });
    }
}

impl ClaudeSessionManager {
    /// Starts nothing: no process until [`prewarm`](Self::prewarm) or [`plan_turn`](Self::plan_turn).
    pub fn new(claude_bin: PathBuf, workdir: Option<PathBuf>, idle_timeout: Duration) -> Self {
        Self {
            inner: Arc::new(Inner {
                claude_bin,
                workdir,
                idle_timeout,
                slot: Mutex::new(None),
                epoch: watch::Sender::new(0),
                #[cfg(test)]
                fake_args: None,
            }),
        }
    }

    /// Starts a fresh `claude.exe` for `(model, effort, allow_read_tool)` in the background, so turn 1 of
    /// the coming task skips the cold start. Keeps an unused matching process; replaces a used one, so the
    /// new task starts with an empty conversation. Never blocks; no-op outside a Tokio runtime.
    pub fn prewarm(&self, model: String, effort: String, allow_read_tool: bool) {
        let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
        let key = SessionKey::new(&model, &effort, allow_read_tool);
        let (inner, epoch, requested) = (self.inner.clone(), *self.inner.epoch.borrow(), Instant::now());
        rt.spawn(async move {
            let mut slot = inner.slot.lock().await;
            if *inner.epoch.borrow() != epoch {
                return; // shut down after this prewarm was requested
            }
            // Only turns before this request belong to an old task; one queued ahead of us is the new task's.
            match inner.ensure(&mut slot, &key, &key, Some(requested)).await {
                Ok(_) => {
                    if let Some(s) = slot.as_mut() {
                        s.last_used = Instant::now();
                    }
                }
                Err(e) => tracing::warn!(error = error_kind(&e), "claude prewarm failed"),
            }
        });
    }

    /// Kills the warm `claude.exe` now and aborts a turn in flight with [`BrainError::Cancelled`].
    pub async fn shutdown(&self) {
        self.inner.epoch.send_modify(|e| *e += 1);
        let session = self.inner.slot.lock().await.take();
        if let Some(session) = session {
            session.kill().await;
        }
    }

    /// Plans one turn on the warm process, starting or replacing it when the model or effort changed, it
    /// died, it hit [`MAX_TURNS_PER_PROCESS`], or `fresh_session` is set and it already served a turn
    /// (pass `true` on turn 1 of a task). A new process gets the Read tool and `--add-dir <temp_dir>`, so
    /// text-only and screenshot turns share it; `screenshot_path` must be inside `std::env::temp_dir()`.
    /// Cancel, `shutdown` and timeout kill the process at once.
    #[allow(clippy::too_many_arguments)]
    pub async fn plan_turn(
        &self,
        model: &str,
        effort: &str,
        turn_prompt: &str,
        screenshot_path: Option<&Path>,
        fresh_session: bool,
        timeout: Duration,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<ClaudeTurnOutput, BrainError> {
        if *cancel.borrow() {
            return Err(BrainError::Cancelled);
        }
        if screenshot_path.is_some_and(|p| !p.starts_with(std::env::temp_dir())) {
            return Err(BrainError::Process("screenshot must be in the temp dir".into()));
        }
        let started = Instant::now();
        let want = SessionKey::new(model, effort, screenshot_path.is_some());
        let spawn_key = SessionKey { allow_read_tool: true, ..want.clone() };
        let model_id = model_id(&want.model);
        let mut epoch = self.inner.epoch.subscribe();
        let mut slot = self.inner.slot.lock().await;

        let turn = async {
            let recycle = fresh_session.then(Instant::now);
            let reused = self.inner.ensure(&mut slot, &want, &spawn_key, recycle).await?;
            let session = slot.as_mut().ok_or_else(|| BrainError::Process("no claude session".into()))?;
            let (event, ttft) = session.exchange(model_id, turn_prompt, started).await?;
            session.turns_used += 1;
            session.last_used = Instant::now();
            Ok::<_, BrainError>((event, ttft, reused))
        };
        let result = tokio::select! {
            biased;
            _ = wait_cancelled(&mut cancel) => Err(BrainError::Cancelled),
            _ = epoch.changed() => Err(BrainError::Cancelled),
            _ = tokio::time::sleep(timeout) => Err(BrainError::Timeout),
            r = turn => r,
        };
        let (event, ttft, reused_process) = match result {
            Ok(done) => done,
            Err(e) => {
                // Mid-turn state is unknown: never reuse it.
                if let Some(session) = slot.take() {
                    session.kill().await;
                }
                tracing::debug!(error = error_kind(&e), total_ms = started.elapsed().as_millis() as u64, "claude turn failed");
                return Err(e);
            }
        };
        drop(slot);
        let total_ms = started.elapsed().as_millis() as u64;
        let ttft_ms = ttft.unwrap_or(total_ms);
        tracing::debug!(ttft_ms, total_ms, reused_process, "claude stream-json turn");
        let batch = batch_from_result(model_id, &event)?;
        Ok(ClaudeTurnOutput { batch, ttft_ms, total_ms, reused_process })
    }
}

/// One NDJSON line (newline included) carrying `prompt` as a user message.
fn user_message(prompt: &str) -> String {
    let msg = json!({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": prompt}]}});
    format!("{msg}\n")
}

/// First visible model text: a streamed `text_delta`, or a complete `assistant` text block.
fn is_text_chunk(event: &Value) -> bool {
    match event["type"].as_str() {
        Some("stream_event") => event["event"]["type"] == "content_block_delta" && event["event"]["delta"]["type"] == "text_delta",
        Some("assistant") => event["message"]["content"].as_array().is_some_and(|c| c.iter().any(|b| b["type"] == "text")),
        _ => false,
    }
}

fn batch_from_result(model: ModelId, event: &Value) -> Result<ActionBatch, BrainError> {
    let text = event["result"].as_str().unwrap_or_default();
    let unavailable = || BrainError::BrainUnavailable { model, reason: "provider unavailable".into() };
    if event["is_error"] == true || event["subtype"].as_str().is_some_and(|s| s != "success") {
        let diagnostic = format!("{text} {}", event["api_error_status"]);
        if is_unavailable_error(&diagnostic) {
            return Err(unavailable());
        }
        let subtype = event["subtype"].as_str().filter(|s| s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
        return Err(BrainError::Process(format!("claude turn failed: {}", subtype.unwrap_or("error"))));
    }
    extract_action_batch(text, None).map_err(|e| match e {
        BrainError::InvalidOutput(_) if is_unavailable_error(text) => unavailable(),
        e => e,
    })
}

fn model_id(cli_model: &str) -> ModelId {
    if cli_model.contains("opus") { ModelId::ClaudeOpus } else { ModelId::ClaudeHaiku }
}

fn error_kind(e: &BrainError) -> &'static str {
    match e {
        BrainError::BrainUnavailable { .. } => "unavailable",
        BrainError::T3DelegationRequired => "t3",
        BrainError::Cancelled => "cancelled",
        BrainError::Timeout => "timeout",
        BrainError::InvalidOutput(_) => "invalid_output",
        BrainError::Process(_) => "process",
    }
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
    std::future::pending::<()>().await; // sender dropped: never a spurious cancel
}

/// Ties the child to Opal's process with a kill-on-close job object: Windows ends it when Opal exits or
/// crashes, also on paths that skip destructors.
#[cfg(windows)]
fn kill_with_opal(child: &Child) {
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
    };
    use windows::core::PCWSTR;
    // One job for the whole process. Its handle is never closed: the OS closes it when Opal ends.
    static JOB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let job = *JOB.get_or_init(|| {
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: plain Win32 calls with a valid, correctly sized struct; null attributes and name are allowed.
        unsafe {
            let Ok(job) = CreateJobObjectW(None, PCWSTR::null()) else { return 0 };
            let set = SetInformationJobObject(job, JobObjectExtendedLimitInformation, (&raw const info).cast(), size_of_val(&info) as u32);
            if set.is_ok() { job.0 as usize } else { 0 }
        }
    });
    // SAFETY: `job` is a live job handle and `h` the child's process handle, both owned by this process.
    let tied = job != 0
        && child.raw_handle().is_some_and(|h| unsafe { AssignProcessToJobObject(HANDLE(job as *mut _), HANDLE(h)) }.is_ok());
    if !tied {
        tracing::warn!("claude session not tied to Opal's process; it may outlive a crash");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_message_is_one_ndjson_line() {
        let line = user_message("Zeile 1\nline \"2\" {x}");
        assert!(line.ends_with('\n') && line.matches('\n').count() == 1);
        let v: Value = serde_json::from_str(line.trim_end()).unwrap();
        assert_eq!(v["type"], "user");
        assert_eq!(v["message"]["role"], "user");
        assert_eq!(v["message"]["content"][0]["type"], "text");
        assert_eq!(v["message"]["content"][0]["text"], "Zeile 1\nline \"2\" {x}");
    }

    #[test]
    fn args_match_live_cli_flags() {
        let key = SessionKey::new("claude-haiku-5-5", "low", true);
        let args = key.args();
        let pair = |a: &str, b: &str| args.windows(2).any(|w| w[0] == a && w[1] == b);
        assert_eq!(args[0], "-p");
        assert!(pair("--model", "claude-haiku-5-5") && pair("--effort", "low") && pair("--tools", "Read"));
        assert!(pair("--input-format", "stream-json") && pair("--output-format", "stream-json"));
        assert!(pair("--permission-prompts", "none"));
        assert!(pair("--add-dir", &std::env::temp_dir().display().to_string()));
        for flag in ["--verbose", "--include-partial-messages", "--restricted", "--no-session-persistence", "--disable-slash-commands", "--system-prompt"] {
            assert!(args.iter().any(|a| a == flag), "{flag}");
        }
        assert!(!args.iter().any(|a| matches!(a.as_str(), "--resume" | "--continue" | "--session-id")));

        let text_only = SessionKey::new("claude-haiku-5-5", "", false).args();
        assert!(text_only.windows(2).any(|w| w == ["--tools", ""]));
        assert!(!text_only.iter().any(|a| a == "--add-dir" || a == "--effort"));
    }

    #[test]
    fn read_session_serves_text_turns_only_for_same_model_and_effort() {
        let read = SessionKey::new("claude-haiku-5-5", "low", true);
        assert!(read.serves(&SessionKey::new("claude-haiku-5-5", "low", false)));
        assert!(!read.serves(&SessionKey::new("claude-haiku-5-5", "high", false)));
        assert!(!read.serves(&SessionKey::new("claude-opus-5-5", "low", true)));
        assert!(!SessionKey::new("claude-haiku-5-5", "low", false).serves(&read));
    }

    #[test]
    fn parses_stream_events_and_results() {
        let delta = json!({"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"{"}}});
        let start = json!({"type":"stream_event","event":{"type":"message_start","message":{"content":[]}}});
        let assistant = json!({"type":"assistant","message":{"content":[{"type":"text","text":"hi"}]}});
        let tool = json!({"type":"assistant","message":{"content":[{"type":"tool_use","name":"Read"}]}});
        assert!(is_text_chunk(&delta) && is_text_chunk(&assistant));
        for other in [start, tool, json!({"type":"system","subtype":"init"}), json!({"type":"rate_limit_event"})] {
            assert!(!is_text_chunk(&other), "{other}");
        }

        let ok = json!({"type":"result","subtype":"success","is_error":false,"api_error_status":null,
            "result":"```json\n{\"observation_seq\":4,\"actions\":[{\"type\":\"done\",\"summary\":\"ok\"}]}\n```"});
        let batch = batch_from_result(ModelId::ClaudeHaiku, &ok).unwrap();
        assert_eq!((batch.observation_seq, batch.actions.len()), (4, 1));

        let limit = json!({"type":"result","subtype":"success","is_error":true,"api_error_status":null,"result":"You've hit your limit · resets 5pm"});
        let status_429 = json!({"type":"result","subtype":"success","is_error":true,"api_error_status":429,"result":"API Error"});
        let login = json!({"type":"result","subtype":"success","is_error":true,"result":"Not logged in · Please run /login"});
        for e in [limit, status_429, login] {
            assert!(matches!(batch_from_result(ModelId::ClaudeOpus, &e), Err(BrainError::BrainUnavailable { model: ModelId::ClaudeOpus, .. })), "{e}");
        }
        let max_turns = json!({"type":"result","subtype":"error_max_turns","is_error":true,"result":"secret prompt text"});
        assert_eq!(batch_from_result(ModelId::ClaudeHaiku, &max_turns), Err(BrainError::Process("claude turn failed: error_max_turns".into())));
        let prose = json!({"type":"result","subtype":"success","is_error":false,"result":"I cannot help"});
        assert!(matches!(batch_from_result(ModelId::ClaudeHaiku, &prose), Err(BrainError::InvalidOutput(_))));
    }

    #[tokio::test]
    async fn new_manager_runs_nothing() {
        let m = ClaudeSessionManager::new("claude-does-not-exist.exe".into(), None, IDLE_TIMEOUT);
        assert!(m.inner.slot.lock().await.is_none());
        m.shutdown().await;
        let (_tx, rx) = watch::channel(false);
        let err = m.plan_turn("claude-haiku-5-5", "low", "x", None, true, Duration::from_secs(5), rx).await.unwrap_err();
        assert!(matches!(err, BrainError::BrainUnavailable { .. }), "{err:?}");
        assert!(m.inner.slot.lock().await.is_none());
    }

    #[tokio::test]
    async fn screenshot_outside_temp_dir_is_refused() {
        let m = ClaudeSessionManager::new("unused".into(), None, IDLE_TIMEOUT);
        let (_tx, rx) = watch::channel(false);
        let err = m.plan_turn("claude-haiku-5-5", "low", "x", Some(Path::new("Z:\\elsewhere\\s.png")), false, Duration::from_secs(1), rx).await;
        assert!(matches!(err, Err(BrainError::Process(_))));
        assert!(m.inner.slot.lock().await.is_none());
    }

    /// Stand-in CLI: answers each NDJSON line with a delta and a `result` whose `observation_seq` counts
    /// the turns this process served. `HANG` never answers, `LIMIT` returns a rate-limit error.
    #[cfg(windows)]
    fn fake(idle: Duration) -> ClaudeSessionManager {
        use base64::Engine;
        let script = r#"
$n = 0
while ($null -ne ($l = [Console]::In.ReadLine())) {
  $n++
  if ($l -match 'HANG') { Start-Sleep 120 }
  if ($l -match 'LIMIT') {
    [Console]::Out.WriteLine('{"type":"result","subtype":"success","is_error":true,"api_error_status":429,"result":"You have hit your limit"}')
  } else {
    [Console]::Out.WriteLine('{"type":"system","subtype":"status"}')
    [Console]::Out.WriteLine('{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"x"}}}')
    [Console]::Out.WriteLine('{"type":"result","subtype":"success","is_error":false,"result":"{\"observation_seq\":' + $n + ',\"actions\":[{\"type\":\"done\",\"summary\":\"ok\"}]}"}')
  }
  [Console]::Out.Flush()
}"#;
        let utf16: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let encoded = base64::engine::general_purpose::STANDARD.encode(utf16);
        let mut m = ClaudeSessionManager::new("powershell.exe".into(), None, idle);
        Arc::get_mut(&mut m.inner).unwrap().fake_args =
            Some(["-NoProfile", "-NonInteractive", "-EncodedCommand", &encoded].map(String::from).into());
        m
    }

    #[cfg(windows)]
    fn alive(pid: u32) -> bool {
        let out = std::process::Command::new("tasklist").args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"]).output().unwrap();
        String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\""))
    }

    #[cfg(windows)]
    async fn pid(m: &ClaudeSessionManager) -> Option<u32> {
        m.inner.slot.lock().await.as_ref().and_then(|s| s.child.id())
    }

    #[cfg(windows)]
    async fn turn(m: &ClaudeSessionManager, prompt: &str, fresh: bool) -> Result<ClaudeTurnOutput, BrainError> {
        let (_tx, rx) = watch::channel(false);
        m.plan_turn("claude-haiku-5-5", "low", prompt, None, fresh, Duration::from_secs(30), rx).await
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn turns_reuse_the_process_and_fresh_session_recycles_it() {
        let m = fake(IDLE_TIMEOUT);
        let first = turn(&m, "task A turn 1", true).await.unwrap();
        assert!(!first.reused_process);
        assert_eq!(first.batch.observation_seq, 1);
        assert!(first.ttft_ms <= first.total_ms);
        let pid_a = pid(&m).await.unwrap();

        let second = turn(&m, "task A turn 2", false).await.unwrap();
        assert!(second.reused_process);
        assert_eq!(second.batch.observation_seq, 2, "same conversation");
        assert_eq!(pid(&m).await, Some(pid_a));

        let next_task = turn(&m, "task B turn 1", true).await.unwrap();
        assert!(!next_task.reused_process);
        assert_eq!(next_task.batch.observation_seq, 1, "task B must not continue task A's conversation");
        let pid_b = pid(&m).await.unwrap();
        assert_ne!(pid_b, pid_a);
        assert!(!alive(pid_a));

        // Prewarm for task C replaces task B's used process with an empty, warm one.
        m.prewarm("claude-haiku-5-5".into(), "low".into(), true);
        tokio::time::sleep(Duration::from_millis(300)).await;
        let task_c = turn(&m, "task C turn 1", true).await.unwrap();
        assert!(task_c.reused_process);
        assert_eq!(task_c.batch.observation_seq, 1);
        assert_ne!(pid(&m).await, Some(pid_b));
        m.shutdown().await;
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn prewarmed_process_serves_turn_one_and_shutdown_kills_it() {
        let m = fake(IDLE_TIMEOUT);
        m.prewarm("claude-haiku-5-5".into(), "low".into(), false);
        m.prewarm("claude-haiku-5-5".into(), "low".into(), false); // coalesced: same process
        tokio::time::sleep(Duration::from_millis(300)).await;
        let warm = pid(&m).await.expect("prewarm started a process");
        let out = turn(&m, "turn 1", true).await.unwrap();
        assert!(out.reused_process);
        assert_eq!(out.batch.observation_seq, 1);
        assert_eq!(pid(&m).await, Some(warm));

        m.shutdown().await;
        assert!(m.inner.slot.lock().await.is_none());
        assert!(!alive(warm));
        // A prewarm requested before shutdown but queued behind it must not start anything.
        m.prewarm("claude-haiku-5-5".into(), "low".into(), false);
        m.shutdown().await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(m.inner.slot.lock().await.is_none());
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn cancel_timeout_and_shutdown_kill_a_turn_in_flight() {
        let m = fake(IDLE_TIMEOUT);
        turn(&m, "warm", true).await.unwrap();
        let victim = pid(&m).await.unwrap();
        let (tx, rx) = watch::channel(false);
        let t0 = Instant::now();
        let canceller = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            tx.send(true).unwrap();
            tx
        });
        let err = m.plan_turn("claude-haiku-5-5", "low", "HANG", None, false, Duration::from_secs(60), rx).await;
        assert_eq!(err, Err(BrainError::Cancelled));
        assert!(t0.elapsed() < Duration::from_secs(5));
        assert!(m.inner.slot.lock().await.is_none());
        assert!(!alive(victim));
        drop(canceller.await);

        let (_tx, rx) = watch::channel(false);
        let err = m.plan_turn("claude-haiku-5-5", "low", "HANG", None, false, Duration::from_millis(1500), rx).await;
        assert_eq!(err, Err(BrainError::Timeout));
        assert!(m.inner.slot.lock().await.is_none());

        let m2 = m.clone();
        let stopper = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(1500)).await;
            m2.shutdown().await;
        });
        let t0 = Instant::now();
        assert_eq!(turn(&m, "HANG", false).await, Err(BrainError::Cancelled));
        assert!(t0.elapsed() < Duration::from_secs(10));
        stopper.await.unwrap();
        assert!(m.inner.slot.lock().await.is_none());
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn rate_limit_result_maps_to_unavailable() {
        let m = fake(IDLE_TIMEOUT);
        assert!(matches!(turn(&m, "LIMIT", true).await, Err(BrainError::BrainUnavailable { .. })));
        m.shutdown().await;
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn idle_reaper_kills_the_process() {
        let m = fake(Duration::from_millis(1500));
        turn(&m, "turn", true).await.unwrap();
        let p = pid(&m).await.unwrap();
        tokio::time::sleep(Duration::from_millis(700)).await;
        turn(&m, "keeps it alive", false).await.unwrap();
        tokio::time::sleep(Duration::from_millis(1000)).await;
        assert_eq!(pid(&m).await, Some(p), "reaped while in use");
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert!(m.inner.slot.lock().await.is_none(), "idle process kept running");
        assert!(!alive(p));
    }

    /// Live: two turns on one real `claude.exe`. Costs a little quota, so opt in with `--ignored`.
    #[tokio::test]
    #[ignore]
    async fn live_claude_keeps_one_process_across_turns() {
        let bin = crate::runner::CliBrainRunner::new(Default::default()).resolve_claude_bin();
        let m = ClaudeSessionManager::new(bin, None, IDLE_TIMEOUT);
        m.prewarm("claude-haiku-5-5".into(), "low".into(), true);
        tokio::time::sleep(Duration::from_secs(3)).await; // as when voice mode opens ahead of the first turn
        let ask = |seq: u64| format!("Reply with exactly this JSON and nothing else: {{\"observation_seq\":{seq},\"actions\":[{{\"type\":\"done\",\"summary\":\"ok\"}}]}}");
        for (i, seq) in [7u64, 8].into_iter().enumerate() {
            let (_tx, rx) = watch::channel(false);
            let out = m.plan_turn("claude-haiku-5-5", "low", &ask(seq), None, i == 0, Duration::from_secs(90), rx).await.unwrap();
            eprintln!("turn {i}: ttft_ms={} total_ms={} reused={}", out.ttft_ms, out.total_ms, out.reused_process);
            assert!(out.reused_process);
            assert_eq!(out.batch.observation_seq, seq);
        }
        m.shutdown().await;
    }
}
