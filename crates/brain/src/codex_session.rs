//! One initialized app-server per active Opal session. Each plan gets a new ephemeral thread.
//! A turn owns the transport exclusively. Dropping an unfinished future drops the job too.

use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex as StdMutex},
    time::{Duration, Instant},
};

use opal_core::{ActionBatch, ModelId};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, Lines},
    process::Child,
    sync::{Mutex, oneshot, watch},
    task::JoinHandle,
    time::{sleep, timeout as bounded},
};

use crate::runner::{BrainError, extract_action_batch, is_unavailable_error};

pub const IDLE_TIMEOUT: Duration = Duration::from_secs(5 * 60);
pub const RETRY_AFTER: Duration = Duration::from_secs(30);
const START_TIMEOUT: Duration = Duration::from_secs(10);
const INTERRUPT_GRACE: Duration = Duration::from_millis(350);

#[derive(Debug)]
pub struct CodexTurnOutput {
    pub batch: ActionBatch,
    pub ttft_ms: u64,
    pub total_ms: u64,
    pub reused_process: bool,
}

#[derive(Clone)]
pub struct CodexSessionManager(Arc<Inner>);

impl std::fmt::Debug for CodexSessionManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodexSessionManager")
            .field("idle_timeout", &self.0.idle_timeout)
            .finish_non_exhaustive()
    }
}

struct Inner {
    program: PathBuf,
    workdir: Option<PathBuf>,
    idle_timeout: Duration,
    session: Arc<Mutex<Option<Idle>>>,
    shutdown: watch::Sender<()>,
    retry_at: StdMutex<Option<Instant>>,
    #[cfg(test)]
    mock: Option<tokio::sync::mpsc::UnboundedSender<tokio::io::DuplexStream>>,
}

impl CodexSessionManager {
    pub fn new(codex_bin: PathBuf, workdir: Option<PathBuf>, idle_timeout: Duration) -> Self {
        Self(Arc::new(Inner {
            program: codex_bin,
            workdir,
            idle_timeout,
            session: Arc::default(),
            shutdown: watch::Sender::new(()),
            retry_at: StdMutex::new(None),
            #[cfg(test)]
            mock: None,
        }))
    }

    pub fn is_temporarily_disabled(&self) -> bool {
        self.0
            .retry_at
            .lock()
            .unwrap()
            .is_some_and(|at| Instant::now() < at)
    }

    /// Call from a Tokio runtime. The handshake is model-independent, so effort
    /// and model selection take effect when the caller submits a plan.
    pub fn prewarm(&self, model: String, _effort: String) {
        let mut stop = self.0.shutdown.subscribe();
        let Ok(mut slot) = self.0.session.clone().try_lock_owned() else {
            return;
        };
        if self.is_temporarily_disabled() {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let manager = self.clone();
        runtime.spawn(async move {
            tokio::select! {
                biased;
                _ = stop.changed() => {}
                result = manager.acquire(&mut slot, &model) => {
                    if let Ok((session, _)) = result {
                        *slot = Some(session.park(manager.0.idle_timeout));
                    }
                }
            }
        });
    }

    /// Wake active and queued calls before waiting for exclusive ownership of the session.
    pub async fn shutdown(&self) {
        self.0.shutdown.send_replace(());
        let mut slot = self.0.session.lock().await;
        if let Some(idle) = slot.take() {
            idle.task.abort();
            let _ = idle.task.await;
        }
    }

    async fn acquire(
        &self,
        slot: &mut Option<Idle>,
        model: &str,
    ) -> Result<(Session, bool), BrainError> {
        if let Some(idle) = slot.take() {
            let _ = idle.wake.send(());
            if let Ok(Some(mut session)) = idle.task.await
                && session.alive()
            {
                return Ok((session, true));
            }
        }
        if self.is_temporarily_disabled() {
            return Err(process_error("app-server startup backoff"));
        }
        let start = async {
            let mut session = self.0.spawn()?;
            session.initialize(model).await?;
            Ok((session, false))
        };
        let result = bounded(START_TIMEOUT, start)
            .await
            .unwrap_or_else(|_| Err(process_error("app-server initialization timeout")));
        if result.is_err() {
            *self.0.retry_at.lock().unwrap() = Some(Instant::now() + RETRY_AFTER);
        }
        result
    }

    pub async fn plan_turn(
        &self,
        model: &str,
        effort: &str,
        turn_prompt: &str,
        screenshot_path: Option<&Path>,
        timeout: Duration,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<CodexTurnOutput, BrainError> {
        let started = Instant::now();
        let mut stop = self.0.shutdown.subscribe();
        let deadline = sleep(timeout);
        tokio::pin!(deadline);
        let acquire = async {
            let mut slot = self.0.session.lock().await;
            let (session, reused) = self.acquire(&mut slot, model).await?;
            Ok::<_, BrainError>((slot, session, reused))
        };
        let (mut slot, mut session, reused_process) = tokio::select! {
            biased;
            _ = stop.changed() => return Err(BrainError::Cancelled),
            _ = cancelled(&mut cancel) => return Err(BrainError::Cancelled),
            _ = &mut deadline => return Err(BrainError::Timeout),
            result = acquire => result?,
        };

        let mut turn = Turn::default();
        let interruption = tokio::select! {
            biased;
            _ = stop.changed() => return Err(BrainError::Cancelled),
            _ = cancelled(&mut cancel) => Some(BrainError::Cancelled),
            _ = &mut deadline => Some(BrainError::Timeout),
            result = session.run(&mut turn, model, effort, turn_prompt, screenshot_path, started) => {
                result?;
                None
            },
        };
        if let Some(err) = interruption {
            // An interrupt acknowledgement alone doesn't mean the model stopped.
            if let Some(id) = &turn.id {
                tokio::select! {
                    _ = stop.changed() => {}
                    _ = bounded(INTERRUPT_GRACE, session.interrupt(&turn.thread, id)) => {}
                }
            }
            // Discard the transport even after a clean interrupt. A cancelled write
            // could have left a partial frame or a late response in either pipe.
            return Err(err);
        }
        *slot = Some(session.park(self.0.idle_timeout));
        drop(slot);

        let batch = extract_action_batch(&turn.text, None).map_err(|error| {
            if is_unavailable_error(&turn.text) {
                unavailable(model)
            } else {
                error
            }
        })?;
        let total_ms = started.elapsed().as_millis() as u64;
        let ttft_ms = turn.ttft.unwrap_or(total_ms);
        tracing::debug!(ttft_ms, total_ms, reused_process, "codex turn");
        Ok(CodexTurnOutput {
            batch,
            ttft_ms,
            total_ms,
            reused_process,
        })
    }
}

async fn cancelled(cancel: &mut watch::Receiver<bool>) {
    if cancel.wait_for(|flag| *flag).await.is_err() {
        std::future::pending::<()>().await;
    }
}

fn process_error(kind: &'static str) -> BrainError {
    BrainError::Process(kind.into())
}

fn unavailable(model: &str) -> BrainError {
    BrainError::BrainUnavailable {
        model: if model.contains("astra") {
            ModelId::CodexAstra
        } else {
            ModelId::CodexTerra
        },
        reason: "provider unavailable".into(),
    }
}

fn rpc_error(model: &str, error: &Value) -> BrainError {
    let details = error.to_string().to_ascii_lowercase();
    if is_unavailable_error(&details)
        || [
            "usagelimitexceeded",
            "quota",
            "authentication",
            "401",
            "403",
        ]
        .iter()
        .any(|key| details.contains(key))
    {
        unavailable(model)
    } else {
        process_error("app-server RPC failed")
    }
}

impl Inner {
    fn spawn(&self) -> Result<Session, BrainError> {
        #[cfg(test)]
        if let Some(mock) = &self.mock {
            let (client, server) = tokio::io::duplex(64 * 1024);
            mock.send(server)
                .map_err(|_| process_error("mock closed"))?;
            let (read, write) = tokio::io::split(client);
            return Ok(Session::new(read, write));
        }
        let program = native_program(&self.program);
        let mut cmd = crate::subscription_command(&program);
        cmd.arg("app-server")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if let Some(dir) = &self.workdir {
            cmd.current_dir(dir);
        }
        #[cfg(windows)]
        cmd.creation_flags(windows::Win32::System::Threading::CREATE_NO_WINDOW.0);
        let mut child = cmd
            .spawn()
            .map_err(|_| process_error("app-server spawn failed"))?;
        #[cfg(windows)]
        let job =
            bind_job(&child).map_err(|_| process_error("app-server job assignment failed"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| process_error("missing stdout"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| process_error("missing stdin"))?;
        let mut session = Session::new(stdout, stdin);
        session.child = Some(child);
        #[cfg(windows)]
        {
            session.job = Some(job);
        }
        Ok(session)
    }
}

fn native_program(bin: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(name) = bin.file_name().and_then(|s| s.to_str())
        && ["codex", "codex.cmd", "codex.ps1"]
            .iter()
            .any(|s| name.eq_ignore_ascii_case(s))
        && let Some(appdata) = std::env::var_os("APPDATA")
    {
        let root = PathBuf::from(appdata).join("npm/node_modules/@openai/codex");
        let builds = [("arm64", "aarch64"), ("x64", "x86_64")];
        for (npm, rust) in builds
            .iter()
            .filter(|(_, arch)| *arch == std::env::consts::ARCH)
            .chain(
                builds
                    .iter()
                    .filter(|(_, arch)| *arch != std::env::consts::ARCH),
            )
        {
            for base in [
                root.join(format!("node_modules/@openai/codex-win32-{npm}")),
                root.clone(),
            ] {
                let vendor = base.join(format!("vendor/{rust}-pc-windows-msvc"));
                for rel in ["bin/codex.exe", "codex/codex.exe"] {
                    let exe = vendor.join(rel);
                    if exe.is_file() {
                        return exe;
                    }
                }
            }
        }
    }
    bin.to_owned()
}

#[cfg(windows)]
fn bind_job(child: &Child) -> windows::core::Result<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows::Win32::{Foundation::HANDLE, System::JobObjects::*};
    let process = child
        .raw_handle()
        .ok_or_else(windows::core::Error::from_thread)?;
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: the unnamed job is transferred to exactly one OwnedHandle. Both handles
    // and the correctly sized limits struct remain live throughout the Win32 calls.
    unsafe {
        let job = OwnedHandle::from_raw_handle(CreateJobObjectW(None, None)?.0);
        let handle = HANDLE(job.as_raw_handle());
        SetInformationJobObject(
            handle,
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            size_of_val(&limits) as u32,
        )?;
        AssignProcessToJobObject(handle, HANDLE(process))?;
        Ok(job)
    }
}

/// The reaper owns the child only while idle. Hand ownership back on demand, or
/// close the job on EOF, deadline, manager drop or task abort. No polling timer.
struct Idle {
    wake: oneshot::Sender<()>,
    task: JoinHandle<Option<Session>>,
}

struct Session {
    child: Option<Child>,
    #[cfg(windows)]
    job: Option<std::os::windows::io::OwnedHandle>,
    lines: Lines<BufReader<Box<dyn AsyncRead + Send + Unpin>>>,
    stdin: Box<dyn AsyncWrite + Send + Unpin>,
    next_id: u64,
    fast: bool,
}

#[derive(Default)]
struct Turn {
    thread: String,
    id: Option<String>,
    item: String,
    text: String,
    ttft: Option<u64>,
}

impl Session {
    fn new(
        read: impl AsyncRead + Send + Unpin + 'static,
        write: impl AsyncWrite + Send + Unpin + 'static,
    ) -> Self {
        Self {
            child: None,
            #[cfg(windows)]
            job: None,
            lines: BufReader::new(Box::new(read) as Box<dyn AsyncRead + Send + Unpin>).lines(),
            stdin: Box::new(write),
            next_id: 0,
            fast: true,
        }
    }

    fn alive(&mut self) -> bool {
        self.child
            .as_mut()
            .is_none_or(|child| matches!(child.try_wait(), Ok(None)))
    }

    fn park(mut self, idle_timeout: Duration) -> Idle {
        let (wake, mut active) = oneshot::channel();
        let task = tokio::spawn(async move {
            let expiry = sleep(idle_timeout);
            tokio::pin!(expiry);
            loop {
                tokio::select! {
                    biased;
                    _ = &mut expiry => return None,
                    ready = &mut active => return ready.ok().map(|_| self),
                    frame = self.read() => {
                        let frame = frame.ok()?;
                        if Self::is_request(&frame) {
                            bounded(INTERRUPT_GRACE, self.reject(&frame)).await.ok()?.ok()?;
                        }
                    }
                }
            }
        });
        Idle { wake, task }
    }

    async fn write(&mut self, frame: Value) -> Result<(), BrainError> {
        let mut line = frame.to_string().into_bytes();
        line.push(b'\n');
        self.stdin
            .write_all(&line)
            .await
            .map_err(|_| process_error("app-server write failed"))?;
        self.stdin
            .flush()
            .await
            .map_err(|_| process_error("app-server flush failed"))
    }

    async fn read(&mut self) -> Result<Value, BrainError> {
        let line = self
            .lines
            .next_line()
            .await
            .map_err(|_| process_error("app-server read failed"))?
            .ok_or_else(|| process_error("app-server exited"))?;
        serde_json::from_str(&line).map_err(|_| process_error("invalid app-server frame"))
    }

    fn is_request(frame: &Value) -> bool {
        frame.get("method").is_some() && frame.get("id").is_some()
    }

    async fn reject(&mut self, frame: &Value) -> Result<(), BrainError> {
        let id = &frame["id"];
        let reply = match frame["method"].as_str() {
            Some("item/commandExecution/requestApproval" | "item/fileChange/requestApproval") => {
                json!({"jsonrpc":"2.0","id":id,"result":{"decision":"decline"}})
            }
            _ => {
                json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Unsupported request"}})
            }
        };
        self.write(reply).await
    }

    async fn receive(&mut self) -> Result<Value, BrainError> {
        loop {
            let frame = self.read().await?;
            if !Self::is_request(&frame) {
                return Ok(frame);
            }
            self.reject(&frame).await?;
        }
    }

    async fn send(&mut self, method: &str, params: Value) -> Result<u64, BrainError> {
        self.next_id += 1;
        self.write(json!({"jsonrpc":"2.0","id":self.next_id,"method":method,"params":params}))
            .await?;
        Ok(self.next_id)
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value, BrainError> {
        let id = self.send(method, params).await?;
        loop {
            let frame = self.receive().await?;
            if frame["id"] == id {
                return Ok(frame);
            }
        }
    }

    async fn initialize(&mut self, model: &str) -> Result<(), BrainError> {
        let reply = self
            .request(
                "initialize",
                json!({
                    "clientInfo":{"name":"opal","version":env!("CARGO_PKG_VERSION")}
                }),
            )
            .await?;
        if !reply["result"].is_object() {
            return Err(rpc_error(model, &reply["error"]));
        }
        self.write(json!({"jsonrpc":"2.0","method":"initialized"}))
            .await
    }

    async fn start_thread(&mut self, model: &str) -> Result<String, BrainError> {
        loop {
            let mut params = json!({
                "model":model, "ephemeral":true, "sandbox":"read-only", "approvalPolicy":"never",
                "baseInstructions":crate::prompt::system_prompt(),
            });
            // CLI 0.177.3 accepts "fast" and resolves it to "priority".
            if self.fast {
                params["serviceTier"] = json!("fast");
            }
            let reply = self.request("thread/start", params).await?;
            if let Some(error) = reply.get("error") {
                if self.fast
                    && (error["code"] == -32602
                        || error.to_string().to_ascii_lowercase().contains("tier"))
                {
                    self.fast = false;
                    continue;
                }
                return Err(rpc_error(model, error));
            }
            return reply["result"]["thread"]["id"]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| process_error("missing thread id"));
        }
    }

    async fn run(
        &mut self,
        turn: &mut Turn,
        model: &str,
        effort: &str,
        prompt: &str,
        image: Option<&Path>,
        started: Instant,
    ) -> Result<(), BrainError> {
        turn.thread = self.start_thread(model).await?;
        let mut input = vec![json!({"type":"text","text":prompt})];
        if let Some(path) = image {
            input.push(json!({"type":"localImage","path":path.to_string_lossy()}));
        }
        let request = self
            .send(
                "turn/start",
                json!({
                    "threadId":turn.thread, "model":model, "effort":effort, "input":input
                }),
            )
            .await?;
        loop {
            let frame = self.receive().await?;
            if frame["id"] == request {
                if let Some(error) = frame.get("error") {
                    return Err(rpc_error(model, error));
                }
                let id = frame["result"]["turn"]["id"]
                    .as_str()
                    .ok_or_else(|| process_error("missing turn id"))?;
                turn.id = Some(id.to_owned());
                continue;
            }
            let p = &frame["params"];
            if p["threadId"] != turn.thread {
                continue;
            }
            let Some(id) = p["turnId"].as_str().or_else(|| p["turn"]["id"].as_str()) else {
                continue;
            };
            // A fresh thread has exactly one turn. turn/started can precede the RPC reply.
            if turn.id.as_deref().is_some_and(|expected| id != expected) {
                continue;
            }
            turn.id.get_or_insert_with(|| id.to_owned());
            match frame["method"].as_str() {
                Some("item/agentMessage/delta") => {
                    if let Some(delta) = p["delta"].as_str() {
                        turn.ttft
                            .get_or_insert_with(|| started.elapsed().as_millis() as u64);
                        if let Some(item) = p["itemId"].as_str()
                            && item != turn.item
                        {
                            turn.item = item.to_owned();
                            turn.text.clear();
                        }
                        turn.text.push_str(delta);
                    }
                }
                Some("item/completed") => {
                    if let Some(text) = agent_text(&p["item"]) {
                        turn.text = text.to_owned();
                    }
                }
                Some("error") if p["willRetry"] == false => {
                    return Err(rpc_error(model, &p["error"]));
                }
                Some("turn/completed") => {
                    let completed = &p["turn"];
                    match completed["status"].as_str() {
                        Some("completed") => {}
                        Some("interrupted") => return Err(BrainError::Cancelled),
                        _ => return Err(rpc_error(model, &completed["error"])),
                    }
                    if let Some(text) = completed["items"]
                        .as_array()
                        .and_then(|items| items.iter().rev().find_map(agent_text))
                    {
                        turn.text = text.to_owned();
                    }
                    // Release the ephemeral thread. Its reply is ignored by request id.
                    self.send("thread/unsubscribe", json!({"threadId":turn.thread}))
                        .await?;
                    return Ok(());
                }
                _ => {}
            }
        }
    }

    async fn interrupt(&mut self, thread: &str, turn: &str) -> Result<(), BrainError> {
        let id = self
            .send("turn/interrupt", json!({"threadId":thread,"turnId":turn}))
            .await?;
        loop {
            let frame = self.receive().await?;
            if (frame["id"] == id && frame.get("error").is_some())
                || (frame["method"] == "turn/completed"
                    && frame["params"]["threadId"] == thread
                    && frame["params"]["turn"]["id"] == turn)
            {
                return Ok(());
            }
        }
    }
}

fn agent_text(item: &Value) -> Option<&str> {
    if item["type"] == "agentMessage" {
        item["text"].as_str().filter(|s| !s.is_empty())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{
        io::{DuplexStream, ReadHalf, WriteHalf},
        sync::mpsc,
    };

    const MODEL: &str = "gpt-6.3-astra";
    const BATCH: &str =
        r#"{"observation_seq":7,"actions":[{"type":"click","target":{"element":3}}]}"#;
    const WAIT: Duration = Duration::from_secs(3);

    struct Server {
        lines: Lines<BufReader<ReadHalf<DuplexStream>>>,
        writer: WriteHalf<DuplexStream>,
    }

    fn setup(idle: Duration) -> (CodexSessionManager, mpsc::UnboundedReceiver<DuplexStream>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let mut manager = CodexSessionManager::new("mock".into(), None, idle);
        Arc::get_mut(&mut manager.0).unwrap().mock = Some(tx);
        (manager, rx)
    }

    impl Server {
        async fn accept(rx: &mut mpsc::UnboundedReceiver<DuplexStream>) -> Self {
            let (read, writer) = tokio::io::split(bounded(WAIT, rx.recv()).await.unwrap().unwrap());
            Self {
                lines: BufReader::new(read).lines(),
                writer,
            }
        }

        async fn read(&mut self) -> Value {
            let line = bounded(WAIT, self.lines.next_line())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            serde_json::from_str(&line).unwrap()
        }

        async fn expect(&mut self, method: &str) -> Value {
            let frame = self.read().await;
            assert_eq!(frame["jsonrpc"], "2.0");
            assert_eq!(frame["method"], method);
            frame
        }

        async fn send(&mut self, frame: Value) {
            self.writer
                .write_all(format!("{frame}\n").as_bytes())
                .await
                .unwrap();
        }

        async fn eof(&mut self) {
            assert!(
                bounded(WAIT, self.lines.next_line())
                    .await
                    .unwrap()
                    .unwrap()
                    .is_none()
            );
        }

        async fn handshake(&mut self) {
            let init = self.expect("initialize").await;
            assert_eq!(init["params"]["clientInfo"]["name"], "opal");
            assert!(init["params"]["clientInfo"]["version"].is_string());
            self.send(json!({"id":init["id"],"result":{"userAgent":"fake"}}))
                .await;
            let ready = self.expect("initialized").await;
            assert!(ready.get("id").is_none());
        }

        async fn start(&mut self, thread: &str, fast: bool) {
            let request = self.expect("thread/start").await;
            let p = &request["params"];
            assert_eq!(p["model"], MODEL);
            assert_eq!(p["sandbox"], "read-only");
            assert_eq!(p["approvalPolicy"], "never");
            assert_eq!(p["ephemeral"], true);
            assert_eq!(p["baseInstructions"], crate::prompt::system_prompt());
            assert_eq!(p.get("serviceTier"), fast.then(|| json!("fast")).as_ref());
            self.send(json!({"id":request["id"],"result":{"thread":{"id":thread}}}))
                .await;
            let req = self.expect("turn/start").await;
            let params = &req["params"];
            assert_eq!(params["threadId"], thread);
            assert_eq!(params["effort"], "low");
            assert_eq!(params["model"], MODEL);
            assert_eq!(params["input"][0], json!({"type":"text","text":"plan"}));
            assert_eq!(
                params["input"][1],
                json!({"type":"localImage","path":"shot.png"})
            );
            self.send(json!({"id":req["id"],"result":{"turn":{"id":"t","status":"inProgress"}}}))
                .await;
        }

        async fn complete(&mut self, thread: &str, items: Value) {
            self.send(
                json!({"method":"turn/completed","params":{"threadId":thread,
                "turn":{"id":"t","status":"completed","items":items}}}),
            )
            .await;
            let req = self.expect("thread/unsubscribe").await;
            assert_eq!(req["params"]["threadId"], thread);
        }

        async fn barrier(&mut self) {
            // The reply proves that the client has received the preceding turn id.
            self.send(json!({"id":"approval","method":"item/commandExecution/requestApproval","params":{}})).await;
            let frame = self.read().await;
            assert_eq!(frame["id"], "approval");
            assert_eq!(frame["result"]["decision"], "decline");
        }
    }

    fn plan(
        manager: &CodexSessionManager,
        cancel: watch::Receiver<bool>,
    ) -> JoinHandle<Result<CodexTurnOutput, BrainError>> {
        let manager = manager.clone();
        tokio::spawn(async move {
            manager
                .plan_turn(
                    MODEL,
                    "low",
                    "plan",
                    Some(Path::new("shot.png")),
                    WAIT,
                    cancel,
                )
                .await
        })
    }

    fn uncancelled() -> watch::Receiver<bool> {
        watch::channel(false).1
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn closing_the_windows_job_kills_the_child() {
        use windows::Win32::System::Threading::CREATE_NO_WINDOW;
        // Keep stdin open independently of Child::wait, which normally closes it.
        let mut child = crate::subscription_command(Path::new("cmd.exe"))
            .args(["/d", "/q", "/k"])
            .creation_flags(CREATE_NO_WINDOW.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let _stdin = child.stdin.take().unwrap();
        let job = bind_job(&child).unwrap();
        assert!(
            bounded(Duration::from_millis(100), child.wait())
                .await
                .is_err()
        );
        drop(job);
        // Windows can report status 0 for kill-on-close. The observable
        // guarantee is that the process exits while stdin is still open.
        bounded(WAIT, child.wait()).await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn lazy_spawn_reuses_one_connection_for_two_fresh_threads() {
        let (manager, mut rx) = setup(IDLE_TIMEOUT);
        assert!(rx.try_recv().is_err());
        let first = plan(&manager, uncancelled());
        let mut server = Server::accept(&mut rx).await;
        server.handshake().await;
        server.start("a", true).await;
        server
            .send(
                json!({"method":"turn/completed","params":{"threadId":"unrelated",
            "turn":{"id":"t","status":"failed"}}}),
            )
            .await;
        for delta in [&BATCH[..10], &BATCH[10..]] {
            server
                .send(json!({"method":"item/agentMessage/delta","params":{
                "threadId":"a","turnId":"t","itemId":"i","delta":delta}}))
                .await;
        }
        server.barrier().await;
        sleep(Duration::from_millis(20)).await;
        server.complete("a", json!([])).await;
        let first = first.await.unwrap().unwrap();
        assert_eq!(first.batch.observation_seq, 7);
        assert!(!first.reused_process);
        assert!(first.ttft_ms < first.total_ms);

        let second = plan(&manager, uncancelled());
        server.start("b", true).await;
        server
            .send(
                json!({"method":"item/completed","params":{"threadId":"b","turnId":"t",
            "item":{"type":"agentMessage","text":"commentary"}}}),
            )
            .await;
        server
            .complete("b", json!([{"type":"agentMessage","id":"i","text":BATCH}]))
            .await;
        let second = second.await.unwrap().unwrap();
        assert!(second.reused_process);
        assert_eq!(second.batch.observation_seq, 7);
        assert!(rx.try_recv().is_err());
        manager.shutdown().await;
        server.eof().await;
    }

    #[tokio::test]
    async fn prewarm_coalesces_and_fast_rejection_retries_without_tier() {
        let (manager, mut rx) = setup(IDLE_TIMEOUT);
        for _ in 0..10 {
            manager.prewarm(MODEL.into(), "low".into());
        }
        let mut server = Server::accept(&mut rx).await;
        server.handshake().await;
        let result = plan(&manager, uncancelled());
        let req = server.expect("thread/start").await;
        assert_eq!(req["params"]["serviceTier"], "fast");
        server
            .send(json!({"id":req["id"],"error":{"code":-32602,"message":"invalid serviceTier"}}))
            .await;
        server.start("a", false).await;
        server
            .send(
                json!({"method":"item/completed","params":{"threadId":"a","turnId":"t",
            "item":{"type":"agentMessage","text":BATCH}}}),
            )
            .await;
        server.complete("a", json!([])).await;
        assert!(result.await.unwrap().unwrap().reused_process);
        assert!(rx.try_recv().is_err());
        manager.shutdown().await;
        server.eof().await;
    }

    #[tokio::test]
    async fn cancel_interrupts_wedged_turn_then_next_call_recovers() {
        let (manager, mut rx) = setup(IDLE_TIMEOUT);
        let (tx, cancel) = watch::channel(false);
        let result = plan(&manager, cancel);
        let mut server = Server::accept(&mut rx).await;
        server.handshake().await;
        server.start("a", true).await;
        server.barrier().await;
        tx.send(true).unwrap();
        let interrupt = server.expect("turn/interrupt").await;
        assert_eq!(interrupt["params"], json!({"threadId":"a","turnId":"t"}));
        server.send(json!({"id":interrupt["id"],"result":{}})).await;
        assert_eq!(
            bounded(WAIT, result).await.unwrap().unwrap().unwrap_err(),
            BrainError::Cancelled
        );
        server.eof().await;
        let result = plan(&manager, uncancelled());
        let mut fresh = Server::accept(&mut rx).await;
        fresh.handshake().await;
        fresh.start("b", true).await;
        fresh
            .complete("b", json!([{"type":"agentMessage","text":BATCH}]))
            .await;
        assert!(!result.await.unwrap().unwrap().reused_process);
    }

    #[tokio::test]
    async fn shutdown_breaks_an_active_turn_and_cancels_pending_prewarm() {
        let (manager, mut rx) = setup(IDLE_TIMEOUT);
        manager.prewarm(MODEL.into(), "low".into());
        manager.shutdown().await;
        assert!(rx.try_recv().is_err());
        let result = plan(&manager, uncancelled());
        let mut server = Server::accept(&mut rx).await;
        server.handshake().await;
        server.start("a", true).await;
        server.barrier().await;
        bounded(WAIT, manager.shutdown()).await.unwrap();
        assert_eq!(result.await.unwrap().unwrap_err(), BrainError::Cancelled);
        server.eof().await;
    }

    #[tokio::test]
    async fn idle_reaper_expires_even_with_unexpected_requests() {
        let (manager, mut rx) = setup(Duration::from_millis(100));
        manager.prewarm(MODEL.into(), "low".into());
        let mut server = Server::accept(&mut rx).await;
        server.handshake().await;
        server.send(json!({"method":"unknown","id":13})).await;
        let reply = server.read().await;
        assert_eq!(reply["id"], 13);
        assert_eq!(reply["error"]["code"], -32601);
        server.eof().await;
        assert!(
            manager
                .0
                .session
                .lock()
                .await
                .as_ref()
                .unwrap()
                .task
                .is_finished()
        );
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn failed_turn_redacts_and_maps_provider_errors() {
        let (manager, mut rx) = setup(IDLE_TIMEOUT);
        let result = plan(&manager, uncancelled());
        let mut server = Server::accept(&mut rx).await;
        server.handshake().await;
        server.start("a", true).await;
        server.send(json!({"method":"turn/completed","params":{"threadId":"a","turn":{
            "id":"t","status":"failed","items":[],"error":{"message":"429 rate limit private data"}}}})).await;
        assert_eq!(
            result.await.unwrap().unwrap_err(),
            BrainError::BrainUnavailable {
                model: ModelId::CodexAstra,
                reason: "provider unavailable".into()
            }
        );
        for message in [
            "authentication required",
            "quota exceeded",
            "usageLimitExceeded",
        ] {
            assert!(matches!(
                rpc_error("gpt-6.1-terra", &json!({"message":message})),
                BrainError::BrainUnavailable {
                    model: ModelId::CodexTerra,
                    ..
                }
            ));
        }
    }

    #[tokio::test]
    async fn startup_failure_backs_off_without_spawning_again() {
        let (manager, mut rx) = setup(IDLE_TIMEOUT);
        let result = plan(&manager, uncancelled());
        let mut server = Server::accept(&mut rx).await;
        let req = server.expect("initialize").await;
        server
            .send(json!({"id":req["id"],"error":{"code":-32601,"message":"unsupported"}}))
            .await;
        assert!(matches!(result.await.unwrap(), Err(BrainError::Process(_))));
        assert!(manager.is_temporarily_disabled());
        manager.prewarm(MODEL.into(), "low".into());
        assert!(matches!(
            plan(&manager, uncancelled()).await.unwrap(),
            Err(BrainError::Process(_))
        ));
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn timeout_covers_handshake_and_already_cancelled_never_spawns() {
        let (manager, mut rx) = setup(IDLE_TIMEOUT);
        assert_eq!(
            plan(&manager, watch::channel(true).1)
                .await
                .unwrap()
                .unwrap_err(),
            BrainError::Cancelled
        );
        assert!(rx.try_recv().is_err());
        let result = manager
            .plan_turn(
                MODEL,
                "low",
                "plan",
                None,
                Duration::from_millis(50),
                uncancelled(),
            )
            .await;
        assert_eq!(result.unwrap_err(), BrainError::Timeout);
        let mut server = Server::accept(&mut rx).await;
        server.expect("initialize").await;
        server.eof().await;
    }
}
