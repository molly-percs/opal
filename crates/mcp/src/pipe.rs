//! Local-only named pipe between the Opal daemon and its clients (`opal-mcp`, tests).
//! Wire: one JSON `IpcRequest` per line in, one JSON `IpcResponse` per line out.

use std::future::Future;
use std::io;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use opal_core::{IpcRequest, IpcResponse, MAX_WAIT_ANSWER_MS};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::windows::named_pipe::{ClientOptions, NamedPipeServer, ServerOptions};
use tokio::sync::Mutex;
use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_NO_DATA, ERROR_PIPE_BUSY};

/// Shown to MCP clients when no daemon listens on the pipe.
pub const NOT_RUNNING: &str = "Opal is not running. Start the Opal app and try again.";
pub const BUSY: &str = "busy";
/// `IpcResponse::Error` text of a `WaitAnswer` whose question the user closed, as opposed to a timeout.
pub const ANSWER_CANCELLED: &str = "question cancelled";
/// How long a client waits while every pipe instance is busy.
const CONNECT_BUSY_TIMEOUT: Duration = Duration::from_secs(3);

/// The daemon side: executes one request. Implementations may use `async fn handle`.
pub trait DaemonHandler: Send + Sync + 'static {
    fn handle(&self, req: IpcRequest) -> impl Future<Output = IpcResponse> + Send;
}

pub struct PipeServer<H> {
    name: String,
    handler: Arc<H>,
    /// Held while a request that drives mouse, keyboard or windows runs.
    task_lock: Arc<Mutex<()>>,
    first: NamedPipeServer,
}

impl<H: DaemonHandler> PipeServer<H> {
    /// Creates the first pipe instance right away, so clients can connect as soon as this returns.
    /// Fails if another process already owns the name: no second daemon, no pipe squatting.
    pub fn bind(name: impl Into<String>, handler: H) -> Result<Self> {
        let name = name.into();
        let first = new_instance(&name, true).with_context(|| format!("create pipe {name}"))?;
        Ok(Self { name, handler: Arc::new(handler), task_lock: Arc::new(Mutex::new(())), first })
    }

    /// Accepts clients forever; each connection is served on its own task.
    pub async fn run(self) -> Result<()> {
        let Self { name, handler, task_lock, first } = self;
        let mut server = first;
        loop {
            if let Err(e) = server.connect().await {
                // A client can close before ConnectNamedPipe sees it. Keep ownership of
                // the pipe name while replacing this stale instance.
                if e.raw_os_error() == Some(ERROR_NO_DATA.0 as i32) {
                    server = new_instance(&name, false)?;
                    continue;
                }
                return Err(e).context("pipe connect");
            }
            let connected = std::mem::replace(&mut server, new_instance(&name, false)?);
            let (handler, lock) = (handler.clone(), task_lock.clone());
            tokio::spawn(async move {
                if let Err(e) = serve_connection(connected, handler, lock).await {
                    tracing::debug!("pipe client dropped: {e:#}");
                }
            });
        }
    }
}

fn new_instance(name: &str, first: bool) -> io::Result<NamedPipeServer> {
    ServerOptions::new().first_pipe_instance(first).reject_remote_clients(true).create(name)
}

async fn serve_connection<H: DaemonHandler>(pipe: NamedPipeServer, handler: Arc<H>, lock: Arc<Mutex<()>>) -> Result<()> {
    let (read, mut write) = tokio::io::split(pipe);
    let mut reader = BufReader::new(read);
    loop {
        let mut line = String::new();
        if !read_frame(&mut reader, &mut line, 4 << 20).await? {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<IpcRequest>(&line) {
            Ok(req) => dispatch(&*handler, &lock, req).await,
            Err(e) => IpcResponse::Error(format!("bad request: {e}")),
        };
        let mut out = serde_json::to_vec(&resp)?;
        out.push(b'\n');
        write.write_all(&out).await?;
        write.flush().await?;
    }
    Ok(())
}

async fn read_frame<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R, out: &mut String, limit: u64,
) -> io::Result<bool> {
    let count = reader.take(limit).read_line(out).await?;
    if count == 0 {
        return Ok(false);
    }
    if !out.ends_with('\n') {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "oversize or incomplete IPC frame"));
    }
    Ok(true)
}

async fn dispatch<H: DaemonHandler>(handler: &H, lock: &Mutex<()>, mut req: IpcRequest) -> IpcResponse {
    if let IpcRequest::WaitAnswer { timeout_ms } = &mut req {
        *timeout_ms = (*timeout_ms).min(MAX_WAIT_ANSWER_MS);
    }
    if !req.takes_task_lock() {
        return handler.handle(req).await;
    }
    // shortcut: the lock covers one request, not a client's whole task; add a lease per client if two agents start racing.
    let Ok(_guard) = lock.try_lock() else { return IpcResponse::Error(BUSY.into()) };
    handler.handle(req).await
}

pub struct PipeClient;

impl PipeClient {
    /// One request on a fresh connection. Errors with [`NOT_RUNNING`] when no daemon listens.
    pub async fn call(pipe_name: &str, req: &IpcRequest) -> Result<IpcResponse> {
        let started = Instant::now();
        let pipe = loop {
            match ClientOptions::new().open(pipe_name) {
                Ok(p) => break p,
                Err(e) if e.raw_os_error() == Some(ERROR_FILE_NOT_FOUND.0 as i32) => return Err(anyhow!(NOT_RUNNING)),
                Err(e) if e.raw_os_error() == Some(ERROR_PIPE_BUSY.0 as i32) && started.elapsed() < CONNECT_BUSY_TIMEOUT => {
                    tokio::time::sleep(Duration::from_millis(20)).await
                }
                Err(e) => return Err(anyhow!(e).context(format!("open pipe {pipe_name}"))),
            }
        };
        let (read, mut write) = tokio::io::split(pipe);
        let mut line = serde_json::to_vec(req)?;
        line.push(b'\n');
        write.write_all(&line).await?;
        write.flush().await?;
        let mut resp = String::new();
        read_frame(&mut BufReader::new(read), &mut resp, 32 << 20).await?;
        if resp.is_empty() {
            return Err(anyhow!("Opal hat die Verbindung ohne Antwort beendet"));
        }
        Ok(serde_json::from_str(&resp)?)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use opal_core::{AgentState, ModelId, StatusInfo};
    use std::sync::atomic::{AtomicU32, Ordering};

    pub fn test_pipe_name() -> String {
        static N: AtomicU32 = AtomicU32::new(0);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos();
        format!(r"\\.\pipe\opal-test-{}-{nanos}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed))
    }

    /// Echoes enough to see what arrived; `Open` sleeps so the task lock can be observed.
    pub struct Mock;

    impl DaemonHandler for Mock {
        async fn handle(&self, req: IpcRequest) -> IpcResponse {
            match req {
                IpcRequest::Status => IpcResponse::Status(StatusInfo {
                    state: AgentState::Idle,
                    model: ModelId::ClaudeHaiku,
                    task: None,
                    pending_question: false,
                }),
                IpcRequest::WaitAnswer { timeout_ms } => IpcResponse::Answer(Some(timeout_ms.to_string())),
                IpcRequest::ReadFile { path } => IpcResponse::Text(format!("{path}\n{}", "ä".repeat(8_000))),
                IpcRequest::Open { target } => {
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    IpcResponse::Answer(Some(target))
                }
                other => IpcResponse::Error(format!("unexpected {other:?}")),
            }
        }
    }

    pub fn spawn_mock() -> String {
        let name = test_pipe_name();
        let server = PipeServer::bind(name.clone(), Mock).unwrap();
        tokio::spawn(server.run());
        name
    }

    #[tokio::test]
    async fn bounded_frames_reject_truncation_and_preserve_next_line() {
        let mut input = &b"ok\nnext\n"[..];
        let mut line = String::new();
        assert!(read_frame(&mut input, &mut line, 3).await.unwrap());
        assert_eq!(line, "ok\n");
        assert!(read_frame(&mut input, &mut String::new(), 4).await.is_err());
        assert!(read_frame(&mut &b"partial"[..], &mut String::new(), 20).await.is_err());
    }

    #[tokio::test]
    async fn roundtrip_cap_and_lock() {
        let name = spawn_mock();
        let status = PipeClient::call(&name, &IpcRequest::Status).await.unwrap();
        assert!(matches!(status, IpcResponse::Status(StatusInfo { state: AgentState::Idle, .. })));

        let capped = PipeClient::call(&name, &IpcRequest::WaitAnswer { timeout_ms: 999_999 }).await.unwrap();
        assert_eq!(capped, IpcResponse::Answer(Some(MAX_WAIT_ANSWER_MS.to_string())));

        // ~16 KB of multi-byte text with a newline survives one bounded frame.
        let text = PipeClient::call(&name, &IpcRequest::ReadFile { path: "a.md".into() }).await.unwrap();
        assert_eq!(text, IpcResponse::Text(format!("a.md\n{}", "ä".repeat(8_000))));

        // Second client tries to drive input while the first one holds the task lock.
        let first = tokio::spawn({
            let name = name.clone();
            async move { PipeClient::call(&name, &IpcRequest::Open { target: "a".into() }).await.unwrap() }
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        let second = PipeClient::call(&name, &IpcRequest::Open { target: "b".into() }).await.unwrap();
        assert_eq!(second, IpcResponse::Error(BUSY.into()));
        // Read-only requests are never blocked by the lock.
        assert!(matches!(PipeClient::call(&name, &IpcRequest::Status).await.unwrap(), IpcResponse::Status(_)));
        assert_eq!(first.await.unwrap(), IpcResponse::Answer(Some("a".into())));
        // Lock released after the first batch finished.
        let third = PipeClient::call(&name, &IpcRequest::Open { target: "c".into() }).await.unwrap();
        assert_eq!(third, IpcResponse::Answer(Some("c".into())));
    }

    #[tokio::test]
    async fn bad_line_and_second_daemon() {
        let name = spawn_mock();
        let pipe = ClientOptions::new().open(&name).unwrap();
        let (read, mut write) = tokio::io::split(pipe);
        write.write_all(b"not json\n").await.unwrap();
        let mut line = String::new();
        BufReader::new(read).read_line(&mut line).await.unwrap();
        assert!(matches!(serde_json::from_str(&line).unwrap(), IpcResponse::Error(e) if e.starts_with("bad request")));
        assert!(PipeServer::bind(name, Mock).is_err(), "second daemon must not bind the same pipe");
    }

    #[tokio::test]
    async fn not_running() {
        let err = PipeClient::call(&test_pipe_name(), &IpcRequest::Status).await.unwrap_err();
        assert_eq!(err.to_string(), NOT_RUNNING);
    }
}
