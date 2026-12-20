//! Local speech to text: NVIDIA Parakeet TDT 0.6B v3 INT8 through sherpa-onnx.
//! German, English and 23 more languages, detected per utterance. Nothing leaves the machine.
//! A resident `sherpa-onnx-offline-websocket-server` on loopback keeps the model in RAM (about 0.1 s
//! per sentence); the one-shot `sherpa-onnx-offline` CLI (about 2 s, temporary WAV deleted right
//! after) is the fallback whenever the server cannot start or fails.

use std::future::Future;
use std::io::Write;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

pub const MODEL_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2";
pub const MODEL_DIR: &str = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8";
pub const MODEL_FILES: [&str; 4] = ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"];
/// SHA-256 of the [`MODEL_URL`] archive, checked before it is unpacked.
pub const MODEL_SHA256: &str = "a2bc508667e1016024d4a335627c1f3d866a0b9e70a2279fed299b18e756e3d1";
/// Official `k2-fsa/sherpa-onnx` Windows runtime matching the host architecture (`bin/` holds CLI + `onnxruntime.dll`).
#[cfg(target_arch = "aarch64")]
pub const RUNTIME_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/sherpa-onnx-v2.0.4-win-arm64-shared-MT-Release-no-tts.tar.bz2";
#[cfg(target_arch = "aarch64")]
const RUNTIME_DIR: &str = "sherpa-onnx-v2.0.4-win-arm64-shared-MT-Release-no-tts";
/// SHA-256 of the [`RUNTIME_URL`] archive, checked before it is unpacked.
#[cfg(target_arch = "aarch64")]
pub const RUNTIME_SHA256: &str = "ccf41308d53f7ffea7b17a8c41d8e0022b81be7500f80ed53b5bc01659414912";
#[cfg(not(target_arch = "aarch64"))]
pub const RUNTIME_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/sherpa-onnx-v2.0.4-win-x64-shared-MT-Release-no-tts.tar.bz2";
#[cfg(not(target_arch = "aarch64"))]
const RUNTIME_DIR: &str = "sherpa-onnx-v2.0.4-win-x64-shared-MT-Release-no-tts";
/// SHA-256 of the [`RUNTIME_URL`] archive, checked before it is unpacked.
#[cfg(not(target_arch = "aarch64"))]
pub const RUNTIME_SHA256: &str = "156c0bc9d11c2e487988af145b1884e52b407930e4fbe5f0ff16fb65c7a639a8";
pub const EXE: &str = "sherpa-onnx-offline.exe";
/// Same runtime archive as [`EXE`]. Optional: without it every utterance takes the one-shot CLI.
pub const SERVER_EXE: &str = "sherpa-onnx-offline-websocket-server.exe";
/// Duration after the last transcription before the model manager considers the engine idle
/// and the resident server is stopped.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(10 * 60);
/// Inference threads for sherpa-onnx. `OPAL_VOICE_THREADS` (1-16) overrides the default.
fn inference_threads() -> u32 {
    let env = std::env::var("OPAL_VOICE_THREADS").ok().and_then(|v| v.trim().parse().ok());
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    threads_for(env, cpus)
}

/// Half the logical CPUs, kept in 2..=6. Using every logical CPU was slower than half of them
/// (measured on 8 logical CPUs: 2 threads 130-180 ms, 4 threads 100-125 ms, 8 threads 115-155 ms);
/// the cap of 6 keeps a short utterance from occupying a whole desktop CPU.
fn threads_for(env: Option<u32>, cpus: usize) -> u32 {
    match env {
        Some(n) => n.clamp(1, 16),
        None => (cpus / 2).clamp(2, 6) as u32,
    }
}

/// The model loads in about 1.6 s on an 8-thread laptop; a cold disk and Defender's first scan add more.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(20);
/// A warm request takes about 0.1 s, so this only trips on a wedged server.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// After a failed start, utterances go straight to the CLI this long before the server is tried again.
const RETRY_AFTER: Duration = Duration::from_secs(60);
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Speech to text for 16 kHz mono audio.
pub trait Transcriber: Send + Sync {
    fn transcribe(&self, pcm_16khz: &[f32]) -> impl Future<Output = Result<String>> + Send;
    /// Fast, non-fallback mid-speech partial transcription.
    ///
    /// Returns `Ok(None)` immediately when the engine is busy (e.g. warming up or transcribing
    /// a final utterance) or not yet ready, so partials never block a final utterance or trigger
    /// a slow one-shot fallback.
    fn try_transcribe_partial(
        &self,
        _pcm_16khz: &[f32],
    ) -> impl Future<Output = Result<Option<String>>> + Send {
        async { Ok(None) }
    }
    fn is_ready(&self) -> bool;
    /// Load the model ahead of the first utterance, in the background. Called when the mic opens.
    fn warm_up(&self) {}
    /// Immediately unload any resident STT server (called on `Escape` / full idle exit).
    fn cool_down(&self) {}
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStatus {
    Ready,
    /// Files still to download. `download_model_and_runtime` fetches them.
    Missing(Vec<PathBuf>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    /// `"runtime"` (30 MB) or `"model"` (488 MB).
    pub item: &'static str,
    pub downloaded: u64,
    pub total: Option<u64>,
    /// Download done, unpacking (the model takes 20 to 40 s).
    pub extracting: bool,
}

/// Where the model and CLI live: `%LOCALAPPDATA%\Opal\voice\{models,bin}`, plus shared 10-minute idle tracking.
#[derive(Debug, Clone)]
pub struct ModelManager {
    root: PathBuf,
    last_used: Arc<Mutex<Option<Instant>>>,
}

impl ModelManager {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into(), last_used: Arc::new(Mutex::new(None)) }
    }

    /// `%LOCALAPPDATA%\Opal\voice`.
    pub fn default_location() -> Result<Self> {
        let local = std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA is not set")?;
        Ok(Self::new(PathBuf::from(local).join("Opal").join("voice")))
    }

    pub fn model_dir(&self) -> PathBuf {
        self.root.join("models").join(MODEL_DIR)
    }

    pub fn bin_dir(&self) -> PathBuf {
        self.root.join("bin")
    }

    pub fn exe(&self) -> PathBuf {
        self.bin_dir().join(EXE)
    }

    pub fn status(&self) -> ModelStatus {
        let missing: Vec<_> = std::iter::once(self.exe())
            .chain(MODEL_FILES.iter().map(|f| self.model_dir().join(f)))
            .filter(|p| !p.is_file())
            .collect();
        if missing.is_empty() { ModelStatus::Ready } else { ModelStatus::Missing(missing) }
    }

    /// Record transcription activity now (shared across clones of this `ModelManager`).
    pub fn mark_used(&self) {
        self.mark_used_at(Instant::now());
    }

    /// Record transcription activity at a specific instant (useful for deterministic tests).
    pub fn mark_used_at(&self, at: Instant) {
        *self.last_used.lock().unwrap_or_else(|e| e.into_inner()) = Some(at);
    }

    /// Clear activity timestamp so the manager is treated as idle immediately.
    pub fn mark_idle(&self) {
        *self.last_used.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Timestamp of the last recorded transcription activity, if any.
    pub fn last_used(&self) -> Option<Instant> {
        *self.last_used.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Time elapsed since the last activity, or `None` if never used / explicitly marked idle.
    pub fn idle_duration(&self) -> Option<Duration> {
        self.last_used().map(|t| t.elapsed())
    }

    /// `true` when never used or idle for at least [`IDLE_TIMEOUT`] (10 minutes).
    pub fn is_idle(&self) -> bool {
        self.is_idle_for(IDLE_TIMEOUT)
    }

    /// `true` when never used or idle for at least `timeout`.
    pub fn is_idle_for(&self, timeout: Duration) -> bool {
        self.is_idle_at(Instant::now(), timeout)
    }

    /// Deterministic idle check relative to `now`.
    pub fn is_idle_at(&self, now: Instant, timeout: Duration) -> bool {
        match self.last_used() {
            None => true,
            Some(at) => now.saturating_duration_since(at) >= timeout,
        }
    }

    /// Fetches whatever is missing from the official k2-fsa/sherpa-onnx releases and unpacks it
    /// with Windows' own `tar.exe` once its SHA-256 matches the pinned digest. Safe to call again
    /// after a failure: partial files are replaced.
    pub async fn download_model_and_runtime(&self, mut progress: impl FnMut(DownloadProgress)) -> Result<()> {
        // Staging paths are shared even by independently constructed managers.
        static INSTALL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
        let _install = INSTALL.lock().await;
        if self.status() == ModelStatus::Ready { return Ok(()); }
        std::fs::create_dir_all(&self.root).with_context(|| format!("create {}", self.root.display()))?;
        let client = reqwest::Client::builder().connect_timeout(Duration::from_secs(20)).read_timeout(Duration::from_secs(60)).build()?;
        if !self.exe().is_file() {
            let staging = self.fetch_and_unpack(&client, RUNTIME_URL, RUNTIME_SHA256, "runtime", &mut progress).await?;
            replace_dir(&staging.join(RUNTIME_DIR).join("bin"), &self.bin_dir())?;
            let _ = std::fs::remove_dir_all(&staging);
        }
        if MODEL_FILES.iter().any(|f| !self.model_dir().join(f).is_file()) {
            let staging = self.fetch_and_unpack(&client, MODEL_URL, MODEL_SHA256, "model", &mut progress).await?;
            replace_dir(&staging.join(MODEL_DIR), &self.model_dir())?;
            let _ = std::fs::remove_dir_all(&staging);
        }
        match self.status() {
            ModelStatus::Ready => Ok(()),
            ModelStatus::Missing(files) => bail!("download finished but files are missing: {files:?}"),
        }
    }

    async fn fetch_and_unpack(
        &self,
        client: &reqwest::Client,
        url: &str,
        sha256: &str,
        item: &'static str,
        progress: &mut impl FnMut(DownloadProgress),
    ) -> Result<PathBuf> {
        use sha2::Digest;
        let archive = self.root.join(format!("{item}.tar.bz2.part"));
        let staging = self.root.join(format!(".staging-{item}"));
        let _ = std::fs::remove_dir_all(&staging);

        let mut resp = client.get(url).send().await.and_then(|r| r.error_for_status()).with_context(|| format!("download {url}"))?;
        let total = resp.content_length();
        let mut file = std::io::BufWriter::new(std::fs::File::create(&archive)?);
        let mut hasher = sha2::Sha256::new();
        let (mut done, mut reported) = (0u64, 0u64);
        progress(DownloadProgress { item, downloaded: 0, total, extracting: false });
        while let Some(chunk) = resp.chunk().await.with_context(|| format!("download {url}"))? {
            // Blocking write of a few KB per chunk; tokio's fs feature isn't enabled in this workspace.
            file.write_all(&chunk)?;
            hasher.update(&chunk);
            done += chunk.len() as u64;
            if done - reported >= 1 << 20 {
                reported = done;
                progress(DownloadProgress { item, downloaded: done, total, extracting: false });
            }
        }
        file.flush()?;
        drop(file);
        if let Some(total) = total {
            ensure!(done == total, "download of {item} stopped at {done} of {total} bytes");
        }
        // Nothing from the network is unpacked or run unless it is byte-for-byte the pinned release.
        if let Err(e) = verify_sha256(&hex(&hasher.finalize()), sha256) {
            let _ = std::fs::remove_file(&archive);
            return Err(e.context(format!("download of {item} from {url} rejected")));
        }
        progress(DownloadProgress { item, downloaded: done, total, extracting: true });

        std::fs::create_dir_all(&staging)?;
        let tar = std::env::var_os("SystemRoot").map(PathBuf::from).unwrap_or_else(|| "C:\\Windows".into()).join("System32").join("tar.exe");
        let mut tar_cmd = tokio::process::Command::new(&tar);
        tar_cmd.kill_on_drop(true).arg("-xf").arg(&archive).arg("-C").arg(&staging);
        #[cfg(windows)]
        tar_cmd.creation_flags(CREATE_NO_WINDOW);
        let status = tar_cmd.status().await;
        let _ = std::fs::remove_file(&archive);
        ensure!(status.with_context(|| format!("run {}", tar.display()))?.success(), "unpacking {item} failed");
        Ok(staging)
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Compares a computed SHA-256 hex digest with the expected one, ignoring case.
fn verify_sha256(actual: &str, expected: &str) -> Result<()> {
    ensure!(
        actual.eq_ignore_ascii_case(expected.trim()),
        "SHA-256 mismatch: expected {expected}, got {actual}"
    );
    Ok(())
}

fn replace_dir(from: &Path, to: &Path) -> Result<()> {
    ensure!(from.is_dir(), "archive did not contain {}", from.display());
    if to.exists() {
        std::fs::remove_dir_all(to)?;
    }
    std::fs::create_dir_all(to.parent().context("no parent dir")?)?;
    std::fs::rename(from, to).with_context(|| format!("move {} to {}", from.display(), to.display()))?;
    Ok(())
}

/// Parakeet through a resident `sherpa-onnx-offline-websocket-server` on loopback, started on
/// first use (or [`warm_up`](Self::warm_up)) and stopped after [`IDLE_TIMEOUT`] without utterances,
/// so idle RAM and CPU return to zero. Clones share one server; it dies with the last clone and,
/// through a Windows job object, with Opal's process even when that ends without destructors.
/// Any server failure falls back to a fresh `sherpa-onnx-offline` process for that utterance.
#[derive(Debug, Clone)]
pub struct ParakeetEngine {
    models: ModelManager,
    resident: Arc<tokio::sync::Mutex<Resident>>,
}

#[derive(Debug, Default)]
struct Resident {
    server: Option<Server>,
    retry_after: Option<Instant>,
}

#[derive(Debug)]
struct Server {
    /// `kill_on_drop`: clearing the slot ends the process.
    child: tokio::process::Child,
    port: u16,
}

impl ParakeetEngine {
    pub fn new(models: ModelManager) -> Self {
        Self { models, resident: Arc::default() }
    }

    pub fn models(&self) -> &ModelManager {
        &self.models
    }

    /// Starts the resident server in the background so the first utterance skips the model load.
    /// Counts as activity for the idle timer. No-op outside a Tokio runtime or without the model.
    pub fn warm_up(&self) {
        let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
        if !self.is_ready() {
            return;
        }
        self.models.mark_used();
        let me = self.clone();
        rt.spawn(async move {
            if let Err(e) = me.start(&mut *me.resident.lock().await).await {
                tracing::warn!(error = %e, "resident parakeet warm-up failed; utterances use the one-shot CLI");
            }
        });
    }

    /// Stops the resident server now (RAM back to zero); the next utterance starts it again.
    pub async fn stop_resident(&self) {
        self.resident.lock().await.server = None;
    }

    /// Fast, non-fallback partial transcription using an already-running resident server.
    ///
    /// Uses `try_lock()` so partials immediately return `Ok(None)` while `warm_up()` or a final
    /// utterance holds the resident lock, or before the resident server is ready. Never spawns the
    /// server and never falls back to the ~2 s one-shot CLI.
    pub async fn try_transcribe_partial(&self, pcm_16khz: &[f32]) -> Result<Option<String>> {
        if pcm_16khz.is_empty() {
            return Ok(None);
        }
        let Ok(mut resident) = self.resident.try_lock() else {
            return Ok(None);
        };
        let port = if let Some(server) = resident.server.as_mut() {
            if matches!(server.child.try_wait(), Ok(None)) {
                server.port
            } else {
                tracing::warn!("resident parakeet exited; skipping partial");
                resident.server = None;
                return Ok(None);
            }
        } else {
            return Ok(None);
        };
        self.models.mark_used();
        let result = tokio::time::timeout(REQUEST_TIMEOUT, ws_transcribe(port, pcm_16khz))
            .await
            .context("resident parakeet partial timed out")
            .and_then(|r| r);
        match result {
            Ok(text) => {
                self.models.mark_used();
                Ok(Some(text))
            }
            Err(e) => {
                resident.server = None;
                Err(e)
            }
        }
    }

    fn model_args(&self) -> [String; 6] {
        let dir = self.models.model_dir();
        let arg = |name: &str, file: &str| format!("--{name}={}", dir.join(file).display());
        [
            arg("tokens", "tokens.txt"),
            arg("encoder", "encoder.int8.onnx"),
            arg("decoder", "decoder.int8.onnx"),
            arg("joiner", "joiner.int8.onnx"),
            "--model-type=nemo_transducer".into(),
            format!("--num-threads={}", inference_threads()),
        ]
    }

    async fn transcribe_resident(&self, pcm: &[f32]) -> Result<String> {
        let mut resident = self.resident.lock().await;
        let port = self.start(&mut resident).await?;
        let result = tokio::time::timeout(REQUEST_TIMEOUT, ws_transcribe(port, pcm))
            .await
            .context("resident parakeet timed out")
            .and_then(|r| r);
        if result.is_err() {
            resident.server = None; // wedged or crashed: kill it, the next utterance starts a fresh one
        }
        result
    }

    /// With the lock held: returns the running server's port, (re)starting it if needed.
    async fn start(&self, resident: &mut Resident) -> Result<u16> {
        if let Some(server) = &mut resident.server {
            if matches!(server.child.try_wait(), Ok(None)) {
                return Ok(server.port);
            }
            tracing::warn!("resident parakeet exited; restarting");
            resident.server = None;
        }
        if resident.retry_after.is_some_and(|t| Instant::now() < t) {
            bail!("resident parakeet failed to start recently");
        }
        let started = Instant::now();
        match self.spawn_server().await {
            Ok(server) => {
                let port = server.port;
                tracing::info!(ms = started.elapsed().as_millis() as u64, port, "resident parakeet ready");
                self.stop_when_idle(server.child.id(), IDLE_TIMEOUT);
                (resident.server, resident.retry_after) = (Some(server), None);
                Ok(port)
            }
            Err(e) => {
                resident.retry_after = Some(Instant::now() + RETRY_AFTER);
                Err(e)
            }
        }
    }

    async fn spawn_server(&self) -> Result<Server> {
        let port = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?.local_addr()?.port();
        let (log, log_writer) = std::io::pipe()?;
        let mut cmd = tokio::process::Command::new(self.models.bin_dir().join(SERVER_EXE));
        cmd.args(self.model_args())
            .arg(format!("--port={port}"))
            .args(["--num-work-threads=1", "--num-io-threads=1", "--max-batch-size=1", "--log-file=NUL"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log_writer)
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let child = cmd.spawn().context("start sherpa-onnx-offline-websocket-server")?;
        drop(cmd); // closes our end of the log pipe's writer, so the reader sees EOF when the server exits
        #[cfg(windows)]
        kill_with_opal(&child);
        // A plain thread, not Tokio's blocking pool, whose pending pipe read would hold up runtime shutdown.
        // It also drains about 0.5 KB of log per utterance that would otherwise fill the pipe and stall the server.
        let (ready, is_ready) = tokio::sync::oneshot::channel();
        std::thread::Builder::new().name("opal-parakeet-log".into()).spawn(move || {
            let mut ready = Some(ready);
            for line in std::io::BufRead::split(std::io::BufReader::new(log), b'\n').map_while(Result::ok) {
                // Printed once the model is in RAM and the socket accepts; faster than polling the port.
                if line.windows(12).any(|w| w == b"Listening on") && let Some(ready) = ready.take() {
                    let _ = ready.send(());
                }
            }
        })?;
        tokio::time::timeout(STARTUP_TIMEOUT, is_ready)
            .await
            .context("resident parakeet start timed out")?
            .context("server exited while loading the model")?;
        Ok(Server { child, port })
    }

    /// Immediately stops the resident Parakeet WebSocket server so idle RAM and CPU drop to zero.
    pub fn cool_down(&self) {
        self.models.mark_idle();
        let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
        let resident = self.resident.clone();
        rt.spawn(async move {
            let mut guard = resident.lock().await;
            if guard.server.take().is_some() {
                tracing::info!("resident parakeet stopped on exit");
            }
        });
    }

    /// Stops the server `pid` once nothing was transcribed for `idle`; ends early if it is gone or replaced.
    fn stop_when_idle(&self, pid: Option<u32>, idle: Duration) {
        let (resident, models) = (Arc::downgrade(&self.resident), self.models.clone());
        tokio::spawn(async move {
            loop {
                let left = idle.saturating_sub(models.idle_duration().unwrap_or(idle));
                tokio::time::sleep(left.max(Duration::from_millis(50))).await;
                let Some(resident) = resident.upgrade() else { return };
                let mut resident = resident.lock().await;
                if resident.server.as_ref().is_none_or(|s| s.child.id() != pid) {
                    return;
                }
                if models.is_idle_for(idle) {
                    tracing::info!(idle_s = idle.as_secs(), "resident parakeet idle; stopped");
                    resident.server = None;
                    return;
                }
            }
        });
    }

    async fn transcribe_once(&self, pcm_16khz: &[f32]) -> Result<String> {
        let wav = TempWav::write(pcm_16khz)?;
        let mut cmd = tokio::process::Command::new(self.models.exe());
        cmd.args(self.model_args()).arg(&wav.0).kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW); // no console flash per utterance
        let out = tokio::time::timeout(Duration::from_secs(120), cmd.output())
            .await.context("transcription timed out")?.context("start sherpa-onnx-offline")?;
        drop(wav);
        let stderr = String::from_utf8_lossy(&out.stderr);
        ensure!(out.status.success(), "sherpa-onnx-offline failed: {}", out.status);
        parse_transcript(&String::from_utf8_lossy(&out.stdout), &stderr)
    }
}

impl Transcriber for ParakeetEngine {
    fn is_ready(&self) -> bool {
        self.models.status() == ModelStatus::Ready
    }

    fn warm_up(&self) {
        ParakeetEngine::warm_up(self);
    }

    fn cool_down(&self) {
        ParakeetEngine::cool_down(self);
    }

    async fn try_transcribe_partial(&self, pcm_16khz: &[f32]) -> Result<Option<String>> {
        ParakeetEngine::try_transcribe_partial(self, pcm_16khz).await
    }

    async fn transcribe(&self, pcm_16khz: &[f32]) -> Result<String> {
        if pcm_16khz.is_empty() {
            return Ok(String::new());
        }
        ensure!(self.is_ready(), "Parakeet model not downloaded yet");
        self.models.mark_used();
        let result = match self.transcribe_resident(pcm_16khz).await {
            Ok(text) => Ok(text),
            Err(e) => {
                tracing::warn!(error = %e, "resident parakeet unavailable; one-shot CLI");
                self.transcribe_once(pcm_16khz).await
            }
        };
        self.models.mark_used();
        result
    }
}

/// One utterance over the server's protocol (checked against v2.0.4): one binary message
/// `[sample rate i32][byte count i32][f32 samples]`, little-endian, answered by one text message
/// holding the same JSON object the CLI prints. Minimal RFC 6455 client for our own loopback child.
async fn ws_transcribe(port: u16, pcm: &[f32]) -> Result<String> {
    let tcp = tokio::net::TcpStream::connect((Ipv4Addr::LOCALHOST, port)).await?;
    tcp.set_nodelay(true)?;
    let mut tcp = BufReader::new(tcp);
    // Fixed key, accept hash unchecked: no proxy or browser sits between Opal and its child.
    let upgrade = format!(
        "GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    );
    tcp.write_all(upgrade.as_bytes()).await?;
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        ensure!(tcp.read_until(b'\n', &mut head).await? > 0 && head.len() < 4096, "bad websocket handshake");
    }
    ensure!(head.starts_with(b"HTTP/1.1 101"), "websocket upgrade refused");

    let len = 8 + pcm.len() * 4;
    let mut msg = Vec::with_capacity(len + 14);
    msg.push(0x82); // FIN, binary
    match len {
        0..=125 => msg.push(0x80 | len as u8),
        126..=0xFFFF => msg.extend([0x80 | 126, (len >> 8) as u8, len as u8]),
        _ => {
            msg.push(0x80 | 127);
            msg.extend((len as u64).to_be_bytes());
        }
    }
    // Client frames must be masked; the all-zero key leaves the payload bytes as they are.
    msg.extend([0; 4]);
    msg.extend(16_000i32.to_le_bytes());
    msg.extend(((pcm.len() * 4) as i32).to_le_bytes());
    for &s in pcm {
        msg.extend((if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 }).to_le_bytes());
    }
    tcp.write_all(&msg).await?;

    loop {
        let mut h = [0u8; 2];
        tcp.read_exact(&mut h).await?;
        let len = match h[1] & 0x7F {
            126 => u64::from(tcp.read_u16().await?),
            127 => tcp.read_u64().await?,
            n => u64::from(n),
        };
        ensure!(h[1] & 0x80 == 0 && len <= 1 << 20, "bad websocket frame from server");
        let mut body = vec![0; len as usize];
        tcp.read_exact(&mut body).await?;
        match h[0] & 0x0F {
            0x1 => return parse_transcript(&String::from_utf8_lossy(&body), ""),
            0x8 => bail!("server closed the connection"),
            _ => {} // ping or pong
        }
    }
}

/// Ties the server to Opal's process with a kill-on-close job object: Windows ends it when Opal
/// exits or crashes, also on paths that skip destructors (Tauri's `exit` ends the process directly).
#[cfg(windows)]
fn kill_with_opal(child: &tokio::process::Child) {
    use std::ffi::c_void;
    /// `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` with its basic-limit and I/O-counter parts inlined.
    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimits {
        per_process_time: i64,
        per_job_time: i64,
        flags: u32,
        min_working_set: usize,
        max_working_set: usize,
        active_processes: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
        io_counters: [u64; 6],
        process_memory: usize,
        job_memory: usize,
        peak_process_memory: usize,
        peak_job_memory: usize,
    }
    const _: () = assert!(size_of::<ExtendedLimits>() == if cfg!(target_pointer_width = "64") { 144 } else { 112 });
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    }
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
    // One job for the whole process. Its handle is never closed: the OS closes it when Opal ends.
    static JOB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let job = *JOB.get_or_init(|| {
        let limits = ExtendedLimits { flags: JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, ..Default::default() };
        // SAFETY: plain Win32 calls with a valid, correctly sized struct; null attributes and name are allowed.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            let set = !job.is_null()
                && SetInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, (&raw const limits).cast(),
                    size_of::<ExtendedLimits>() as u32) != 0;
            if set { job as usize } else { 0 }
        }
    });
    // SAFETY: `job` is a live job handle and `h` the child's process handle, both owned by this process.
    let tied = job != 0 && child.raw_handle().is_some_and(|h| unsafe { AssignProcessToJobObject(job as *mut c_void, h) } != 0);
    if !tied {
        tracing::warn!("resident parakeet not tied to Opal's process; it may outlive a crash");
    }
}

/// The CLI prints one JSON result line per file, `{"lang": .., "text": " Hallo Welt.", ..}`, among its logs.
fn parse_transcript(stdout: &str, stderr: &str) -> Result<String> {
    stdout
        .lines()
        .chain(stderr.lines())
        .filter(|l| l.trim_start().starts_with('{'))
        .find_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()?.get("text")?.as_str().map(|t| t.trim().to_string()))
        .context("no transcript in sherpa-onnx output")
}

/// Deleted on drop, so audio never stays on disk, also when transcription fails.
struct TempWav(PathBuf);

impl TempWav {
    fn write(pcm: &[f32]) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = format!("opal-voice-{}-{}.wav", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let wav = Self(std::env::temp_dir().join(name));
        write_wav_16khz(&wav.0, pcm)?;
        Ok(wav)
    }
}

impl Drop for TempWav {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// 16-bit PCM, mono, 16 kHz WAV with the plain 44-byte header. Samples are clamped to -1..=1.
pub fn write_wav_16khz(path: &Path, pcm: &[f32]) -> std::io::Result<()> {
    let data_len = (pcm.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + pcm.len() * 2);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&1u16.to_le_bytes()); // mono
    b.extend_from_slice(&16_000u32.to_le_bytes());
    b.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    b.extend_from_slice(&2u16.to_le_bytes()); // block align
    b.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for &s in pcm {
        let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        b.extend_from_slice(&((clamped * 32767.0).round() as i16).to_le_bytes());
    }
    std::fs::write(path, b)
}

/// Fixed reply, records the length of every buffer it got. For tests here and in the app.
#[derive(Debug, Default)]
pub struct MockTranscriber {
    pub reply: String,
    pub calls: Mutex<Vec<usize>>,
    warm_ups: AtomicUsize,
}

impl MockTranscriber {
    pub fn new(reply: impl Into<String>) -> Self {
        Self { reply: reply.into(), ..Self::default() }
    }

    pub fn calls(&self) -> Vec<usize> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// How often [`Transcriber::warm_up`] was called.
    pub fn warm_ups(&self) -> usize {
        self.warm_ups.load(Ordering::Relaxed)
    }
}

impl Transcriber for MockTranscriber {
    fn is_ready(&self) -> bool {
        true
    }

    fn warm_up(&self) {
        self.warm_ups.fetch_add(1, Ordering::Relaxed);
    }

    async fn transcribe(&self, pcm_16khz: &[f32]) -> Result<String> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).push(pcm_16khz.len());
        Ok(self.reply.clone())
    }

    async fn try_transcribe_partial(&self, pcm_16khz: &[f32]) -> Result<Option<String>> {
        self.transcribe(pcm_16khz).await.map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("opal-voice-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn wav_header_and_samples() {
        let path = scratch("wav").join("a.wav");
        write_wav_16khz(&path, &[0.0, 1.0, -1.0, 2.0, 0.5]).unwrap();
        let b = std::fs::read(&path).unwrap();
        assert_eq!(b.len(), 44 + 10);
        assert_eq!(&b[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 36 + 10);
        assert_eq!(&b[8..16], b"WAVEfmt ");
        assert_eq!(u16::from_le_bytes([b[22], b[23]]), 1); // mono
        assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 16_000);
        assert_eq!(u16::from_le_bytes([b[34], b[35]]), 16);
        assert_eq!(&b[36..40], b"data");
        let samples: Vec<i16> = b[44..].chunks(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(samples, [0, 32767, -32767, 32767, 16384]);
    }

    #[test]
    fn sha256_check_ignores_case_and_rejects_mismatch() {
        use sha2::Digest;
        let abc = hex(&sha2::Sha256::digest(b"abc"));
        assert_eq!(abc, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert!(verify_sha256(&abc, &abc.to_ascii_uppercase()).is_ok());
        let err = verify_sha256(&abc, MODEL_SHA256).unwrap_err().to_string();
        assert!(err.contains("SHA-256 mismatch") && err.contains(MODEL_SHA256), "{err}");
        for pinned in [MODEL_SHA256, RUNTIME_SHA256] {
            assert!(pinned.len() == 64 && pinned.bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }

    #[test]
    fn inference_threads_follow_cpus_and_env() {
        assert_eq!(threads_for(None, 4), 2);
        assert_eq!(threads_for(None, 8), 4);
        assert_eq!(threads_for(None, 16), 6);
        assert_eq!(threads_for(None, 1), 2);
        assert_eq!(threads_for(None, 64), 6);
        assert_eq!(threads_for(Some(3), 16), 3);
        assert_eq!(threads_for(Some(0), 8), 1);
        assert_eq!(threads_for(Some(99), 8), 16);
    }

    #[test]
    fn temp_wav_is_deleted() {
        let wav = TempWav::write(&[0.1; 160]).unwrap();
        let path = wav.0.clone();
        assert!(path.is_file() && path.starts_with(std::env::temp_dir()));
        drop(wav);
        assert!(!path.exists());
    }

    #[test]
    fn transcript_parsing() {
        let stderr = "C:\\x\\parse-options.cc:Read:375 sherpa-onnx-offline.exe --tokens=..\n\
            Started\nDone!\n\nC:\\Temp\\opal-voice-1-0.wav\n\
            {\"lang\": \"\", \"emotion\": \"\", \"event\": \"\", \"text\": \" Öffne bitte den Browser.\", \"timestamps\": [0.32, 0.48], \"tokens\":[\" Ö\", \"ff\"], \"words\": []}\n\
            ----\nnum threads: 4\nElapsed seconds: 0.412 s\n";
        assert_eq!(parse_transcript("", stderr).unwrap(), "Öffne bitte den Browser.");
        assert_eq!(parse_transcript("{\"text\": \"\"}", "").unwrap(), "");
        assert!(!parse_transcript("", "private-sentinel").unwrap_err().to_string().contains("private-sentinel"));
    }

    #[test]
    fn status_lists_missing_files() {
        let m = ModelManager::new(scratch("models"));
        let ModelStatus::Missing(files) = m.status() else { panic!("empty dir cannot be ready") };
        assert_eq!(files.len(), 5);
        assert!(files[0].ends_with(Path::new("bin").join(EXE)));
        std::fs::create_dir_all(m.bin_dir()).unwrap();
        std::fs::create_dir_all(m.model_dir()).unwrap();
        for f in std::iter::once(m.exe()).chain(MODEL_FILES.iter().map(|f| m.model_dir().join(f))) {
            std::fs::write(f, b"x").unwrap();
        }
        assert_eq!(m.status(), ModelStatus::Ready);
        assert!(ParakeetEngine::new(m).is_ready());
    }

    #[tokio::test]
    async fn not_ready_engine_errors_cleanly() {
        let engine = ParakeetEngine::new(ModelManager::new(scratch("none")));
        assert!(!engine.is_ready());
        assert_eq!(engine.transcribe(&[]).await.unwrap(), "");
        let err = engine.transcribe(&[0.0; 1600]).await.unwrap_err();
        assert!(err.to_string().contains("not downloaded"), "{err}");
    }

    #[test]
    fn model_manager_tracks_ten_minute_idle_window() {
        let m = ModelManager::new(scratch("idle"));
        let clone = m.clone();
        assert!(m.is_idle());
        assert!(m.idle_duration().is_none());

        let t0 = Instant::now();
        m.mark_used_at(t0);
        // Shared across clones (e.g. ParakeetEngine and caller handle).
        assert_eq!(clone.last_used(), Some(t0));
        assert!(!clone.is_idle_at(t0 + Duration::from_secs(9 * 60 + 59), IDLE_TIMEOUT));
        assert!(clone.is_idle_at(t0 + IDLE_TIMEOUT, IDLE_TIMEOUT));
        assert!(clone.idle_duration().is_some());

        clone.mark_idle();
        assert!(m.is_idle());
        assert!(m.idle_duration().is_none());
    }

    #[tokio::test]
    async fn mock_records_calls() {
        let m = MockTranscriber::new("hallo");
        assert_eq!(m.transcribe(&[0.0; 320]).await.unwrap(), "hallo");
        assert_eq!(m.calls(), [320]);
    }

    /// Fake server: checks the upgrade and the audio message, answers with a 16-bit-length text frame.
    #[tokio::test]
    async fn websocket_client_speaks_the_server_protocol() {
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut tcp = BufReader::new(tcp);
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                tcp.read_until(b'\n', &mut head).await.unwrap();
            }
            assert!(head.starts_with(b"GET / HTTP/1.1\r\n") && head.windows(18).any(|w| w == b"Upgrade: websocket"));
            tcp.write_all(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n").await.unwrap();
            let mut h = [0u8; 4];
            tcp.read_exact(&mut h).await.unwrap();
            assert_eq!(h, [0x82, 0x80 | 126, 0x01, 0x98]); // FIN binary, masked, 8 + 100 * 4 = 408 bytes
            let mut msg = vec![0u8; 4 + 408];
            tcp.read_exact(&mut msg).await.unwrap();
            assert_eq!(&msg[..4], &[0; 4]); // mask key
            assert_eq!(i32::from_le_bytes(msg[4..8].try_into().unwrap()), 16_000);
            assert_eq!(i32::from_le_bytes(msg[8..12].try_into().unwrap()), 400);
            assert_eq!(f32::from_le_bytes(msg[12..16].try_into().unwrap()), 0.25);
            assert_eq!(f32::from_le_bytes(msg[16..20].try_into().unwrap()), 1.0); // clamped from 3.0
            let reply = format!(r#"{{"lang": "", "text": " Hallo Welt.", "pad": "{}"}}"#, "x".repeat(200));
            tcp.write_all(&[0x81, 126]).await.unwrap();
            tcp.write_all(&(reply.len() as u16).to_be_bytes()).await.unwrap();
            tcp.write_all(reply.as_bytes()).await.unwrap();
        });
        let mut pcm = vec![0.25; 100];
        pcm[1] = 3.0;
        assert_eq!(ws_transcribe(port, &pcm).await.unwrap(), "Hallo Welt.");
        server.await.unwrap();
    }

    /// Fake model files but no server exe: the start fails at once and is not retried for a while.
    #[tokio::test]
    async fn failed_server_start_backs_off() {
        let m = ModelManager::new(scratch("noserver"));
        std::fs::create_dir_all(m.bin_dir()).unwrap();
        let engine = ParakeetEngine::new(m);
        let mut resident = engine.resident.lock().await;
        assert!(engine.start(&mut resident).await.unwrap_err().to_string().contains("websocket-server"));
        assert!(resident.retry_after.is_some_and(|t| t > Instant::now()));
        assert!(engine.start(&mut resident).await.unwrap_err().to_string().contains("recently"));
    }

    /// A stand-in child: stopped once idle, kept while utterances keep coming, and stops its reaper when replaced.
    #[cfg(windows)]
    #[tokio::test]
    async fn idle_server_is_stopped() {
        let engine = ParakeetEngine::new(ModelManager::new(scratch("reaper")));
        let child = tokio::process::Command::new("cmd").args(["/c", "ping -n 30 127.0.0.1 >NUL"]).kill_on_drop(true).spawn().unwrap();
        let pid = child.id();
        engine.resident.lock().await.server = Some(Server { child, port: 1 });
        engine.models.mark_used();
        engine.stop_when_idle(pid, Duration::from_millis(300));
        for _ in 0..4 {
            tokio::time::sleep(Duration::from_millis(150)).await;
            engine.models.mark_used();
        }
        assert!(engine.resident.lock().await.server.is_some(), "stopped while still in use");
        tokio::time::sleep(Duration::from_millis(700)).await;
        assert!(engine.resident.lock().await.server.is_none(), "idle server kept running");
    }

    #[tokio::test]
    async fn try_transcribe_partial_skips_when_not_running_or_locked() {
        let m = ModelManager::new(scratch("partial_skip"));
        std::fs::create_dir_all(m.bin_dir()).unwrap();
        std::fs::create_dir_all(m.model_dir()).unwrap();
        for f in std::iter::once(m.exe()).chain(MODEL_FILES.iter().map(|f| m.model_dir().join(f))) {
            std::fs::write(f, b"not-an-exe").unwrap();
        }
        let engine = ParakeetEngine::new(m);
        assert!(engine.is_ready());

        // Not started yet: returns Ok(None) immediately and never falls back to the one-shot CLI.
        assert_eq!(engine.try_transcribe_partial(&[0.1; 1600]).await.unwrap(), None);

        // Lock held (e.g. warm_up or final utterance in flight): returns Ok(None) without blocking.
        let _held = engine.resident.lock().await;
        assert_eq!(engine.try_transcribe_partial(&[0.1; 1600]).await.unwrap(), None);
        drop(_held);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn try_transcribe_partial_uses_warm_resident_server() {
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut tcp = BufReader::new(tcp);
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                tcp.read_until(b'\n', &mut head).await.unwrap();
            }
            tcp.write_all(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
                .await
                .unwrap();
            let mut h = [0u8; 4];
            tcp.read_exact(&mut h).await.unwrap();
            let payload_len = u16::from_be_bytes([h[2], h[3]]) as usize;
            let mut body = vec![0u8; 4 + payload_len];
            tcp.read_exact(&mut body).await.unwrap();
            let reply = r#"{"lang": "de", "text": " Öffne Chrome"}"#;
            tcp.write_all(&[0x81, reply.len() as u8]).await.unwrap();
            tcp.write_all(reply.as_bytes()).await.unwrap();
        });

        let engine = ParakeetEngine::new(ModelManager::new(scratch("partial_warm")));
        let child = tokio::process::Command::new("cmd")
            .args(["/c", "ping -n 30 127.0.0.1 >NUL"])
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        engine.resident.lock().await.server = Some(Server { child, port });

        let text = engine.try_transcribe_partial(&[0.1; 100]).await.unwrap();
        assert_eq!(text.as_deref(), Some("Öffne Chrome"));
        server.await.unwrap();
    }

    /// Live: the real resident server against the model's own test WAVs (22.05 and 24 kHz, resampled
    /// like the mic path), cold start, warm calls, a crashed server, and the one-shot CLI for comparison.
    /// Downloads about 520 MB into `%LOCALAPPDATA%\Opal\voice` if missing.
    /// Run with `cargo test -p opal-voice --lib -- --ignored --nocapture real_parakeet`.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore]
    async fn real_parakeet_end_to_end() {
        let models = ModelManager::default_location().unwrap();
        models
            .download_model_and_runtime(|p| {
                if p.extracting || p.downloaded % (50 << 20) < (1 << 20) {
                    eprintln!("{p:?}");
                }
            })
            .await
            .unwrap();
        let engine = ParakeetEngine::new(models.clone());
        let mut wavs: Vec<_> = std::fs::read_dir(models.model_dir().join("test_wavs")).unwrap().map(|e| e.unwrap().path()).collect();
        wavs.sort();
        let de = read_wav_as_16k(&models.model_dir().join("test_wavs").join("de.wav"));
        let timed = async |label: &str, pcm: &[f32]| {
            let t = Instant::now();
            let text = engine.transcribe(pcm).await.unwrap();
            eprintln!("{label}: {} ms for {} ms audio: {text}", t.elapsed().as_millis(), pcm.len() / 16);
            assert!(!text.is_empty());
            text
        };
        assert_eq!(timed("de cold (server start + decode)", &de).await, "Alles hat ein Ende, nur die Wurst hat zwei.");
        for wav in &wavs {
            timed(&format!("{} warm", wav.file_name().unwrap().display()), &read_wav_as_16k(wav)).await;
        }
        timed("de warm", &de).await;

        // The server dies under us: the next utterance restarts it transparently.
        engine.resident.lock().await.server.as_mut().unwrap().child.start_kill().unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        timed("de after server crash (restart)", &de).await;
        timed("de warm again", &de).await;

        let t = Instant::now();
        let text = engine.transcribe_once(&de).await.unwrap();
        eprintln!("de one-shot CLI (old path): {} ms: {text}", t.elapsed().as_millis());
        engine.stop_resident().await;
        assert!(engine.resident.lock().await.server.is_none());
    }

    /// Live: `warm_up` loads the server in the background; leaking the engine skips every destructor,
    /// like Tauri's `exit`. Afterwards no `sherpa-onnx-offline-websocket-server` may remain.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore]
    async fn real_server_dies_with_opal() {
        let engine = ParakeetEngine::new(ModelManager::default_location().unwrap());
        engine.warm_up();
        let t = Instant::now();
        while engine.resident.try_lock().map_or(true, |r| r.server.is_none()) {
            assert!(t.elapsed() < STARTUP_TIMEOUT, "warm-up never finished");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        eprintln!("warm-up ready after {} ms", t.elapsed().as_millis());
        std::mem::forget(engine);
    }

    /// Test helper for 16-bit mono WAVs at any rate: decodes the `data` chunk and resamples to 16 kHz.
    fn read_wav_as_16k(path: &Path) -> Vec<f32> {
        let b = std::fs::read(path).unwrap();
        assert_eq!(u16::from_le_bytes([b[22], b[23]]), 1, "{}", path.display());
        let rate = u32::from_le_bytes(b[24..28].try_into().unwrap());
        let at = b.windows(4).position(|w| w == b"data").unwrap() + 8;
        let mut out = Vec::new();
        crate::capture::Resampler::new(rate, 1)
            .process(b[at..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0), &mut out);
        out
    }
}
