use anyhow::{Context, Result, bail, ensure};
use futures_util::{SinkExt, StreamExt};
use opal_core::safety;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    process::Command,
    sync::{mpsc, oneshot},
    time::{sleep, timeout},
};
use tokio_tungstenite::{connect_async, tungstenite::Message};

/// The Chromium browser that runs the agent profile: `OPAL_BROWSER_PATH`, else Google Chrome,
/// else Microsoft Edge, which ships with every Windows 10/11 and takes the same CDP flags.
fn browser() -> Result<Command> {
    if let Some(path) = std::env::var_os("OPAL_BROWSER_PATH").map(PathBuf::from)
        && path.is_file()
    {
        return Ok(Command::new(path));
    }
    let candidates = [
        ("chrome.exe", ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"], "Google/Chrome/Application/chrome.exe"),
        ("msedge.exe", ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"], "Microsoft/Edge/Application/msedge.exe"),
    ];
    for (exe, vars, install) in candidates {
        if let Some(path) = find_installed(exe, &vars, install) {
            return Ok(Command::new(path));
        }
    }
    bail!("No Chromium browser (Chrome or Edge) found; install one or set OPAL_BROWSER_PATH")
}

fn find_installed(exe: &str, vars: &[&str], install: &str) -> Option<PathBuf> {
    // Read App Paths in-process: spawning reg.exe from Opal's GUI process flashes the
    // "app starting" cursor, which a background agent must never do.
    for hive in [windows::Win32::System::Registry::HKEY_CURRENT_USER, windows::Win32::System::Registry::HKEY_LOCAL_MACHINE] {
        if let Some(path) = app_path(hive, exe).map(PathBuf::from)
            && path.is_file()
        {
            return Some(path);
        }
    }
    vars.iter()
        .filter_map(|var| std::env::var_os(var))
        .map(|dir| PathBuf::from(dir).join(install))
        .find(|path| path.is_file())
}

pub fn command(profile: &Path) -> Result<Command> {
    let mut cmd = browser()?;
    cmd.arg(format!("--user-data-dir={}", profile.display()))
        .args([
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-mode",
        ]);
    Ok(cmd)
}

fn endpoint(file: &str) -> Option<String> {
    let mut lines = file.lines();
    let port = lines.next()?.parse::<u16>().ok()?;
    let id = lines.next()?.strip_prefix("/devtools/browser/")?;
    (port != 0 && !id.is_empty() && id.bytes().all(|c| c.is_ascii_hexdigit() || c == b'-'))
        .then(|| format!("ws://127.0.0.1:{port}/devtools/browser/{id}"))
}

pub async fn launch(profile: &Path) -> Result<(Headless, String)> {
    std::fs::create_dir_all(profile)?;
    let file = profile.join("DevToolsActivePort");
    if file.exists() {
        std::fs::remove_file(&file)?;
    }
    let mut child = spawn_quiet(command(profile)?.args(["--headless=new", "--remote-debugging-port=0", "about:blank"]))?;
    let url = timeout(Duration::from_secs(12), async {
        loop {
            ensure!(
                child.try_wait()?.is_none(),
                "Browser exited; close the login window first"
            );
            if let Ok(data) = std::fs::read_to_string(&file)
                && let Some(url) = endpoint(&data)
            {
                return Ok::<_, anyhow::Error>(url);
            }
            sleep(Duration::from_millis(30)).await;
        }
    })
    .await
    .context("Browser startup timeout")??;
    Ok((child, url))
}

/// Headless Chrome started with `STARTF_FORCEOFFFEEDBACK`: a plain spawn shows the user the
/// "app starting" cursor for a moment, which a background agent must never do. Killed on drop.
pub struct Headless(windows::Win32::Foundation::HANDLE);

// shortcut: std's `startupinfo_force_feedback` is unstable in Rust 1.95; switch to it once it is stable.
fn spawn_quiet(cmd: &mut Command) -> Result<Headless> {
    use windows::Win32::System::Threading::{CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CreateProcessW, ResumeThread, PROCESS_INFORMATION, STARTF_FORCEOFFFEEDBACK, STARTUPINFOW};
    use windows::core::PWSTR;
    let std = cmd.as_std();
    let mut line = format!("\"{}\"", std.get_program().to_string_lossy());
    for arg in std.get_args() {
        // Our arguments never contain quotes; paths may contain spaces.
        line.push_str(&format!(" \"{}\"", arg.to_string_lossy()));
    }
    let mut wide: Vec<u16> = line.encode_utf16().chain([0]).collect();
    let si = STARTUPINFOW { cb: size_of::<STARTUPINFOW>() as u32, dwFlags: STARTF_FORCEOFFFEEDBACK, ..Default::default() };
    let mut pi = PROCESS_INFORMATION::default();
    unsafe {
        CreateProcessW(None, Some(PWSTR(wide.as_mut_ptr())), None, None, false, CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED, None, None, &si, &mut pi)
            .context("start headless browser")?;
        // Assigned before it runs, so every Chrome child joins the job and dies with Opal.
        let assigned = kill_with_opal_job().and_then(|job| windows::Win32::System::JobObjects::AssignProcessToJobObject(job, pi.hProcess).map_err(Into::into));
        let _ = ResumeThread(pi.hThread);
        let _ = windows::Win32::Foundation::CloseHandle(pi.hThread);
        if let Err(e) = assigned {
            tracing::warn!(error = %e, "headless Chrome outlives a crashed Opal");
        }
    }
    Ok(Headless(pi.hProcess))
}

/// Job that kills its processes when Opal exits, crashes or is killed: an orphaned headless
/// Chrome would keep the agent profile locked and break every later background open.
fn kill_with_opal_job() -> Result<windows::Win32::Foundation::HANDLE> {
    use windows::Win32::System::JobObjects::*;
    static JOB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(&job) = JOB.get() {
        return Ok(windows::Win32::Foundation::HANDLE(job as *mut _));
    }
    unsafe {
        let job = CreateJobObjectW(None, None)?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, (&raw const info).cast(), size_of_val(&info) as u32)?;
        // Never closed: the handle must live exactly as long as the Opal process.
        Ok(windows::Win32::Foundation::HANDLE(*JOB.get_or_init(|| job.0 as usize) as *mut _))
    }
}

// SAFETY: a process handle may be used and closed from any thread.
unsafe impl Send for Headless {}
unsafe impl Sync for Headless {}

impl Headless {
    pub fn try_wait(&mut self) -> std::io::Result<Option<()>> {
        use windows::Win32::System::Threading::WaitForSingleObject;
        Ok((unsafe { WaitForSingleObject(self.0, 0) } == windows::Win32::Foundation::WAIT_OBJECT_0).then_some(()))
    }
    pub async fn kill(&mut self) -> std::io::Result<()> {
        unsafe { windows::Win32::System::Threading::TerminateProcess(self.0, 1) }.map_err(std::io::Error::other)
    }
}

impl Drop for Headless {
    fn drop(&mut self) {
        unsafe {
            let _ = windows::Win32::System::Threading::TerminateProcess(self.0, 1);
            let _ = windows::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

/// Default value of `App Paths\<exe>` in `hive`, e.g. `exe = "chrome.exe"` or `"msedge.exe"`.
fn app_path(hive: windows::Win32::System::Registry::HKEY, exe: &str) -> Option<String> {
    use windows::Win32::System::Registry::{RRF_RT_REG_SZ, RegGetValueW};
    use windows::core::PCWSTR;
    let mut buf = [0u16; 1024];
    let mut len = size_of_val(&buf) as u32;
    let key: Vec<u16> = format!(r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}").encode_utf16().chain([0]).collect();
    unsafe { RegGetValueW(hive, PCWSTR(key.as_ptr()), None, RRF_RT_REG_SZ, None, Some(buf.as_mut_ptr().cast()), Some(&mut len)) }.ok().ok()?;
    let chars = (len as usize / 2).saturating_sub(1);
    Some(String::from_utf16_lossy(&buf[..chars]).trim().trim_matches('"').to_owned())
}

type Request = (Value, oneshot::Sender<Value>);
pub struct Cdp {
    tx: mpsc::Sender<Request>,
    pub session: String,
    pub denied: Arc<AtomicBool>,
}

impl Cdp {
    pub async fn connect(url: &str) -> Result<Self> {
        let (mut socket, _) = timeout(Duration::from_secs(5), connect_async(url)).await??;
        let (tx, mut rx) = mpsc::channel::<Request>(1);
        let denied = Arc::new(AtomicBool::new(false));
        let blocked = denied.clone();
        // One browser socket per tab. Service paused navigations even between agent calls.
        tokio::spawn(async move {
            let mut id = 0u64;
            let mut pending = None;
            loop {
                let msg = tokio::select! {
                    req=rx.recv()=>{
                        let Some((mut req,reply))=req else{break};
                        id+=1;
                        req["id"]=json!(id);
                        pending=Some(reply);
                        req
                    }
                    event=socket.next()=>{
                        let Some(Ok(frame))=event else{break};
                        let Ok(v)=serde_json::from_slice::<Value>(&frame.into_data()) else{continue};
                        if v["id"].as_u64()==Some(id) && let Some(reply)=pending.take(){let _=reply.send(v);continue}
                        if v["method"]!="Fetch.requestPaused"{continue}
                        let p=&v["params"];
                        let mut params=json!({"requestId":p["requestId"]});
                        let method=if p["request"]["url"].as_str().is_none_or(safety::is_banking_url){
                            blocked.store(true,Ordering::Release);
                            params["errorReason"]=json!("BlockedByClient");
                            "Fetch.failRequest"
                        } else {"Fetch.continueRequest"};
                        json!({"id":-1,"sessionId":v["sessionId"],"method":method,"params":params})
                    }
                };
                if !matches!(
                    timeout(
                        Duration::from_secs(5),
                        socket.send(Message::text(msg.to_string()))
                    )
                    .await,
                    Ok(Ok(()))
                ) {
                    break;
                }
            }
        });
        Ok(Self {
            tx,
            session: String::new(),
            denied,
        })
    }

    pub async fn call(&self, method: &str, params: Value) -> Result<Value> {
        let mut req = json!({"method":method,"params":params});
        if !self.session.is_empty() {
            req["sessionId"] = json!(self.session.clone())
        }
        let (tx, rx) = oneshot::channel();
        let reply = timeout(Duration::from_secs(10), async {
            self.tx
                .send((req, tx))
                .await
                .map_err(|_| anyhow::anyhow!("Chrome disconnected"))?;
            rx.await.context("Chrome disconnected")
        })
        .await
        .with_context(|| format!("{method} timeout"))??;
        if let Some(err) = reply.get("error") {
            bail!("{method}: {err}")
        }
        Ok(reply["result"].clone())
    }
}

#[test]
fn active_port() {
    assert_eq!(
        endpoint("4567\r\n/devtools/browser/ab-12\n").unwrap(),
        "ws://127.0.0.1:4567/devtools/browser/ab-12"
    );
    for bad in [
        "",
        "0\n/devtools/browser/a",
        "42\n/devtools/page/f",
        "65536\n/devtools/browser/b",
    ] {
        assert!(endpoint(bad).is_none())
    }
}
