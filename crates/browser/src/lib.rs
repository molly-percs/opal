//! Dedicated headless Chrome. All input goes through a flattened CDP session.
mod actions;
mod cdp;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, bail, ensure};
use cdp::Cdp;
use opal_core::*;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};
use tokio::{process::Child, sync::Mutex};

pub const AGENT_BROWSER_PROCESS: &str = "opal-agent-browser";
const WIDTH: i32 = 1280;
const HEIGHT: i32 = 800;
static NEXT: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
struct State {
    chrome: Option<(cdp::Headless, String)>,
    login: Option<Child>,
    tabs: HashMap<String, Arc<Mutex<Tab>>>,
}
#[derive(Default)]
pub struct AgentBrowser {
    state: Mutex<State>,
    profile: Option<PathBuf>,
}

fn check_url(url: &str) -> Result<()> {
    let scheme = url
        .split_once(':')
        .context("expected web URL")?
        .0
        .to_ascii_lowercase();
    ensure!(
        matches!(scheme.as_str(), "http" | "https" | "data") || url == "about:blank",
        "unsupported URL"
    );
    ensure!(!safety::is_banking_url(url), "banking URL refused");
    Ok(())
}

impl AgentBrowser {
    pub fn new() -> Self {
        Self::default()
    }
    fn profile(&self) -> Result<PathBuf> {
        if let Some(path) = &self.profile {
            return Ok(path.clone());
        }
        Ok(
            PathBuf::from(std::env::var_os("LOCALAPPDATA").context("missing LOCALAPPDATA")?)
                .join("Opal/agent-browser"),
        )
    }
    pub async fn open(&self, url: &str) -> Result<String> {
        check_url(url)?;
        let mut state = self.state.lock().await;
        if let Some(child) = &mut state.login {
            ensure!(child.try_wait()?.is_some(), "close the login window first");
            state.login = None;
        }
        if let Some((child, _)) = &mut state.chrome
            && child.try_wait()?.is_some()
        {
            state.tabs.clear();
            state.chrome = None;
        }
        if state.chrome.is_none() {
            state.chrome = Some(cdp::launch(&self.profile()?).await?)
        }
        let endpoint = state.chrome.as_ref().unwrap().1.clone();
        drop(state);
        let mut c = Cdp::connect(&endpoint).await?;
        let target = c
            .call("Target.createTarget", json!({"url":"about:blank"}))
            .await?;
        let id = target["targetId"]
            .as_str()
            .context("missing target")?
            .to_owned();
        let result = async {
            let attached = c
                .call(
                    "Target.attachToTarget",
                    json!({"targetId":id,"flatten":true}),
                )
                .await?;
            c.session = attached["sessionId"]
                .as_str()
                .context("missing session")?
                .into();
            c.call(
                "Emulation.setDeviceMetricsOverride",
                json!({"width":WIDTH,"height":HEIGHT,"deviceScaleFactor":1,"mobile":false}),
            )
            .await?;
            c.call(
                "Fetch.enable",
                json!({"patterns":[{"resourceType":"Document","requestStage":"Request"}]}),
            )
            .await?;
            let nav = c.call("Page.navigate", json!({"url":url})).await?;
            ensure!(!c.denied.load(Ordering::Acquire), "banking URL refused");
            if let Some(err) = nav.get("errorText") {
                bail!("navigation failed: {err}")
            }
            Ok(())
        }
        .await;
        if let Err(err) = result {
            c.session.clear();
            let _ = c.call("Target.closeTarget", json!({"targetId":id})).await;
            return Err(err);
        }
        let mut state = self.state.lock().await;
        ensure!(
            state.chrome.as_ref().is_some_and(|(_, e)| e == &endpoint),
            "browser stopped"
        );
        state
            .tabs
            .insert(id.clone(), Arc::new(Mutex::new(Tab { c, last: None })));
        Ok(id)
    }
    pub async fn show_for_login(&self, url: &str) -> Result<()> {
        check_url(url)?;
        let mut state = self.state.lock().await;
        state.stop().await;
        let child = cdp::command(&self.profile()?)?
            .args(["--new-window", url])
            .spawn()?;
        if state
            .login
            .as_mut()
            .is_none_or(|old| !matches!(old.try_wait(), Ok(None)))
        {
            state.login = Some(child)
        }
        Ok(())
    }
    async fn tab(&self, id: &str) -> Result<tokio::sync::OwnedMutexGuard<Tab>> {
        let tab = self
            .state
            .lock()
            .await
            .tabs
            .get(id)
            .cloned()
            .context("unknown tab")?;
        Ok(tab.lock_owned().await)
    }
    pub async fn observe(&self, tab: &str, screenshot: bool) -> Result<ScreenObservation> {
        self.tab(tab).await?.observe(screenshot).await
    }
    pub async fn execute(
        &self,
        tab: &str,
        batch: &ActionBatch,
        cancel: Arc<AtomicBool>,
    ) -> BatchReport {
        let mut report = BatchReport {
            executed: 0,
            status: BatchStatus::Completed,
            error: None,
            observation: None,
            read_output: None,
        };
        if let Err(err) =
            async { self.tab(tab).await?.run(batch, &cancel, &mut report).await }.await
        {
            report.status = BatchStatus::Failed;
            report.error = Some(format!("{err:#}"));
        }
        report
    }
    pub async fn read_page(&self, tab: &str) -> Result<String> {
        let tab = self.tab(tab).await?;
        ensure!(tab.scan().await?.blocked.is_none(), "page blocked");
        tab.read().await
    }
    pub async fn screenshot(&self, tab: &str) -> Result<Screenshot> {
        let tab = self.tab(tab).await?;
        ensure!(tab.scan().await?.blocked.is_none(), "page blocked");
        tab.capture().await
    }
    pub async fn shutdown(&self) {
        self.state.lock().await.stop().await
    }
}
impl State {
    async fn stop(&mut self) {
        self.tabs.clear();
        if let Some((mut child, _)) = self.chrome.take() {
            let _ = child.kill().await;
        }
    }
}

struct Tab {
    c: Cdp,
    last: Option<ScreenObservation>,
}

#[derive(serde::Deserialize)]
struct Scan {
    title: String,
    url: String,
    elements: Vec<UiElement>,
    text: Vec<String>,
    frames: Vec<String>,
}

fn control(role: &str) -> Option<&'static str> {
    Some(match role {
        "button" | "summary" => "Button",
        "textbox" | "textarea" | "searchbox" => "Edit",
        "link" => "Hyperlink",
        "checkbox" | "switch" => "CheckBox",
        "radio" => "RadioButton",
        "select" | "combobox" => "ComboBox",
        "li" | "listitem" | "option" => "ListItem",
        "menuitem" | "menuitemcheckbox" | "menuitemradio" => "MenuItem",
        "tab" => "TabItem",
        "iframe" | "document" => "Document",
        "range" | "slider" => "Slider",
        "number" | "spinbutton" => "Spinner",
        "listbox" => "List",
        "treeitem" => "TreeItem",
        _ => return None,
    })
}
fn challenge(src: &str) -> bool {
    let lower = src.to_ascii_lowercase();
    [
        "recaptcha",
        "hcaptcha",
        "challenges.cloudflare.com",
        "arkoselabs",
        "funcaptcha",
    ]
    .iter()
    .any(|s| lower.contains(s))
}

impl Tab {
    async fn evaluate(&self, full: bool) -> Result<Value> {
        let frame = self.c.call("Page.getFrameTree", json!({})).await?;
        let world = self
            .c
            .call(
                "Page.createIsolatedWorld",
                json!({"frameId":frame["frameTree"]["frame"]["id"],"worldName":"opal"}),
            )
            .await?;
        let script = include_str!("scan.js")
            .replace("FULL", &full.to_string())
            .replace("MAX_VISIBLE_SNIPPETS", &MAX_VISIBLE_SNIPPETS.to_string())
            .replace("MAX_VISIBLE_CHARS", &MAX_VISIBLE_CHARS.to_string())
            .replace("MAX_SNIPPET_CHARS", &MAX_SNIPPET_CHARS.to_string());
        let mut result = self
            .c
            .call(
                "Runtime.evaluate",
                json!({
                    "contextId": world["executionContextId"],
                    "expression": script,
                    "returnByValue": true,
                    "timeout": 4000
                }),
            )
            .await?;
        ensure!(result.get("exceptionDetails").is_none(), "page scan failed");
        Ok(result["result"]["value"].take())
    }
    async fn scan(&self) -> Result<ScreenObservation> {
        let start = Instant::now();
        let mut s: Scan = serde_json::from_value(self.evaluate(false).await?)?;
        s.elements.retain_mut(|e| {
            let Some(name) = control(&e.control_type) else {
                return false;
            };
            e.control_type = name.into();
            true
        });
        let blocked = if self.c.denied.load(Ordering::Acquire) || safety::is_banking_url(&s.url) {
            Some(BlockReason::Banking)
        } else if s.frames.iter().any(|f| challenge(f)) {
            Some(BlockReason::Captcha)
        } else {
            safety::detect_captcha_in_elements(&s.elements, &s.title)
        };
        Ok(ScreenObservation {
            seq: 0,
            window: Some(WindowInfo {
                hwnd: 0,
                title: s.title,
                process: AGENT_BROWSER_PROCESS.into(),
                rect: Rect {
                    left: 0,
                    top: 0,
                    right: WIDTH,
                    bottom: HEIGHT,
                },
            }),
            // A data URL embeds the entire source, including initial password values.
            url: Some(if s.url.starts_with("data:") {
                "data:".into()
            } else {
                s.url
            }),
            elements: s.elements,
            visible_text: s.text,
            screenshot: None,
            blocked,
            scan_ms: start.elapsed().as_millis() as u32,
        })
    }
    async fn observe(&mut self, screenshot: bool) -> Result<ScreenObservation> {
        let mut obs = self.scan().await?;
        obs.seq = NEXT.fetch_add(1, Ordering::Relaxed);
        if screenshot && obs.blocked.is_none() {
            let mut shot = self.capture().await?;
            // Rects are already screenshot pixels (fixed viewport, scale 1), so tags line up 1:1.
            shot.base64 = annotate_jpeg(&shot.base64, &obs.elements)?;
            obs.screenshot = Some(shot)
        }
        let image = obs.screenshot.take();
        self.last = Some(obs.clone());
        obs.screenshot = image;
        Ok(obs)
    }
    async fn read(&self) -> Result<String> {
        serde_json::from_value(self.evaluate(true).await?).map_err(Into::into)
    }
    async fn capture(&self) -> Result<Screenshot> {
        let data = self
            .c
            .call(
                "Page.captureScreenshot",
                json!({"format":"jpeg","quality":85}),
            )
            .await?;
        Ok(Screenshot {
            mime: "image/jpeg".into(),
            base64: data["data"].as_str().context("missing JPEG")?.into(),
            width: WIDTH as u32,
            height: HEIGHT as u32,
            scale: 1.,
            origin_x: 0,
            origin_y: 0,
        })
    }
}

/// Draws the same Set-of-Mark `[id]` tags as foreground screenshots onto a CDP JPEG.
fn annotate_jpeg(b64: &str, elements: &[opal_core::UiElement]) -> Result<String> {
    use base64::Engine as _;
    let engine = base64::engine::general_purpose::STANDARD;
    let mut img = image::load_from_memory(&engine.decode(b64)?)?.to_rgb8();
    opal_desktop::som::annotate(&mut img, elements, 0, 0, 1.0);
    let mut out = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 85).encode_image(&img)?;
    Ok(engine.encode(out.into_inner()))
}
