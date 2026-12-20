//! MCP server over stdio (JSON-RPC 2.0, one message per line) for T3 Code agents.
//! Every tool forwards to the running Opal daemon over the named pipe; screenshots come back as image blocks.

use std::io::{self, Write};
use std::sync::Arc;

use anyhow::Result;
use opal_core::{ExecTarget, IpcRequest, IpcResponse, MAX_WAIT_ANSWER_MS};
use serde_json::{Value, json};

use crate::pipe::{ANSWER_CANCELLED, PipeClient};

pub const PROTOCOL_VERSION: &str = "2024-11-05";

const INSTRUCTIONS: &str = "Opal drives the user's real Windows desktop. Loop: opal_observe, then opal_act_batch with 5 to 20 actions \
that use element ids from that observation_seq, read the fresh observation in the report, repeat. Batch boldly, decide on your own, \
ask the user only when you truly cannot. Multi-page forms and long documents: call opal_read_page once to get all text and fields, \
including those below the fold, instead of scroll-and-screenshot loops; use opal_read_file and opal_read_clipboard for fast local data. \
Visual pages: opal_observe with screenshot true draws Set-of-Mark [id] tags on the image that match the element ids. \
Captchas and online banking are hard stops: never try to solve or bypass them, hand over with opal_ask_user kind handover. \
Background mode is the default when the user keeps working meanwhile: it never moves the mouse, takes focus or touches the clipboard. \
For websites call opal_open with background true and pass the returned {tab} as `target` to opal_observe, opal_act_batch, \
opal_read_page and opal_screenshot. For native apps pass {hwnd} from opal_list_windows as `target`. \
An error starting with needs_foreground means that step has no background route: ask the user, and switch to foreground \
(no target) only with their consent. A login, captcha or blocked tab: call opal_open with show true on that URL so the user \
can do it in a visible window, then opal_ask_user kind handover.";

pub struct McpServer {
    pipe_name: String,
}

impl McpServer {
    pub fn new(pipe_name: impl Into<String>) -> Self {
        Self { pipe_name: pipe_name.into() }
    }

    /// Serves stdin/stdout until stdin closes. Requests run concurrently, so a long `opal_wait_answer` never blocks `ping`.
    pub async fn run_stdio(self) -> Result<()> {
        let server = Arc::new(self);
        let (in_tx, mut in_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        // Plain threads for stdio: the workspace tokio build has no `io-std`.
        std::thread::spawn(move || {
            for line in io::stdin().lines() {
                let Ok(line) = line else { break };
                if in_tx.send(line).is_err() {
                    break;
                }
            }
        });
        let (out_tx, out_rx) = std::sync::mpsc::channel::<String>();
        let writer = std::thread::spawn(move || -> io::Result<()> {
            let mut out = io::stdout().lock();
            for line in out_rx {
                writeln!(out, "{line}")?;
                out.flush()?;
            }
            Ok(())
        });
        let mut inflight = tokio::task::JoinSet::new();
        while let Some(line) = in_rx.recv().await {
            while inflight.try_join_next().is_some() {}
            let (server, out_tx) = (server.clone(), out_tx.clone());
            inflight.spawn(async move {
                if let Some(resp) = server.handle_line(&line).await {
                    let _ = out_tx.send(resp.to_string());
                }
            });
        }
        while inflight.join_next().await.is_some() {}
        drop(out_tx);
        writer.join().map_err(|_| io::Error::other("stdio writer panicked"))??;
        Ok(())
    }

    /// One raw line from the client; `None` when nothing must be sent back.
    pub async fn handle_line(&self, line: &str) -> Option<Value> {
        if line.trim().is_empty() {
            return None;
        }
        match serde_json::from_str::<Value>(line) {
            Ok(msg) if msg.is_object() => self.handle_message(msg).await,
            Ok(_) => Some(error_response(Value::Null, -32600, "expected a single JSON-RPC object")),
            Err(e) => Some(error_response(Value::Null, -32700, &format!("parse error: {e}"))),
        }
    }

    pub async fn handle_message(&self, msg: Value) -> Option<Value> {
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        if !matches!(id, Value::Null | Value::String(_) | Value::Number(_)) {
            return Some(error_response(Value::Null, -32600, "invalid request id"));
        }
        if msg.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(error_response(id, -32600, "expected JSON-RPC 2.0"));
        }
        let Some(method) = msg.get("method").and_then(Value::as_str) else {
            if msg.get("method").is_none() && (msg.get("result").is_some() || msg.get("error").is_some()) {
                return None;
            }
            return Some(error_response(id, -32600, "expected a method"));
        };
        // A notification never receives a response.
        msg.get("id")?;
        if msg.get("params").is_some_and(|p| !p.is_object() && !p.is_array()) {
            return Some(error_response(id, -32602, "invalid parameters"));
        }
        let params = msg.get("params").cloned().unwrap_or(Value::Null);
        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "opal", "version": env!("CARGO_PKG_VERSION") },
                "instructions": INSTRUCTIONS,
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tools() })),
            "tools/call" => self.call_tool(&params).await,
            _ => Err((-32601, format!("method not found: {method}"))),
        };
        Some(match result {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err((code, message)) => error_response(id, code, &message),
        })
    }

    async fn call_tool(&self, params: &Value) -> Result<Value, (i64, String)> {
        let name = params.get("name").and_then(Value::as_str).unwrap_or_default();
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
        if name.is_empty() || !args.is_object() {
            return Err((-32602, "expected tool name and object arguments".into()));
        }
        let req = match to_request(name, args) {
            Ok(Some(req)) => req,
            Ok(None) => return Err((-32602, format!("unknown tool: {name}"))),
            // Bad arguments go back as a tool error so the model can correct itself.
            Err(e) => return Ok(text_result(&format!("invalid arguments for {name}: {e}"), true)),
        };
        Ok(match PipeClient::call(&self.pipe_name, &req).await {
            Ok(IpcResponse::Text(text)) if read_page_needs_visual_fallback(&text) && let Some(observe) = visual_fallback(&req) => {
                match PipeClient::call(&self.pipe_name, &observe).await {
                    Ok(obs_resp) => {
                        let mut res = tool_result(obs_resp);
                        if let Some(arr) = res.get_mut("content").and_then(Value::as_array_mut) {
                            arr.insert(
                                0,
                                json!({ "type": "text", "text": "visual_fallback=true: no UIA text on page, attached Set-of-Mark screenshot" }),
                            );
                        }
                        res
                    }
                    Err(_) => text_result(&text, false),
                }
            }
            Ok(resp) => tool_result(resp),
            Err(e) => text_result(&format!("{e:#}"), true),
        })
    }
}

/// Triggers an immediate visual fallback when `opal_read_page` returns empty text or an error
/// (never on an arbitrary character threshold, so short clean dialogs stay pure cheap text).
fn read_page_needs_visual_fallback(text: &str) -> bool {
    text.trim().is_empty()
}

/// The observation that stands in for an empty read, on the same target as the read.
fn visual_fallback(req: &IpcRequest) -> Option<IpcRequest> {
    match req {
        IpcRequest::ReadPage => Some(IpcRequest::Observe { screenshot: true }),
        IpcRequest::BgReadPage { target } => Some(IpcRequest::BgObserve { target: target.clone(), screenshot: true }),
        _ => None,
    }
}

fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn to_request(name: &str, mut args: Value) -> Result<Option<IpcRequest>, String> {
    // `target` routes to background mode; `opal_open` uses the same key for its URL or app.
    let bg = match args.get("target") {
        Some(t) if name != "opal_open" => Some(serde_json::from_value::<ExecTarget>(t.clone()).map_err(|_| "`target` must be {tab} or {hwnd}".to_string())?),
        _ => None,
    };
    if bg.is_some() && let Some(map) = args.as_object_mut() {
        map.remove("target");
    }
    let string = |key: &str| args.get(key).and_then(Value::as_str).map(str::to_owned).ok_or_else(|| format!("missing string `{key}`"));
    let flag = |key: &str| args.get(key).and_then(Value::as_bool).unwrap_or(false);
    if let Some(target) = bg {
        return Ok(Some(match name {
            "opal_observe" => IpcRequest::BgObserve { target, screenshot: flag("screenshot") },
            "opal_act_batch" => IpcRequest::BgActBatch { target, batch: serde_json::from_value(args).map_err(|e| e.to_string())? },
            "opal_read_page" => IpcRequest::BgReadPage { target },
            "opal_screenshot" => IpcRequest::BgScreenshot { target },
            _ => return Err("`target` only applies to opal_observe, opal_act_batch, opal_read_page and opal_screenshot".into()),
        }));
    }
    Ok(Some(match name {
        "opal_observe" => IpcRequest::Observe { screenshot: flag("screenshot") },
        "opal_act_batch" => IpcRequest::ActBatch(serde_json::from_value(args).map_err(|e| e.to_string())?),
        "opal_screenshot" => IpcRequest::Screenshot,
        "opal_open" if flag("background") || flag("show") => IpcRequest::BgOpen { url: string("target")?, show: flag("show") },
        "opal_open" => IpcRequest::Open { target: string("target")? },
        "opal_list_windows" => IpcRequest::ListWindows,
        "opal_focus_window" => IpcRequest::FocusWindow { query: string("query")? },
        "opal_read_page" => IpcRequest::ReadPage,
        "opal_read_clipboard" => IpcRequest::ReadClipboard,
        "opal_read_file" => IpcRequest::ReadFile { path: string("path")? },
        "opal_ask_user" => IpcRequest::AskUser(serde_json::from_value(args).map_err(|e| e.to_string())?),
        "opal_wait_answer" => {
            IpcRequest::WaitAnswer { timeout_ms: args.get("timeout_ms").and_then(Value::as_u64).unwrap_or(MAX_WAIT_ANSWER_MS) }
        }
        "opal_status" => IpcRequest::Status,
        "opal_stop" => IpcRequest::Stop,
        _ => return Ok(None),
    }))
}

fn text_result(text: &str, is_error: bool) -> Value {
    json!({ "content": [{ "type": "text", "text": text }], "isError": is_error })
}

/// Compact JSON text plus one native image block per screenshot found anywhere in the response.
fn tool_result(resp: IpcResponse) -> Value {
    // A closed question is an answer, not a failure, and unlike a timeout it is final.
    if matches!(&resp, IpcResponse::Error(e) if e == ANSWER_CANCELLED) {
        return text_result(&json!({ "type": "cancelled" }).to_string(), false);
    }
    // Read results go back as plain text, not JSON-escaped, so the model reads them as written.
    if let IpcResponse::Text(text) = &resp {
        return text_result(text, false);
    }
    let is_error = matches!(resp, IpcResponse::Error(_));
    let mut value = serde_json::to_value(&resp).unwrap_or(Value::Null);
    let mut images = Vec::new();
    take_images(&mut value, &mut images);
    let mut content = vec![json!({ "type": "text", "text": value.to_string() })];
    content.extend(images.into_iter().map(|(data, mime)| json!({ "type": "image", "data": data, "mimeType": mime })));
    json!({ "content": content, "isError": is_error })
}

/// Moves every `Screenshot::base64` out of the JSON text, so the model gets pixels once, as an image.
fn take_images(value: &mut Value, out: &mut Vec<(String, String)>) {
    match value {
        Value::Object(map) => {
            if let Some(Value::String(mime)) = map.get("mime").cloned()
                && let Some(Value::String(data)) = map.remove("base64")
                && !data.is_empty()
            {
                out.push((data, mime));
            }
            map.values_mut().for_each(|v| take_images(v, out));
        }
        Value::Array(items) => items.iter_mut().for_each(|v| take_images(v, out)),
        _ => {}
    }
}

fn tools() -> Value {
    let none = json!({ "type": "object", "properties": {} });
    json!([
        {
            "name": "opal_observe",
            "description": "Fast native Windows UI Automation scan of the foreground window: title, process, browser URL, window rect \
                to tell fullscreen, maximized and normal windows apart, up to 255 interactive UI elements with ids, \
                and `visible_text` lines such as labels, questions and messages on screen. Returns `seq`; actions must cite it. \
                Set screenshot true to also see the screen as an image with Set-of-Mark [id] tags drawn on it that match the `elements` ids. \
                For long forms or documents call opal_read_page first instead of scrolling. \
                Then send 5 to 20 actions per opal_act_batch call, never one action per turn. `blocked` set means captcha or banking: stop and hand over.",
            "inputSchema": { "type": "object", "properties": {
                "screenshot": { "type": "boolean", "description": "Attach a JPEG of the screen. Default false. Background: agent-browser tabs only." },
                "target": { "type": "object", "description": "Background mode: {\"tab\": id} from opal_open background, or {\"hwnd\": n} from opal_list_windows. Omit for the foreground window." } } }
        },
        {
            "name": "opal_act_batch",
            "description": "Execute 5 to 20 actions in one go on the screen of `observation_seq`. The batch stops early when the user moves the mouse, \
                a safety gate fires or an action fails; the report says how many ran and returns a fresh observation. \
                Actions: {type:click|double_click, target:{element:ID} or {x,y} in screenshot pixels}, {type:type_text, text}, \
                {type:press_keys, keys:[\"ctrl\",\"l\"]}, {type:scroll, dy:3, target?}, {type:wait_ms, ms}, {type:open_target, target:URL or app}, \
                {type:focus_window, query}, {type:read_clipboard}, {type:read_file, path}, {type:read_page}, \
                {type:ask_user, prompt:{kind:choice|text|handover,...}}, {type:done, summary}. \
                Text from read_* actions comes back in the report as `read_output`. \
                Optional `plan` sets your checklist and `memory` your notes for this run, so they survive across batches. \
                With `target` the batch runs in the background on that tab or window, invisibly and without touching mouse, focus or clipboard; \
                open_target, focus_window and read_clipboard are refused there, and steps without a background route fail with needs_foreground.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "observation_seq": { "type": "integer", "description": "`seq` of the observation the element ids come from." },
                    "actions": {
                        "type": "array",
                        "description": "Actions in order, see tool description.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": [
                                        "click", "double_click", "type_text", "press_keys", "scroll", "wait_ms", "open_target",
                                        "focus_window", "read_clipboard", "read_file", "read_page", "ask_user", "done"
                                    ]
                                }
                            },
                            "required": ["type"]
                        }
                    },
                    "observe_after": { "type": "boolean", "description": "Return a fresh observation in the report. Default true." },
                    "plan": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional checklist replacing the task plan, e.g. [\"[x] Read form\", \"[ ] Fill address\"]."
                    },
                    "memory": { "type": "string", "description": "Optional notes replacing the planner's memory, e.g. values read so far." },
                    "target": { "type": "object", "description": "Background mode: {\"tab\": id} from opal_open background, or {\"hwnd\": n} from opal_list_windows. Omit for the foreground window." }
                },
                "required": ["observation_seq", "actions"]
            }
        },
        {
            "name": "opal_screenshot",
            "description": "JPEG of the screen as an image block, plus scale and origin to map pixels. With `target` {tab}: that agent-browser tab.",
            "inputSchema": { "type": "object", "properties": { "target": { "type": "object", "description": "Background mode: {\"tab\": id} from opal_open background, or {\"hwnd\": n} from opal_list_windows. Omit for the foreground window." } } }
        },
        {
            "name": "opal_open",
            "description": "Open a URL in the user's real Chrome, or an app, path or shell URI, directly in a maximized window. Banking sites are refused. \
                background true: open the URL in a new tab of Opal's invisible agent browser and return its {tab} target; the user keeps working undisturbed. \
                show true: open the URL in a visible agent-browser window on the same profile, so the user can log in or solve a check once.",
            "inputSchema": { "type": "object", "properties": {
                "target": { "type": "string" },
                "background": { "type": "boolean", "description": "Invisible agent-browser tab, returns {tab}. Default false." },
                "show": { "type": "boolean", "description": "Visible agent-browser window for a one-time login. Default false." }
            }, "required": ["target"] }
        },
        {
            "name": "opal_list_windows",
            "description": "Top-level windows with hwnd, title, process and rect.",
            "inputSchema": none
        },
        {
            "name": "opal_focus_window",
            "description": "Bring a window to the front by a substring of its title or process name. Normal resizable windows are maximized; \
                fullscreen and already maximized windows stay as they are.",
            "inputSchema": { "type": "object", "properties": { "query": { "type": "string" } }, "required": ["query"] }
        },
        {
            "name": "opal_read_page",
            "description": "Read the ENTIRE text and all form fields of the foreground page in one fast call of about 60 ms, \
                including controls off-screen below the fold. On multi-page forms and long documents call this before scrolling \
                or taking screenshots: it costs about 10x fewer tokens and lets you plan every field at once. \
                If the page yields no UIA text, this call automatically attaches a Set-of-Mark screenshot in the same response; \
                if text alone is not enough for visual/image content, call opal_observe with screenshot true. \
                With `target` it reads that background tab or window instead.",
            "inputSchema": { "type": "object", "properties": { "target": { "type": "object", "description": "Background mode: {\"tab\": id} from opal_open background, or {\"hwnd\": n} from opal_list_windows. Omit for the foreground window." } } }
        },
        {
            "name": "opal_read_clipboard",
            "description": "Read the current Windows clipboard text directly, without pasting it anywhere.",
            "inputSchema": none
        },
        {
            "name": "opal_read_file",
            "description": "Read a local UTF-8 text, Markdown, JSON or CSV file without opening an editor. \
                Restricted and secret directories are refused.",
            "inputSchema": {
                "type": "object",
                "properties": { "path": { "type": "string", "description": "Absolute path of the file." } },
                "required": ["path"]
            }
        },
        {
            "name": "opal_ask_user",
            "description": "Show a floating question card on the user's screen, then call opal_wait_answer. Only when you cannot decide yourself. \
                The user answers hands-free by voice, matched to one of the options, or by click or typing. \
                Plain short words that read well aloud, no parentheses, no em dashes. \
                kind handover: the user does one step by hand, such as a captcha or a login only they can do.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["choice", "text", "handover"] },
                    "question": { "type": "string", "description": "For choice and text." },
                    "options": { "type": "array", "items": { "type": "string" }, "description": "For choice." },
                    "reason": { "type": "string", "description": "For handover: what the user should do." }
                },
                "required": ["kind"]
            }
        },
        {
            "name": "opal_wait_answer",
            "description": "Wait for the answer to the open question, spoken, clicked or typed. For choice it is the matched option. \
                Returns null on timeout: call again. Returns type cancelled when the user closed the question: \
                do not wait again, decide yourself or ask a new question.",
            "inputSchema": { "type": "object", "properties": { "timeout_ms": { "type": "integer", "description": "At most 50000, the default." } } }
        },
        {
            "name": "opal_status",
            "description": "Agent state, selected model, current task and whether a question is open.",
            "inputSchema": none
        },
        {
            "name": "opal_stop",
            "description": "Stop the running task and every background operation immediately, release mouse and keyboard and close the agent browser.",
            "inputSchema": none
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipe::{DaemonHandler, NOT_RUNNING, PipeServer, tests::test_pipe_name};
    use opal_core::{
        AgentState, BatchReport, BatchStatus, BlockReason, ModelId, QuestionPrompt, Rect,
        ScreenObservation, Screenshot, StatusInfo, WindowInfo,
    };
    use std::time::Duration;

    struct Screen;

    fn shot() -> Screenshot {
        Screenshot { mime: "image/jpeg".into(), base64: "/9j/AAAA".into(), width: 2, height: 2, scale: 1.0, origin_x: 0, origin_y: 0 }
    }

    impl DaemonHandler for Screen {
        async fn handle(&self, req: IpcRequest) -> IpcResponse {
            match req {
                IpcRequest::Observe { screenshot } => IpcResponse::Observation(ScreenObservation {
                    seq: 7,
                    window: Some(WindowInfo {
                        hwnd: 42,
                        title: "Chrome".into(),
                        process: "chrome.exe".into(),
                        rect: Rect { left: 0, top: 0, right: 1280, bottom: 720 },
                    }),
                    url: Some("https://example.com".into()),
                    elements: vec![],
                    visible_text: vec![],
                    screenshot: screenshot.then(shot),
                    blocked: None,
                    scan_ms: 3,
                }),
                IpcRequest::ActBatch(b) => IpcResponse::Report(BatchReport {
                    executed: b.actions.len() as u32,
                    status: BatchStatus::Completed,
                    error: None,
                    observation: b.observe_after.then(|| ScreenObservation {
                        seq: b.observation_seq + 1,
                        window: None,
                        url: None,
                        elements: vec![],
                        visible_text: vec![],
                        screenshot: Some(shot()),
                        blocked: None,
                        scan_ms: 2,
                    }),
                    read_output: b.plan.map(|p| p.join("|")),
                }),
                IpcRequest::Screenshot => IpcResponse::Screenshot(shot()),
                IpcRequest::Open { target } => {
                    if target == "slow://lock" {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                        IpcResponse::Ok
                    } else if opal_core::safety::is_banking_url(&target) {
                        IpcResponse::Blocked(BlockReason::Banking)
                    } else {
                        IpcResponse::Ok
                    }
                }
                IpcRequest::ListWindows => IpcResponse::Windows(vec![WindowInfo {
                    hwnd: 101,
                    title: "LinkedIn - Google Chrome".into(),
                    process: "chrome.exe".into(),
                    rect: Rect { left: 0, top: 0, right: 1920, bottom: 1080 },
                }]),
                IpcRequest::FocusWindow { query } => {
                    if query.eq_ignore_ascii_case("missing") {
                        IpcResponse::Error("window not found".into())
                    } else {
                        IpcResponse::Ok
                    }
                }
                // Big enough to prove a ~12 KB page crosses the pipe intact; quotes and newlines must not be escaped in the result.
                IpcRequest::ReadPage => IpcResponse::Text(format!("Name: \"Alex\"\n{}", "x".repeat(12_000))),
                IpcRequest::ReadClipboard => IpcResponse::Text("clip: Köln".into()),
                IpcRequest::ReadFile { path } => {
                    if path.contains(".ssh") {
                        IpcResponse::Error("restricted path".into())
                    } else {
                        IpcResponse::Text(format!("file:{path}"))
                    }
                }
                IpcRequest::AskUser(p) => match p {
                    QuestionPrompt::Choice { question, .. } => IpcResponse::Answer(Some(question)),
                    QuestionPrompt::Text { question } => IpcResponse::Answer(Some(question)),
                    QuestionPrompt::Handover { reason } => IpcResponse::Answer(Some(reason)),
                },
                IpcRequest::WaitAnswer { timeout_ms } => {
                    if timeout_ms == 1 {
                        IpcResponse::Answer(None)
                    } else if timeout_ms == 2 {
                        IpcResponse::Error(ANSWER_CANCELLED.into())
                    } else {
                        IpcResponse::Answer(Some(format!("waited:{timeout_ms}")))
                    }
                }
                IpcRequest::Status => IpcResponse::Status(StatusInfo {
                    state: AgentState::Active,
                    model: ModelId::GeminiNeon,
                    task: Some("Apply on LinkedIn".into()),
                    pending_question: false,
                }),
                IpcRequest::BgOpen { .. } | IpcRequest::BgObserve { .. } | IpcRequest::BgActBatch { .. } | IpcRequest::BgReadPage { .. } | IpcRequest::BgScreenshot { .. } => IpcResponse::Error("bg".into()),
                IpcRequest::Stop => IpcResponse::Ok,
            }
        }
    }

    fn server() -> McpServer {
        let name = test_pipe_name();
        tokio::spawn(PipeServer::bind(name.clone(), Screen).unwrap().run());
        McpServer::new(name)
    }

    async fn call(s: &McpServer, name: &str, args: Value) -> Value {
        let msg = json!({ "jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": { "name": name, "arguments": args } });
        s.handle_message(msg).await.unwrap()["result"].clone()
    }

    #[tokio::test]
    async fn malformed_requests_never_dispatch_tools() {
        let s = McpServer::new(test_pipe_name());
        for msg in [
            json!({}),
            json!({"jsonrpc":"1.0", "id":1, "method":"tools/call"}),
            json!({"jsonrpc":"2.0", "id":1, "method":false}),
            json!({"jsonrpc":"2.0", "id":[], "method":"ping"}),
        ] {
            assert_eq!(s.handle_message(msg).await.unwrap()["error"]["code"], -32600);
        }
        let msg = json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"opal_stop","arguments":false}});
        assert_eq!(s.handle_message(msg).await.unwrap()["error"]["code"], -32602);
    }

    #[tokio::test]
    async fn initialize_list_ping_notifications() {
        let s = McpServer::new(test_pipe_name());
        let init = s.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}"#).await.unwrap();
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
        assert!(init["result"]["capabilities"]["tools"].is_object());

        assert!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).await.is_none());
        assert!(s.handle_line("   ").await.is_none());
        assert_eq!(s.handle_line(r#"{"jsonrpc":"2.0","id":"p","method":"ping"}"#).await.unwrap()["result"], json!({}));

        let list = s.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).await.unwrap();
        let names: Vec<&str> = list["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, [
            "opal_observe", "opal_act_batch", "opal_screenshot", "opal_open", "opal_list_windows", "opal_focus_window",
            "opal_read_page", "opal_read_clipboard", "opal_read_file", "opal_ask_user", "opal_wait_answer", "opal_status", "opal_stop"
        ]);
        let instructions = init["result"]["instructions"].as_str().unwrap();
        assert!(instructions.contains("opal_read_page") && instructions.contains("[id]"));
        for t in list["result"]["tools"].as_array().unwrap() {
            assert_eq!(t["inputSchema"]["type"], "object", "{}", t["name"]);
        }

        assert_eq!(s.handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"nope"}"#).await.unwrap()["error"]["code"], -32601);
        assert_eq!(s.handle_line("{oops").await.unwrap()["error"]["code"], -32700);
        assert_eq!(s.handle_line("[1,2]").await.unwrap()["error"]["code"], -32600);
    }

    #[tokio::test]
    async fn all_thirteen_tools_over_named_pipe() {
        let s = server();

        // 1. opal_observe (with and without screenshot)
        let r = call(&s, "opal_observe", json!({ "screenshot": true })).await;
        assert_eq!(r["isError"], false);
        let content = r["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        let text = content[0]["text"].as_str().unwrap();
        assert!(text.contains(r#""seq":7"#) && !text.contains("/9j/AAAA"), "{text}");
        assert_eq!(content[1], json!({ "type": "image", "data": "/9j/AAAA", "mimeType": "image/jpeg" }));

        let no_shot = call(&s, "opal_observe", json!({})).await;
        assert_eq!(no_shot["isError"], false);
        assert_eq!(no_shot["content"].as_array().unwrap().len(), 1);

        // 2. opal_act_batch (extracts embedded screenshot from fresh observation)
        let batch = json!({
            "observation_seq": 7,
            "actions": [{ "type": "click", "target": { "element": 2 } }, { "type": "wait_ms", "ms": 5 }]
        });
        let r = call(&s, "opal_act_batch", batch).await;
        assert_eq!(r["isError"], false);
        let content = r["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert!(content[0]["text"].as_str().unwrap().contains(r#""executed":2"#));
        assert!(!content[0]["text"].as_str().unwrap().contains("/9j/AAAA"));
        assert_eq!(content[1]["type"], "image");

        let bad_batch = call(&s, "opal_act_batch", json!({ "actions": [] })).await;
        assert_eq!(bad_batch["isError"], true);

        // plan, memory and read actions deserialize; read_output comes back in the report.
        let batch = json!({
            "observation_seq": 7,
            "actions": [{ "type": "read_clipboard" }, { "type": "read_file", "path": "a.md" }, { "type": "read_page" }],
            "plan": ["[x] Read", "[ ] Fill"],
            "memory": "City: Köln",
            "observe_after": false
        });
        let r = call(&s, "opal_act_batch", batch).await;
        assert_eq!(r["isError"], false);
        let text = r["content"][0]["text"].as_str().unwrap();
        assert!(text.contains(r#""executed":3"#) && text.contains(r#""read_output":"[x] Read|[ ] Fill""#), "{text}");

        // 3. opal_screenshot
        let r = call(&s, "opal_screenshot", json!({})).await;
        assert_eq!(r["isError"], false);
        let content = r["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert!(content[0]["text"].as_str().unwrap().contains(r#""width":2"#));
        assert!(!content[0]["text"].as_str().unwrap().contains("/9j/AAAA"));
        assert_eq!(content[1], json!({ "type": "image", "data": "/9j/AAAA", "mimeType": "image/jpeg" }));

        // 4. opal_open (allowed, blocked banking, missing arg)
        let r = call(&s, "opal_open", json!({ "target": "https://www.linkedin.com" })).await;
        assert_eq!(r["isError"], false);
        assert!(r["content"][0]["text"].as_str().unwrap().contains(r#""type":"ok""#));

        let banked = call(&s, "opal_open", json!({ "target": "https://banking.dkb.de" })).await;
        assert_eq!(banked["isError"], false);
        assert!(banked["content"][0]["text"].as_str().unwrap().contains(r#""banking""#));

        let bad_open = call(&s, "opal_open", json!({})).await;
        assert_eq!(bad_open["isError"], true);

        // 5. opal_list_windows
        let r = call(&s, "opal_list_windows", json!({})).await;
        assert_eq!(r["isError"], false);
        assert!(r["content"][0]["text"].as_str().unwrap().contains("LinkedIn - Google Chrome"));

        // 6. opal_focus_window (found, not found, missing arg)
        let r = call(&s, "opal_focus_window", json!({ "query": "Chrome" })).await;
        assert_eq!(r["isError"], false);
        let miss = call(&s, "opal_focus_window", json!({ "query": "missing" })).await;
        assert_eq!(miss["isError"], true);
        let bad_focus = call(&s, "opal_focus_window", json!({})).await;
        assert_eq!(bad_focus["isError"], true);

        // 7. opal_read_page: ~12 KB plain text, unescaped, no image block
        let r = call(&s, "opal_read_page", json!({})).await;
        assert_eq!(r["isError"], false);
        assert_eq!(r["content"].as_array().unwrap().len(), 1);
        let page = r["content"][0]["text"].as_str().unwrap();
        assert!(page.starts_with("Name: \"Alex\"\nxxx") && page.len() > 12_000, "{}", &page[..40]);

        // 8. opal_read_clipboard
        let r = call(&s, "opal_read_clipboard", json!({})).await;
        assert_eq!(r, json!({ "content": [{ "type": "text", "text": "clip: Köln" }], "isError": false }));

        // 9. opal_read_file (ok, refused by daemon, missing arg)
        let r = call(&s, "opal_read_file", json!({ "path": r"C:\notes\cv.md" })).await;
        assert_eq!(r["isError"], false);
        assert_eq!(r["content"][0]["text"], r"file:C:\notes\cv.md");
        let refused = call(&s, "opal_read_file", json!({ "path": r"C:\Users\a\.ssh\id_rsa" })).await;
        assert_eq!(refused["isError"], true);
        assert!(refused["content"][0]["text"].as_str().unwrap().contains("restricted path"));
        let bad_read = call(&s, "opal_read_file", json!({})).await;
        assert_eq!(bad_read["isError"], true);
        assert!(bad_read["content"][0]["text"].as_str().unwrap().contains("missing string `path`"));

        // 10. opal_ask_user (choice, text, handover)
        let r = call(&s, "opal_ask_user", json!({ "kind": "choice", "question": "Welcher CV?", "options": ["A", "B"] })).await;
        assert_eq!(r["isError"], false);
        assert!(r["content"][0]["text"].as_str().unwrap().contains("Welcher CV?"));

        let r = call(&s, "opal_ask_user", json!({ "kind": "text", "question": "Gehaltswunsch?" })).await;
        assert_eq!(r["isError"], false);
        assert!(r["content"][0]["text"].as_str().unwrap().contains("Gehaltswunsch?"));

        let r = call(&s, "opal_ask_user", json!({ "kind": "handover", "reason": "Bitte Captcha lösen" })).await;
        assert_eq!(r["isError"], false);
        assert!(r["content"][0]["text"].as_str().unwrap().contains("Bitte Captcha lösen"));

        // 11. opal_wait_answer (default, capped above MAX_WAIT_ANSWER_MS, timeout null)
        let r = call(&s, "opal_wait_answer", json!({})).await;
        assert_eq!(r["isError"], false);
        assert!(r["content"][0]["text"].as_str().unwrap().contains(&format!("waited:{MAX_WAIT_ANSWER_MS}")));

        let capped = call(&s, "opal_wait_answer", json!({ "timeout_ms": 999_999 })).await;
        assert!(capped["content"][0]["text"].as_str().unwrap().contains(&format!("waited:{MAX_WAIT_ANSWER_MS}")));

        let none = call(&s, "opal_wait_answer", json!({ "timeout_ms": 1 })).await;
        assert_eq!(none["isError"], false);
        assert!(none["content"][0]["text"].as_str().unwrap().contains(r#""data":null"#));

        // A closed question is final and distinct from a timeout.
        let cancelled = call(&s, "opal_wait_answer", json!({ "timeout_ms": 2 })).await;
        assert_eq!(cancelled["isError"], false);
        assert_eq!(cancelled["content"][0]["text"], r#"{"type":"cancelled"}"#);

        // 12. opal_status
        let r = call(&s, "opal_status", json!({})).await;
        assert_eq!(r["isError"], false);
        assert!(r["content"][0]["text"].as_str().unwrap().contains("Apply on LinkedIn"));
        assert!(r["content"][0]["text"].as_str().unwrap().contains("gemini_neon"));

        // 13. opal_stop (never blocked by task lock)
        let s = Arc::new(s);
        let slow = tokio::spawn({
            let s = s.clone();
            async move { call(&s, "opal_open", json!({ "target": "slow://lock" })).await }
        });
        tokio::time::sleep(Duration::from_millis(60)).await;
        let stop = call(&s, "opal_stop", json!({})).await;
        assert_eq!(stop["isError"], false);
        assert!(stop["content"][0]["text"].as_str().unwrap().contains(r#""type":"ok""#));
        assert_eq!(slow.await.unwrap()["isError"], false);

        // Unknown tool returns JSON-RPC -32602
        let unknown = s.handle_message(json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": { "name": "x" } })).await.unwrap();
        assert_eq!(unknown["error"]["code"], -32602);
    }

    #[tokio::test]
    async fn read_page_auto_falls_back_to_screenshot_when_empty() {
        struct EmptyScreen;
        impl DaemonHandler for EmptyScreen {
            async fn handle(&self, req: IpcRequest) -> IpcResponse {
                match req {
                    IpcRequest::ReadPage | IpcRequest::BgReadPage { .. } => IpcResponse::Text("   ".into()),
                    IpcRequest::Observe { screenshot: true } | IpcRequest::BgObserve { target: ExecTarget::Tab { .. }, screenshot: true } => IpcResponse::Observation(ScreenObservation {
                        seq: 9,
                        window: None,
                        url: None,
                        elements: vec![],
                        visible_text: vec![],
                        screenshot: Some(shot()),
                        blocked: None,
                        scan_ms: 4,
                    }),
                    _ => IpcResponse::Error("unexpected".into()),
                }
            }
        }
        let name = test_pipe_name();
        tokio::spawn(PipeServer::bind(name.clone(), EmptyScreen).unwrap().run());
        let s = McpServer::new(name);
        let r = call(&s, "opal_read_page", json!({})).await;
        assert_eq!(r["isError"], false);
        assert!(r["content"][0]["text"].as_str().unwrap().contains("visual_fallback=true"));
        assert!(r["content"][1]["text"].as_str().unwrap().contains(r#""seq":9"#));
        assert_eq!(r["content"][2]["type"], "image");
        assert_eq!(r["content"][2]["data"], "/9j/AAAA");
        // The background fallback observes the same tab, never the user's foreground.
        let r = call(&s, "opal_read_page", json!({ "target": { "tab": "T1" } })).await;
        assert!(r["content"][0]["text"].as_str().unwrap().contains("visual_fallback=true"));
        assert_eq!(r["content"][2]["type"], "image");
        // A short non-empty dialog stays pure cheap text with no wasted screenshot.
        assert!(!read_page_needs_visual_fallback("E-Mail\nPasswort\nAnmelden"));
    }

    #[test]
    fn target_routes_tools_to_background_requests() {
        let tab = || ExecTarget::Tab { tab: "T1".into() };
        let req = |name: &str, args: Value| to_request(name, args).unwrap().unwrap();
        assert_eq!(req("opal_observe", json!({ "target": { "tab": "T1" }, "screenshot": true })), IpcRequest::BgObserve { target: tab(), screenshot: true });
        assert_eq!(req("opal_read_page", json!({ "target": { "hwnd": 42 } })), IpcRequest::BgReadPage { target: ExecTarget::Window { hwnd: 42 } });
        assert_eq!(req("opal_screenshot", json!({ "target": { "tab": "T1" } })), IpcRequest::BgScreenshot { target: tab() });
        let IpcRequest::BgActBatch { target, batch } = req("opal_act_batch", json!({ "target": { "tab": "T1" }, "observation_seq": 3, "actions": [{ "type": "wait_ms", "ms": 1 }] })) else {
            panic!("expected a background batch");
        };
        assert_eq!((target, batch.observation_seq), (tab(), 3));
        assert_eq!(req("opal_open", json!({ "target": "https://a.de", "background": true })), IpcRequest::BgOpen { url: "https://a.de".into(), show: false });
        assert_eq!(req("opal_open", json!({ "target": "https://a.de", "show": true })), IpcRequest::BgOpen { url: "https://a.de".into(), show: true });
        assert_eq!(req("opal_open", json!({ "target": "notepad" })), IpcRequest::Open { target: "notepad".into() });
        assert_eq!(req("opal_observe", json!({})), IpcRequest::Observe { screenshot: false });
        assert!(to_request("opal_observe", json!({ "target": "chrome" })).is_err());
        assert!(to_request("opal_focus_window", json!({ "target": { "tab": "T1" }, "query": "x" })).is_err());
    }

    #[tokio::test]
    async fn opal_not_running() {
        let s = McpServer::new(test_pipe_name());
        let r = call(&s, "opal_status", json!({})).await;
        assert_eq!(r["isError"], true);
        assert_eq!(r["content"][0]["text"], NOT_RUNNING);
    }
}
