# Opal

**Native Windows 10/11 desktop automation companion, local voice assistant, and MCP server — built in Rust for Windows x64 and ARM64.**

Opal lets AI agents and hands-free voice commands perceive and drive real Windows applications and web pages with native Win32 speed, strict hard-stop safety gates, and an invisible background mode that leaves your mouse, focus, and clipboard untouched.

---

## Highlights

- **Native Win32 + Tauri 2 Core (x64 & ARM64):** Direct Windows UI Automation (UIA), GDI `BitBlt` screen capture (no yellow capture border, no consent prompt), Unicode `SendInput` (layout-independent / QWERTZ-safe), and layered hardware-independent overlays excluded from screen capture (`WDA_EXCLUDEFROMCAPTURE`).
- **Invisible Background Mode:** Agents can automate websites via a dedicated headless Chromium instance over CDP (Chrome with automatic Microsoft Edge fallback) and drive native Windows apps through pure UIA patterns — without moving your cursor, stealing window focus, or touching your clipboard.
- **Standard MCP Server (`opal-mcp`):** Standalone stdio JSON-RPC 2.0 (`2024-11-05`) bridge exposing 13 structured desktop, browser, read-channel, and human-handover tools to any MCP client (T3 Code, Claude, Codex, and others) over a local-only named pipe (`\\.\pipe\opal-ipc`).
- **100% Local Speech-to-Text:** On-device transcription powered by **NVIDIA Parakeet TDT 0.6B v3 INT8** via `sherpa-onnx` (25 languages including English and German, auto-detected per utterance). Runs a resident WebSocket server (~0.1 s latency per utterance, automatically unloaded after 10 minutes idle or `Esc`), paired with WASAPI loopback acoustic echo cancellation (two-path NLMS) and ultra-low-CPU VAD. Raw audio never leaves your machine (see [SECURITY.md](SECURITY.md) for transcript and optional Decision 2 data flow).
- **Account-Authenticated CLI Brains:** Uses your existing local CLI sessions (`claude`, `codex`, `agy`) with runtime model catalog discovery and automatic cross-provider fallback — frontier API key environment variables are stripped from CLI subprocesses. Can also delegate directly to an active T3 Code thread (`T3Active`).
- **Hard Safety Gates by Design:** Online banking and CAPTCHAs are non-negotiable hard stops enforced in `opal-core`. Opal never logs into banking pages and never solves or bypasses CAPTCHAs; it pauses immediately and hands over to you.

---

## Quick Start

### Prerequisites

- **OS:** Windows 10 or Windows 11 (`x64` or `ARM64`)
- **Rust:** `1.92+` (`edition = "2024"`) with the Visual Studio C++ Build Tools (MSVC toolchain)
- **Node.js:** `22.18+` with `npm` (for building the lightweight Vite + TypeScript overlay UI)
- **WebView2 Runtime:** Pre-installed on Windows 11 (available via Microsoft Edge WebView2 on Windows 10)
- **Browser (for background web mode):** Google Chrome or Microsoft Edge (auto-detected; override via `OPAL_BROWSER_PATH`)
- **AI Brain / Client (at least one):**
  - Any MCP client (e.g., T3 Code) connecting to `opal-mcp.exe`, **or**
  - One or more signed-in local CLIs (`claude`, `codex`, `agy`)

### Build from Source

Run the included PowerShell build script (works on both Windows x64 and ARM64):

```powershell
git clone https://github.com/molly-percs/opal.git
cd opal
.\scripts\build.ps1
```

Or run the build steps manually:

```powershell
npm ci --prefix ui
npm --prefix ui run build
cargo build --release -p opal-app -p opal-mcp
```

This produces two native release binaries:
- `target\release\opal.exe` — The Opal desktop app, tray icon, overlays, voice engine, and local named-pipe daemon
- `target\release\opal-mcp.exe` — The standalone stdio MCP server bridge

### Run & Connect via MCP

1. **Start Opal:**
   ```powershell
   .\target\release\opal.exe
   ```
   Opal runs silently in the Windows system tray and binds the local-only named pipe `\\.\pipe\opal-ipc`.

2. **Register `opal-mcp.exe` in your MCP client:**
   ```json
   {
     "mcpServers": {
       "opal": {
         "command": "C:\\path\\to\\opal\\target\\release\\opal-mcp.exe",
         "args": []
       }
     }
   }
   ```
   *(Replace `C:\path\to\opal` with your actual checkout or release directory. Opal must be running for tool calls to execute.)*

---

## Global Hotkeys

Opal installs a non-blocking, low-level keyboard hook (`WH_KEYBOARD_LL`) that never swallows keystrokes and safely ignores `AltGr` (including German QWERTZ synthetic `LCtrl` events):

| Gesture | Action |
|---|---|
| **Tap `LCtrl + LAlt`** *(release < 240 ms)* | Toggle hands-free Voice Mode, or pause if currently listening/working |
| **Hold `LCtrl + LAlt`** *(≥ 240 ms)* | Open and focus the floating command bar (or refocus an active question card) |
| **`Esc`** *(plain, no modifiers)* | Immediately stop any active foreground/background task and return to Idle |
| **`LCtrl + Win`** *(external dictation, e.g. Wispr Flow)* | Never triggers Opal; temporarily mutes Opal's mic and discards pending speech |

---

## MCP Tools Reference

`opal-mcp` speaks MCP over stdio (JSON-RPC 2.0, protocol `2024-11-05`) and returns screenshots as native MCP image content blocks.

| Tool | Purpose | Key Parameters |
|---|---|---|
| `opal_observe` | Native UIA scan of the active window (title, process, URL, rect, up to 255 elements with IDs, `visible_text`, `seq`). Optional Set-of-Mark `[id]` JPEG screenshot. | `screenshot`, `target` |
| `opal_act_batch` | Execute 5–20 actions against `observation_seq` (`click`, `double_click`, `type_text`, `press_keys`, `scroll`, `wait_ms`, `open_target`, `focus_window`, `read_clipboard`, `read_file`, `read_page`, `ask_user`, `done`). Stops early on user takeover or safety gate. | `observation_seq`, `actions`, `observe_after`, `plan`, `memory`, `target` |
| `opal_screenshot` | Capture a JPEG screenshot with pixel scale and origin metadata. | `target` |
| `opal_open` | Open a URL, app, file path, or shell URI. Use `background: true` for an invisible agent-browser tab (returns `{tab}`), or `show: true` for a visible login window on the same profile. | `target`, `background`, `show` |
| `opal_list_windows` | List visible top-level windows with `hwnd`, title, process name, and physical bounds. | — |
| `opal_focus_window` | Focus a window by title or process substring (maximizes normal resizable windows). | `query` |
| `opal_read_page` | Fast full-page text and form-field extraction (~60 ms), including off-screen controls below the fold. Automatically attaches a Set-of-Mark screenshot if no UIA text is present. | `target` |
| `opal_read_clipboard` | Read current Windows clipboard text directly without pasting (capped at 8,000 chars). | — |
| `opal_read_file` | Read local UTF-8 text/Markdown/JSON/CSV files (capped at 64 KiB / 12,000 chars); sensitive system and credential paths are refused. | `path` |
| `opal_ask_user` | Show a floating question or handover card (`choice`, `text`, or `handover`) answered by voice, click, or keyboard. | `kind`, `question`, `options`, `reason` |
| `opal_wait_answer` | Long-poll for the user's reply to an open card (returns `null` on timeout, `{"type":"cancelled"}` if dismissed). | `timeout_ms` |
| `opal_status` | Return agent state, selected model, current task, and whether a question is open. | — |
| `opal_stop` | Immediately stop foreground and background operations, release input, and close the agent browser. | — |

Passing `target: {"tab": "<id>"}` (from `opal_open` with `background: true`) or `target: {"hwnd": 12345}` (from `opal_list_windows`) routes `opal_observe`, `opal_act_batch`, `opal_read_page`, and `opal_screenshot` into invisible background mode.

---

## Local Voice & On-Demand Downloads

On first voice use, Opal downloads and verifies (via pinned SHA-256 checksums) the `sherpa-onnx` runtime matching your CPU architecture (`win-x64` or `win-arm64`, ~30 MB) and the **Parakeet TDT 0.6B v3 INT8** model (~488 MB) into:

```text
%LOCALAPPDATA%\Opal\voice\
```

No raw audio leaves your machine for transcription. Temporary fallback WAV files are deleted immediately after transcription, and the resident `sherpa-onnx` WebSocket server automatically shuts down after 10 minutes of inactivity (or immediately on `Esc`). *(Note: upstream `sherpa-onnx` v2.0.4 binds its ephemeral WebSocket port on all IPv4 interfaces while active; see [SECURITY.md](SECURITY.md) for details.)*

---

## Architecture

```text
opal/
├── app/               # opal-app (bin: opal) — Tauri 2 floating bar, tray, pipe daemon, runtime
├── ui/                # Vite + TypeScript frontend (aurora canvas, 2-stage model & effort picker)
├── crates/
│   ├── core/          # opal-core — Wire contracts, state machine, hard safety gates (pure Rust)
│   ├── desktop/       # opal-desktop — Win32 UIA, GDI BitBlt, Set-of-Mark, SendInput, Background UIA
│   ├── browser/       # opal-browser — Invisible headless Chromium (Chrome/Edge) over CDP
│   ├── overlay/       # opal-overlay — Click-through capture-excluded halo, PrismCursor, ripple, hotkey hook
│   ├── voice/         # opal-voice — WASAPI capture, loopback AEC, low-CPU VAD, Parakeet STT
│   ├── mcp/           # opal-mcp (bin: opal-mcp) — Named-pipe server & stdio MCP JSON-RPC 2.0 bridge
│   └── brain/         # opal-brain — Dynamic CLI model catalog, Claude/Codex/agy runners, Decision 2 reflex, orchestrator
└── scripts/           # Build helper (build.ps1) and background E2E verification script (bg-e2e.ps1)
```

---

## Configuration & Data Paths

| Environment Variable / Path | Purpose |
|---|---|
| `OPAL_LOG` | Optional `tracing` log filter override (default: `info`). Logs to `%LOCALAPPDATA%\Opal\opal.log` without secrets, transcripts, or task text. |
| `OPAL_VOICE_THREADS` | Optional integer (`1..=16`) overriding CPU thread count for local `sherpa-onnx` inference (default: auto-sized from CPU cores, clamped `2..=6`). |
| `OPAL_BROWSER_PATH` | Optional path to a Chromium executable for background browser mode (default: auto-detects Chrome, then Edge). |
| `OPAL_BANK_HOSTS` | Optional comma- or semicolon-separated extra banking domains to block under the banking hard stop. |
| `OPAL_RESTRICTED_PATHS` | Optional comma- or semicolon-separated extra path segments to block in `opal_read_file`. |
| `GEMINI_API_KEY` | Optional API key (env var or `%LOCALAPPDATA%\Opal\config.json`) for the low-latency Decision 2 speech/step reflex layer (`gemini-decision-2`). When configured, hands-free utterances are evaluated via Gemini; without it, Opal falls back cleanly to local heuristics. |
| `%LOCALAPPDATA%\Opal\audit.jsonl` | Local action audit log with free text stored only as SHA-256 hash + length. |
| `%LOCALAPPDATA%\Opal\agent-browser\` | Isolated Chromium profile used by background mode. |

---

## Development & Testing

```powershell
# Frontend typecheck, build, and tests
npm ci --prefix ui
npm --prefix ui run build
npm --prefix ui test

# Rust workspace unit tests (safe headless suite)
cargo test --workspace --lib --bins

# Dev mode (Vite dev server on port 1420 + Tauri app)
npm --prefix ui run dev
cargo run -p opal-app --no-default-features
```

---

## Security & Privacy

See [SECURITY.md](SECURITY.md) for the full threat model, local named-pipe trust boundary, safety gates, and vulnerability reporting instructions.

---

## Third-Party Attributions

Opal downloads the following third-party components at runtime when voice mode is enabled:
- **NVIDIA Parakeet TDT 0.6B v3** — licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) by NVIDIA.
- **sherpa-onnx** (`k2-fsa/sherpa-onnx`) — licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

---

## License

Licensed under the [MIT License](LICENSE).
