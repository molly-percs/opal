# Security and privacy

Opal controls your real Windows desktop: it reads screen content, clicks, and types. This page explains what it will never do, who can talk to it, where your data goes, and how to report a vulnerability.

## Hard stops

`opal-core` enforces hard stops that no model, prompt, or MCP client can turn off:

- **Online banking.** Opal refuses to act on known online-banking domains, generic banking subdomains/paths (such as `ebanking.*`, `onlinebanking.*`, `banking.*`, `/online-banking`, `/e-banking`), and banking window titles (see `crates/core/src/safety.rs`). Career pages on bank domains remain usable. You can add additional domains via the `OPAL_BANK_HOSTS` environment variable (comma- or semicolon-separated).
- **CAPTCHAs.** Opal never solves, clicks, or bypasses a CAPTCHA. Detection is read-only.
- **Restricted local file reads.** `opal_read_file` refuses sensitive credential, secret, and OS directories (`.env`, `.ssh`, `.aws`, `.gnupg`, `.kube`, `appdata`, `programdata`, `system32`, `credentials`, `keychain`, `passwords`, `secrets`, `*.pem`, `*.key`, `*.pfx`, `*.p12`, `*.kdbx`, `..`, and UNC paths). You can add your own private folder names via `OPAL_RESTRICTED_PATHS` (comma- or semicolon-separated path segments).

When Opal hits a hard stop, it pauses and hands control back to you. It resumes only after you confirm.

## Local IPC & voice server trust model

- **Named pipe (`\\.\pipe\opal-ipc`):** `opal-mcp` and local clients talk to the Opal daemon over this pipe. The pipe is created with `reject_remote_clients(true)`, so remote SMB connections are refused. Any local process running under **your Windows user account** can connect; Opal does not authenticate clients beyond Windows user-session isolation.
- **Resident voice server (`sherpa-onnx-offline-websocket-server.exe`):** Opal spawns the official `k2-fsa/sherpa-onnx` v2.0.4 WebSocket server on an ephemeral port and connects to it via `127.0.0.1`. **Important upstream behavior:** `sherpa-onnx` v2.0.4 binds its TCP listener to all IPv4 interfaces (`0.0.0.0:<port>`) and does not provide a bind-host flag. The server is only started when voice mode is used, automatically exits after 10 minutes idle or immediately on `Esc`, and is tied to Opal's lifetime via a Windows Job Object. On untrusted networks, rely on Windows Firewall to keep inbound traffic to `sherpa-onnx-offline-websocket-server.exe` blocked (Windows' default), or leave voice mode unused.

## Where your data goes

| Data | Destination |
|---|---|
| Raw voice audio | Stays on your machine. Speech-to-text runs locally using NVIDIA Parakeet TDT 0.6B v3 (INT8) through `sherpa-onnx`. The runtime and model archives are downloaded from the official `k2-fsa/sherpa-onnx` GitHub releases and checked against pinned SHA-256 hashes before unpacking. Fallback temporary WAV files are deleted immediately after transcription. |
| Resulting voice transcripts | Sent to the model provider you chose (`claude`, `codex`, `agy`, or connected MCP client) when executing a command. If the optional **Decision 2** reflex layer is enabled with an API key (via `GEMINI_API_KEY` or `%LOCALAPPDATA%\Opal\config.json`), hands-free utterances are also sent to Google's Gemini Decision 2 endpoint to determine whether speech is directed at Opal. Without a Gemini API key, Decision 2 stays off and local heuristics decide. |
| Desktop observations (UI Automation text, optional screenshots) | Sent only to the model provider you chose (`claude`, `codex`, `agy`) or the MCP client you connected (for example T3 Code). |
| API keys in your environment | Removed from CLI subprocesses. Opal strips `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, and `GOOGLE_API_KEY` before starting `claude`, `codex`, or `agy`, so those CLIs use your signed-in account instead of a billed API key. |

Opal itself has no telemetry and no Opal-operated server.

## Logs

Logs live in `%LOCALAPPDATA%\Opal\`:

- `audit.jsonl` records every action Opal takes. Free text (typed values, task text) is stored only as a SHA-256 hash and a length, never as plaintext.
- `opal.log` is the diagnostic log. It never contains secrets, transcripts, or task text.

Delete the folder at any time to remove all local state, including downloaded voice models and the isolated agent-browser profile.

## Reporting a vulnerability

Please report security issues privately through [GitHub Security Advisories](https://github.com/molly-percs/opal/security/advisories/new) on `molly-percs/opal`. Include steps to reproduce, the affected version, and your Windows version and architecture (x64 or ARM64).

For non-sensitive bugs, open a regular [issue](https://github.com/molly-percs/opal/issues). Please do not post exploit details in public issues.
