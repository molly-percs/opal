//! Opal Tauri 2 desktop application: transparent frameless command bar, system tray,
//! capture exclusion (`WDA_EXCLUDEFROMCAPTURE`), single-instance named-pipe daemon,
//! global hotkeys, local voice controller, and native Win32 overlays.

pub mod desktop_worker;
pub mod logfile;
pub mod overlay_rig;
pub mod runtime;
pub mod window;

use std::sync::Arc;

use anyhow::Context;
use opal_brain::{CliBrainRunner, GeminiDecision2};
use opal_core::{Decision2Config, Glow, PIPE_NAME, VoiceStatus};
use opal_mcp::PipeServer;
use opal_overlay::{HotkeyConfig, HotkeyEvent, HotkeyListener};
use opal_voice::{ModelManager, ParakeetEngine, VoiceController, VoiceEvent};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, WindowEvent};
use tokio::sync::mpsc::unbounded_channel;

use crate::desktop_worker::DesktopWorker;
use crate::overlay_rig::{LiveOverlayRig, OverlayBackend};
use crate::runtime::{
    AppRuntime, CoreServices, OpalDaemonHandler, StateEvent, UiModeEvent, UiSink,
};
use crate::window::{
    active_monitor_work_area, compute_top_middle_position, hide_window_raw, is_visible_and_foreground,
    show_window_focused, show_window_no_activate, size_on_monitor,
};

type LiveRuntime = AppRuntime<DesktopWorker, CliBrainRunner, ParakeetEngine>;

/// Keeps background Win32 hooks alive for the lifetime of the Tauri app.
struct ManagedGuards {
    _hotkey: HotkeyListener,
}

/// Bridges `runtime::UiSink` to the Tauri `"main"` webview window.
struct TauriUiSink {
    app: AppHandle,
    /// Main window HWND, so focus checks never round-trip through the event loop.
    hwnd: isize,
    /// Monotonic visibility token so a smooth exit fade never hides a newer `show_window`.
    vis_gen: Arc<std::sync::atomic::AtomicU64>,
}

/// Centers the window on the cursor's monitor at that monitor's DPI, even when it still sits on another.
fn position_top_middle(win: &tauri::WebviewWindow) {
    let (work, dest_scale) = active_monitor_work_area();
    let place = |(w, h): (i32, i32)| {
        let (x, y) = compute_top_middle_position(work, w, h);
        let _ = win.set_position(PhysicalPosition::new(x, y));
    };
    let outer = win.outer_size().map(|s| (s.width, s.height)).unwrap_or((680, 540));
    place(size_on_monitor(outer, win.scale_factor().unwrap_or(dest_scale), dest_scale));
    // Crossing monitors resizes through WM_DPICHANGED: re-center once on the real size.
    if let Ok(s) = win.outer_size()
        && (s.width, s.height) != outer
    {
        place((s.width as i32, s.height as i32));
    }
}

impl TauriUiSink {
    /// `interactive` cards and the command bar take clicks; only `focus` also activates them.
    fn show(&self, interactive: bool, focus: bool) {
        self.vis_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let app = self.app.clone();
        let _ = self.app.run_on_main_thread(move || {
            let Some(win) = app.get_webview_window("main") else {
                return;
            };
            position_top_middle(&win);
            // The listening badge is a click-through, non-activating 680x540 DIP surface: it never
            // swallows the user's clicks, Opal's own SendInput clicks, or the foreground. Cards
            // and the command bar take input again before they show.
            let _ = win.set_focusable(interactive);
            let _ = win.set_ignore_cursor_events(!interactive);
            let Ok(hwnd) = win.hwnd() else {
                tracing::warn!(focus, "opal window has no native handle");
                let _ = win.show();
                return;
            };
            if focus {
                show_window_focused(hwnd);
                let _ = win.set_focus();
            } else {
                show_window_no_activate(hwnd);
            }
            let (visible, foreground) = is_visible_and_foreground(hwnd);
            tracing::info!(focus, visible, foreground, "window shown");
        });
    }
}

impl UiSink for TauriUiSink {
    fn emit_ui_mode(&self, payload: UiModeEvent) {
        // Queued behind any pending show on the main thread, so the window is visible first.
        let app = self.app.clone();
        let _ = self.app.run_on_main_thread(move || {
            let _ = app.emit("opal:ui_mode", payload);
        });
    }

    fn emit_state(&self, payload: StateEvent) {
        let _ = self.app.emit("opal:state", payload);
    }

    fn emit_voice_status(&self, status: VoiceStatus) {
        let _ = self.app.emit("opal:voice_status", status);
    }

    fn emit_dictation_text(&self, text: String, is_final: bool) {
        let _ = self.app.emit(
            "opal:dictation_text",
            serde_json::json!({ "text": text, "is_final": is_final }),
        );
    }

    fn emit_activity(&self, event: crate::runtime::ActivityEvent) {
        let _ = self.app.emit("opal:activity", event);
    }

    fn show_window(&self, focus: bool) {
        self.show(focus, focus);
    }

    fn show_window_no_activate(&self) {
        self.show(true, false);
    }

    fn hide_window(&self) {
        let seq = self.vis_gen.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        let app = self.app.clone();
        let vis_gen = self.vis_gen.clone();
        // Immediately make the exiting surface click-through so zero clicks are ever blocked
        // during the 205 ms smooth fade-out, then truly hide the HWND once the fade completes.
        let _ = self.app.run_on_main_thread(move || {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.set_focusable(false);
                let _ = win.set_ignore_cursor_events(true);
            }
        });
        let app_hide = self.app.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(205));
            if vis_gen.load(std::sync::atomic::Ordering::SeqCst) != seq {
                return;
            }
            let app_inner = app_hide.clone();
            let _ = app_hide.run_on_main_thread(move || {
                if vis_gen.load(std::sync::atomic::Ordering::SeqCst) != seq {
                    return;
                }
                if let Some(win) = app_inner.get_webview_window("main") {
                    let _ = win.hide();
                    if let Ok(hwnd) = win.hwnd() {
                        hide_window_raw(hwnd);
                        let (visible, _) = is_visible_and_foreground(hwnd);
                        tracing::info!(visible, "window hidden");
                    }
                }
            });
        });
    }

    fn owns_foreground(&self) -> bool {
        is_visible_and_foreground(windows::Win32::Foundation::HWND(self.hwnd as *mut _)).1
    }
}

// ---------- Tauri frontend commands (matching ui/src/tauri_bridge.ts 1:1) ----------

#[tauri::command]
fn ui_ready(runtime: tauri::State<'_, Arc<LiveRuntime>>) {
    runtime.core.replay_ui_mode();
    runtime.core.replay_state();
    runtime.core.ui.emit_voice_status(runtime.voice.status());
}

#[tauri::command]
async fn list_available_models() -> Result<opal_brain::catalog::ModelCatalog, String> {
    Ok(opal_brain::catalog::cached_catalog().await)
}

#[tauri::command]
async fn submit_command(
    runtime: tauri::State<'_, Arc<LiveRuntime>>,
    task: String,
    model: String,
    effort: String,
) -> Result<(), String> {
    runtime.inner().submit_command_raw(task, model, effort).await;
    Ok(())
}

#[tauri::command]
async fn answer_question(
    runtime: tauri::State<'_, Arc<LiveRuntime>>,
    answer: String,
) -> Result<(), String> {
    runtime.inner().answer_question(answer);
    Ok(())
}

#[tauri::command]
fn set_model(
    runtime: tauri::State<'_, Arc<LiveRuntime>>,
    model: String,
    effort: String,
) -> Result<(), String> {
    runtime.inner().set_model_raw(model, effort);
    Ok(())
}

#[tauri::command]
async fn toggle_mute(runtime: tauri::State<'_, Arc<LiveRuntime>>) -> Result<(), String> {
    runtime.inner().toggle_mute();
    Ok(())
}

#[tauri::command]
async fn toggle_hands_free(runtime: tauri::State<'_, Arc<LiveRuntime>>) -> Result<(), String> {
    runtime.inner().toggle_voice_mode().await;
    Ok(())
}

#[tauri::command]
async fn resume_task(runtime: tauri::State<'_, Arc<LiveRuntime>>) -> Result<(), String> {
    runtime.inner().resume_task().await;
    Ok(())
}

#[tauri::command]
async fn dismiss_overlay(runtime: tauri::State<'_, Arc<LiveRuntime>>) -> Result<(), String> {
    runtime.inner().dismiss_overlay();
    Ok(())
}

#[tauri::command]
async fn exit_opal(runtime: tauri::State<'_, Arc<LiveRuntime>>) -> Result<(), String> {
    runtime.inner().exit_opal().await;
    Ok(())
}

#[tauri::command]
async fn set_decision2_enabled(
    runtime: tauri::State<'_, Arc<LiveRuntime>>,
    enabled: bool,
) -> Result<(), String> {
    runtime.inner().set_decision2_enabled(enabled);
    Ok(())
}

fn setup_tray(app: &tauri::App, runtime: Arc<LiveRuntime>) -> tauri::Result<()> {
    // Clean German labels: zero parentheses, zero em dashes.
    let open = MenuItem::with_id(app, "open", "Öffnen", true, None::<&str>)?;
    let listen = MenuItem::with_id(app, "listen", "Zuhören umschalten", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Beenden", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&open, &listen, &quit])?;

    let icon = tauri::image::Image::from_bytes(include_bytes!("../icons/32x32.png"))?;

    let rt_menu = runtime.clone();
    let rt_click = runtime;

    TrayIconBuilder::with_id("opal-tray")
        .icon(icon)
        .tooltip("Opal")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(move |app, event| match event.id().as_ref() {
            "open" => rt_menu.toggle_command_bar(),
            "listen" => {
                let rt = rt_menu.clone();
                tauri::async_runtime::spawn(async move { rt.toggle_voice_mode().await });
            }
            "quit" => {
                opal_overlay::ripple::restore_system_cursors();
                let rt = rt_menu.clone();
                let handle = app.clone();
                tauri::async_runtime::spawn(async move {
                    rt.stop_everything().await;
                    handle.exit(0);
                });
            }
            _ => {}
        })
        .on_tray_icon_event(move |_tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                rt_click.toggle_command_bar();
            }
        })
        .build(app)?;

    Ok(())
}

/// Launches the Opal Tauri 2 desktop application.
pub fn run() {
    logfile::init();

    // Recover normal Windows cursors unconditionally in case a prior process was hard-killed.
    opal_overlay::ripple::restore_system_cursors();
    opal_desktop::ensure_dpi_awareness();

    let builder = tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            ui_ready,
            list_available_models,
            submit_command,
            answer_question,
            set_model,
            toggle_mute,
            toggle_hands_free,
            resume_task,
            dismiss_overlay,
            exit_opal,
            set_decision2_enabled,
        ])
        .setup(|app| {
            // Enter Tauri's Tokio runtime so NamedPipeServer and VoiceController can spawn tasks cleanly.
            let rt_handle = tauri::async_runtime::handle();
            let _tokio_guard = rt_handle.inner().enter();

            let main_win = app
                .get_webview_window("main")
                .context("missing main webview window")?;
            let hwnd = main_win.hwnd().context("resolve main window HWND")?;
            opal_overlay::exclude_from_capture(hwnd)
                .context("apply WDA_EXCLUDEFROMCAPTURE to Opal window")?;

            // Keep app alive in tray if the floating window ever receives a close request.
            let app_for_close = app.handle().clone();
            main_win.on_window_event(move |event| {
                if let WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    if let Some(rt) = app_for_close.try_state::<Arc<LiveRuntime>>() {
                        rt.dismiss_overlay();
                    }
                }
            });

            // 1. Native Win32 overlays (Halo, PrismCursor, Ripple).
            let overlays: Arc<dyn OverlayBackend> =
                Arc::new(LiveOverlayRig::spawn().context("spawn native overlays")?);

            // 2. Dedicated UIA COM desktop worker wired to PrismCursor + Ripple on click.
            let click_overlays = overlays.clone();
            let desktop = Arc::new(
                DesktopWorker::spawn(Some(Box::new(move |x, y| {
                    click_overlays.move_cursor(x, y);
                    click_overlays.flash_ripple(x, y, Glow::Rose);
                })))
                .context("spawn desktop COM worker")?,
            );

            // 3. Shared services + local voice controller + Decision 2 + orchestrator.
            let ui = Arc::new(TauriUiSink {
                app: app.handle().clone(),
                hwnd: hwnd.0 as isize,
                vis_gen: Arc::default(),
            });
            let core = Arc::new(CoreServices::new(
                desktop,
                overlays,
                ui,
                CoreServices::<DesktopWorker>::default_audit_path(),
            ));

            let model_manager = ModelManager::default_location().ok();
            match model_manager.as_ref().map(ModelManager::status) {
                Some(opal_voice::ModelStatus::Ready) => tracing::info!("parakeet ready"),
                other => tracing::warn!(has_manager = other.is_some(), "parakeet not ready; downloads on first voice use"),
            }
            let transcriber = Arc::new(ParakeetEngine::new(
                model_manager
                    .clone()
                    .unwrap_or_else(|| ModelManager::new(std::env::temp_dir().join("opal-voice"))),
            ));
            let (voice_tx, mut voice_rx) = unbounded_channel::<VoiceEvent>();
            let voice = Arc::new(VoiceController::new(transcriber, voice_tx));

            let decision2 = Arc::new(GeminiDecision2::new(Decision2Config::default()));
            let planner = Arc::new(CliBrainRunner::default());

            let runtime = AppRuntime::new(core, planner, decision2, voice, model_manager);

            // 4. Single-instance Named-Pipe Daemon (`\\.\pipe\opal-ipc`).
            let pipe_server =
                match PipeServer::bind(PIPE_NAME, OpalDaemonHandler::new(runtime.clone())) {
                    Ok(server) => server,
                    Err(e) if e.downcast_ref::<std::io::Error>().is_some_and(|err|
                        err.kind() == std::io::ErrorKind::PermissionDenied) => {
                        tracing::info!("Opal pipe already owned or inaccessible; exiting");
                        app.handle().exit(0);
                        return Ok(());
                    }
                    Err(e) => return Err(e.into()),
                };
            tracing::info!(pipe = PIPE_NAME, "pipe bound");
            tokio::spawn(async move {
                if let Err(e) = pipe_server.run().await {
                    tracing::error!(error = %e, "named-pipe daemon stopped");
                }
            });

            // 5. Real-time 30 Hz VoiceStatus and speech boundaries inline; transcripts in order on
            //    their own worker, so the bars never freeze while Decision 2 or the desktop works.
            let (transcript_tx, mut transcript_rx) = unbounded_channel::<VoiceEvent>();
            let rt_voice = runtime.clone();
            tokio::spawn(async move {
                while let Some(ev) = voice_rx.recv().await {
                    rt_voice.route_voice_event(ev, &transcript_tx);
                }
            });
            let rt_transcripts = runtime.clone();
            tokio::spawn(async move {
                while let Some(ev) = transcript_rx.recv().await {
                    rt_transcripts.handle_voice_event(ev).await;
                }
            });

            // 6. Global HotkeyListener: LCtrl+LAlt tap toggles Voice Mode or pauses, hold opens the
            //    command bar, Esc exits, Ctrl+Win (Wispr Flow) suppresses the mic. Never swallows keys.
            let (hk_tx, mut hk_rx) = unbounded_channel::<HotkeyEvent>();
            let hotkey_listener = HotkeyListener::spawn(HotkeyConfig::default(), move |ev| {
                let _ = hk_tx.send(ev);
            })
            .context("spawn global hotkey listener")?;
            tracing::info!("hotkey hook installed");

            let rt_hotkey = runtime.clone();
            tokio::spawn(async move {
                while let Some(ev) = hk_rx.recv().await {
                    rt_hotkey.handle_hotkey(ev).await;
                }
            });

            // 7. System tray icon + minimal German menu.
            setup_tray(app, runtime.clone())?;

            // 8. Warm dynamic CLI model catalog cache asynchronously so the first picker open is instant.
            tokio::spawn(async {
                let _ = opal_brain::catalog::cached_catalog().await;
            });

            app.manage(runtime);
            app.manage(ManagedGuards {
                _hotkey: hotkey_listener,
            });
            tracing::info!("opal ready");
            Ok(())
        });

    if let Err(e) = builder.run(tauri::generate_context!()) {
        tracing::error!(error = %e, "Opal Tauri runtime exited with error");
    }
    opal_overlay::ripple::restore_system_cursors();
}
