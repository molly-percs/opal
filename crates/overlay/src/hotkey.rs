//! Dedicated-thread `WH_KEYBOARD_LL` hotkey listener with a lock-free SPSC ring buffer.
//!
//! Architecture:
//! - The low-level Windows hook callback performs **zero locks, zero I/O, zero allocations, and
//!   zero user callbacks**: it validates non-injected keystrokes, pushes a compact `RawKeyEvent`
//!   into a lock-free SPSC ring buffer, wakes the dispatch thread, and returns immediately so
//!   Windows never evicts the hook under `LowLevelHooksTimeout`. It never swallows a key.
//! - A dedicated gesture dispatch thread pops raw events, drives the pure-Rust [`HotkeyMachine`]
//!   with an exact `hold_ms` timer deadline, parks at 0% CPU when idle, and delivers high-level
//!   [`HotkeyEvent`]s to the caller.
//!
//! Exactly three gestures: short tap `LCtrl+LAlt`, hold `LCtrl+LAlt`, and `Escape`.
//!
//! German QWERTZ / `AltGr` safety:
//! - `VK_RMENU` (`AltGr`) and Windows's synthesized fake `VK_LCONTROL` (`scanCode == 0x21D` or
//!   `LLKHF_EXTENDED`) are strictly ignored and cancel any active chord.
//! - Pressing **any** other key while `LCtrl` or `LAlt` is held (`@`, `€`, `[`, `]`, `{`, `}`,
//!   `Ctrl+Alt+Del`, `Ctrl+C`, etc.) immediately taints and cancels the chord.
//! - `Ctrl+Win` (Wispr Flow) never triggers Opal; it only reports [`HotkeyEvent::ExternalDictation`].

use std::cell::{Cell, UnsafeCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use anyhow::Context;
use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::layered;

pub const VK_LSHIFT: u32 = 0xA0;
pub const VK_RSHIFT: u32 = 0xA1;
pub const VK_LCONTROL: u32 = 0xA2;
pub const VK_RCONTROL: u32 = 0xA3;
pub const VK_LMENU: u32 = 0xA4;
pub const VK_RMENU: u32 = 0xA5;
pub const VK_LWIN: u32 = 0x5B;
pub const VK_RWIN: u32 = 0x5C;
pub const VK_ESCAPE: u32 = 0x1B;
/// Scan code of the fake Left Ctrl Windows synthesizes immediately ahead of `AltGr` (`VK_RMENU`).
pub const ALTGR_FAKE_CTRL_SCAN: u32 = 0x21D;
/// Bit 0 of `KBDLLHOOKSTRUCT.flags`: extended key flag (set on `VK_RMENU`, `VK_RCONTROL`, etc.).
pub const FLAG_EXTENDED: u32 = 0x01;

/// High-level semantic hotkey events emitted by [`HotkeyListener`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyEvent {
    /// `LCtrl+LAlt` released before `hold_ms`. Fires on release with zero delay.
    Tap,
    /// `LCtrl+LAlt` held for `hold_ms` (default 240 ms). Fires once while held; the release emits nothing.
    Hold,
    /// Plain `Escape` pressed without `Ctrl`, `Alt`, `AltGr`, `Shift` or `Win` (auto-repeat filtered).
    /// Observed only: the key always reaches the foreground app.
    Escape,
    /// `LCtrl+Win` (Wispr Flow dictation) went down (`true`) or was released (`false`).
    ExternalDictation(bool),
}

/// Timing settings for [`HotkeyListener`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotkeyConfig {
    /// Minimum hold duration (ms) for `LCtrl+LAlt` to become [`HotkeyEvent::Hold`]. Default: `240`.
    pub hold_ms: u32,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self { hold_ms: 240 }
    }
}

fn is_fake_altgr_ctrl(vk: u32, scan: u32, flags: u32) -> bool {
    vk == VK_LCONTROL && (scan == ALTGR_FAKE_CTRL_SCAN || (flags & FLAG_EXTENDED) != 0)
}

fn is_real_lctrl(vk: u32, scan: u32, flags: u32) -> bool {
    vk == VK_LCONTROL && !is_fake_altgr_ctrl(vk, scan, flags)
}

fn is_real_lalt(vk: u32, flags: u32) -> bool {
    vk == VK_LMENU && (flags & FLAG_EXTENDED) == 0
}

/// Pure-Rust, deterministic gesture state machine for `LCtrl+LAlt` (tap / hold), `Escape`, and
/// `LCtrl+Win` dictation tracking. Completely decoupled from Win32 for exhaustive unit testing.
#[derive(Debug, Clone)]
pub struct HotkeyMachine {
    config: HotkeyConfig,
    lctrl: bool,
    rctrl: bool,
    lalt: bool,
    rmenu: bool,
    lshift: bool,
    rshift: bool,
    lwin: bool,
    rwin: bool,
    esc_down: bool,
    /// Last reported `LCtrl+Win` state.
    dictating: bool,
    /// Set whenever any non-chord key (or `AltGr`) is pressed while `LCtrl` or `LAlt` is held.
    /// Cleared only once both `LCtrl` and `LAlt` have been released.
    tainted: bool,
    /// Timestamp (ms) when the current clean `LCtrl+LAlt` chord became active.
    chord_down_at: Option<u64>,
    /// True once `Hold` has been emitted for the active chord.
    held: bool,
}

impl HotkeyMachine {
    pub fn new(config: HotkeyConfig) -> Self {
        Self {
            config,
            lctrl: false,
            rctrl: false,
            lalt: false,
            rmenu: false,
            lshift: false,
            rshift: false,
            lwin: false,
            rwin: false,
            esc_down: false,
            dictating: false,
            tainted: false,
            chord_down_at: None,
            held: false,
        }
    }

    pub fn config(&self) -> HotkeyConfig {
        self.config
    }

    fn win_down(&self) -> bool {
        self.lwin || self.rwin
    }

    fn extra_modifiers_down(&self) -> bool {
        self.lshift || self.rshift || self.rctrl || self.rmenu || self.lwin || self.rwin
    }

    fn has_tracked_modifier(&self) -> bool {
        self.lctrl
            || self.rctrl
            || self.lalt
            || self.rmenu
            || self.lshift
            || self.rshift
            || self.lwin
            || self.rwin
            || self.dictating
            || self.tainted
            || self.chord_down_at.is_some()
            || self.held
    }

    /// Reconcile tracked modifier state against OS async key states (e.g. `GetAsyncKeyState`).
    ///
    /// Clears any modifier stuck `true` when the OS reports it is no longer physically down
    /// (for instance after `Win+L`, `Ctrl+Alt+Del`, or a UAC Secure Desktop swallowed the key-up),
    /// clears stuck chord/tainted state when chord modifiers were released off-desktop, and emits
    /// [`HotkeyEvent::ExternalDictation`]`(false)` if dictation was stuck `true`.
    #[allow(clippy::too_many_arguments)]
    pub fn reconcile_modifiers(
        &mut self,
        lctrl: bool,
        rctrl: bool,
        lalt: bool,
        ralt: bool,
        lshift: bool,
        rshift: bool,
        lwin: bool,
        rwin: bool,
    ) -> Vec<HotkeyEvent> {
        self.lctrl &= lctrl;
        self.rctrl &= rctrl;
        self.lalt &= lalt;
        self.rmenu &= ralt;
        self.lshift &= lshift;
        self.rshift &= rshift;
        self.lwin &= lwin;
        self.rwin &= rwin;

        if !self.lctrl || !self.lalt {
            self.chord_down_at = None;
            self.held = false;
        }
        if !self.lctrl && !self.lalt {
            self.tainted = false;
        }

        let mut out = Vec::new();
        let dictating = self.lctrl && self.win_down();
        if self.dictating && !dictating {
            self.dictating = false;
            out.push(HotkeyEvent::ExternalDictation(false));
        }
        out
    }

    /// Next timer deadline (ms) that requires an [`on_tick`](Self::on_tick) call, or `None` when idle.
    pub fn next_deadline_ms(&self) -> Option<u64> {
        self.chord_down_at
            .filter(|_| !self.held)
            .map(|down_at| down_at.saturating_add(self.config.hold_ms as u64))
    }

    /// Advance the time-based `Hold` transition.
    pub fn on_tick(&mut self, now_ms: u64) -> Vec<HotkeyEvent> {
        let mut out = Vec::new();
        self.advance_timers(now_ms, &mut out);
        out
    }

    /// Process one physical (non-injected) keyboard event at monotonic timestamp `now_ms`.
    pub fn on_key(&mut self, vk: u32, scan: u32, flags: u32, down: bool, now_ms: u64) -> Vec<HotkeyEvent> {
        let mut out = Vec::new();
        self.advance_timers(now_ms, &mut out);
        self.apply_key(vk, scan, flags, down, now_ms, &mut out);
        let dictating = self.lctrl && self.win_down();
        if dictating != self.dictating {
            self.dictating = dictating;
            out.push(HotkeyEvent::ExternalDictation(dictating));
        }
        out
    }

    fn apply_key(&mut self, vk: u32, scan: u32, flags: u32, down: bool, now_ms: u64, out: &mut Vec<HotkeyEvent>) {
        // 1. German AltGr safety: fake LCtrl synthesized ahead of VK_RMENU.
        if is_fake_altgr_ctrl(vk, scan, flags) {
            if down && (self.lctrl || self.lalt) {
                self.taint_and_cancel();
            }
            return;
        }

        // 2. German AltGr safety: strictly ignore VK_RMENU as Alt and cancel any chord.
        if vk == VK_RMENU {
            self.rmenu = down;
            if down && (self.lctrl || self.lalt) {
                self.taint_and_cancel();
            }
            return;
        }

        // 3. Windows key safety (protects Wispr Flow Ctrl+Win and Windows shortcuts):
        // track LWin and RWin separately, ignore Win chords, and cancel any active chord.
        if vk == VK_LWIN {
            self.lwin = down;
            if down && (self.lctrl || self.lalt) {
                self.taint_and_cancel();
            }
            return;
        }
        if vk == VK_RWIN {
            self.rwin = down;
            if down && (self.lctrl || self.lalt) {
                self.taint_and_cancel();
            }
            return;
        }

        // 4. Shift and Right Ctrl safety (protects Shift+Esc Chrome Task Manager, RCtrl+Esc,
        // and Shift+LCtrl+LAlt): track separately and cancel any active chord.
        if vk == VK_LSHIFT {
            self.lshift = down;
            if down && (self.lctrl || self.lalt) {
                self.taint_and_cancel();
            }
            return;
        }
        if vk == VK_RSHIFT {
            self.rshift = down;
            if down && (self.lctrl || self.lalt) {
                self.taint_and_cancel();
            }
            return;
        }
        if vk == VK_RCONTROL {
            self.rctrl = down;
            if down && (self.lctrl || self.lalt) {
                self.taint_and_cancel();
            }
            return;
        }

        // 5. Physical Left Ctrl / Left Alt chord modifiers.
        let is_ctrl = is_real_lctrl(vk, scan, flags);
        let is_alt = is_real_lalt(vk, flags);
        if is_ctrl || is_alt {
            if is_ctrl {
                self.lctrl = down;
            } else {
                self.lalt = down;
            }
            if down && self.extra_modifiers_down() {
                self.taint_and_cancel();
            }

            if self.lctrl && self.lalt {
                // Both halves are now down; ignore keyboard auto-repeat if already tracking a chord.
                if !self.tainted && !self.extra_modifiers_down() && self.chord_down_at.is_none() {
                    self.chord_down_at = Some(now_ms);
                }
            } else {
                // At least one half was released. advance_timers already ran for now_ms, so a
                // chord that is not `held` was released strictly before hold_ms: fire at once.
                if self.chord_down_at.take().is_some() && !std::mem::take(&mut self.held) {
                    out.push(HotkeyEvent::Tap);
                }
                if !self.lctrl && !self.lalt {
                    self.tainted = false;
                }
            }
            return;
        }

        // 6. Any other key: pressing it while LCtrl or LAlt is held immediately cancels the chord
        //    (protects @, €, [, ], {, }, Ctrl+Alt+Del, Ctrl+C, etc.).
        if down && (self.lctrl || self.lalt) {
            self.taint_and_cancel();
        }

        // 7. Escape: observed only, never as part of Ctrl+Esc, Alt+Esc, AltGr+Esc, Shift+Esc or Win+Esc.
        if vk == VK_ESCAPE {
            let plain = !(self.lctrl || self.lalt || self.extra_modifiers_down());
            if down && !self.esc_down && plain {
                out.push(HotkeyEvent::Escape);
            }
            self.esc_down = down;
        }
    }

    fn advance_timers(&mut self, now_ms: u64, out: &mut Vec<HotkeyEvent>) {
        if self.next_deadline_ms().is_some_and(|deadline| now_ms >= deadline) {
            self.held = true;
            out.push(HotkeyEvent::Hold);
        }
    }

    fn taint_and_cancel(&mut self) {
        self.tainted = true;
        self.chord_down_at = None;
        self.held = false;
    }
}

// --- Lock-free SPSC ring buffer between WH_KEYBOARD_LL callback and dispatch thread ---

const RING_CAP: usize = 256; // must be a power of two

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RawKeyEvent {
    vk: u32,
    scan: u32,
    flags: u32,
    down: bool,
    time_ms: u64,
}

struct KeyRing {
    buf: [UnsafeCell<RawKeyEvent>; RING_CAP],
    head: AtomicUsize,
    tail: AtomicUsize,
}

// SAFETY: Strictly single-producer (hook thread) and single-consumer (dispatch thread).
unsafe impl Sync for KeyRing {}

impl KeyRing {
    fn new() -> Self {
        Self {
            buf: std::array::from_fn(|_| UnsafeCell::new(RawKeyEvent::default())),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    /// Lock-free producer push. Returns `false` if full (never blocks the Windows hook).
    fn push(&self, ev: RawKeyEvent) -> bool {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= RING_CAP {
            return false;
        }
        unsafe {
            *self.buf[head & (RING_CAP - 1)].get() = ev;
        }
        self.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// Lock-free consumer pop.
    fn pop(&self) -> Option<RawKeyEvent> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail == head {
            return None;
        }
        let ev = unsafe { *self.buf[tail & (RING_CAP - 1)].get() };
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(ev)
    }

    fn is_empty(&self) -> bool {
        self.tail.load(Ordering::Relaxed) == self.head.load(Ordering::Acquire)
    }

    /// Consumer-only scan for a queued key-up of `vk`, so async key state reconciliation
    /// never prematurely clears a modifier whose physical key-up is still buffered in the ring.
    fn has_pending_up(&self, vk: u32) -> bool {
        let mut idx = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        while idx != head {
            let ev = unsafe { *self.buf[idx & (RING_CAP - 1)].get() };
            if !ev.down && ev.vk == vk {
                return true;
            }
            idx = idx.wrapping_add(1);
        }
        false
    }
}

struct HookContext {
    ring: Arc<KeyRing>,
    worker: Thread,
    start: Instant,
}

thread_local! {
    static HOOK_CTX: Cell<*const HookContext> = const { Cell::new(std::ptr::null()) };
}

struct ClearHookCtx;
impl Drop for ClearHookCtx {
    fn drop(&mut self) {
        HOOK_CTX.set(std::ptr::null());
    }
}

unsafe extern "system" fn hook_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    unsafe {
        if code == HC_ACTION as i32 {
            let k = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
            // Ignore every injected key event (SendInput, OPAL_INPUT_TAG, etc.).
            if (k.flags.0 & LLKHF_INJECTED.0) == 0 {
                let msg = wparam.0 as u32;
                let down = matches!(msg, WM_KEYDOWN | WM_SYSKEYDOWN);
                let up = matches!(msg, WM_KEYUP | WM_SYSKEYUP);
                if down || up {
                    let ptr = HOOK_CTX.get();
                    if !ptr.is_null() {
                        let ctx = &*ptr;
                        // Opal's own gesture keys mid-run are talking to Opal, not taking over.
                        // Use the physical event tick: sampling last input at dispatch time
                        // would suppress an unrelated mouse move.
                        if k.vkCode == VK_ESCAPE
                            || is_real_lctrl(k.vkCode, k.scanCode, k.flags.0)
                            || is_real_lalt(k.vkCode, k.flags.0)
                        {
                            opal_desktop::windows_mgr::ignore_input_at(k.time);
                        }
                        let ev = RawKeyEvent {
                            vk: k.vkCode,
                            scan: k.scanCode,
                            flags: k.flags.0,
                            down,
                            time_ms: ctx.start.elapsed().as_millis() as u64,
                        };
                        let _ = ctx.ring.push(ev);
                        ctx.worker.unpark();
                    }
                }
            }
        }
        CallNextHookEx(None, code, wparam, lparam)
    }
}

fn run_dispatch(
    config: HotkeyConfig,
    ring: Arc<KeyRing>,
    stop: Arc<AtomicBool>,
    start: Instant,
    on_event: Box<dyn Fn(HotkeyEvent) + Send>,
) {
    let mut machine = HotkeyMachine::new(config);
    let mut last_ms = 0u64;
    let mut last_logged = (0u32, false);

    loop {
        while let Some(ev) = ring.pop() {
            let now_ms = ev.time_ms.max(last_ms);
            last_ms = now_ms;
            // Modifier keys only, never letters, and auto-repeat collapsed: enough to debug a keyboard, not a keylogger.
            if matches!(ev.vk, VK_LCONTROL | VK_RCONTROL | VK_LMENU | VK_RMENU | VK_LWIN | VK_RWIN)
                && last_logged != (ev.vk, ev.down)
            {
                last_logged = (ev.vk, ev.down);
                tracing::info!(
                    vk = format_args!("{:#04x}", ev.vk),
                    scan = format_args!("{:#x}", ev.scan),
                    flags = format_args!("{:#04x}", ev.flags),
                    down = ev.down,
                    t = now_ms,
                    "hotkey key"
                );
            }
            if ev.down && machine.has_tracked_modifier() {
                let is_down = |vk: u32| unsafe { GetAsyncKeyState(vk as i32) < 0 } || ring.has_pending_up(vk);
                for event in machine.reconcile_modifiers(
                    is_down(VK_LCONTROL),
                    is_down(VK_RCONTROL),
                    is_down(VK_LMENU),
                    is_down(VK_RMENU),
                    is_down(VK_LSHIFT),
                    is_down(VK_RSHIFT),
                    is_down(VK_LWIN),
                    is_down(VK_RWIN),
                ) {
                    tracing::info!(?event, t = now_ms, "hotkey reconcile event");
                    on_event(event);
                }
            }
            for event in machine.on_key(ev.vk, ev.scan, ev.flags, ev.down, now_ms) {
                tracing::info!(?event, t = now_ms, "hotkey event");
                on_event(event);
            }
        }
        if stop.load(Ordering::Acquire) {
            break;
        }
        let now_ms = (start.elapsed().as_millis() as u64).max(last_ms);
        last_ms = now_ms;
        for event in machine.on_tick(now_ms) {
            tracing::info!(?event, t = now_ms, "hotkey event");
            on_event(event);
        }
        if !ring.is_empty() || stop.load(Ordering::Acquire) {
            continue;
        }
        match machine.next_deadline_ms() {
            Some(deadline) => {
                let cur = (start.elapsed().as_millis() as u64).max(last_ms);
                if deadline > cur {
                    std::thread::park_timeout(Duration::from_millis(deadline - cur));
                }
            }
            None => std::thread::park(),
        }
    }
}

/// Owns the `WH_KEYBOARD_LL` hook thread and the lock-free gesture dispatch thread.
/// Dropping it unhooks cleanly and joins both threads.
pub struct HotkeyListener {
    hook_thread_id: u32,
    stop: Arc<AtomicBool>,
    hook_handle: Option<JoinHandle<()>>,
    dispatch_handle: Option<JoinHandle<()>>,
}

impl HotkeyListener {
    /// Start listening for Opal's global hotkeys.
    ///
    /// `on_event` runs on the dedicated dispatch thread (never inside `WH_KEYBOARD_LL`), so
    /// arbitrary work or channel sends in `on_event` can never stall the Windows keyboard hook.
    pub fn spawn(
        config: HotkeyConfig,
        on_event: impl Fn(HotkeyEvent) + Send + 'static,
    ) -> anyhow::Result<Self> {
        let ring = Arc::new(KeyRing::new());
        let stop = Arc::new(AtomicBool::new(false));
        let start = Instant::now();

        let dispatch_ring = ring.clone();
        let dispatch_stop = stop.clone();
        let dispatch_handle = std::thread::Builder::new()
            .name("opal-hotkey-dispatch".into())
            .spawn(move || run_dispatch(config, dispatch_ring, dispatch_stop, start, Box::new(on_event)))
            .context("spawn hotkey dispatch thread")?;

        let worker = dispatch_handle.thread().clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let hook_ring = ring;

        let hook_spawn = layered::spawn_gui_thread("opal-hotkey-hook", move || unsafe {
            let ctx = HookContext { ring: hook_ring, worker, start };
            HOOK_CTX.set(&ctx as *const HookContext);
            let _clear_guard = ClearHookCtx;
            // Windows silently removes a WH_KEYBOARD_LL hook that misses LowLevelHooksTimeout, e.g.
            // while cargo saturates every core. The callback only touches atomics, so top priority is safe.
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);

            match GetModuleHandleW(None)
                .and_then(|m| SetWindowsHookExW(WH_KEYBOARD_LL, Some(hook_proc), Some(m.into()), 0))
            {
                Ok(hook) => {
                    let _ = ready_tx.send(Ok(()));
                    layered::pump(|_| {});
                    let _ = UnhookWindowsHookEx(hook);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                }
            }
        });

        let (hook_thread_id, hook_handle) = match hook_spawn {
            Ok(pair) => pair,
            Err(e) => {
                stop.store(true, Ordering::Release);
                dispatch_handle.thread().unpark();
                let _ = dispatch_handle.join();
                return Err(e);
            }
        };

        let hook_ready = ready_rx
            .recv()
            .context("hotkey thread")
            .and_then(|r| r.map_err(anyhow::Error::msg))
            .context("SetWindowsHookExW");

        if let Err(e) = hook_ready {
            let _ = hook_handle.join();
            stop.store(true, Ordering::Release);
            dispatch_handle.thread().unpark();
            let _ = dispatch_handle.join();
            return Err(e);
        }

        Ok(Self {
            hook_thread_id,
            stop,
            hook_handle: Some(hook_handle),
            dispatch_handle: Some(dispatch_handle),
        })
    }

    /// Convenience constructor returning a channel receiver of [`HotkeyEvent`]s.
    pub fn spawn_channel(
        config: HotkeyConfig,
    ) -> anyhow::Result<(Self, std::sync::mpsc::Receiver<HotkeyEvent>)> {
        let (tx, rx) = std::sync::mpsc::channel();
        let listener = Self::spawn(config, move |ev| {
            let _ = tx.send(ev);
        })?;
        Ok((listener, rx))
    }
}

impl Drop for HotkeyListener {
    fn drop(&mut self) {
        // First unhook and join the producer thread so no more events can enter the ring.
        layered::post(self.hook_thread_id, WM_QUIT);
        if let Some(h) = self.hook_handle.take() {
            let _ = h.join();
        }
        // Then stop and join the dispatch thread cleanly.
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.dispatch_handle.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HotkeyEvent::*;
    use super::*;

    const SC_LCTRL: u32 = 0x1D;
    const SC_LALT: u32 = 0x38;
    const SC_F1: u32 = 0x3B;
    const SC_ESC: u32 = 0x01;
    const VK_F1: u32 = 0x70;
    const VK_Q: u32 = 0x51;
    const VK_E: u32 = 0x45;
    const VK_C: u32 = 0x43;
    const VK_7: u32 = 0x37;
    const VK_8: u32 = 0x38;
    const VK_9: u32 = 0x39;
    const VK_0: u32 = 0x30;
    const VK_DELETE: u32 = 0x2E;
    const VK_L: u32 = 0x4C;

    fn tap_chord(m: &mut HotkeyMachine, t0: u64, hold_dur: u64) -> Vec<HotkeyEvent> {
        let mut evs = Vec::new();
        evs.extend(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, t0));
        evs.extend(m.on_key(VK_LMENU, SC_LALT, 0, true, t0 + 10));
        evs.extend(m.on_key(VK_LMENU, SC_LALT, 0, false, t0 + 10 + hold_dur));
        evs.extend(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, t0 + 20 + hold_dur));
        evs
    }

    #[test]
    fn short_tap_fires_on_release_with_zero_delay() {
        let mut m = HotkeyMachine::new(HotkeyConfig::default());
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 100), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 110), []);
        // Released after 80 ms: Tap fires on that exact key-up, no timer left behind.
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 190), [Tap]);
        assert_eq!(m.next_deadline_ms(), None);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 200), []);
        assert_eq!(m.on_tick(5_000), []);

        // Reverse modifier order plus auto-repeat, released at 239 ms (< 240 ms).
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 1000), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 1010), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 1100), []); // repeat
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 1249), [Tap]);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 1260), []);

        // Two fast taps are two independent taps: there is no double-tap gesture.
        assert_eq!(tap_chord(&mut m, 2000, 50), [Tap]);
        assert_eq!(tap_chord(&mut m, 2100, 50), [Tap]);
        assert_eq!(m.on_tick(3000), []);
    }

    #[test]
    fn hold_opens_command_bar_at_240ms_and_release_is_silent() {
        let mut m = HotkeyMachine::new(HotkeyConfig::default());
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 100), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 120), []);
        assert_eq!(m.next_deadline_ms(), Some(360));

        // Keyboard auto-repeat must never reset the 240 ms hold timer.
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 250), []);
        assert_eq!(m.on_tick(359), []);
        assert_eq!(m.on_tick(360), [Hold]);
        assert_eq!(m.next_deadline_ms(), None);
        assert_eq!(m.on_tick(2000), []);

        // Releasing after the hold keeps the command bar open: no Tap, no event at all.
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 1500), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 1520), []);
        assert_eq!(m.on_tick(3000), []);

        // Exact 240 ms release without an intermediate tick still resolves as a hold.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 4000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 4000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 4240), [Hold]);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 4250), []);

        // The next short tap after a hold is a plain Tap again.
        assert_eq!(tap_chord(&mut m, 5000, 60), [Tap]);
    }

    #[test]
    fn plain_escape_is_observed_once_per_press() {
        let mut m = HotkeyMachine::new(HotkeyConfig::default());
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 100), [Escape]);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 150), []); // auto-repeat
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, false, 200), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 300), [Escape]);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, false, 320), []);

        // Ctrl+Esc, Alt+Esc, AltGr+Esc and Win+Esc are other shortcuts, never an Opal exit.
        for (vk, scan, flags) in [
            (VK_LCONTROL, SC_LCTRL, 0),
            (VK_LMENU, SC_LALT, 0),
            (VK_RMENU, SC_LALT, FLAG_EXTENDED),
            (VK_LWIN, 0x5B, FLAG_EXTENDED),
        ] {
            assert_eq!(m.on_key(vk, scan, flags, true, 1000), []);
            assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 1010), []);
            assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, false, 1020), []);
            assert_eq!(m.on_key(vk, scan, flags, false, 1030), []);
        }

        // Escape while the chord is held cancels the chord instead of tapping.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 2000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 2010), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 2050), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, false, 2060), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 2070), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 2080), []);
        assert_eq!(m.on_tick(3000), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 3100), [Escape]);
    }

    #[test]
    fn f1_is_an_ordinary_key() {
        let mut m = HotkeyMachine::new(HotkeyConfig::default());
        assert_eq!(m.on_key(VK_F1, SC_F1, 0, true, 100), []);
        assert_eq!(m.on_key(VK_F1, SC_F1, 0, false, 150), []);
        // Like any other key, F1 during LCtrl+LAlt cancels the chord.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 500), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 510), []);
        assert_eq!(m.on_key(VK_F1, SC_F1, 0, true, 550), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 600), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 610), []);
        assert_eq!(m.on_tick(1500), []);
    }

    #[test]
    fn german_altgr_is_strictly_ignored() {
        let mut m = HotkeyMachine::new(HotkeyConfig::default());

        // Real Windows German QWERTZ sequence for @ (AltGr+Q), € (AltGr+E), { [ ] } (AltGr+7/8/9/0).
        for (idx, vk) in [VK_Q, VK_E, VK_7, VK_8, VK_9, VK_0].into_iter().enumerate() {
            let t = (idx as u64) * 1000;
            assert_eq!(m.on_key(VK_LCONTROL, ALTGR_FAKE_CTRL_SCAN, 0, true, t), []);
            assert_eq!(m.on_key(VK_RMENU, SC_LALT, FLAG_EXTENDED, true, t), []);
            assert_eq!(m.on_key(vk, 0x10, 0, true, t + 40), []);
            assert_eq!(m.on_key(vk, 0x10, 0, false, t + 90), []);
            assert_eq!(m.on_key(VK_RMENU, SC_LALT, FLAG_EXTENDED, false, t + 120), []);
            assert_eq!(m.on_key(VK_LCONTROL, ALTGR_FAKE_CTRL_SCAN, 0, false, t + 120), []);
            assert_eq!(m.on_tick(t + 600), []);
        }

        // Long AltGr hold (>= 500 ms) alone must never trigger Tap or Hold.
        assert_eq!(m.on_key(VK_LCONTROL, ALTGR_FAKE_CTRL_SCAN, 0, true, 10_000), []);
        assert_eq!(m.on_key(VK_RMENU, SC_LALT, FLAG_EXTENDED, true, 10_000), []);
        assert_eq!(m.on_tick(10_500), []);
        assert_eq!(m.on_key(VK_RMENU, SC_LALT, FLAG_EXTENDED, false, 10_600), []);
        assert_eq!(m.on_key(VK_LCONTROL, ALTGR_FAKE_CTRL_SCAN, 0, false, 10_600), []);
        assert_eq!(m.on_tick(11_500), []);

        // AltGr driver variant sending extended flag on LCtrl or plain LCtrl + VK_RMENU.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, FLAG_EXTENDED, true, 12_000), []);
        assert_eq!(m.on_key(VK_RMENU, SC_LALT, FLAG_EXTENDED, true, 12_000), []);
        assert_eq!(m.on_tick(12_500), []);
        assert_eq!(m.on_key(VK_RMENU, SC_LALT, FLAG_EXTENDED, false, 12_600), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, FLAG_EXTENDED, false, 12_600), []);

        // Pressing AltGr while real LCtrl+LAlt is held cancels the chord immediately.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 15_000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 15_010), []);
        assert_eq!(m.on_key(VK_RMENU, SC_LALT, FLAG_EXTENDED, true, 15_060), []);
        assert_eq!(m.on_key(VK_RMENU, SC_LALT, FLAG_EXTENDED, false, 15_100), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 15_120), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 15_130), []);
        assert_eq!(m.on_tick(16_000), []);
    }

    #[test]
    fn chord_with_any_other_key_is_cancelled() {
        let mut m = HotkeyMachine::new(HotkeyConfig::default());

        // Ctrl+Alt+Q (@), Ctrl+Alt+E (€), Ctrl+Alt+7/8/9/0 ({ [ ] }), Ctrl+Alt+Del, Ctrl+Alt+Shift.
        for (idx, vk) in [VK_Q, VK_E, VK_7, VK_8, VK_9, VK_0, VK_DELETE, VK_LSHIFT].into_iter().enumerate() {
            let t = (idx as u64) * 1000;
            assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, t), []);
            assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, t + 10), []);
            assert_eq!(m.on_key(vk, 0x10, 0, true, t + 70), []);
            assert_eq!(m.on_key(vk, 0x10, 0, false, t + 110), []);
            assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, t + 140), []);
            assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, t + 150), []);
            assert_eq!(m.on_tick(t + 700), []);
        }

        // Ctrl+C followed by LAlt while Ctrl stayed held must NOT trigger.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 10_000), []);
        assert_eq!(m.on_key(VK_C, 0x2E, 0, true, 10_030), []);
        assert_eq!(m.on_key(VK_C, 0x2E, 0, false, 10_060), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 10_090), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 10_140), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 10_160), []);
        assert_eq!(m.on_tick(11_000), []);

        // Right Ctrl + Left Alt is NOT LCtrl+LAlt.
        assert_eq!(m.on_key(VK_RCONTROL, SC_LCTRL, FLAG_EXTENDED, true, 12_000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 12_010), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 12_080), []);
        assert_eq!(m.on_key(VK_RCONTROL, SC_LCTRL, FLAG_EXTENDED, false, 12_090), []);
        assert_eq!(m.on_tick(13_000), []);

        // Del after the hold fired leaves the open command bar alone and never taps on release.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 14_000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 14_010), []);
        assert_eq!(m.on_tick(14_250), [Hold]);
        assert_eq!(m.on_key(VK_DELETE, 0x53, FLAG_EXTENDED, true, 14_300), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 14_350), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 14_360), []);
        assert_eq!(m.on_tick(15_000), []);

        // Real Surface flags: LAlt down carries LLKHF_ALTDOWN (0x20), up adds LLKHF_UP (0x80). Still a clean, instant tap.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 30_000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0x20, true, 30_020), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0xA0, false, 30_090), [Tap]);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0x80, false, 30_100), []);
        assert_eq!(m.on_tick(31_000), []);
    }

    #[test]
    fn ctrl_win_wispr_flow_only_reports_external_dictation() {
        let mut m = HotkeyMachine::new(HotkeyConfig::default());

        // LCtrl + LWin held well past hold_ms: dictation on/off, never Tap or Hold.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 20_000), []);
        assert_eq!(m.on_key(VK_LWIN, 0x5B, FLAG_EXTENDED, true, 20_010), [ExternalDictation(true)]);
        assert_eq!(m.on_key(VK_LWIN, 0x5B, FLAG_EXTENDED, true, 20_300), []); // repeat
        assert_eq!(m.on_tick(20_500), []);
        assert_eq!(m.on_key(VK_LWIN, 0x5B, FLAG_EXTENDED, false, 21_000), [ExternalDictation(false)]);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 21_020), []);
        assert_eq!(m.on_tick(22_000), []);

        // Win first, then LCtrl, released Ctrl first; RWin counts too.
        assert_eq!(m.on_key(VK_RWIN, 0x5C, FLAG_EXTENDED, true, 23_000), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 23_010), [ExternalDictation(true)]);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 23_400), [ExternalDictation(false)]);
        assert_eq!(m.on_key(VK_RWIN, 0x5C, FLAG_EXTENDED, false, 23_410), []);

        // LCtrl+LAlt chord interrupted by Win cancels the chord; LAlt added during dictation never taps.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 25_000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 25_010), []);
        assert_eq!(m.on_key(VK_LWIN, 0x5B, FLAG_EXTENDED, true, 25_060), [ExternalDictation(true)]);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 25_100), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 25_120), []);
        assert_eq!(m.on_tick(25_600), []);
        assert_eq!(m.on_key(VK_LWIN, 0x5B, FLAG_EXTENDED, false, 25_700), [ExternalDictation(false)]);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, 25_710), []);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 25_720), []);
        assert_eq!(m.on_tick(27_000), []);

        // A clean tap right after Wispr Flow still works.
        assert_eq!(tap_chord(&mut m, 28_000, 60), [Tap]);
    }

    #[test]
    fn lock_free_ring_preserves_fifo_order_and_drops_when_full() {
        let ring = KeyRing::new();
        assert!(ring.is_empty());
        for i in 0..RING_CAP {
            assert!(ring.push(RawKeyEvent { vk: i as u32, ..Default::default() }));
        }
        // Full ring drops instead of blocking.
        assert!(!ring.push(RawKeyEvent { vk: 999, ..Default::default() }));

        for i in 0..RING_CAP {
            assert_eq!(ring.pop().unwrap().vk, i as u32);
        }
        assert!(ring.is_empty());
        assert_eq!(ring.pop(), None);

        // Wrap-around works cleanly beyond RING_CAP.
        for i in 0..64u32 {
            assert!(ring.push(RawKeyEvent { vk: 1000 + i, ..Default::default() }));
            assert_eq!(ring.pop().unwrap().vk, 1000 + i);
        }
        assert!(ring.is_empty());
    }

    #[test]
    fn shift_and_rctrl_mask_escape_and_chord() {
        let mut m = HotkeyMachine::new(HotkeyConfig::default());

        // Shift+Esc (Chrome Task Manager), RShift+Esc, RCtrl+Esc, and RWin+Esc never exit Opal.
        for (idx, (vk, scan, flags)) in [
            (VK_LSHIFT, 0x2A, 0),
            (VK_RSHIFT, 0x36, 0),
            (VK_RCONTROL, SC_LCTRL, FLAG_EXTENDED),
            (VK_RWIN, 0x5C, FLAG_EXTENDED),
        ]
        .into_iter()
        .enumerate()
        {
            let t = 1000 + (idx as u64) * 500;
            assert_eq!(m.on_key(vk, scan, flags, true, t), []);
            assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, t + 10), []);
            assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, false, t + 20), []);
            assert_eq!(m.on_key(vk, scan, flags, false, t + 30), []);
        }

        // Holding both LShift and RShift then releasing only LShift still masks Escape until RShift is up.
        assert_eq!(m.on_key(VK_LSHIFT, 0x2A, 0, true, 5000), []);
        assert_eq!(m.on_key(VK_RSHIFT, 0x36, 0, true, 5010), []);
        assert_eq!(m.on_key(VK_LSHIFT, 0x2A, 0, false, 5020), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 5030), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, false, 5040), []);
        assert_eq!(m.on_key(VK_RSHIFT, 0x36, 0, false, 5050), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 5060), [Escape]);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, false, 5070), []);

        // Shift+LCtrl+LAlt (and RShift/RCtrl variants) never start a chord, even if Shift releases early
        // while LCtrl+LAlt auto-repeat.
        for (idx, (vk, scan, flags)) in [
            (VK_LSHIFT, 0x2A, 0),
            (VK_RSHIFT, 0x36, 0),
            (VK_RCONTROL, SC_LCTRL, FLAG_EXTENDED),
        ]
        .into_iter()
        .enumerate()
        {
            let t = 10_000 + (idx as u64) * 2000;
            assert_eq!(m.on_key(vk, scan, flags, true, t), []);
            assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, t + 10), []);
            assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, t + 20), []);
            assert_eq!(m.next_deadline_ms(), None);
            assert_eq!(m.on_key(vk, scan, flags, false, t + 40), []);
            assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, t + 80), []); // auto-repeat after extra mod release
            assert_eq!(m.next_deadline_ms(), None);
            assert_eq!(m.on_tick(t + 500), []);
            assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, false, t + 520), []);
            assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, t + 530), []);
        }

        // Clean LCtrl+LAlt tap still works immediately afterwards.
        assert_eq!(tap_chord(&mut m, 20_000, 60), [Tap]);
    }

    #[test]
    fn win_l_and_secure_desktop_reconcile_recovers_hotkeys_and_dictation() {
        let mut m = HotkeyMachine::new(HotkeyConfig::default());

        // 1. Win+L locks Windows; Secure Desktop swallows LWin key-up.
        assert_eq!(m.on_key(VK_LWIN, 0x5B, FLAG_EXTENDED, true, 100), []);
        assert_eq!(m.on_key(VK_L, 0x26, 0, true, 120), []);
        // Without reconciliation, LWin would still look held and block Escape & LCtrl+LAlt.
        assert_eq!(m.reconcile_modifiers(false, false, false, false, false, false, false, false), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 5000), [Escape]);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, false, 5020), []);
        assert_eq!(tap_chord(&mut m, 5100, 60), [Tap]);

        // 2. Wispr Flow LCtrl+LWin active when UAC / Secure Desktop swallows both key-ups.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 10_000), []);
        assert_eq!(m.on_key(VK_LWIN, 0x5B, FLAG_EXTENDED, true, 10_010), [ExternalDictation(true)]);
        // Reconciling while both are still physically down keeps dictation active.
        assert_eq!(m.reconcile_modifiers(true, false, false, false, false, false, true, false), []);
        // Once OS reports they were released on Secure Desktop, ExternalDictation(false) fires.
        assert_eq!(
            m.reconcile_modifiers(false, false, false, false, false, false, false, false),
            [ExternalDictation(false)]
        );
        // Repeated reconcile is a no-op and clean tap works immediately.
        assert_eq!(m.reconcile_modifiers(false, false, false, false, false, false, false, false), []);
        assert_eq!(tap_chord(&mut m, 11_000, 60), [Tap]);

        // 3. Ctrl+Alt+Del switches to Secure Desktop mid-chord and swallows LCtrl/LAlt key-ups.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 15_000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 15_010), []);
        assert_eq!(m.on_key(VK_DELETE, 0x53, FLAG_EXTENDED, true, 15_020), []);
        // Reconcile clears stuck lctrl, lalt, tainted, and chord state without emitting Tap.
        assert_eq!(m.reconcile_modifiers(false, false, false, false, false, false, false, false), []);
        assert_eq!(m.next_deadline_ms(), None);
        assert_eq!(tap_chord(&mut m, 16_000, 60), [Tap]);

        // 4. Mid-chord UAC (before Del) also clears chord_down_at cleanly without firing Tap or Hold.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 20_000), []);
        assert_eq!(m.on_key(VK_LMENU, SC_LALT, 0, true, 20_010), []);
        assert!(m.next_deadline_ms().is_some());
        assert_eq!(m.reconcile_modifiers(false, false, false, false, false, false, false, false), []);
        assert_eq!(m.next_deadline_ms(), None);
        assert_eq!(m.on_tick(21_000), []);
        assert_eq!(tap_chord(&mut m, 22_000, 60), [Tap]);

        // 5. Holding both LWin and RWin keeps dictation active if only LWin is released.
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, true, 25_000), []);
        assert_eq!(m.on_key(VK_LWIN, 0x5B, FLAG_EXTENDED, true, 25_010), [ExternalDictation(true)]);
        assert_eq!(m.on_key(VK_RWIN, 0x5C, FLAG_EXTENDED, true, 25_020), []);
        assert_eq!(m.on_key(VK_LWIN, 0x5B, FLAG_EXTENDED, false, 25_030), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, true, 25_040), []);
        assert_eq!(m.on_key(VK_ESCAPE, SC_ESC, 0, false, 25_050), []);
        assert_eq!(m.on_key(VK_RWIN, 0x5C, FLAG_EXTENDED, false, 25_060), [ExternalDictation(false)]);
        assert_eq!(m.on_key(VK_LCONTROL, SC_LCTRL, 0, false, 25_070), []);
    }

    #[test]
    fn key_ring_has_pending_up_detects_buffered_release() {
        let ring = KeyRing::new();
        assert!(!ring.has_pending_up(VK_LCONTROL));
        assert!(ring.push(RawKeyEvent { vk: VK_LCONTROL, down: true, ..Default::default() }));
        assert!(!ring.has_pending_up(VK_LCONTROL));
        assert!(ring.push(RawKeyEvent { vk: VK_LCONTROL, down: false, ..Default::default() }));
        assert!(ring.has_pending_up(VK_LCONTROL));
        assert!(!ring.has_pending_up(VK_LWIN));
        let _ = ring.pop();
        assert!(ring.has_pending_up(VK_LCONTROL));
        let _ = ring.pop();
        assert!(!ring.has_pending_up(VK_LCONTROL));
    }
}
