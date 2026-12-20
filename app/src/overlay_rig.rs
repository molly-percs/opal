//! Native Win32 overlay coordinator wrapping `Halo`, `PrismCursor`, and `Ripple`,
//! plus a 0%-idle-CPU cursor-following thread active only during `AgentState::Active`.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::Result;
use opal_core::Glow;
use opal_overlay::{Halo, PrismCursor, Ripple};

/// Abstraction over the native overlay primitives so runtime logic can be tested headlessly.
pub trait OverlayBackend: Send + Sync + 'static {
    fn set_glow(&self, glow: Glow);
    fn show_cursor(&self, x: i32, y: i32);
    fn move_cursor(&self, x: i32, y: i32);
    fn hide_cursor(&self);
    fn flash_ripple(&self, x: i32, y: i32, glow: Glow);
}

#[derive(Default)]
struct FollowState {
    active: bool,
    shutdown: bool,
}

/// Owns the live Win32 click-through, capture-excluded `Halo`, `PrismCursor`, and `Ripple`.
pub struct LiveOverlayRig {
    halo: Halo,
    cursor: Arc<PrismCursor>,
    ripple: Ripple,
    follow: Arc<(Mutex<FollowState>, Condvar)>,
    tracker_thread: Option<JoinHandle<()>>,
}

impl LiveOverlayRig {
    pub fn spawn() -> Result<Self> {
        let halo = Halo::spawn()?;
        let cursor = Arc::new(PrismCursor::spawn()?);
        let ripple = Ripple::spawn()?;
        let follow = Arc::new((Mutex::new(FollowState::default()), Condvar::new()));

        let follow_bg = follow.clone();
        let cursor_bg = cursor.clone();
        let tracker_thread = std::thread::Builder::new()
            .name("opal-cursor-follow".into())
            .spawn(move || run_cursor_follower(follow_bg, cursor_bg))?;

        Ok(Self {
            halo,
            cursor,
            ripple,
            follow,
            tracker_thread: Some(tracker_thread),
        })
    }
}

impl OverlayBackend for LiveOverlayRig {
    fn set_glow(&self, glow: Glow) {
        self.halo.set(glow);
        // Whenever the active rose computer-use frame is not showing, ensure the normal Windows
        // mouse cursor is immediately restored.
        if glow != Glow::Rose {
            self.hide_cursor();
        }
    }

    fn show_cursor(&self, x: i32, y: i32) {
        self.cursor.move_to(x, y);
        self.cursor.show();
        let (lock, cvar) = &*self.follow;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !st.active {
            st.active = true;
            cvar.notify_one();
        }
    }

    fn move_cursor(&self, x: i32, y: i32) {
        self.cursor.move_to(x, y);
    }

    fn hide_cursor(&self) {
        let (lock, _) = &*self.follow;
        lock.lock().unwrap_or_else(|e| e.into_inner()).active = false;
        self.cursor.hide();
    }

    fn flash_ripple(&self, x: i32, y: i32, glow: Glow) {
        self.ripple.flash(x, y, glow);
    }
}

impl Drop for LiveOverlayRig {
    fn drop(&mut self) {
        self.hide_cursor();
        {
            let (lock, cvar) = &*self.follow;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.active = false;
            st.shutdown = true;
            cvar.notify_all();
        }
        if let Some(h) = self.tracker_thread.take() {
            let _ = h.join();
        }
        self.halo.set(Glow::Off);
        self.cursor.hide();
    }
}

/// Parks on `Condvar` at 0% CPU whenever Opal is not actively gliding the cursor;
/// tracks `GetCursorPos` smoothly at ~60 Hz while `AgentState::Active`.
fn run_cursor_follower(follow: Arc<(Mutex<FollowState>, Condvar)>, cursor: Arc<PrismCursor>) {
    let (lock, cvar) = &*follow;
    let mut last = (i32::MIN, i32::MIN);
    loop {
        {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !st.active && !st.shutdown {
                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.shutdown {
                return;
            }
        }
        let pos = opal_desktop::input::cursor_pos();
        if pos != last {
            last = pos;
            cursor.move_to(pos.0, pos.1);
        }
        std::thread::sleep(Duration::from_millis(14));
    }
}
