//! One per-pixel-alpha layered window backed by a 32-bit premultiplied DIB.

use std::ffi::c_void;
use std::sync::OnceLock;

use anyhow::{Context, bail};
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::w;

/// Posted to the owning thread when monitors or DPI change; owners rebuild their surfaces.
pub const WM_OPAL_REBUILD: u32 = WM_APP + 0x50;

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    unsafe {
        match msg {
            WM_DISPLAYCHANGE | WM_DPICHANGED => {
                let _ = PostThreadMessageW(GetCurrentThreadId(), WM_OPAL_REBUILD, WPARAM(0), LPARAM(0));
                LRESULT(0)
            }
            WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }
}

fn class() -> anyhow::Result<HINSTANCE> {
    static CLASS: OnceLock<Result<isize, String>> = OnceLock::new();
    let h = CLASS
        .get_or_init(|| unsafe {
            let module = GetModuleHandleW(None).map_err(|e| e.to_string())?;
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(wndproc),
                hInstance: module.into(),
                lpszClassName: w!("OpalOverlay"),
                ..Default::default()
            };
            if RegisterClassExW(&wc) == 0 {
                return Err("RegisterClassExW failed".into());
            }
            Ok(module.0 as isize)
        })
        .clone()
        .map_err(anyhow::Error::msg)?;
    Ok(HINSTANCE(h as *mut c_void))
}

pub struct Surface {
    pub hwnd: HWND,
    dc: HDC,
    bitmap: HBITMAP,
    old: HGDIOBJ,
    bits: *mut u32,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    shown: bool,
}

impl Surface {
    /// Click-through, no-activate, topmost, hidden from Alt-Tab; excluded from capture unless told otherwise.
    pub fn new(x: i32, y: i32, w: i32, h: i32, exclude_from_capture: bool) -> anyhow::Result<Self> {
        if w <= 0 || h <= 0 || w.checked_mul(h).and_then(|n| n.checked_mul(4)).is_none() {
            bail!("surface dimensions must be positive ({w}x{h})");
        }
        let hinstance = class()?;
        unsafe {
            let hwnd = CreateWindowExW(
                WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST,
                w!("OpalOverlay"),
                w!(""),
                WS_POPUP,
                x,
                y,
                w,
                h,
                None,
                None,
                Some(hinstance),
                None,
            )
            .context("CreateWindowExW")?;
            if exclude_from_capture
                && let Err(e) = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
            {
                let _ = DestroyWindow(hwnd);
                return Err(e).context("WDA_EXCLUDEFROMCAPTURE");
            }
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                let _ = DestroyWindow(hwnd);
                bail!("CreateCompatibleDC failed");
            }
            let info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w,
                    biHeight: -h,
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut c_void = std::ptr::null_mut();
            let bitmap = match CreateDIBSection(Some(dc), &info, DIB_RGB_COLORS, &mut bits, None, 0) {
                Ok(b) if !bits.is_null() => b,
                Ok(b) => {
                    let _ = DeleteObject(b.into());
                    let _ = DeleteDC(dc);
                    let _ = DestroyWindow(hwnd);
                    bail!("CreateDIBSection returned null bits");
                }
                Err(e) => {
                    let _ = DeleteDC(dc);
                    let _ = DestroyWindow(hwnd);
                    return Err(e).context("CreateDIBSection");
                }
            };
            let old = SelectObject(dc, bitmap.into());
            if old.is_invalid() {
                let _ = DeleteObject(bitmap.into());
                let _ = DeleteDC(dc);
                let _ = DestroyWindow(hwnd);
                bail!("SelectObject failed");
            }
            Ok(Self { hwnd, dc, bitmap, old, bits: bits as *mut u32, x, y, w, h, shown: false })
        }
    }

    /// Premultiplied BGRA, row-major, top-down. Starts fully transparent.
    pub fn pixels(&mut self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.bits, (self.w * self.h) as usize) }
    }

    pub fn move_to(&mut self, x: i32, y: i32) {
        self.x = x;
        self.y = y;
    }

    pub fn is_shown(&self) -> bool {
        self.shown
    }

    /// Reposition an already-visible layered window without re-uploading its DIB.
    pub fn move_shown(&mut self, x: i32, y: i32) {
        self.x = x;
        self.y = y;
        if self.shown {
            unsafe {
                let _ = SetWindowPos(
                    self.hwnd,
                    Some(HWND_TOPMOST),
                    x,
                    y,
                    0,
                    0,
                    SWP_NOSIZE | SWP_NOACTIVATE,
                );
            }
        }
    }

    /// Push the bitmap with a global opacity on top of its per-pixel alpha.
    pub fn present(&mut self, opacity: u8) -> anyhow::Result<()> {
        let pos = POINT { x: self.x, y: self.y };
        let size = SIZE { cx: self.w, cy: self.h };
        let src = POINT::default();
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: opacity,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        unsafe {
            UpdateLayeredWindow(
                self.hwnd,
                None,
                Some(&pos),
                Some(&size),
                Some(self.dc),
                Some(&src),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            )
            .context("UpdateLayeredWindow")?;
            if !self.shown {
                let _ = ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
                let _ = SetWindowPos(self.hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
                self.shown = true;
            }
        }
        Ok(())
    }

    pub fn hide(&mut self) {
        if self.shown {
            unsafe {
                let _ = ShowWindow(self.hwnd, SW_HIDE);
            }
            self.shown = false;
        }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.old);
            let _ = DeleteObject(self.bitmap.into());
            let _ = DeleteDC(self.dc);
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

/// Physical rect and DPI scale (1.0 = 96 dpi) of every monitor.
pub fn monitors() -> Vec<(windows::Win32::Foundation::RECT, f32)> {
    unsafe extern "system" fn collect(
        m: HMONITOR,
        _: HDC,
        _: *mut windows::Win32::Foundation::RECT,
        data: LPARAM,
    ) -> windows::core::BOOL {
        unsafe { (*(data.0 as *mut Vec<HMONITOR>)).push(m) };
        true.into()
    }
    let mut handles: Vec<HMONITOR> = Vec::new();
    unsafe {
        let _ = EnumDisplayMonitors(None, None, Some(collect), LPARAM(&mut handles as *mut _ as isize));
    }
    handles
        .into_iter()
        .filter_map(|m| unsafe {
            let mut mi = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
            GetMonitorInfoW(m, &mut mi).as_bool().then(|| {
                let (mut dx, mut dy) = (96u32, 96u32);
                let _ = GetDpiForMonitor(m, MDT_EFFECTIVE_DPI, &mut dx, &mut dy);
                (mi.rcMonitor, (dx as f32 / 96.0).max(0.5))
            })
        })
        .collect()
}

/// Effective DPI scale (1.0 = 96 dpi) of the monitor nearest `(x, y)`.
pub(crate) fn scale_at(x: i32, y: i32) -> f32 {
    let (mut dx, mut dy) = (96u32, 96u32);
    unsafe {
        let _ = GetDpiForMonitor(
            MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTONEAREST),
            MDT_EFFECTIVE_DPI,
            &mut dx,
            &mut dy,
        );
    }
    (dx as f32 / 96.0).max(0.5)
}

/// Drain any queued duplicate thread messages with id `msg_id` so bursts coalesce to one update.
pub(crate) fn drain_thread_msg(msg_id: u32) {
    let mut msg = MSG::default();
    unsafe {
        while PeekMessageW(&mut msg, Some(HWND(-1isize as *mut c_void)), msg_id, msg_id, PM_REMOVE).as_bool() {}
    }
}

/// Run a thread's message loop until WM_QUIT, handing every thread message (hwnd == 0) to `on_thread_msg`.
pub(crate) fn pump(mut on_thread_msg: impl FnMut(&MSG)) {
    let mut msg = MSG::default();
    unsafe {
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            if msg.hwnd.is_invalid() {
                on_thread_msg(&msg);
            } else {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
}

/// Spawn a GUI thread (per-monitor DPI aware) and return its thread id once it is ready for messages.
pub(crate) fn spawn_gui_thread(
    name: &str,
    body: impl FnOnce() + Send + 'static,
) -> anyhow::Result<(u32, std::thread::JoinHandle<()>)> {
    use windows::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext};
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::Builder::new().name(name.into()).spawn(move || unsafe {
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        // Force the thread's message queue into existence before anyone posts to it.
        let mut msg = MSG::default();
        let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
        let _ = tx.send(GetCurrentThreadId());
        body();
    })?;
    Ok((rx.recv().context("GUI thread died during startup")?, handle))
}

pub(crate) fn post(thread_id: u32, msg: u32) {
    unsafe {
        let _ = PostThreadMessageW(thread_id, msg, WPARAM(0), LPARAM(0));
    }
}
