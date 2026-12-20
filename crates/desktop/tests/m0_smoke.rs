//! M0 spikes against the live desktop. Read-only: no clicks, no typing, no cursor movement.
//! Run with `cargo test -p opal-desktop --test m0_smoke -- --nocapture --test-threads=1` to see timings.
//! Output holds counts and timings only, never element names, values or window titles.

use std::collections::BTreeMap;
use std::time::Instant;

use base64::Engine;
use opal_desktop::{ScanOptions, UiaScanner, capture, windows_mgr};
use windows::Win32::Foundation::HWND;
use windows::Win32::System::Performance::QueryPerformanceCounter;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, INPUT, LASTINPUTINFO, SendInput};
use windows::Win32::UI::WindowsAndMessaging::GetDesktopWindow;

fn median(mut v: Vec<u32>) -> u32 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn scan_report(scanner: &UiaScanner, label: &str, hwnd: HWND) -> u32 {
    let cold = scanner.scan(hwnd).expect("scan");
    let warm: Vec<u32> = (0..5).map(|_| scanner.scan(hwnd).expect("scan").elapsed_ms).collect();
    let last = scanner.scan(hwnd).unwrap();
    let mut types: BTreeMap<&str, usize> = BTreeMap::new();
    for e in &last.elements {
        *types.entry(e.control_type.as_str()).or_default() += 1;
    }
    let m = median(warm);
    println!(
        "UIA {label:<16} cold {:>4} ms | warm median {m:>4} ms | {:>4} matched, {:>3} kept | url {} | captcha {:?} | {types:?}",
        cold.elapsed_ms,
        last.scanned,
        last.elements.len(),
        if last.url.is_some() { "found" } else { "-" },
        last.captcha,
    );
    assert!(last.elements.len() <= 250);
    assert!(last.elements.iter().enumerate().all(|(i, e)| e.id == i as u32 && !e.rect.is_empty()));
    m
}

#[test]
fn m0_uia_scan_latency() {
    let scanner = UiaScanner::new(ScanOptions::default()).expect("UIA init (COM MTA + CUIAutomation8)");
    let fg = windows_mgr::foreground().expect("foreground window");
    let fg_proc = windows_mgr::window_info(fg).map(|w| w.process).unwrap_or_default();
    let fg_ms = scan_report(&scanner, &format!("fg {fg_proc}"), fg);

    for proc_name in ["chrome.exe", "explorer.exe", "t3", "code.exe"] {
        if let Some(w) = windows_mgr::list_windows().into_iter().find(|w| w.process.to_lowercase().contains(proc_name)) {
            scan_report(&scanner, &w.process, windows_mgr::hwnd_from_u64(w.hwnd));
        }
    }
    // Worst case: the desktop root spans every top-level window.
    let started = Instant::now();
    let desk = scanner.scan(unsafe { GetDesktopWindow() });
    println!("UIA desktop root: {:?} kept in {} ms", desk.as_ref().map(|d| d.elements.len()), started.elapsed().as_millis());

    assert!(fg_ms < 1500, "foreground scan too slow: {fg_ms} ms");
}

#[test]
fn m0_bitblt_capture() {
    opal_desktop::ensure_dpi_awareness();
    let rect = capture::primary_monitor_rect();
    let t = Instant::now();
    let bgra = capture::grab_bgra(rect).expect("BitBlt");
    let blt_ms = t.elapsed().as_millis();
    assert_eq!(bgra.len(), (rect.width() * rect.height() * 4) as usize);
    // A black frame means capture is blocked (secure desktop, DRM); a real desktop has variance.
    let distinct: std::collections::HashSet<[u8; 3]> = bgra.chunks_exact(4).step_by(97).map(|p| [p[0], p[1], p[2]]).collect();
    assert!(distinct.len() > 16, "frame looks blank: {} distinct colors", distinct.len());

    let runs: Vec<u32> = (0..5)
        .map(|_| {
            let t = Instant::now();
            let s = capture::capture_rect(rect, capture::MAX_WIDTH).expect("capture");
            assert!(s.width <= capture::MAX_WIDTH);
            t.elapsed().as_millis() as u32
        })
        .collect();
    let s = capture::capture_rect(rect, capture::MAX_WIDTH).unwrap();
    let bytes = base64::engine::general_purpose::STANDARD.decode(&s.base64).unwrap();
    let decoded = image::load_from_memory(&bytes).unwrap().to_rgb8();
    assert_eq!(decoded.dimensions(), (s.width, s.height));
    assert_eq!(s.height, (rect.height() as u64 * s.width as u64 / rect.width() as u64).max(1) as u32);
    let colors: std::collections::HashSet<_> = decoded.pixels().step_by(97).map(|p| p.0).collect();
    assert!(colors.len() > 16, "downscaled JPEG looks blank");
    println!(
        "BitBlt {}x{} raw grab {blt_ms} ms | grab+downscale+JPEG median {} ms -> {}x{} JPEG {} KB, scale {:.3}",
        rect.width(),
        rect.height(),
        median(runs),
        s.width,
        s.height,
        s.base64.len() * 3 / 4 / 1024,
        s.scale
    );
    if let Some(fg) = windows_mgr::foreground() {
        let r = windows_mgr::capture_rect(fg);
        let t = Instant::now();
        let w = capture::capture_rect(r, capture::MAX_WIDTH).expect("window capture");
        println!("BitBlt foreground window {}x{} -> {}x{} in {} ms", r.width(), r.height(), w.width, w.height, t.elapsed().as_millis());
    }
}

#[test]
fn m0_input_and_timing_apis() {
    let mut lii = LASTINPUTINFO { cbSize: size_of::<LASTINPUTINFO>() as u32, dwTime: 0 };
    assert!(unsafe { GetLastInputInfo(&mut lii) }.as_bool());
    let mut qpc = 0i64;
    unsafe { QueryPerformanceCounter(&mut qpc) }.unwrap();
    assert!(qpc > 0);
    // Zero events: proves the binding links and the call is allowed, without injecting anything.
    assert_eq!(unsafe { SendInput(&[] as &[INPUT], size_of::<INPUT>() as i32) }, 0);
    let windows = windows_mgr::list_windows();
    println!("windows: {} user windows; idle {} ms", windows.len(), windows_mgr::TakeoverMonitor::new().idle_ms());
    assert!(!windows.is_empty());
}
