//! Run on an idle desktop. Events go to stderr, the final summary to stdout.
use anyhow::{ensure, Context, Result};
use std::{
    process::ExitCode,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        OnceLock,
    },
    time::{Duration, Instant},
};
use windows::Win32::{
    Foundation::{HWND, POINT},
    Media::{timeBeginPeriod, timeEndPeriod},
    System::DataExchange::GetClipboardSequenceNumber,
    UI::{
        Accessibility::{SetWinEventHook, UnhookWinEvent, HWINEVENTHOOK},
        WindowsAndMessaging::*,
    },
};

static START: OnceLock<Instant> = OnceLock::new();
static CHANGES: AtomicUsize = AtomicUsize::new(0);
static STOP: AtomicBool = AtomicBool::new(false);

fn record(kind: &str, value: impl std::fmt::Debug) {
    CHANGES.fetch_add(1, Ordering::Relaxed);
    eprintln!(
        "{} ms {kind} {value:?}",
        START.get().unwrap().elapsed().as_millis()
    );
}

unsafe extern "system" fn foreground(
    _: HWINEVENTHOOK,
    _: u32,
    hwnd: HWND,
    _: i32,
    _: i32,
    _: u32,
    _: u32,
) {
    record("foreground", hwnd);
}

struct Sample {
    position: POINT,
    cursor: HCURSOR,
    clipboard: u32,
    focus: HWND,
}

fn sample() -> Result<Sample> {
    let mut position = POINT::default();
    let mut cursor = CURSORINFO {
        cbSize: size_of::<CURSORINFO>() as u32,
        ..Default::default()
    };
    let mut gui = GUITHREADINFO {
        cbSize: size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    unsafe {
        GetCursorPos(&mut position)?;
        GetCursorInfo(&mut cursor)?;
        // Thread id zero means the current foreground thread.
        GetGUIThreadInfo(0, &mut gui)?;
        Ok(Sample {
            position,
            cursor: cursor.hCursor,
            clipboard: GetClipboardSequenceNumber(),
            focus: gui.hwndFocus,
        })
    }
}

fn main() -> Result<ExitCode> {
    let mut duration = 10u64;
    let mut json = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--duration" => duration = args.next().context("missing seconds")?.parse()?,
            "--json" => json = true,
            "--until-stdin" => {
                std::thread::spawn(|| {
                    let _ = std::io::stdin().read_line(&mut String::new());
                    STOP.store(true, Ordering::Relaxed);
                });
            }
            _ => anyhow::bail!("usage: bg_probe [--duration seconds] [--json] [--until-stdin]"),
        }
    }
    ensure!(duration > 0, "duration must be positive");
    let start = *START.get_or_init(Instant::now);
    let hook = unsafe {
        SetWinEventHook(
            EVENT_SYSTEM_FOREGROUND,
            EVENT_SYSTEM_FOREGROUND,
            None,
            Some(foreground),
            0,
            0,
            WINEVENT_OUTOFCONTEXT,
        )
    };
    ensure!(!hook.is_invalid(), "SetWinEventHook failed");
    ensure!(
        unsafe { timeBeginPeriod(1) } == 0,
        "timer resolution unavailable"
    );
    let mut last = sample()?;
    eprintln!("ready");
    let mut previous = start;
    let mut max_gap = 0;
    loop {
        // Out-of-context events are delivered to the installing thread's message queue.
        unsafe {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                let _ = DispatchMessageW(&msg);
            }
        }
        let now = sample()?;
        max_gap = max_gap.max(previous.elapsed().as_millis());
        previous = Instant::now();
        if last.position != now.position {
            record("position", now.position);
        }
        if last.cursor != now.cursor {
            record("cursor", now.cursor);
        }
        if last.clipboard != now.clipboard {
            record("clipboard_sequence", now.clipboard);
        }
        if last.focus != now.focus {
            record("focus", now.focus);
        }
        last = now;
        if STOP.load(Ordering::Relaxed) || start.elapsed().as_secs() >= duration {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    unsafe {
        timeEndPeriod(1);
        let _ = UnhookWinEvent(hook);
    }
    let violations = CHANGES.load(Ordering::Relaxed);
    let ms = start.elapsed().as_millis();
    if json {
        println!("{{\"duration_ms\":{ms},\"max_gap_ms\":{max_gap},\"violations\":{violations}}}");
    } else {
        println!("{violations} violations in {ms} ms (max poll gap {max_gap} ms)");
    }
    Ok(if violations == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
