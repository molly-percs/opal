use super::*;
use std::{io::Read, time::Duration};

pub(super) fn point(obs: &ScreenObservation, target: Target) -> Result<(i32, i32)> {
    let (x, y) = match target {
        Target::Point { x, y } => (x, y),
        Target::Element { element } => {
            let e = obs.element(element).context("unknown element")?;
            ensure!(e.enabled, "element disabled");
            e.rect.center()
        }
    };
    ensure!(
        (0..WIDTH).contains(&x) && (0..HEIGHT).contains(&y),
        "point outside viewport"
    );
    Ok((x, y))
}

pub(super) fn key_event(keys: &[String]) -> Result<Value> {
    let Some((key, mods)) = keys.split_last() else {
        bail!("empty chord")
    };
    let mut mask = 0;
    for m in mods {
        mask |= match m.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => 2,
            "alt" => 1,
            "shift" => 8,
            "win" | "meta" => 4,
            _ => bail!("{NEEDS_FOREGROUND}: unsupported chord"),
        };
    }
    let lower = key.to_ascii_lowercase();
    ensure!(
        mask & 6 == 0 || !matches!(lower.as_str(), "x" | "v" | "c"),
        "{NEEDS_FOREGROUND}: clipboard shortcut"
    );
    ensure!(
        mask & 8 == 0 || !matches!(lower.as_str(), "delete" | "del"),
        "{NEEDS_FOREGROUND}: clipboard shortcut"
    );
    let (key, vk) = match lower.as_str() {
        "enter" | "return" => ("Enter", 13),
        "tab" => ("Tab", 9),
        "backspace" => ("Backspace", 8),
        "delete" | "del" => ("Delete", 46),
        "esc" | "escape" => ("Escape", 27),
        "space" | " " => (" ", 32),
        "home" => ("Home", 36),
        "end" => ("End", 35),
        "pageup" => ("PageUp", 33),
        "pagedown" => ("PageDown", 34),
        "up" | "arrowup" => ("ArrowUp", 38),
        "down" | "arrowdown" => ("ArrowDown", 40),
        "left" | "arrowleft" => ("ArrowLeft", 37),
        "right" | "arrowright" => ("ArrowRight", 39),
        s if s.len() == 1 && s.as_bytes()[0].is_ascii_alphanumeric() => {
            (s, s.as_bytes()[0].to_ascii_uppercase())
        }
        _ => bail!("{NEEDS_FOREGROUND}: unsupported key"),
    };
    let mut e = json!({"type":"rawKeyDown","key":key,"windowsVirtualKeyCode":vk,"modifiers":mask});
    if mask & 7 == 0 && (vk == 13 || key.len() == 1) {
        e["type"] = json!("keyDown");
        e["text"] = json!(if vk == 13 {
            "\r".into()
        } else if mask & 8 != 0 {
            key.to_uppercase()
        } else {
            key.to_string()
        });
    }
    Ok(e)
}

fn read_file(path: &str) -> Result<String> {
    ensure!(!safety::is_restricted_read_path(path), "path is restricted");
    let resolved = std::fs::canonicalize(path.trim())?;
    let name = resolved.to_string_lossy();
    ensure!(
        !name.starts_with(r"\\?\UNC\")
            && !safety::is_restricted_read_path(name.strip_prefix(r"\\?\").unwrap_or(&name)),
        "path is restricted"
    );
    let file = std::fs::File::open(resolved)?;
    ensure!(file.metadata()?.is_file(), "not a file");
    let mut bytes = Vec::new();
    file.take(65537).read_to_end(&mut bytes)?;
    ensure!(!bytes.contains(&0), "binary file");
    let data = String::from_utf8_lossy(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes));
    let mut out: String = data.chars().take(12000).collect();
    if out.len() < data.len() {
        out.push_str("\n... truncated")
    }
    Ok(out)
}

impl Tab {
    pub(super) async fn run(
        &mut self,
        batch: &ActionBatch,
        cancel: &AtomicBool,
        r: &mut BatchReport,
    ) -> Result<()> {
        let obs = self
            .last
            .as_ref()
            .filter(|o| o.seq == batch.observation_seq)
            .context("stale observation")?;
        if let Some(reason) = obs.blocked {
            r.status = BatchStatus::Blocked(reason);
            return Ok(());
        }
        let stopped = || cancel.load(Ordering::Acquire);
        for action in &batch.actions {
            if stopped() {
                r.status = BatchStatus::Interrupted;
                return Ok(());
            }
            if matches!(
                action,
                Action::Click { .. }
                    | Action::DoubleClick { .. }
                    | Action::PressKeys { .. }
                    | Action::TypeText { .. }
                    | Action::Scroll { .. }
                    | Action::ReadPage
            ) {
                if let Some(reason) = self.scan().await?.blocked {
                    r.status = BatchStatus::Blocked(reason);
                    return Ok(());
                }
                if stopped() {
                    r.status = BatchStatus::Interrupted;
                    return Ok(());
                }
            }
            match action {
                Action::WaitMs { ms } => {
                    let end = Instant::now() + Duration::from_millis((*ms).min(10000).into());
                    while Instant::now() < end {
                        if stopped() {
                            r.status = BatchStatus::Interrupted;
                            return Ok(());
                        }
                        tokio::time::sleep(
                            end.saturating_duration_since(Instant::now())
                                .min(Duration::from_millis(20)),
                        )
                        .await;
                    }
                }
                Action::ReadFile { .. } | Action::ReadPage => {
                    let text = if let Action::ReadFile { path } = action {
                        let path = path.clone();
                        tokio::task::spawn_blocking(move || read_file(&path)).await??
                    } else {
                        self.read().await?
                    };
                    let out = r.read_output.get_or_insert_default();
                    if !out.is_empty() {
                        out.push_str("\n\n")
                    }
                    out.push_str(&format!("[{}]\n{text}", action.kind()));
                }
                Action::AskUser { .. } => r.status = BatchStatus::NeedsUser,
                Action::Done { .. } => r.status = BatchStatus::Done,
                Action::OpenTarget { .. } | Action::FocusWindow { .. } | Action::ReadClipboard => {
                    bail!(
                        "{NEEDS_FOREGROUND}: {} not allowed in background",
                        action.kind()
                    )
                }
                Action::Click { target } | Action::DoubleClick { target } => {
                    let (x, y) = point(obs, *target)?;
                    let count = if matches!(action, Action::DoubleClick { .. }) {
                        2
                    } else {
                        1
                    };
                    for click in 1..=count {
                        for kind in ["mousePressed", "mouseReleased"] {
                            self.c.call("Input.dispatchMouseEvent",json!({"type":kind,"x":x,"y":y,"button":"left","clickCount":click})).await?;
                        }
                    }
                }
                Action::Scroll { target, dx, dy } => {
                    let (x, y) = target
                        .map(|t| point(obs, t))
                        .transpose()?
                        .unwrap_or((WIDTH / 2, HEIGHT / 2));
                    self.c.call("Input.dispatchMouseEvent",json!({"type":"mouseWheel","x":x,"y":y,"deltaX":f64::from(*dx)*120.,"deltaY":f64::from(*dy)*120.})).await?;
                }
                Action::TypeText { text } => {
                    self.c
                        .call("Input.insertText", json!({"text":text}))
                        .await?;
                }
                Action::PressKeys { keys } => {
                    let mut e = key_event(keys)?;
                    self.c.call("Input.dispatchKeyEvent", e.clone()).await?;
                    e["type"] = json!("keyUp");
                    e.as_object_mut().unwrap().remove("text");
                    self.c.call("Input.dispatchKeyEvent", e).await?;
                }
            }
            r.executed += 1;
            if r.status != BatchStatus::Completed {
                break;
            }
        }
        if stopped() {
            r.status = BatchStatus::Interrupted
        } else if batch.observe_after {
            let fresh = self.observe(false).await?;
            if let Some(reason) = fresh.blocked {
                r.status = BatchStatus::Blocked(reason)
            }
            r.observation = Some(fresh);
        }
        Ok(())
    }
}
