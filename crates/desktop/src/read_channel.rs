//! Read-only local data for the model: clipboard text and small text files. Never logs content.

use std::io::Read;
use std::time::Duration;

use anyhow::{Context, bail};
use opal_core::safety;
use windows::Win32::Foundation::HGLOBAL;
use windows::Win32::System::DataExchange::{CloseClipboard, GetClipboardData, OpenClipboard};
use windows::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
use windows::Win32::System::Ole::CF_UNICODETEXT;

pub const MAX_CLIPBOARD_CHARS: usize = 8_000;
pub const MAX_FILE_CHARS: usize = 12_000;
const MAX_FILE_BYTES: u64 = 64 * 1024;
const TRUNCATED: &str = "\n... truncated";

/// Keeps at most `max` chars, marking a cut.
pub(crate) fn cap_chars(mut s: String, max: usize) -> String {
    if let Some((end, _)) = s.char_indices().nth(max) {
        s.truncate(end);
        s.push_str(TRUNCATED);
    }
    s
}

struct OpenedClipboard;

impl Drop for OpenedClipboard {
    fn drop(&mut self) {
        let _ = unsafe { CloseClipboard() };
    }
}

/// `Ok(None)` when the clipboard holds no text. Retries briefly: clipboard managers hold it open.
pub(crate) fn clipboard_unicode() -> anyhow::Result<Option<String>> {
    let mut tries = 0;
    let _open = loop {
        match unsafe { OpenClipboard(None) } {
            Ok(()) => break OpenedClipboard,
            Err(_) if tries < 10 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => return Err(e).context("OpenClipboard"),
        }
    };
    unsafe {
        let Ok(h) = GetClipboardData(CF_UNICODETEXT.0 as u32) else { return Ok(None) };
        let hg = HGLOBAL(h.0);
        let p = GlobalLock(hg) as *const u16;
        if p.is_null() {
            return Ok(None);
        }
        let units = std::slice::from_raw_parts(p, GlobalSize(hg) / 2);
        let s = String::from_utf16_lossy(units.split(|&v| v == 0).next().unwrap_or_default());
        let _ = GlobalUnlock(hg);
        Ok(Some(s))
    }
}

/// Current clipboard text, empty when it holds none.
pub fn read_clipboard_text() -> anyhow::Result<String> {
    Ok(cap_chars(clipboard_unicode()?.unwrap_or_default(), MAX_CLIPBOARD_CHARS))
}

/// A small local text file. Restricted paths are refused before and after resolving links.
pub fn read_local_file(path: &str) -> anyhow::Result<String> {
    if safety::is_restricted_read_path(path) {
        bail!("path is restricted");
    }
    let canonical = std::fs::canonicalize(path.trim()).context("file not found")?;
    let canonical = canonical.to_string_lossy();
    if canonical.starts_with(r"\\?\UNC\") {
        bail!("network paths are restricted");
    }
    if safety::is_restricted_read_path(canonical.strip_prefix(r"\\?\").unwrap_or(&canonical)) {
        bail!("path is restricted");
    }
    let file = std::fs::File::open(&*canonical).context("cannot open file")?;
    if !file.metadata()?.is_file() {
        bail!("not a file");
    }
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    let cut = bytes.len() as u64 > MAX_FILE_BYTES;
    bytes.truncate(MAX_FILE_BYTES as usize);
    if bytes.contains(&0) {
        bail!("binary file");
    }
    // Lossy keeps ANSI umlauts readable; a cut at 64 KB may split one trailing character.
    let mut text = String::from_utf8_lossy(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes)).into_owned();
    if cut {
        text.push_str(TRUNCATED);
    }
    Ok(cap_chars(text, MAX_FILE_CHARS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caps_on_char_boundaries() {
        assert_eq!(cap_chars("äöü".into(), 3), "äöü");
        assert_eq!(cap_chars("äöü".into(), 2), format!("äö{TRUNCATED}"));
    }

    #[test]
    fn refuses_restricted_paths() {
        for p in [
            r"C:\project\.env",
            r"C:\Users\x\.ssh\id_rsa",
            r"C:\Users\x\Documents\Passwords\list.txt",
            r"C:\Users\x\.aws\credentials",
            r"\\server\share\notes.txt",
        ] {
            assert!(read_local_file(p).unwrap_err().to_string().contains("restricted"), "{p}");
        }
    }

    #[test]
    fn reads_small_text_files_and_refuses_binary() {
        // Not the temp dir: it lives under AppData, which is restricted.
        let exe = std::env::current_exe().unwrap();
        let dir = exe.parent().unwrap().join(format!("opal-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let text = dir.join("notes.md");
        std::fs::write(&text, "\u{FEFF}# Köln\nok").unwrap();
        assert_eq!(read_local_file(text.to_str().unwrap()).unwrap(), "# Köln\nok");
        let big = dir.join("big.log");
        std::fs::write(&big, "ä".repeat(40_000)).unwrap();
        let out = read_local_file(big.to_str().unwrap()).unwrap();
        assert_eq!(out.chars().count(), MAX_FILE_CHARS + TRUNCATED.chars().count());
        let bin = dir.join("x.bin");
        std::fs::write(&bin, [1u8, 0, 2]).unwrap();
        assert!(read_local_file(bin.to_str().unwrap()).is_err());
        assert!(read_local_file(dir.to_str().unwrap()).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reads_clipboard_without_changing_it() {
        let text = read_clipboard_text().unwrap();
        assert!(text.chars().count() <= MAX_CLIPBOARD_CHARS + TRUNCATED.chars().count());
    }
}
