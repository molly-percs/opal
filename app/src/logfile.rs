//! Local diagnostic log at `%LOCALAPPDATA%\Opal\opal.log`. The release build has no console,
//! so without this every `tracing` line was dropped. Only state, timing and error metadata is
//! logged anywhere in Opal: never keys, passwords, transcripts or task text.

use std::fs::{File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use tracing_subscriber::EnvFilter;

/// The file restarts empty once it passes this size, so it can never grow without bound.
const LOG_CAP: u64 = 2 << 20;

struct CappedLog {
    file: File,
    len: u64,
}

impl Write for CappedLog {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.len >= LOG_CAP {
            self.file.set_len(0)?;
            self.file.seek(SeekFrom::Start(0))?;
            self.len = 0;
        }
        let n = self.file.write(buf)?;
        self.len += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

fn open_capped(path: &Path) -> io::Result<CappedLog> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Not append mode: Windows refuses to truncate a file opened for append only.
    let mut file = OpenOptions::new().create(true).write(true).truncate(false).open(path)?;
    let len = file.seek(SeekFrom::End(0))?;
    Ok(CappedLog { file, len })
}

pub fn log_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Opal").join("opal.log"))
}

/// Routes `tracing` to the capped log file and logs panics. `OPAL_LOG` overrides the `info` filter.
pub fn init() {
    let filter = EnvFilter::try_from_env("OPAL_LOG").unwrap_or_else(|_| EnvFilter::new("info"));
    let file = log_path().and_then(|p| open_capped(&p).ok());
    let builder = tracing_subscriber::fmt().with_env_filter(filter).with_ansi(false).with_target(false);
    let _ = match file {
        Some(f) => builder.with_writer(Mutex::new(f)).try_init(),
        None => builder.try_init(),
    };
    std::panic::set_hook(Box::new(|info| {
        tracing::error!(location = ?info.location(), "panic");
    }));
    tracing::info!(version = env!("CARGO_PKG_VERSION"), pid = std::process::id(), "opal starting");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_restarts_once_it_reaches_the_cap() {
        let path = std::env::temp_dir().join(format!("opal-log-test-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut log = open_capped(&path).unwrap();
        log.write_all(&vec![b'x'; LOG_CAP as usize]).unwrap();
        log.write_all(b"after cap\n").unwrap();
        log.flush().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"after cap\n");
        // Reopening keeps the current size, so the cap holds across restarts.
        assert_eq!(open_capped(&path).unwrap().len, 10);
        let _ = std::fs::remove_file(&path);
    }
}
