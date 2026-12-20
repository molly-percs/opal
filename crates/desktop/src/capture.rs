//! GDI BitBlt capture. No Windows.Graphics.Capture, so no yellow border and no consent prompt.
//! Windows marked `WDA_EXCLUDEFROMCAPTURE` (our halo, ripple and floating UI) do not appear in the frame.

use std::ffi::c_void;
use std::io::Cursor;

use anyhow::{Context, bail};
use base64::Engine;
use image::{ImageEncoder, RgbImage, RgbaImage, codecs::jpeg::JpegEncoder, imageops::FilterType};
use opal_core::{Rect, Screenshot, UiElement};
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};

use crate::som;

/// Wider frames cost tokens without helping the model.
pub const MAX_WIDTH: u32 = 1280;
const JPEG_QUALITY: u8 = 70;

pub fn primary_monitor_rect() -> Rect {
    let (w, h) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
    Rect { left: 0, top: 0, right: w, bottom: h }
}

/// Raw top-down BGRA pixels of a physical screen rect.
pub fn grab_bgra(rect: Rect) -> anyhow::Result<Vec<u8>> {
    grab_scaled(rect, rect.width(), rect.height())
}

fn grab_scaled(rect: Rect, w: i32, h: i32) -> anyhow::Result<Vec<u8>> {
    if rect.is_empty() || w <= 0 || h <= 0 {
        bail!("empty capture rect");
    }
    let len = w.checked_mul(h).and_then(|n| n.checked_mul(4)).context("capture too large")?;
    unsafe {
        let screen = GetDC(None);
        if screen.is_invalid() {
            bail!("GetDC failed");
        }
        let mem = CreateCompatibleDC(Some(screen));
        if mem.is_invalid() {
            ReleaseDC(None, screen);
            bail!("CreateCompatibleDC failed");
        }
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // negative: top-down rows
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut c_void = std::ptr::null_mut();
        let result = CreateDIBSection(Some(mem), &info, DIB_RGB_COLORS, &mut bits, None, 0)
            .context("CreateDIBSection")
            .and_then(|dib| {
                let old = SelectObject(mem, dib.into());
                if old.is_invalid() || bits.is_null() {
                    if !old.is_invalid() {
                        SelectObject(mem, old);
                    }
                    let _ = DeleteObject(dib.into());
                    bail!("invalid capture bitmap");
                }
                let blt = if w == rect.width() && h == rect.height() {
                    BitBlt(mem, 0, 0, w, h, Some(screen), rect.left, rect.top, SRCCOPY | CAPTUREBLT).context("BitBlt")
                } else {
                    // Scale into the destination DIB so only the small frame crosses into Rust.
                    SetStretchBltMode(mem, HALFTONE);
                    let _ = SetBrushOrgEx(mem, 0, 0, None);
                    StretchBlt(mem, 0, 0, w, h, Some(screen), rect.left, rect.top,
                        rect.width(), rect.height(), SRCCOPY | CAPTUREBLT).ok().context("StretchBlt")
                };
                let pixels = blt.and_then(|_| {
                    if !GdiFlush().as_bool() {
                        bail!("GdiFlush failed");
                    }
                    Ok(std::slice::from_raw_parts(bits as *const u8, len as usize).to_vec())
                });
                SelectObject(mem, old);
                let _ = DeleteObject(dib.into());
                pixels
            });
        let _ = DeleteDC(mem);
        ReleaseDC(None, screen);
        result
    }
}

/// Downscale (Triangle filter) and JPEG-encode BGRA pixels.
pub fn encode_jpeg(bgra: Vec<u8>, width: u32, height: u32, max_width: u32) -> anyhow::Result<(Vec<u8>, u32, u32)> {
    encode(bgra, width, height, max_width, |_| {})
}

/// `draw` sees the final-size RGB frame, after downscaling and before JPEG encoding.
fn encode(bgra: Vec<u8>, width: u32, height: u32, max_width: u32, draw: impl FnOnce(&mut RgbImage)) -> anyhow::Result<(Vec<u8>, u32, u32)> {
    // Resize is channel-agnostic, so downscale the BGRA frame first and swizzle only the small result.
    let mut frame = RgbaImage::from_raw(width, height, bgra).context("pixel buffer size")?;
    if width > max_width {
        let h = ((height as u64 * max_width as u64) / width as u64).max(1) as u32;
        frame = image::imageops::resize(&frame, max_width, h, FilterType::Triangle);
    }
    let rgb: Vec<u8> = frame.as_raw().chunks_exact(4).flat_map(|p| [p[2], p[1], p[0]]).collect();
    let mut img = RgbImage::from_raw(frame.width(), frame.height(), rgb).context("pixel buffer size")?;
    draw(&mut img);
    let mut out = Cursor::new(Vec::with_capacity(256 * 1024));
    JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY).write_image(&img, img.width(), img.height(), image::ExtendedColorType::Rgb8)?;
    Ok((out.into_inner(), img.width(), img.height()))
}

/// Clean frame, as the user sees it.
pub fn capture_rect(rect: Rect, max_width: u32) -> anyhow::Result<Screenshot> {
    capture_rect_annotated(rect, max_width, &[])
}

/// Frame with each element's Set-of-Mark `[id]` tag drawn on, matching `ScreenObservation::elements`.
pub fn capture_rect_annotated(rect: Rect, max_width: u32, elements: &[UiElement]) -> anyhow::Result<Screenshot> {
    if rect.is_empty() || max_width == 0 {
        bail!("empty capture rect");
    }
    let w = (rect.width() as u32).min(max_width);
    let h = (rect.height() as u64 * w as u64 / rect.width() as u64).max(1) as u32;
    let draw = |img: &mut RgbImage| {
        if !elements.is_empty() {
            som::annotate(img, elements, rect.left, rect.top, img.width() as f32 / rect.width() as f32);
        }
    };
    let (jpeg, width, height) = match grab_scaled(rect, w as i32, h as i32) {
        Ok(bgra) => encode(bgra, w, h, max_width, draw)?,
        Err(_) if w < rect.width() as u32 => {
            // Some display drivers don't support StretchBlt from a screen DC.
            encode(grab_bgra(rect)?, rect.width() as u32, rect.height() as u32, max_width, draw)?
        }
        Err(e) => return Err(e),
    };
    Ok(Screenshot {
        mime: "image/jpeg".into(),
        base64: base64::engine::general_purpose::STANDARD.encode(jpeg),
        width,
        height,
        scale: width as f32 / rect.width() as f32,
        origin_x: rect.left,
        origin_y: rect.top,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_overflow_before_allocating_gdi_resources() {
        assert!(grab_bgra(Rect { left: 0, top: 0, right: 65536, bottom: 65536 }).is_err());
    }
}
