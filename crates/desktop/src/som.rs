//! Set-of-Mark: draw each element's `[id]` onto the screenshot so the model can match pixels to ids.

use image::RgbImage;
use opal_core::UiElement;

/// 5×7 bitmap digits, one row per byte, bit 4 = leftmost column.
const DIGITS: [[u8; 7]; 10] = [
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
];
/// Font pixel size: 1× digits turn to mush in a q70 JPEG.
const S: i32 = 2;
const PAD: i32 = 2;
const TAG_BG: [u8; 3] = [14, 15, 22];
const TAG_ALPHA: u32 = 218; // ~85 %
const ICE: [u8; 3] = [125, 211, 252];
const ROSE: [u8; 3] = [251, 113, 133];
const BORDER_ALPHA: u32 = 140;

#[derive(Clone, Copy)]
struct Box2 {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

impl Box2 {
    fn overlaps(&self, o: &Box2) -> bool {
        self.x0 < o.x1 && o.x0 < self.x1 && self.y0 < o.y1 && o.y0 < self.y1
    }
}

fn blend(img: &mut RgbImage, x: i32, y: i32, c: [u8; 3], a: u32) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 {
        return;
    }
    let p = img.get_pixel_mut(x as u32, y as u32);
    for (dst, src) in p.0.iter_mut().zip(c) {
        *dst = ((src as u32 * a + *dst as u32 * (256 - a)) >> 8) as u8;
    }
}

fn fill(img: &mut RgbImage, b: Box2, c: [u8; 3], a: u32) {
    for y in b.y0..b.y1 {
        for x in b.x0..b.x1 {
            blend(img, x, y, c, a);
        }
    }
}

/// Draws borders and `[id]` tags; returns how many tags were placed. Element rects are physical
/// pixels, mapped through the screenshot's `origin` and `scale`. A tag never covers another tag.
pub fn annotate(img: &mut RgbImage, elements: &[UiElement], origin_x: i32, origin_y: i32, scale: f32) -> usize {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let frame = (w as i64 * h as i64) as f32;
    let map = |v: i32, o: i32| ((v - o) as f32 * scale).floor() as i32;
    let mut visible: Vec<(Box2, &UiElement)> = elements
        .iter()
        .filter(|e| !e.rect.is_empty())
        .map(|e| {
            let r = &e.rect;
            let b = Box2 {
                x0: map(r.left, origin_x).max(0),
                y0: map(r.top, origin_y).max(0),
                x1: map(r.right, origin_x).min(w),
                y1: map(r.bottom, origin_y).min(h),
            };
            (b, e)
        })
        .filter(|(b, _)| b.x0 < b.x1 && b.y0 < b.y1)
        .collect();
    // Small controls first, so a page-sized Document never takes the corner of the button inside it.
    visible.sort_by_key(|(b, _)| (b.x1 - b.x0) as i64 * (b.y1 - b.y0) as i64);

    let mut placed: Vec<Box2> = Vec::new();
    for (b, el) in visible {
        let (bw, bh) = (b.x1 - b.x0, b.y1 - b.y0);
        if bw >= 8 && bh >= 8 && (bw as f32 * bh as f32) <= frame * 0.85 {
            let c = if el.enabled { ICE } else { ROSE };
            for x in b.x0..b.x1 {
                blend(img, x, b.y0, c, BORDER_ALPHA);
                blend(img, x, b.y1 - 1, c, BORDER_ALPHA);
            }
            for y in b.y0 + 1..b.y1 - 1 {
                blend(img, b.x0, y, c, BORDER_ALPHA);
                blend(img, b.x1 - 1, y, c, BORDER_ALPHA);
            }
        }
        let digits = el.id.to_string();
        let n = digits.len() as i32;
        let (tw, th) = (n * 5 * S + (n - 1) * S + 2 * PAD, 7 * S + 2 * PAD);
        if tw > w || th > h {
            continue;
        }
        let x0 = b.x0.clamp(0, w - tw);
        let y0 = b.y0.clamp(0, h - th);
        let tag = Box2 { x0, y0, x1: x0 + tw, y1: y0 + th };
        if placed.iter().any(|p| p.overlaps(&tag)) {
            continue;
        }
        fill(img, tag, TAG_BG, TAG_ALPHA);
        for (i, d) in digits.bytes().enumerate() {
            let gx = x0 + PAD + i as i32 * 6 * S;
            for (row, bits) in DIGITS[(d - b'0') as usize].iter().enumerate() {
                for col in 0..5 {
                    if bits & (0x10 >> col) != 0 {
                        let (px, py) = (gx + col * S, y0 + PAD + row as i32 * S);
                        fill(img, Box2 { x0: px, y0: py, x1: px + S, y1: py + S }, [255; 3], 256);
                    }
                }
            }
        }
        placed.push(tag);
    }
    placed.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use opal_core::Rect;

    fn el(id: u32, left: i32, top: i32, right: i32, bottom: i32) -> UiElement {
        UiElement {
            id, name: String::new(), control_type: "Button".into(),
            rect: Rect { left, top, right, bottom }, value: None, enabled: true,
        }
    }

    #[test]
    fn draws_readable_tags_without_overlap() {
        let mut img = RgbImage::from_pixel(200, 100, image::Rgb([200, 200, 200]));
        let els = [
            el(7, 100, 0, 200, 40),     // origin 100 → screenshot x 0
            el(12, 102, 2, 160, 30),    // same corner: must not stack on tag 7
            el(3, 260, 80, 400, 300),   // partly outside: tag clamped inside
            el(4, 900, 900, 950, 950),  // off-frame
            el(5, 0, 0, 0, 0),          // empty rect
        ];
        assert_eq!(annotate(&mut img, &els, 100, 0, 1.0), 2);
        // The smaller element 12 won the corner: dark background with white glyph pixels.
        let px = |x, y| img.get_pixel(x, y).0;
        assert!(px(3, 3)[0] < 60);
        assert!((0..28).flat_map(|x| (0..20).map(move |y| (x, y))).any(|(x, y)| px(x, y) == [255; 3]));
        assert!(px(161, 81)[0] < 60);
        assert_ne!(px(199, 99), [200; 3]);
        assert_eq!(px(150, 60), [200; 3]);
    }

    #[test]
    fn clamps_tag_at_frame_edge_and_skips_borders_on_full_screen_panes() {
        let mut img = RgbImage::from_pixel(100, 50, image::Rgb([0, 0, 0]));
        // A full-frame Document gets a tag but no border.
        assert_eq!(annotate(&mut img, &[el(123, 0, 0, 200, 100)], 0, 0, 0.5), 1);
        assert_eq!(img.get_pixel(99, 49).0, [0; 3]);
        let mut img = RgbImage::from_pixel(100, 50, image::Rgb([0, 0, 0]));
        assert_eq!(annotate(&mut img, &[el(99, 196, 96, 200, 100)], 0, 0, 0.5), 1);
        assert_ne!(img.get_pixel(99, 49).0, [0; 3]);
    }

    #[test]
    fn annotating_a_full_frame_is_fast() {
        let mut img = RgbImage::new(1280, 720);
        let els: Vec<_> = (0..250).map(|i| el(i, (i as i32 % 25) * 100, (i as i32 / 25) * 70, (i as i32 % 25) * 100 + 90, (i as i32 / 25) * 70 + 30)).collect();
        let start = std::time::Instant::now();
        annotate(&mut img, &els, 0, 0, 0.5);
        println!("som annotate 250 elements: {:?}", start.elapsed());
    }
}
