//! Prioritize OCR crops from the same captured client frame. A menu hint
//! changes which pixels we read, never the classification of those pixels.
use super::eyes::measure_toolbar_chromatic_ratio;
use super::ui_perception::TextBox;
use image::RgbImage;

/// Look for several vertically separated groups of colored brush icons.
/// Neither an isolated highlighted control nor a solid background qualifies.
/// This is supporting evidence for the abbreviated selector, never a mode.
pub(super) fn toolbar_color_active(frame: &RgbImage) -> bool {
    let (w, h) = frame.dimensions();
    if w < 96 || h < 128 {
        return false;
    }
    // Match blender_left_toolbar_rect, limiting the strip on wide screens.
    let width = ((w as f32 * 0.08).round() as u32).clamp(48, 96);
    let top = (h as f32 * 0.12).round() as u32;
    let band = (h as f32 * 0.11).floor() as u32;
    (0..6)
        .filter(|i| {
            let y = top + i * band;
            let ratio = |x| {
                let strip = image::imageops::crop_imm(frame, x, y, width, band);
                measure_toolbar_chromatic_ratio(&strip.to_image())
            };
            let icons = ratio(0);
            (0.025..=0.65).contains(&icons) && icons > ratio(width) + 0.015
        })
        .take(3)
        .count()
        == 3
}

/// Reserve space in the 80-crop budget for the selector, workspace tabs,
/// dropdown and pie menu. Empty slots are reused, and no box is discarded.
pub(super) fn prioritize(boxes: &mut [TextBox], width: u32, height: u32, menu: Option<(f32, f32)>) {
    let (nx, ny) = menu.unwrap_or((0.12, 0.06));
    let radial = ny > 0.25;
    let drop_x = (width as f32 * if radial { 0.12 } else { nx }) as u32;
    let drop_y = (height as f32 * if radial { 0.06 } else { ny }) as u32;
    let header = (height / 8).clamp(72, 136);
    let left = (width / 3).clamp(200, 420);
    let mut groups: [Vec<(u32, TextBox)>; 5] = Default::default();
    for &b in boxes.iter() {
        let (x, y) = (b.x + b.w / 2, b.y + b.h / 2);
        let (dx, dy) = (x.abs_diff(drop_x), y.abs_diff(drop_y));
        let (cx, cy) = (x.abs_diff(width / 2), y.abs_diff(height / 2));
        let dropdown = y > drop_y && dy > 6 && dx <= 220 && dy <= 480;
        let pie = cx <= 360 && cy <= 240;
        let (region, rank) = if dropdown && !(radial && pie) {
            (2, dy + dx / 3)
        } else if y < header && x < left {
            (0, dy + dx / 4)
        } else if y < header {
            (1, y)
        } else if pie {
            (3, cx + cy)
        } else {
            (4, y)
        };
        groups[region].push((rank, b));
    }
    let limits = match menu {
        Some(_) if radial => [16, 16, 12, 36, 0],
        Some(_) => [16, 16, 36, 12, 0],
        None => [20, 20, 20, 20, 0],
    };
    for group in &mut groups {
        group.sort_unstable_by_key(|(rank, b)| (*rank, b.y, b.x, b.h, b.w));
    }
    let order = groups.iter().zip(limits);
    let reserved = order.clone().flat_map(|(group, n)| group.iter().take(n));
    let remaining = order.flat_map(|(group, n)| group.iter().skip(n));
    for (dst, &(_, b)) in boxes.iter_mut().zip(reserved.chain(remaining)) {
        *dst = b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn toolbar_requires_distributed_color_isolated_to_left_strip() {
        let mut frame = RgbImage::from_pixel(800, 800, Rgb([40; 3]));
        let color = Rgb([240, 100, 90]);
        frame.put_pixel(8, 199, color);
        assert!(!toolbar_color_active(&frame));
        for y in [110, 205, 295, 390] {
            for i in 0..20 {
                for j in 0..20 {
                    frame.put_pixel(10 + i, y + j, color);
                }
            }
        }
        assert!(toolbar_color_active(&frame));
        let uniform = RgbImage::from_pixel(800, 800, color);
        assert!(!toolbar_color_active(&uniform));
    }

    #[test]
    fn dense_header_does_not_starve_dropdown_or_pie_menu() {
        let label = |x, y| TextBox { x, y, w: 68, h: 14 };
        let targets = [
            label(60, 40),
            label(690, 12),
            label(80, 208),
            label(520, 380),
        ];
        for hint in [None, Some((0.12, 0.06)), Some((0.5, 0.5))] {
            let mut boxes: Vec<_> = (0..150).map(|i| label(320 + i, 60)).collect();
            boxes.extend(targets);
            prioritize(&mut boxes, 800, 800, hint);
            for target in targets {
                assert!(boxes[..80]
                    .iter()
                    .any(|b| b.x == target.x && b.y == target.y));
            }
        }
    }
}
