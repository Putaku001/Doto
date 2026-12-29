//! Mesh localization and pixel evidence in native viewport coordinates.

use image::{GrayImage, RgbImage, RgbaImage};

/// Minimum for the setup Grab probe and legacy standalone frame comparison.
pub const MIN_ROI_PIXEL_DELTA: f32 = 0.0035;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshRegion {
    /// Local pixel coordinates, relative to the captured viewport.
    pub centroid: (u32, u32),
    /// Left, top, width and height of the connected silhouette.
    pub bounds: (u32, u32, u32, u32),
    path: [(u32, u32); 3],
}

impl MeshRegion {
    /// Start on the actual silhouette, then drag outwards on the less crowded side.
    pub fn grab_path(&self) -> [(u32, u32); 3] {
        self.path
    }

    fn roi(&self, width: u32, height: u32) -> (u32, u32, u32, u32) {
        let (x, y, w, h) = self.bounds;
        // Add 35% to each dimension, split evenly across both sides.
        let padding = |n: u32| (u64::from(n) * 7).div_ceil(40) as u32;
        let (px, py) = (padding(w), padding(h));
        (
            x.saturating_sub(px).min(width),
            y.saturating_sub(py).min(height),
            x.saturating_add(w).saturating_add(px).min(width),
            y.saturating_add(h).saturating_add(py).min(height),
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StrokeDelta {
    pub viewport_delta_px: f32,
    pub roi_delta_px: f32,
}

/// Group nearby RGB shades into 4-bit bins and average the dominant border bin.
/// A few grid lines or text labels on the edge should not set the background.
fn border_background(frame: &RgbImage) -> [u8; 3] {
    let (w, h) = frame.dimensions();
    let mut bins = vec![(0_u64, [0_u64; 3]); 4096];
    let mut mode = 0;
    let mut sample = |x, y| {
        let rgb = frame.get_pixel(x, y).0;
        let key = rgb.iter().fold(0, |k, &v| (k << 4) | usize::from(v >> 4));
        let (count, sum) = &mut bins[key];
        *count += 1;
        for (s, value) in sum.iter_mut().zip(rgb) {
            *s += u64::from(value);
        }
        if *count > bins[mode].0 {
            mode = key;
        }
    };
    for x in 0..w {
        for y in [0, 1, h - 2, h - 1] {
            sample(x, y);
        }
    }
    for y in 2..h - 2 {
        for x in [0, 1, w - 2, w - 1] {
            sample(x, y);
        }
    }
    let (count, sum) = bins[mode];
    sum.map(|v| (v / count) as u8)
}

/// Follow a vertical theme gradient only when both side borders agree. An icon
/// or the mesh overlapping one side must not color an entire scanline.
fn row_background(row: &[u8], global: [u8; 3]) -> [u8; 3] {
    let mut local = [0; 3];
    for (i, value) in local.iter_mut().enumerate() {
        let (left, right) = (row[i], row[row.len() - 3 + i]);
        *value = u8::midpoint(left, right);
        if left.abs_diff(right) > 10 || value.abs_diff(global[i]) > 64 {
            return global;
        }
    }
    local
}

/// Keep pixels belonging to at least one filled 3x3 square. This opening removes
/// thin grid lines, axes and brush rings without shrinking a solid rectangle.
/// A zero-valued outside row/column makes component traversal edge-safe.
fn foreground(frame: &RgbImage, stride: usize) -> Vec<u8> {
    let global = border_background(frame);
    let width = frame.width() as usize;
    let mut mask = vec![0; stride * (frame.height() as usize + 2)];
    let mut vertical = vec![0u8; width];
    for (y, row) in frame.as_raw().chunks_exact(width * 3).enumerate() {
        let bg = row_background(row, global);
        let mut run = 0;
        for (x, (p, depth)) in row.chunks_exact(3).zip(&mut vertical).enumerate() {
            let distance = u16::from(p[0].abs_diff(bg[0]))
                + u16::from(p[1].abs_diff(bg[1]))
                + u16::from(p[2].abs_diff(bg[2]));
            *depth = if distance > 52 {
                depth.saturating_add(1)
            } else {
                0
            };
            run = if *depth >= 3 { run + 1 } else { 0 };
            if run >= 3 {
                let last = (y + 1) * stride + x + 1;
                for end in [last, last - stride, last - stride * 2] {
                    if run == 3 {
                        mask[end - 2..=end].fill(1);
                    } else {
                        mask[end] = 1;
                    }
                }
            }
        }
    }
    mask
}

fn locate_component(points: &[usize], stride: usize, viewport_width: u32) -> Option<MeshRegion> {
    let xy = |&i: &usize| ((i % stride - 1) as u32, (i / stride - 1) as u32);
    let (mut left, mut top, mut right, mut bottom) = (u32::MAX, u32::MAX, 0, 0);
    let (mut sx, mut sy) = (0_u64, 0_u64);
    for (x, y) in points.iter().map(xy) {
        left = left.min(x);
        top = top.min(y);
        right = right.max(x);
        bottom = bottom.max(y);
        sx += u64::from(x);
        sy += u64::from(y);
    }
    let (width, height) = (right - left + 1, bottom - top + 1);
    if width < 6 || height < 6 {
        return None;
    }
    let n = points.len() as u64;
    let centroid = (((sx + n / 2) / n) as u32, ((sy + n / 2) / n) as u32);
    let go_right = viewport_width - 1 - right >= left;
    let inset = (width / 30).clamp(1, 16);
    let target = if go_right {
        right - inset
    } else {
        left + inset
    };
    // A centroid or bbox edge can lie in empty space for a concave silhouette.
    let start = points.iter().map(xy).min_by_key(|&(x, y)| {
        u64::from(x.abs_diff(target)).pow(2) + u64::from(y.abs_diff(centroid.1)).pow(2)
    })?;
    let travel = (width as f32 * 0.22).round() as u32;
    let end = if go_right {
        start.0.saturating_add(travel).min(viewport_width - 1)
    } else {
        start.0.saturating_sub(travel)
    };
    Some(MeshRegion {
        centroid,
        bounds: (left, top, width, height),
        path: [
            start,
            (u32::midpoint(start.0, end), start.1),
            (end, start.1),
        ],
    })
}

/// Find the largest substantial four-connected silhouette, not a union of loose
/// HUD text, icons and mesh. Missing evidence never falls back to the viewport.
pub fn detect_mesh_region(frame: &RgbImage) -> Option<MeshRegion> {
    mesh_component(frame).map(|component| component.region)
}

/// Keep the pixels and bounding box from the same connected component.
/// The Grab gate only needs the region, so defer allocating a full mask.
pub(in crate::core::motor_3d) struct Component {
    pub region: MeshRegion,
    pixels: Vec<usize>,
    size: (u32, u32),
}

impl Component {
    pub fn into_mask(self) -> GrayImage {
        let (w, h) = self.size;
        let stride = w as usize + 2;
        let mut image = GrayImage::new(w, h);
        for i in self.pixels {
            image.as_mut()[(i / stride - 1) * w as usize + (i % stride - 1)] = 255;
        }
        image
    }
}

pub(in crate::core::motor_3d) fn mesh_component(frame: &RgbImage) -> Option<Component> {
    let (w, h) = frame.dimensions();
    if w < 6 || h < 6 {
        return None;
    }
    largest_component((w, h), foreground(frame, w as usize + 2))
}

/// Transparent PNGs may have identical foreground and background RGB.
pub(in crate::core::motor_3d) fn alpha_component(frame: &RgbaImage) -> Option<Component> {
    let (w, h) = frame.dimensions();
    let stride = w as usize + 2;
    let mut mask = vec![0; stride * (h as usize + 2)];
    for (x, y, p) in frame.enumerate_pixels() {
        mask[(y as usize + 1) * stride + x as usize + 1] = u8::from(p[3] >= 128);
    }
    largest_component((w, h), mask)
}

fn largest_component(size: (u32, u32), mut mask: Vec<u8>) -> Option<Component> {
    let stride = size.0 as usize + 2;
    let mut component = Vec::new();
    let mut pixels = Vec::new();
    let mut region = None;
    for seed in 0..mask.len() {
        if mask[seed] == 0 {
            continue;
        }
        component.clear();
        component.push(seed);
        mask[seed] = 0;
        let mut cursor = 0;
        while cursor < component.len() {
            let i = component[cursor];
            cursor += 1;
            for adjacent in [i - stride, i - 1, i + 1, i + stride] {
                if mask[adjacent] != 0 {
                    mask[adjacent] = 0;
                    component.push(adjacent);
                }
            }
        }
        if component.len() > pixels.len() && component.len() >= 36 {
            if let Some(candidate) = locate_component(&component, stride, size.0) {
                region = Some(candidate);
                std::mem::swap(&mut pixels, &mut component);
            }
        }
    }
    Some(Component {
        region: region?,
        pixels,
        size,
    })
}

/// Count at native resolution against the same ROI in both frames. A resized
/// window or a missing target cannot establish evidence of a sculpt stroke.
pub fn measure_stroke_delta(
    before: &RgbImage,
    after: &RgbImage,
    region: Option<&MeshRegion>,
) -> StrokeDelta {
    let (w, h) = before.dimensions();
    if w == 0 || h == 0 || after.dimensions() != (w, h) || before == after {
        return StrokeDelta::default();
    }
    let (left, top, right, bottom) = region.map_or((0, 0, 0, 0), |r| r.roi(w, h));
    let (mut changed, mut local) = (0_usize, 0_usize);
    for (i, (a, b)) in before.pixels().zip(after.pixels()).enumerate() {
        if a[0].abs_diff(b[0]) > 10 || a[1].abs_diff(b[1]) > 10 || a[2].abs_diff(b[2]) > 10 {
            changed += 1;
            let (x, y) = ((i % w as usize) as u32, (i / w as usize) as u32);
            if (left..right).contains(&x) && (top..bottom).contains(&y) {
                local += 1;
            }
        }
    }
    let area = (right - left) as f32 * (bottom - top) as f32;
    StrokeDelta {
        viewport_delta_px: changed as f32 / (w as f32 * h as f32),
        roi_delta_px: local as f32 / area.max(1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{judge_stroke_frames, StrokeVerdict};
    use super::*;
    use image::Rgb;

    #[test]
    fn adversarial_v393_test_3_small_edge_change_counts_in_mesh_roi_at_3k() {
        let mut before = RgbImage::from_pixel(2089, 1352, Rgb([60; 3]));
        let object = Rgb([180; 3]);
        for y in 700..860 {
            for x in 1500..1660 {
                before.put_pixel(x, y, object);
            }
        }
        let mesh = detect_mesh_region(&before).expect("160 px mesh");
        assert_eq!(mesh.bounds, (1500, 700, 160, 160));
        assert_eq!(mesh.centroid, (1580, 780));
        let mut after = before.clone();
        for y in 723..836 {
            for x in 1660..1670 {
                after.put_pixel(x, y, object);
            }
        }
        let delta = measure_stroke_delta(&before, &after, Some(&mesh));
        assert!((delta.viewport_delta_px - 0.0004).abs() < 0.000001);
        assert!(delta.roi_delta_px > 0.015);
        assert_eq!(delta.roi_delta_px, 1130.0 / (216.0 * 216.0));
        assert!(!matches!(
            judge_stroke_frames(&before, &after, "busto", 0.0, None),
            StrokeVerdict::NoEvidence { .. }
        ));
        assert_eq!(
            measure_stroke_delta(&before, &before, Some(&mesh)),
            StrokeDelta::default()
        );
        assert!(matches!(
            judge_stroke_frames(&before, &before, "busto", 0.0, None),
            StrokeVerdict::NoEvidence {
                pixel_delta: 0.0,
                credited_score: 0.0,
                ..
            }
        ));
    }

    #[test]
    fn v393_grid_and_remote_hud_changes_are_not_mesh_evidence() {
        let mut frame = RgbImage::from_fn(360, 240, |_, y| {
            let bg = (28 + y * 55 / 240) as u8;
            Rgb([bg, bg + 2, bg + 6])
        });
        for y in 0..240 {
            frame.put_pixel(281, y, Rgb([250, 30, 70]));
        }
        for x in 0..360 {
            frame.put_pixel(x, 108, Rgb([30, 170, 40]));
        }
        assert!(detect_mesh_region(&frame).is_none());
        for y in 80..140 {
            for x in 240..310 {
                frame.put_pixel(x, y, Rgb([163; 3]));
            }
        }
        let mesh = detect_mesh_region(&frame).expect("off-center mesh");
        assert_eq!(mesh.bounds, (240, 80, 70, 60));
        let [start, _, end] = mesh.grab_path();
        assert_eq!(frame.get_pixel(start.0, start.1), &Rgb([163; 3]));
        assert_eq!(start.0 - end.0, 15);
        let mut after = frame.clone();
        for y in 10..40 {
            for x in 10..60 {
                after.put_pixel(x, y, Rgb([239; 3]));
            }
        }
        let delta = measure_stroke_delta(&frame, &after, Some(&mesh));
        assert!(delta.viewport_delta_px > MIN_ROI_PIXEL_DELTA);
        assert_eq!(delta.roi_delta_px, 0.0);
        after.put_pixel(start.0, start.1, Rgb([60; 3]));
        assert!(matches!(
            judge_stroke_frames(&frame, &after, "busto", 0.0, None),
            StrokeVerdict::NoEvidence {
                credited_score: 0.0,
                ..
            }
        ));
    }
}
