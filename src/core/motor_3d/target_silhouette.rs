//! Binary, centroid-aligned goals for closed-loop sculpting. The source
//! transform is kept for real observations only, never taken from a reference.
use super::eyes::roi::{alpha_component, mesh_component, Component};
use super::{MeshRegion, MotorError, ViewportAngle};
use crate::core::mind::normalize_key;
use image::{
    DynamicImage, GrayImage, ImageDecoder, ImageFormat, ImageReader, Limits, Luma, RgbImage,
};
use std::path::Path;

pub const GRID: usize = 160;
const CENTER: f32 = (GRID - 1) as f32 * 0.5;

#[derive(Clone, Debug)]
struct Observation {
    mask: GrayImage,
    region: MeshRegion,
    center: (f32, f32),
    step: f32,
}

#[derive(Clone, Debug)]
pub struct Silhouette {
    mask: Vec<bool>,
    observation: Option<Observation>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SilhouetteScore {
    pub score: f32,
    pub iou: f32,
    pub contour: f32,
    pub symmetry: f32,
}

impl Silhouette {
    pub fn from_viewport(frame: &RgbImage) -> Option<Self> {
        Self::from_component(mesh_component(frame)?, true)
    }

    fn from_component(component: Component, keep_frame: bool) -> Option<Self> {
        let region = keep_frame.then_some(component.region);
        let result = Self::normalize(component.into_mask(), region);
        result.mask.contains(&true).then_some(result)
    }

    /// Accept only PNG/JPEG. Bound both decoder allocations and the number
    /// of pixels subsequently visited by the connected-component traversal.
    pub fn from_reference(path: &Path) -> Result<Self, MotorError> {
        let invalid =
            |s: String| MotorError::InvalidConfig(format!("Referencia '{}': {s}", path.display()));
        let mut reader = ImageReader::open(path)
            .and_then(ImageReader::with_guessed_format)
            .map_err(|e| invalid(e.to_string()))?;
        if !matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)) {
            return Err(invalid("se requiere una imagen PNG o JPEG".into()));
        }
        let mut limits = Limits::default();
        limits.max_image_width = Some(8192);
        limits.max_image_height = Some(8192);
        limits.max_alloc = Some(128 * 1024 * 1024);
        reader.limits(limits);
        let decoder = reader.into_decoder().map_err(|e| invalid(e.to_string()))?;
        let (w, h) = decoder.dimensions();
        if u64::from(w) * u64::from(h) > 16 * 1024 * 1024 {
            return Err(invalid("la imagen supera 16 megapíxeles".into()));
        }
        let image = DynamicImage::from_decoder(decoder).map_err(|e| invalid(e.to_string()))?;
        let component = if image.color().has_alpha() {
            let rgba = image.into_rgba8();
            if rgba.pixels().any(|p| p[3] < 128) {
                alpha_component(&rgba)
            } else {
                mesh_component(&DynamicImage::ImageRgba8(rgba).into_rgb8())
            }
        } else {
            mesh_component(&image.into_rgb8())
        };
        component
            .and_then(|c| Self::from_component(c, false))
            .ok_or_else(|| invalid("no se pudo distinguir una silueta del fondo".into()))
    }

    /// Scale both axes equally so an elongated jaw remains distinct from a
    /// sphere. Center on the mass, match area, then cap the scale by the
    /// bounding box to retain long, thin protrusions in the grid.
    fn normalize(source: GrayImage, region: Option<MeshRegion>) -> Self {
        let (w, h) = source.dimensions();
        let (mut area, mut sx, mut sy) = (0_u64, 0_u64, 0_u64);
        let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
        for (x, y, p) in source.enumerate_pixels() {
            if p[0] == 0 {
                continue;
            }
            area += 1;
            sx += u64::from(x);
            sy += u64::from(y);
            left = left.min(x);
            top = top.min(y);
            right = right.max(x);
            bottom = bottom.max(y);
        }
        let area = area.max(1) as f32;
        let cx = sx as f32 / area;
        let cy = sy as f32 / area;
        let extent = (cx - left as f32)
            .max(right as f32 - cx)
            .max(cy - top as f32)
            .max(bottom as f32 - cy)
            + 0.5;
        let radius = (area / std::f32::consts::PI).sqrt();
        let step = (radius / (GRID as f32 * 0.29)).max(extent / (CENTER - 1.0));
        let mut mask = vec![false; GRID * GRID];
        for y in 0..GRID {
            let v = (cy + (y as f32 - CENTER) * step).round();
            if !(0.0..h as f32).contains(&v) {
                continue;
            }
            for x in 0..GRID {
                let u = (cx + (x as f32 - CENTER) * step).round();
                if (0.0..w as f32).contains(&u) {
                    mask[y * GRID + x] = source.get_pixel(u as u32, v as u32)[0] != 0;
                }
            }
        }
        let observation = region.map(|region| Observation {
            mask: source,
            region,
            center: (cx, cy),
            step,
        });
        Self { mask, observation }
    }

    pub fn contains(&self, x: usize, y: usize) -> bool {
        x < GRID && y < GRID && self.mask[y * GRID + x]
    }

    pub fn region(&self) -> Option<MeshRegion> {
        self.observation.as_ref().map(|o| o.region)
    }

    /// A soft brush can shift the binary outline without any single channel
    /// changing by more than 10. Only use this signal for rollback, never credit.
    pub(super) fn contour_changed_near(&self, after: &Self, path: [(f32, f32); 3]) -> bool {
        let (Some(a), Some(b)) = (&self.observation, &after.observation) else {
            return false;
        };
        if self.mask == after.mask || a.mask.dimensions() != b.mask.dimensions() {
            return false;
        }
        let (w, h) = a.mask.dimensions();
        let (_, _, mw, mh) = a.region.bounds;
        let radius = (mw.min(mh) / 6).max(3);
        path.into_iter().any(|(u, v)| {
            let x = (u * (w - 1) as f32).round() as u32;
            let y = (v * (h - 1) as f32).round() as u32;
            let mut changed = 0;
            for j in y.saturating_sub(radius)..=y.saturating_add(radius).min(h - 1) {
                for i in x.saturating_sub(radius)..=x.saturating_add(radius).min(w - 1) {
                    if a.mask.get_pixel(i, j) != b.mask.get_pixel(i, j) {
                        changed += 1;
                        // Require at least the width of the foreground opening.
                        if changed >= 3 {
                            return true;
                        }
                    }
                }
            }
            false
        })
    }

    /// Inverse grid mapping to normalized viewport coordinates (u,v).
    pub fn to_frame(&self, x: usize, y: usize) -> (f32, f32) {
        let Some(obs) = &self.observation else {
            return (x as f32 / (GRID - 1) as f32, y as f32 / (GRID - 1) as f32);
        };
        let axis = |i: usize, center: f32, size: u32| {
            ((center + (i as f32 - CENTER) * obs.step) / (size - 1) as f32).clamp(0.0, 1.0)
        };
        (
            axis(x, obs.center.0, obs.mask.width()),
            axis(y, obs.center.1, obs.mask.height()),
        )
    }

    /// Test the native pixel, not just the downsampled target grid.
    pub fn on_mesh(&self, u: f32, v: f32) -> bool {
        let Some(obs) = &self.observation else {
            return false;
        };
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return false;
        }
        let x = (u * (obs.mask.width() - 1) as f32).round() as u32;
        let y = (v * (obs.mask.height() - 1) as f32).round() as u32;
        obs.mask.get_pixel(x, y)[0] != 0
    }

    pub fn canonical(goal: &str, view: ViewportAngle) -> Self {
        let goal = normalize_key(goal);
        let has = |keywords: &[&str]| keywords.iter().any(|s| goal.contains(s));
        let head = super::schedule::is_head_goal(&goal);
        let aspect = if has(&["espada", "arma", "lanza"]) {
            0.28
        } else if has(&["cuerpo", "personaje", "estatua"]) {
            0.42
        } else if has(&["esfera", "bola", "sphere"]) {
            1.0
        } else {
            0.85
        };
        // Coordinates in units of height. y increases down the screen.
        let n = (GRID * 2) as u32;
        let source = GrayImage::from_fn(n, n, |x, y| {
            let x = (x as f32 + 0.5) / n as f32 - 0.5;
            let y = (y as f32 + 0.5) / n as f32;
            let ellipse = |ratio: f32| (2.0 * x / ratio).powi(2) + (2.0 * y - 1.0).powi(2) <= 1.0;
            let inside = if head {
                match view {
                    ViewportAngle::Front | ViewportAngle::OrbitDrag { .. } => anime_front(x, y),
                    ViewportAngle::Profile => anime_profile(x, y),
                    ViewportAngle::Top => ellipse(0.79),
                }
            } else {
                ellipse(aspect)
            };
            Luma([if inside { 255 } else { 0 }])
        });
        Self::normalize(source, None)
    }
}

fn anime_front(x: f32, y: f32) -> bool {
    // Elliptical skull, broad temples and a continuous, tapered lower jaw.
    let half_width = if y <= 0.39 {
        0.38 * (1.0 - ((0.39 - y) / 0.39).powi(2)).sqrt()
    } else {
        let t = (y - 0.39) / 0.61;
        0.38 * (1.0 - t.powf(2.4)).powf(0.83)
    };
    x.abs() <= half_width
}

/// Side view looks left. Linear interpolation between landmarks defines
/// forehead, nose, jaw, chin and the short transition to the neck.
fn anime_profile(x: f32, y: f32) -> bool {
    if y < 0.35 {
        let radius = (1.0 - ((0.35 - y) / 0.35).powi(2)).sqrt();
        return (-0.33 * radius..=0.43 * radius).contains(&x);
    }
    let landmarks = [
        (0.35, -0.33, 0.43),
        (0.51, -0.34, 0.405),
        (0.61, -0.39, 0.365),
        (0.65, -0.345, 0.335),
        (0.76, -0.34, 0.24),
        (0.84, -0.31, 0.19),
        (0.87, -0.285, 0.19),
        (0.885, -0.235, 0.19),
        (1.0, -0.05, 0.20),
    ];
    for pair in landmarks.windows(2) {
        let (ya, la, ra) = pair[0];
        let (yb, lb, rb) = pair[1];
        if y <= yb {
            let t = (y - ya) / (yb - ya);
            return x >= la + t * (lb - la) && x <= ra + t * (rb - ra);
        }
    }
    false
}

/// Two linear passes give the exact Manhattan distance to the nearest
/// boundary pixel, including boundaries inside a concave reference.
fn contour_distances(mask: &[bool]) -> Vec<u16> {
    let mut d = vec![(GRID * 2) as u16; GRID * GRID];
    for i in 0..mask.len() {
        let x = i % GRID;
        if mask[i]
            && (x == 0
                || x + 1 == GRID
                || i < GRID
                || i + GRID >= mask.len()
                || !mask[i - 1]
                || !mask[i + 1]
                || !mask[i - GRID]
                || !mask[i + GRID])
        {
            d[i] = 0;
        } else {
            if x > 0 {
                d[i] = d[i].min(d[i - 1] + 1)
            }
            if i >= GRID {
                d[i] = d[i].min(d[i - GRID] + 1)
            }
        }
    }
    for i in (0..mask.len()).rev() {
        if i % GRID + 1 < GRID {
            d[i] = d[i].min(d[i + 1] + 1)
        }
        if i + GRID < mask.len() {
            d[i] = d[i].min(d[i + GRID] + 1)
        }
    }
    d
}

/// The contour breaks close ties. Even a full 1 -> 0 jump in its similarity
/// cannot erase a 0.002 IoU gain: 0.999 * 0.002 - 0.001 > 0. Use one absolute
/// scale across cycles, never a bonus chosen after seeing the previous score.
fn silhouette_score(iou: f32, contour: f32, frontal_symmetry: Option<f32>) -> f32 {
    const CONTOUR_WEIGHT: f32 = 0.001;
    const MAX_SYMMETRY_PENALTY: f32 = 0.05;
    let shape = iou + CONTOUR_WEIGHT * (contour - iou);
    let penalty = frontal_symmetry.map_or(0.0, |s| MAX_SYMMETRY_PENALTY * (1.0 - s));
    shape * (1.0 - penalty)
}

/// Bidirectional contour distance penalizes both surplus mass and missing
/// material. The frontal mirror term does not apply to a profile or top view.
pub fn score_against_target(
    current: &Silhouette,
    target: &Silhouette,
    view: ViewportAngle,
) -> SilhouetteScore {
    const MIRROR_TOLERANCE_PX: u16 = 2;
    let (mut intersection, mut union, mut foreground, mut unmatched) = (0u32, 0u32, 0u32, 0u32);
    let a = contour_distances(&current.mask);
    let b = contour_distances(&target.mask);
    let (mut weighted, mut total_weight) = (0.0, 0.0);
    let front = view == ViewportAngle::Front;
    for i in 0..GRID * GRID {
        let (actual, wanted) = (current.mask[i], target.mask[i]);
        intersection += u32::from(actual && wanted);
        union += u32::from(actual || wanted);
        let (x, y) = (i % GRID, i / GRID);
        if front && actual {
            // The distance map is already available. Ignore a mirrored pixel
            // just outside the contour after centroid and scale quantization.
            let mirror = y * GRID + (GRID - 1 - x);
            foreground += 1;
            unmatched += u32::from(!current.mask[mirror] && a[mirror] > MIRROR_TOLERANCE_PX);
        }
        if a[i] == 0 || b[i] == 0 {
            // Above the temples, cheek line, then jaw/chin.
            let weight = if y >= GRID * 2 / 3 {
                2.0
            } else if y >= GRID / 2 {
                1.5
            } else {
                1.0
            };
            weighted += f32::from(a[i] + b[i]) * weight;
            total_weight += weight * (u8::from(a[i] == 0) + u8::from(b[i] == 0)) as f32;
        }
    }
    let iou = intersection as f32 / union.max(1) as f32;
    let mean_distance = weighted / total_weight.max(1.0);
    let contour = 1.0 / (1.0 + mean_distance / (GRID as f32 * 0.1));
    // The reflection has the same area. Each unmatched pixel reduces the
    // intersection and increases the union by one.
    let symmetry = (foreground - unmatched) as f32 / (foreground + unmatched).max(1) as f32;
    let score = silhouette_score(iou, contour, front.then_some(symmetry));
    SilhouetteScore {
        score,
        iou,
        contour,
        symmetry,
    }
}

#[cfg(test)]
mod tests {
    use super::super::eyes::{judge_stroke_frames, judge_target_delta, StrokeDelta, StrokeVerdict};
    use super::*;
    use image::Rgb;

    #[test]
    fn adversarial_v395_test_2_chin_iou_gain_survives_raster_noise() {
        // A short central pull moves the lower contour and its shaded band.
        // Measure the actual viewport ROI, not an invented pixel delta.
        let chin = |extension: i32| {
            RgbImage::from_fn(240, 240, |x, y| {
                let dx = (x as i32 - 120).abs();
                let dy = y as i32 - 104;
                let pull = if dy > 0 {
                    extension * (29 - dx).max(0) / 29
                } else {
                    0
                };
                let inside = (dx * 53).pow(2) + ((dy - pull) * 59).pow(2) <= (59_i32 * 53).pow(2);
                let shade = if !inside {
                    42
                } else if dy + extension > 26 && dx < 29 {
                    155
                } else {
                    192
                };
                Rgb([shade; 3])
            })
        };
        let goal = "cabeza y mandíbula anime";
        let view = ViewportAngle::Front;
        let target = Silhouette::canonical(goal, view);
        let measure = |frame: &RgbImage| {
            let mask = Silhouette::from_viewport(frame).expect("visible chin");
            score_against_target(&mask, &target, view)
        };
        let (base, pulled) = (chin(0), chin(2));
        let (before, after) = (measure(&base), measure(&pulled));
        assert!((after.iou - before.iou - 0.0039).abs() < 0.00005);
        assert_eq!((before.symmetry, after.symmetry), (1.0, 1.0));
        assert!(after.score > before.score);
        assert!(matches!(
            judge_stroke_frames(&base, &pulled, goal, 0.0, None),
            StrokeVerdict::Accepted { score_delta, .. } if score_delta > 0.0
        ));
        for roi_delta_px in [0.0, f32::NAN, f32::INFINITY] {
            let delta = StrokeDelta {
                roi_delta_px,
                ..StrokeDelta::default()
            };
            assert!(matches!(
                judge_target_delta(0.0, delta, Some(before), Some(after)),
                StrokeVerdict::NoEvidence {
                    credited_score: 0.0,
                    ..
                }
            ));
        }

        // Replay the reported IoUs with a contour regression large enough to
        // turn the old 60/30/10 score negative, then check the theoretical limit.
        for symmetry in [None, Some(1.0), Some(0.8)] {
            assert!(
                silhouette_score(0.8053, 0.7915, symmetry)
                    > silhouette_score(0.8014, 0.8000, symmetry)
            );
            assert!(
                silhouette_score(0.802, 0.0, symmetry) > silhouette_score(0.800, 1.0, symmetry)
            );
        }
    }

    #[test]
    fn v395_mirror_tolerates_two_pixels_only_in_front() {
        let profile = ViewportAngle::Profile;
        let front = ViewportAngle::Front;
        let target = Silhouette::canonical("cabeza", front);
        let shifted = |offset: usize| {
            let mut current = target.clone();
            for y in GRID / 2..GRID * 2 / 3 {
                let left = (0..GRID).find(|&x| current.contains(x, y)).expect("cheek");
                current.mask[y * GRID + left..y * GRID + left + offset].fill(false);
            }
            current
        };
        assert_eq!(
            score_against_target(&shifted(2), &target, front).symmetry,
            1.0
        );
        let asymmetric = shifted(8);
        let frontal = score_against_target(&asymmetric, &target, front);
        let side = score_against_target(&asymmetric, &target, profile);
        assert!(frontal.symmetry < 1.0);
        assert!(frontal.score < side.score && frontal.score >= side.score * 0.95);
        assert_eq!(side.symmetry, 0.0);
    }

    /// Independent fixtures: keep the dome fixed and change only the lower
    /// half of a round mask, extending the tip while reducing the cheeks.
    fn head_fixture(chin: bool) -> RgbImage {
        RgbImage::from_fn(220, 220, |x, y| {
            let dx = (x as f32 - 110.0).abs() / 68.0;
            let dy = (y as f32 - 92.0) / 68.0;
            let inside = if chin && dy > 0.0 {
                dy <= 1.45 && dx <= (1.0 - (dy / 1.45).powf(1.55)).powf(0.90)
            } else {
                dx * dx + dy * dy <= 1.0
            };
            Rgb([if inside { 192 } else { 42 }; 3])
        })
    }

    #[test]
    fn adversarial_v394_test_1_anime_jaw_improves_over_sphere() {
        let view = ViewportAngle::Front;
        let target = Silhouette::canonical("cabeza y mandíbula anime", view);
        let sphere = Silhouette::from_viewport(&head_fixture(false)).expect("circle");
        let head = Silhouette::from_viewport(&head_fixture(true)).expect("tapered jaw");
        let before = score_against_target(&sphere, &target, view);
        let after = score_against_target(&head, &target, view);
        assert!(after.score > before.score + 0.05, "{before:?} -> {after:?}");
        assert!(after.iou > before.iou && after.contour > before.contour);
        assert_eq!(score_against_target(&target, &target, view).iou, 1.0);
    }

    #[test]
    fn v394_reference_jpeg_segments_a_solid_background() -> Result<(), Box<dyn std::error::Error>> {
        let root = std::env::temp_dir().join(format!(
            "doto_reference_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&root)?;
        let path = root.join("perfil de prueba.jpg");
        let original = head_fixture(true);
        original.save(&path)?;
        let decoded = Silhouette::from_reference(&path);
        std::fs::remove_file(&path)?;
        std::fs::remove_dir(&root)?;
        let mesh = Silhouette::from_viewport(&original).ok_or("missing fixture")?;
        let score = score_against_target(&mesh, &decoded?, ViewportAngle::Profile);
        assert!(score.iou > 0.98, "round-trip JPEG {score:?}");
        Ok(())
    }
}
