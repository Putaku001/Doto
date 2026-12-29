//! Read Blender's symmetry control from the Sculpt tool header. The button
//! may already be enabled, hidden by narrower windows or absent altogether.
//! Only a uniquely located inactive control is eligible for one click.

use super::{
    ui_navigator::TITLE_GUARD_PX, MotorAdapter3D, MotorBackend, MotorError, MotorHands,
    MotorPracticeConfig, ScreenRect, ViewportCapturer, WindowCage,
};
use image::RgbImage;

#[derive(Clone, Copy)]
struct Glyph {
    axis: char,
    x: i32,
    y: i32,
    height: i32,
}

// Classify connected light glyphs by their top, waist and foot. This avoids
// treating the coloured viewport axes (or any other blue control) as X.
fn axis_glyphs(image: &RgbImage) -> Vec<Glyph> {
    let (w, h) = image.dimensions();
    let ink = |x, y| image.get_pixel(x, y).0.iter().all(|v| *v >= 144);
    let mut seen = vec![false; w as usize * h as usize];
    let mut queue = Vec::new();
    let mut glyphs = Vec::new();
    for (sx, sy, _) in image.enumerate_pixels() {
        let seed = sy as usize * w as usize + sx as usize;
        if seen[seed] || !ink(sx, sy) {
            continue;
        }
        seen[seed] = true;
        queue.push((sx, sy));
        let (mut left, mut right, mut bottom) = (sx, sx, sy);
        while let Some((x, y)) = queue.pop() {
            left = left.min(x);
            right = right.max(x);
            bottom = bottom.max(y);
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let i = ny as usize * w as usize + nx as usize;
                    if !seen[i] && ink(nx, ny) {
                        seen[i] = true;
                        queue.push((nx, ny));
                    }
                }
            }
        }

        let (width, height) = (right - left + 1, bottom - sy + 1);
        if !(7..=40).contains(&height) || width < height / 2 || width > height + 1 {
            continue;
        }
        let row = |y| {
            (left..=right)
                .filter(|&x| ink(x, y))
                .fold(0u8, |bits, x| bits | (1 << ((x - left) * 3 / width)))
        };
        let cy = u32::midpoint(sy, bottom);
        // At fractional UI scales antialiasing can lose half an end cap or
        // shift the narrowest part of the letter by one scanline.
        if !(cy - 1..=cy + 1).any(|y| row(y) == 0b010) {
            continue;
        }
        let axis = match (row(sy) | row(sy + 1), row(bottom) | row(bottom - 1)) {
            (0b101, 0b101) => 'X',
            (0b101, 0b010) => 'Y',
            (0b111, 0b111) => 'Z',
            _ => continue,
        };
        glyphs.push(Glyph {
            axis,
            x: u32::midpoint(left, right) as i32,
            y: cy as i32,
            height: height as i32,
        });
    }
    glyphs
}

// Blender lays out the butterfly mirror icon and three equally spaced
// buttons. Check the icon's dashed vertical divider just left of X.
fn mirror_divider(image: &RgbImage, x: Glyph, pitch: i32) -> bool {
    let radius = pitch * 2 / 5;
    if x.x < 2 * pitch || x.y < radius || x.y + radius >= image.height() as i32 {
        return false;
    }
    // The dashed divider can be only one antialiased pixel wide.
    let threshold = if x.height < 11 { 108 } else { 144 };
    (x.x - pitch * 5 / 4..=x.x - pitch * 9 / 10).any(|col| {
        let ink = (x.y - radius..=x.y + radius)
            .filter(|&y| {
                image
                    .get_pixel(col as u32, y as u32)
                    .0
                    .iter()
                    .all(|v| *v >= threshold)
            })
            .count();
        ink as i32 >= radius
    })
}

// Ignore the white letter itself. Sample both margins above and below the
// glyph. An unsupported theme or mixed state must never provoke a toggle.
fn button_state(image: &RgbImage, x: Glyph, pitch: i32) -> Option<bool> {
    let inset = pitch / 3;
    let mut blue = 0;
    let mut gray = 0;
    let mut total = 0;
    for row in [x.y - inset, x.y + inset] {
        for col in x.x - inset..=x.x + inset {
            let [r, g, b] = image.get_pixel_checked(col as u32, row as u32)?.0;
            if b > 130 && b.saturating_sub(g) >= 30 && g.saturating_sub(r) >= 15 {
                blue += 1;
            } else if (48..=140).contains(&g) && r.abs_diff(g) <= 10 && g.abs_diff(b) <= 10 {
                gray += 1;
            }
            total += 1;
        }
    }
    if blue * 4 >= total * 3 {
        Some(true)
    } else if gray * 4 >= total * 3 && blue == 0 {
        Some(false)
    } else {
        None
    }
}

fn symmetry_button(image: &RgbImage) -> Option<((i32, i32), bool)> {
    let glyphs = axis_glyphs(image);
    let mut found = None;
    for &x in glyphs.iter().filter(|g| g.axis == 'X') {
        let aligned = |g: &Glyph| g.y.abs_diff(x.y) <= 1 && g.height.abs_diff(x.height) <= 2;
        for y in glyphs.iter().filter(|g| g.axis == 'Y' && aligned(g)) {
            let pitch = y.x - x.x;
            if !(x.height * 17 / 10..=x.height * 26 / 10).contains(&pitch)
                || !glyphs
                    .iter()
                    .any(|z| z.axis == 'Z' && aligned(z) && (z.x - y.x).abs_diff(pitch) <= 2)
                || !mirror_divider(image, x, pitch)
            {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(((x.x, x.y), button_state(image, x, pitch)?));
        }
    }
    found
}

impl<B: MotorBackend + ?Sized, C: ViewportCapturer + ?Sized> MotorAdapter3D<'_, B, C> {
    pub(super) fn ensure_symmetry_x(
        &self,
        cage: &WindowCage,
        hands: &MotorHands<'_, B>,
        cfg: &MotorPracticeConfig,
    ) -> Result<bool, MotorError> {
        let app = cage.full_app_rect;
        let header = ScreenRect {
            left: app.left + app.width() / 3,
            right: app.right - app.width() / 10,
            top: app.top + TITLE_GUARD_PX.max(app.height() / 25),
            bottom: cage
                .viewport_rect
                .top
                .min(app.top + app.height() * 14 / 100),
        };
        if header.height() < 16 || header.width() < 64 {
            return Ok(false);
        }
        let observe = || -> Result<_, MotorError> {
            self.verify_ui_geometry(cage, cfg)?;
            hands.verify_center(cage)?;
            let frame = self.capturer.capture_app_subrect(cage, header)?;
            let button = frame
                .as_ref()
                .filter(|f| f.dimensions() == (header.width() as u32, header.height() as u32))
                .and_then(symmetry_button);
            self.verify_ui_geometry(cage, cfg)?;
            hands.verify_center(cage)?;
            Ok(button)
        };
        let Some(((x, y), active)) = observe()? else {
            return Ok(false);
        };
        let target = (header.left + x, header.top + y);
        if !header.contains(target.0, target.1)
            || (target.1 - app.top < 72 && app.right - target.0 <= 160)
        {
            return Ok(false);
        }
        if active {
            return Ok(active);
        }
        // This input path checks focus, physical modifiers and the cursor
        // at press time and releases LMB even when the kill switch fires.
        hands.navigate_control(cage, target, None)?;
        hands.settle_viewport(cage, 120)?;
        // The active text can gain one antialiased pixel on either edge.
        Ok(
            matches!(observe()?, Some(((px,py), true)) if px.abs_diff(x) <= 1 && py.abs_diff(y) <= 1),
        )
    }
}
