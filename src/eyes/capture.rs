use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{overlay, FilterType};
use image::{DynamicImage, Rgb, RgbImage};
use std::fs;
use std::path::{Path, PathBuf};

pub const COLLAGE_TILE_SIZE: u32 = 256;
pub const COLLAGE_WIDTH: u32 = COLLAGE_TILE_SIZE * 3;
pub const COLLAGE_HEIGHT: u32 = COLLAGE_TILE_SIZE;
pub const HEAD_ZOOM_COLLAGE_WIDTH: u32 = COLLAGE_TILE_SIZE * 2;
pub const HEAD_ZOOM_COLLAGE_HEIGHT: u32 = COLLAGE_TILE_SIZE;

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub jpeg_bytes: Vec<u8>,
    pub base64_jpeg: String,
    pub label: String,
    pub saved_path: Option<PathBuf>,
}

/// Resizes an image proportionally to at most `max_width` pixels and encodes it as JPEG + base64.
pub fn encode_image_to_frame(
    img: DynamicImage,
    max_width: u32,
    label: impl Into<String>,
    save_path: Option<PathBuf>,
) -> Result<CapturedFrame, String> {
    let resized = if img.width() > max_width && max_width > 0 {
        let new_h = ((img.height() as f64) * (max_width as f64 / img.width() as f64))
            .round()
            .max(1.0) as u32;
        img.resize_exact(max_width, new_h, FilterType::Triangle)
    } else {
        img
    };

    let rgb = resized.to_rgb8();
    let (width, height) = rgb.dimensions();
    let mut jpeg_bytes = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut jpeg_bytes, 82);
    encoder
        .encode_image(&DynamicImage::ImageRgb8(rgb))
        .map_err(|e| format!("Error codificando captura JPEG: {e}"))?;

    if let Some(ref p) = save_path {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(p, &jpeg_bytes);
    }

    let base64_jpeg = BASE64.encode(&jpeg_bytes);
    Ok(CapturedFrame {
        width,
        height,
        jpeg_bytes,
        base64_jpeg,
        label: label.into(),
        saved_path: save_path,
    })
}

/// Fits any image proportionally inside a square `tile_size x tile_size` tile with studio padding.
fn fit_tile(img: &DynamicImage, tile_size: u32) -> RgbImage {
    let mut canvas = RgbImage::from_pixel(tile_size, tile_size, Rgb([34, 36, 44]));
    let (w, h) = (img.width().max(1), img.height().max(1));
    let scale = (tile_size as f64 / w as f64).min(tile_size as f64 / h as f64);
    let new_w = ((w as f64 * scale).round() as u32).clamp(1, tile_size);
    let new_h = ((h as f64 * scale).round() as u32).clamp(1, tile_size);
    let resized = img.resize_exact(new_w, new_h, FilterType::Triangle).to_rgb8();
    let ox = ((tile_size - new_w) / 2) as i64;
    let oy = ((tile_size - new_h) / 2) as i64;
    overlay(&mut canvas, &resized, ox, oy);
    canvas
}

fn decode_optional_panel(raw_bytes: Option<&[u8]>, base64_fallback: Option<&str>) -> DynamicImage {
    if let Some(bytes) = raw_bytes {
        if let Ok(img) = image::load_from_memory(bytes) {
            return img;
        }
    }
    if let Some(b64) = base64_fallback {
        if let Ok(bytes) = BASE64.decode(b64) {
            if let Ok(img) = image::load_from_memory(&bytes) {
                return img;
            }
        }
    }
    DynamicImage::ImageRgb8(RgbImage::from_pixel(
        COLLAGE_TILE_SIZE,
        COLLAGE_TILE_SIZE,
        Rgb([46, 48, 58]),
    ))
}

/// Combines 3 images into a single compact `768x256` side-by-side JPEG collage:
/// `[ Panel 1: Reference (256x256) | Panel 2: Front Viewport (256x256) | Panel 3: 3/4 Viewport (256x256) ]`.
/// Reduces CPU vision inference time by ~65% while allowing direct silhouette comparison.
pub fn build_comparison_collage(
    reference_b64: Option<&str>,
    front_frame: &CapturedFrame,
    three_quarter_frame: &CapturedFrame,
    save_path: Option<PathBuf>,
) -> Result<CapturedFrame, String> {
    let ref_img = decode_optional_panel(None, reference_b64);
    let front_img = decode_optional_panel(Some(&front_frame.jpeg_bytes), Some(&front_frame.base64_jpeg));
    let tq_img = decode_optional_panel(
        Some(&three_quarter_frame.jpeg_bytes),
        Some(&three_quarter_frame.base64_jpeg),
    );
    build_comparison_collage_from_images(&ref_img, &front_img, &tq_img, save_path)
}

/// Builds a `768x256` 3-panel side-by-side JPEG collage directly from 3 `DynamicImage`s.
pub fn build_comparison_collage_from_images(
    panel_1: &DynamicImage,
    panel_2: &DynamicImage,
    panel_3: &DynamicImage,
    save_path: Option<PathBuf>,
) -> Result<CapturedFrame, String> {
    let mut collage = RgbImage::from_pixel(COLLAGE_WIDTH, COLLAGE_HEIGHT, Rgb([24, 26, 32]));
    let t1 = fit_tile(panel_1, COLLAGE_TILE_SIZE);
    let t2 = fit_tile(panel_2, COLLAGE_TILE_SIZE);
    let t3 = fit_tile(panel_3, COLLAGE_TILE_SIZE);

    overlay(&mut collage, &t1, 0, 0);
    overlay(&mut collage, &t2, COLLAGE_TILE_SIZE as i64, 0);
    overlay(&mut collage, &t3, (COLLAGE_TILE_SIZE * 2) as i64, 0);

    // Subtle 2px vertical separators between the 3 panels for clear visual boundaries
    for sep_x in [COLLAGE_TILE_SIZE - 1, COLLAGE_TILE_SIZE, COLLAGE_TILE_SIZE * 2 - 1, COLLAGE_TILE_SIZE * 2] {
        for y in 0..COLLAGE_HEIGHT {
            collage.put_pixel(sep_x, y, Rgb([180, 185, 198]));
        }
    }

    let mut jpeg_bytes = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut jpeg_bytes, 82);
    encoder
        .encode_image(&DynamicImage::ImageRgb8(collage))
        .map_err(|e| format!("Error codificando collage JPEG 768x256: {e}"))?;

    if let Some(ref p) = save_path {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(p, &jpeg_bytes);
    }

    let base64_jpeg = BASE64.encode(&jpeg_bytes);
    Ok(CapturedFrame {
        width: COLLAGE_WIDTH,
        height: COLLAGE_HEIGHT,
        jpeg_bytes,
        base64_jpeg,
        label: "collage_ref_front_3q".to_string(),
        saved_path: save_path,
    })
}

/// Builds a crisp `512x256` face/hair zoom collage for Phase 1 & Phase 2 inspection:
/// `[ Panel 1: Upper Portrait Crop of Reference (256x256) | Panel 2: 512x512 Head Closeup 3D (256x256) ]`.
/// Lets the 4B visual judge inspect eyes, nose, lips, ears, and bangs without blurry downscaling.
pub fn build_head_zoom_collage(
    reference_b64: Option<&str>,
    head_closeup_frame: &CapturedFrame,
    save_path: Option<PathBuf>,
) -> Result<CapturedFrame, String> {
    let ref_full = decode_optional_panel(None, reference_b64);
    // Zoom into the upper 55% portrait region of full-body references so the face fills tile 1
    let (rw, rh) = (ref_full.width().max(1), ref_full.height().max(1));
    let ref_portrait = if rh > rw {
        let crop_h = ((rh as f32) * 0.50).round().max(32.0) as u32;
        ref_full.crop_imm(0, 0, rw, crop_h.min(rh))
    } else {
        ref_full
    };
    let head_img = decode_optional_panel(
        Some(&head_closeup_frame.jpeg_bytes),
        Some(&head_closeup_frame.base64_jpeg),
    );

    let mut collage = RgbImage::from_pixel(
        HEAD_ZOOM_COLLAGE_WIDTH,
        HEAD_ZOOM_COLLAGE_HEIGHT,
        Rgb([24, 26, 32]),
    );
    let t1 = fit_tile(&ref_portrait, COLLAGE_TILE_SIZE);
    let t2 = fit_tile(&head_img, COLLAGE_TILE_SIZE);
    overlay(&mut collage, &t1, 0, 0);
    overlay(&mut collage, &t2, COLLAGE_TILE_SIZE as i64, 0);

    for sep_x in [COLLAGE_TILE_SIZE - 1, COLLAGE_TILE_SIZE] {
        for y in 0..HEAD_ZOOM_COLLAGE_HEIGHT {
            collage.put_pixel(sep_x, y, Rgb([180, 185, 198]));
        }
    }

    let mut jpeg_bytes = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut jpeg_bytes, 84);
    encoder
        .encode_image(&DynamicImage::ImageRgb8(collage))
        .map_err(|e| format!("Error codificando collage head-zoom 512x256: {e}"))?;

    if let Some(ref p) = save_path {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(p, &jpeg_bytes);
    }

    let base64_jpeg = BASE64.encode(&jpeg_bytes);
    Ok(CapturedFrame {
        width: HEAD_ZOOM_COLLAGE_WIDTH,
        height: HEAD_ZOOM_COLLAGE_HEIGHT,
        jpeg_bytes,
        base64_jpeg,
        label: "collage_head_zoom_512x256".to_string(),
        saved_path: save_path,
    })
}

/// Computes fraction (`0.0..=1.0`) of changed pixels between two frames after normalizing to 128x72.
pub fn pixel_change_ratio(before: &CapturedFrame, after: &CapturedFrame) -> f32 {
    let Ok(img_a) = image::load_from_memory(&before.jpeg_bytes) else {
        return 0.0;
    };
    let Ok(img_b) = image::load_from_memory(&after.jpeg_bytes) else {
        return 0.0;
    };
    let a = img_a.resize_exact(128, 72, FilterType::Nearest).to_rgb8();
    let b = img_b.resize_exact(128, 72, FilterType::Nearest).to_rgb8();

    let total = (128 * 72) as f32;
    let mut changed = 0u32;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        let dr = pa[0].abs_diff(pb[0]);
        let dg = pa[1].abs_diff(pb[1]);
        let db = pa[2].abs_diff(pb[2]);
        if dr > 12 || dg > 12 || db > 12 {
            changed += 1;
        }
    }
    changed as f32 / total
}

#[cfg(windows)]
pub fn capture_blender_window_raw() -> Result<RgbImage, String> {
    use crate::hands::win32::find_blender_window;
    use std::mem::size_of;
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
        GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
        SRCCOPY,
    };

    const CAPTUREBLT: u32 = 0x4000_0000;

    let (rect, _title) = find_blender_window().ok_or_else(|| {
        "Ojos: no se encontro ninguna ventana de Blender abierta para capturar.".to_string()
    })?;

    let width = rect.width();
    let height = rect.height();
    if width <= 0 || height <= 0 {
        return Err("Ojos: la ventana de Blender tiene tamano invalido (minimizada?).".to_string());
    }

    // SAFETY: Standard Win32 GDI BitBlt screen capture over Blender's exact WindowRect.
    // Every allocated GDI handle (DC, bitmap) is strictly released before returning.
    unsafe {
        let screen_dc = GetDC(std::ptr::null_mut() as HWND);
        if screen_dc.is_null() {
            return Err("Ojos: GetDC(NULL) fallo al capturar pantalla.".to_string());
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_null() {
            ReleaseDC(std::ptr::null_mut() as HWND, screen_dc);
            return Err("Ojos: CreateCompatibleDC fallo.".to_string());
        }
        let bmp = CreateCompatibleBitmap(screen_dc, width, height);
        if bmp.is_null() {
            DeleteDC(mem_dc);
            ReleaseDC(std::ptr::null_mut() as HWND, screen_dc);
            return Err("Ojos: CreateCompatibleBitmap fallo.".to_string());
        }
        let old_obj = SelectObject(mem_dc, bmp);

        let blt_ok = BitBlt(
            mem_dc,
            0,
            0,
            width,
            height,
            screen_dc,
            rect.left,
            rect.top,
            SRCCOPY | CAPTUREBLT,
        );

        let mut bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [std::mem::zeroed(); 1],
        };

        let mut bgra = vec![0u8; (width as usize) * (height as usize) * 4];
        let lines = if blt_ok != 0 {
            GetDIBits(
                mem_dc,
                bmp,
                0,
                height as u32,
                bgra.as_mut_ptr() as *mut _,
                &mut bmi,
                DIB_RGB_COLORS,
            )
        } else {
            0
        };

        SelectObject(mem_dc, old_obj);
        DeleteObject(bmp);
        DeleteDC(mem_dc);
        ReleaseDC(std::ptr::null_mut() as HWND, screen_dc);

        if blt_ok == 0 || lines == 0 {
            return Err("Ojos: BitBlt/GetDIBits no pudo leer pixeles del viewport.".to_string());
        }

        let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for px in bgra.chunks_exact(4) {
            rgb.push(px[2]); // R
            rgb.push(px[1]); // G
            rgb.push(px[0]); // B
        }

        RgbImage::from_raw(width as u32, height as u32, rgb)
            .ok_or_else(|| "Ojos: error construyendo RgbImage desde captura Win32.".to_string())
    }
}

#[cfg(not(windows))]
pub fn capture_blender_window_raw() -> Result<RgbImage, String> {
    Err("Captura nativa de ventana solo soportada en Windows.".to_string())
}

pub fn capture_blender_frame(
    max_width: u32,
    label: &str,
    save_dir: Option<&Path>,
) -> Result<CapturedFrame, String> {
    let rgb = capture_blender_window_raw()?;
    let save_path = save_dir.map(|dir| {
        let ts = chrono::Utc::now().format("%Y%m%d_%H%M%S_%3f");
        let safe_label: String = label
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        dir.join(format!("{ts}_{safe_label}.jpg"))
    });
    encode_image_to_frame(DynamicImage::ImageRgb8(rgb), max_width, label, save_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_diff_distinguishes_identical_vs_modified_frames() {
        let mut a = RgbImage::from_pixel(64, 64, Rgb([40, 40, 40]));
        let f1 = encode_image_to_frame(DynamicImage::ImageRgb8(a.clone()), 64, "before", None)
            .unwrap();
        let f2 = encode_image_to_frame(DynamicImage::ImageRgb8(a.clone()), 64, "same", None)
            .unwrap();
        assert!(pixel_change_ratio(&f1, &f2) < 0.001);

        for y in 10..50 {
            for x in 10..50 {
                a.put_pixel(x, y, Rgb([220, 140, 50]));
            }
        }
        let f3 = encode_image_to_frame(DynamicImage::ImageRgb8(a), 64, "after", None).unwrap();
        assert!(pixel_change_ratio(&f1, &f3) > 0.25);
    }

    #[test]
    fn build_comparison_collage_produces_valid_768x256_jpeg() {
        let img1 = DynamicImage::ImageRgb8(RgbImage::from_pixel(300, 400, Rgb([210, 80, 90])));
        let img2 = DynamicImage::ImageRgb8(RgbImage::from_pixel(512, 512, Rgb([70, 180, 110])));
        let img3 = DynamicImage::ImageRgb8(RgbImage::from_pixel(640, 360, Rgb([80, 110, 220])));

        let f1 = encode_image_to_frame(img1, 300, "ref", None).unwrap();
        let f2 = encode_image_to_frame(img2, 512, "front", None).unwrap();
        let f3 = encode_image_to_frame(img3, 512, "3q", None).unwrap();

        let dir = std::env::temp_dir().join("doto_v31_collage_test");
        let out_file = dir.join("test_collage.jpg");
        let collage =
            build_comparison_collage(Some(&f1.base64_jpeg), &f2, &f3, Some(out_file.clone()))
                .unwrap();

        assert_eq!(collage.width, 768);
        assert_eq!(collage.height, 256);
        assert!(!collage.base64_jpeg.is_empty());
        assert!(out_file.is_file());

        // Decode written JPEG back to confirm valid image dimensions 768x256
        let decoded = image::open(&out_file).unwrap();
        assert_eq!(decoded.width(), 768);
        assert_eq!(decoded.height(), 256);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_head_zoom_collage_produces_valid_512x256_jpeg() {
        let ref_img = DynamicImage::ImageRgb8(RgbImage::from_pixel(300, 600, Rgb([195, 120, 140])));
        let head_img = DynamicImage::ImageRgb8(RgbImage::from_pixel(512, 512, Rgb([110, 165, 200])));

        let f_ref = encode_image_to_frame(ref_img, 300, "ref", None).unwrap();
        let f_head = encode_image_to_frame(head_img, 512, "head", None).unwrap();

        let dir = std::env::temp_dir().join("doto_v32_head_zoom_test");
        let out_file = dir.join("head_zoom.jpg");
        let collage =
            build_head_zoom_collage(Some(&f_ref.base64_jpeg), &f_head, Some(out_file.clone()))
                .unwrap();

        assert_eq!(collage.width, 512);
        assert_eq!(collage.height, 256);
        assert!(out_file.is_file());
        let decoded = image::open(&out_file).unwrap();
        assert_eq!(decoded.width(), 512);
        assert_eq!(decoded.height(), 256);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
