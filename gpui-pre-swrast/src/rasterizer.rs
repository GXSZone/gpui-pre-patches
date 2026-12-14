//! Pure 2D software rasterizer for GPUI [`Scene`] primitives.
//!
//! Produces premultiplied ARGB8888 (`0xAA_RR_GG_BB`, little-endian `[B, G, R, A]`) pixels matching
//! Wayland `wl_shm::Format::Argb8888` / `Xrgb8888`, X11 32-bpp TrueColor ZPixmap, and Apple
//! `IOSurface` `kCVPixelFormatType_32BGRA` layouts.

use std::f32::consts::PI;

use gpui::{
    AtlasTile, Background, BorderStyle, Bounds, Corners, DevicePixels, Hsla, LinearColorStop,
    MonochromeSprite, PaintedPath, PathCurve, PathPaint, PathTile, Point, PolychromeSprite,
    PrimitiveBatch, Quad, ScaledPixels, Scene, Shadow, Size, SubpixelSprite, TransformationMatrix,
    Underline, get_gamma_correction_ratios,
};

use crate::atlas::{CpuAtlas, CpuAtlasBackend, CpuTileData};

const GRAYSCALE_FACTORS: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// ABI-matched mirror of `gpui::Background` (`#[repr(C)]`), used only when `Background::as_solid`
/// returns `None` (linear gradients, slash patterns, and checkerboards).
#[derive(Clone, Copy)]
#[repr(C)]
struct RawBackground {
    tag: u32,
    color_space: u32,
    solid: Hsla,
    gradient_angle_or_pattern_height: f32,
    colors: [LinearColorStop; 2],
    pad: u32,
}

const _: () = {
    assert!(std::mem::size_of::<RawBackground>() == std::mem::size_of::<Background>());
    assert!(std::mem::align_of::<RawBackground>() == std::mem::align_of::<Background>());
};

#[inline]
fn decode_background(bg: &Background) -> RawBackground {
    if let Some(solid) = bg.as_solid() {
        return RawBackground {
            tag: 0,
            color_space: 0,
            solid,
            gradient_angle_or_pattern_height: 0.0,
            colors: [LinearColorStop::default(), LinearColorStop::default()],
            pad: 0,
        };
    }
    // SAFETY: `RawBackground` and `gpui::Background` share the exact `#[repr(C)]` layout
    // verified by the compile-time size/alignment assertions above and GPU instance buffer ABI.
    unsafe { std::ptr::read((bg as *const Background).cast::<RawBackground>()) }
}

#[derive(Clone, Copy)]
struct FontGammaConfig {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl FontGammaConfig {
    fn from_env() -> Self {
        let gamma = std::env::var("ZED_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(1.8)
            .clamp(1.0, 2.2);
        let grayscale_enhanced_contrast = std::env::var("ZED_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(1.0)
            .max(0.0);
        let subpixel_enhanced_contrast = std::env::var("ZED_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.5)
            .max(0.0);
        Self {
            gamma_ratios: get_gamma_correction_ratios(gamma),
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

/// Reusable scratch allocations and font gamma parameters across frames.
pub struct SceneRasterizer {
    gamma: FontGammaConfig,
    apply_font_gamma: bool,
    is_bgr_subpixel: bool,
    path_paints: Vec<PathPaint>,
    path_curves: Vec<PathCurve>,
    path_tiles: Vec<PathTile>,
}

impl Default for SceneRasterizer {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneRasterizer {
    pub fn new() -> Self {
        Self {
            gamma: FontGammaConfig::from_env(),
            apply_font_gamma: true,
            is_bgr_subpixel: false,
            path_paints: Vec::new(),
            path_curves: Vec::new(),
            path_tiles: Vec::new(),
        }
    }

    /// Controls whether monochrome text sprites apply gamma/contrast LUT curves.
    ///
    /// Linux FreeType/swash glyphs need `true` to match `shaders.wgsl`; Apple CoreText glyphs
    /// already bake luminance dilation into the mask and match `shaders.metal` with `false`.
    #[inline]
    pub fn set_apply_font_gamma(&mut self, enabled: bool) {
        self.apply_font_gamma = enabled;
    }

    #[inline]
    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr_subpixel = is_bgr;
    }

    /// Rasterizes `scene` into tightly packed `target` (`width * height` premultiplied `0xAARRGGBB`
    /// pixels).
    pub fn draw_scene(
        &mut self,
        scene: &Scene,
        atlas: &CpuAtlas,
        target: &mut [u32],
        size: Size<DevicePixels>,
        transparent: bool,
    ) {
        let width = size.width.0.max(0) as usize;
        self.draw_scene_strided(scene, atlas, target, size, width, transparent);
    }

    /// Rasterizes `scene` into `target` with an explicit row stride in `u32` pixels
    /// (`stride_pixels >= width`), preserving any trailing row alignment padding (e.g., Apple
    /// `IOSurface` 16/64-byte aligned rows).
    pub fn draw_scene_strided(
        &mut self,
        scene: &Scene,
        atlas: &CpuAtlas,
        target: &mut [u32],
        size: Size<DevicePixels>,
        stride_pixels: usize,
        transparent: bool,
    ) {
        let width = size.width.0.max(0) as usize;
        let height = size.height.0.max(0) as usize;
        if width == 0 || height == 0 || stride_pixels < width {
            return;
        }
        let Some(required_len) = height
            .checked_sub(1)
            .and_then(|rows| rows.checked_mul(stride_pixels))
            .and_then(|offset| offset.checked_add(width))
        else {
            return;
        };
        if target.len() < required_len {
            return;
        }
        let fb = &mut target[..required_len];
        let clear_pixel = if transparent {
            0x0000_0000
        } else {
            0xFF00_0000
        };
        if stride_pixels == width {
            fb.fill(clear_pixel);
        } else {
            for y in 0..height {
                let row_start = y * stride_pixels;
                fb[row_start..row_start + width].fill(clear_pixel);
            }
        }

        self.path_paints.clear();
        self.path_curves.clear();
        self.path_tiles.clear();
        if !scene.paths.is_empty() {
            self.path_paints.reserve(scene.paths.len());
            for path in &scene.paths {
                path.append_to(
                    &mut self.path_paints,
                    &mut self.path_curves,
                    &mut self.path_tiles,
                );
            }
        }

        let atlas_guard = atlas.read_state();
        let atlas_backend = &atlas_guard.backend;
        let viewport = ClipRect {
            x0: 0,
            y0: 0,
            x1: width as i32,
            y1: height as i32,
        };

        let mut canvas = Canvas {
            pixels: fb,
            stride: stride_pixels,
            viewport,
        };

        let mut path_tile_cursor = 0usize;
        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::Shadows(range) => {
                    for shadow in &scene.shadows[range] {
                        draw_shadow(&mut canvas, shadow);
                    }
                }
                PrimitiveBatch::Quads(range) => {
                    for quad in &scene.quads[range] {
                        draw_quad(&mut canvas, quad);
                    }
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    let tile_count: usize =
                        scene.paths[range].iter().map(PaintedPath::tile_count).sum();
                    path_tile_cursor += tile_count;
                    for tile in &self.path_tiles[tiles_start..path_tile_cursor] {
                        if let Some(paint) = self.path_paints.get(tile.paint as usize) {
                            draw_path_tile(&mut canvas, tile, paint, &self.path_curves);
                        }
                    }
                }
                PrimitiveBatch::Underlines(range) => {
                    for underline in &scene.underlines[range] {
                        draw_underline(&mut canvas, underline);
                    }
                }
                PrimitiveBatch::MonochromeSprites { range, .. } => {
                    for sprite in &scene.monochrome_sprites[range] {
                        draw_monochrome_sprite(
                            &mut canvas,
                            sprite,
                            atlas_backend,
                            &self.gamma,
                            self.apply_font_gamma,
                        );
                    }
                }
                PrimitiveBatch::SubpixelSprites { range, .. } => {
                    for sprite in &scene.subpixel_sprites[range] {
                        draw_subpixel_sprite(
                            &mut canvas,
                            sprite,
                            atlas_backend,
                            &self.gamma,
                            self.is_bgr_subpixel,
                        );
                    }
                }
                PrimitiveBatch::PolychromeSprites { range, .. } => {
                    for sprite in &scene.polychrome_sprites[range] {
                        draw_polychrome_sprite(&mut canvas, sprite, atlas_backend);
                    }
                }
                PrimitiveBatch::NativeViews(range) => {
                    // Punch a transparent hole through the layer so native subviews placed beneath
                    // the GPUI view show through identically to Metal's `native_view_fragment`.
                    for native_view in &scene.native_views[range] {
                        if let Some(clip) = ClipRect::from_bounds_intersected(
                            native_view.bounds,
                            native_view.content_mask.bounds,
                            canvas.viewport,
                        ) {
                            for y in clip.y0..clip.y1 {
                                canvas.row_mut(y, clip.x0, clip.x1).fill(0x0000_0000);
                            }
                        }
                    }
                }
                PrimitiveBatch::Surfaces(_) => {}
            }
        }

        if !transparent && scene.native_views.is_empty() {
            if stride_pixels == width {
                for px in canvas.pixels.iter_mut() {
                    *px |= 0xFF00_0000;
                }
            } else {
                for y in 0..height {
                    let row_start = y * stride_pixels;
                    for px in &mut canvas.pixels[row_start..row_start + width] {
                        *px |= 0xFF00_0000;
                    }
                }
            }
        }
    }
}

struct Canvas<'a> {
    pixels: &'a mut [u32],
    stride: usize,
    viewport: ClipRect,
}

impl Canvas<'_> {
    #[inline]
    fn row_mut(&mut self, y: i32, x0: i32, x1: i32) -> &mut [u32] {
        let row_start = (y as usize) * self.stride;
        &mut self.pixels[row_start + (x0 as usize)..row_start + (x1 as usize)]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClipRect {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

impl ClipRect {
    /// Converts floating-point bounds into integer pixel indices using the GPU top-left
    /// half-pixel center coverage rule (`(px + 0.5, py + 0.5)` inside `[min, max)`).
    #[inline]
    fn from_bounds_intersected(
        bounds: Bounds<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
        viewport: ClipRect,
    ) -> Option<Self> {
        let min_x = bounds.origin.x.0.max(mask.origin.x.0);
        let min_y = bounds.origin.y.0.max(mask.origin.y.0);
        let max_x =
            (bounds.origin.x.0 + bounds.size.width.0).min(mask.origin.x.0 + mask.size.width.0);
        let max_y =
            (bounds.origin.y.0 + bounds.size.height.0).min(mask.origin.y.0 + mask.size.height.0);
        if !(min_x < max_x && min_y < max_y) {
            return None;
        }
        Self::from_raw_f32(min_x, min_y, max_x, max_y, viewport)
    }

    #[inline]
    fn from_raw_f32(
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        viewport: ClipRect,
    ) -> Option<Self> {
        if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
            return None;
        }
        let x0 = ((min_x - 0.5).ceil() as i32).max(viewport.x0);
        let y0 = ((min_y - 0.5).ceil() as i32).max(viewport.y0);
        let x1 = ((max_x - 0.5).ceil() as i32).min(viewport.x1);
        let y1 = ((max_y - 0.5).ceil() as i32).min(viewport.y1);
        (x0 < x1 && y0 < y1).then_some(Self { x0, y0, x1, y1 })
    }
}

// --- Color conversion and premultiplied Porter-Duff blending ---

#[inline]
fn div255(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

#[inline]
fn pack_premul_rgba_f32(rgba: [f32; 4], alpha_factor: f32) -> u32 {
    let a = (rgba[3] * alpha_factor).clamp(0.0, 1.0);
    if a <= 0.0 {
        return 0;
    }
    let a_u8 = (a * 255.0 + 0.5) as u32;
    if a_u8 == 0 {
        return 0;
    }
    let r = ((rgba[0].clamp(0.0, 1.0) * a) * 255.0 + 0.5) as u32;
    let g = ((rgba[1].clamp(0.0, 1.0) * a) * 255.0 + 0.5) as u32;
    let b = ((rgba[2].clamp(0.0, 1.0) * a) * 255.0 + 0.5) as u32;
    (a_u8 << 24) | (r.min(a_u8) << 16) | (g.min(a_u8) << 8) | b.min(a_u8)
}

#[inline]
fn blend_premul_pixel(dst: u32, src: u32) -> u32 {
    let sa = src >> 24;
    if sa == 0 {
        return dst;
    }
    if sa == 255 || dst == 0 {
        return src;
    }
    let inv_sa = 255 - sa;
    let rb = (dst & 0x00FF_00FF) * inv_sa + 0x0080_0080;
    let rb = ((rb + ((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let ag = ((dst >> 8) & 0x00FF_00FF) * inv_sa + 0x0080_0080;
    let ag = (ag + ((ag >> 8) & 0x00FF_00FF)) & 0xFF00_FF00;
    src + (rb | ag)
}

#[inline]
fn fill_row_premul(row: &mut [u32], src: u32) {
    let sa = src >> 24;
    if sa == 0 {
        return;
    }
    if sa == 255 {
        row.fill(src);
        return;
    }
    for dst in row.iter_mut() {
        *dst = blend_premul_pixel(*dst, src);
    }
}

#[inline]
fn hsla_to_rgba(hsla: Hsla) -> [f32; 4] {
    let h = hsla.h * 6.0;
    let s = hsla.s;
    let l = hsla.l;
    let a = hsla.a;

    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let m = l - c * 0.5;
    let (mut r, mut g, mut b) = (m, m, m);

    if (0.0..1.0).contains(&h) {
        r += c;
        g += x;
    } else if (1.0..2.0).contains(&h) {
        r += x;
        g += c;
    } else if (2.0..3.0).contains(&h) {
        g += c;
        b += x;
    } else if (3.0..4.0).contains(&h) {
        g += x;
        b += c;
    } else if (4.0..5.0).contains(&h) {
        r += x;
        b += c;
    } else {
        r += c;
        b += x;
    }

    [r, g, b, a]
}

#[inline]
fn srgb_to_linear_c(c: f32) -> f32 {
    if c < 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_c(c: f32) -> f32 {
    if c < 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.max(0.0).powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn linear_to_srgba(c: [f32; 4]) -> [f32; 4] {
    [
        linear_to_srgb_c(c[0]),
        linear_to_srgb_c(c[1]),
        linear_to_srgb_c(c[2]),
        c[3],
    ]
}

#[inline]
fn srgba_to_linear(c: [f32; 4]) -> [f32; 4] {
    [
        srgb_to_linear_c(c[0]),
        srgb_to_linear_c(c[1]),
        srgb_to_linear_c(c[2]),
        c[3],
    ]
}

#[inline]
fn linear_srgb_to_oklab(c: [f32; 4]) -> [f32; 4] {
    let l = 0.412_221_5 * c[0] + 0.536_332_55 * c[1] + 0.051_445_995 * c[2];
    let m = 0.211_903_5 * c[0] + 0.680_699_5 * c[1] + 0.107_396_96 * c[2];
    let s = 0.088_302_46 * c[0] + 0.281_718_85 * c[1] + 0.629_978_7 * c[2];
    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();
    [
        0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_,
        1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
        c[3],
    ]
}

#[inline]
fn oklab_to_linear_srgb(c: [f32; 4]) -> [f32; 4] {
    let l_ = c[0] + 0.396_337_78 * c[1] + 0.215_803_76 * c[2];
    let m_ = c[0] - 0.105_561_346 * c[1] - 0.063_854_17 * c[2];
    let s_ = c[0] - 0.089_484_18 * c[1] - 1.291_485_5 * c[2];
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_4 * s,
        -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
        c[3],
    ]
}

#[inline]
fn over_rgba(below: [f32; 4], above: [f32; 4]) -> [f32; 4] {
    let alpha = above[3] + below[3] * (1.0 - above[3]);
    if alpha == 0.0 {
        return [0.0; 4];
    }
    let inv_above = 1.0 - above[3];
    [
        (above[0] * above[3] + below[0] * below[3] * inv_above) / alpha,
        (above[1] * above[3] + below[1] * below[3] * inv_above) / alpha,
        (above[2] * above[3] + below[2] * below[3] * inv_above) / alpha,
        alpha,
    ]
}

#[derive(Clone, Copy)]
struct PreparedBackground {
    raw: RawBackground,
    color0: [f32; 4],
    color1: [f32; 4],
    gradient_xy: [f32; 2],
    gradient_z: f32,
    center: [f32; 2],
}

impl PreparedBackground {
    fn new(bg: &Background, bounds: Bounds<ScaledPixels>) -> Self {
        let raw = decode_background(bg);
        let mut color0 = hsla_to_rgba(raw.solid);
        let mut color1 = [0.0; 4];
        let mut gradient_xy = [0.0; 2];
        let mut gradient_z = 0.0;
        let center = [
            bounds.origin.x.0 + bounds.size.width.0 * 0.5,
            bounds.origin.y.0 + bounds.size.height.0 * 0.5,
        ];

        if raw.tag == 1 {
            color0 = hsla_to_rgba(raw.colors[0].color);
            color1 = hsla_to_rgba(raw.colors[1].color);
            if raw.color_space == 0 {
                color0 = linear_to_srgba(color0);
                color1 = linear_to_srgba(color1);
            } else if raw.color_space == 1 {
                color0 = linear_srgb_to_oklab(color0);
                color1 = linear_srgb_to_oklab(color1);
            }

            let radians = (raw.gradient_angle_or_pattern_height % 360.0 - 90.0) * PI / 180.0;
            let (mut dx, mut dy) = (radians.cos(), radians.sin());
            let (bw, bh) = (bounds.size.width.0, bounds.size.height.0);
            if bw > bh && bw != 0.0 {
                dy *= bh / bw;
            } else if bh != 0.0 {
                dx *= bw / bh;
            }
            let extent = if dx.abs() > dy.abs() { bw } else { bh };
            let dir_len = dx.hypot(dy);
            let span = raw.colors[1].percentage - raw.colors[0].percentage;
            let offset = 0.5 - raw.colors[0].percentage;
            if dir_len != 0.0 && extent != 0.0 {
                if span == 0.0 {
                    const STEP: f32 = 1e30;
                    let denom = dir_len * extent;
                    gradient_xy = [dx / denom * STEP, dy / denom * STEP];
                    gradient_z = offset * STEP;
                } else {
                    let denom = dir_len * extent * span;
                    gradient_xy = [dx / denom, dy / denom];
                    gradient_z = offset / span;
                }
            }
        }

        Self {
            raw,
            color0,
            color1,
            gradient_xy,
            gradient_z,
            center,
        }
    }

    #[inline]
    fn is_solid(&self) -> bool {
        self.raw.tag == 0
    }

    #[inline]
    fn sample(&self, bounds: Bounds<ScaledPixels>, px: f32, py: f32) -> [f32; 4] {
        match self.raw.tag {
            0 => self.color0,
            1 => {
                let t = ((px - self.center[0]) * self.gradient_xy[0]
                    + (py - self.center[1]) * self.gradient_xy[1]
                    + self.gradient_z)
                    .clamp(0.0, 1.0);
                let mixed = [
                    self.color0[0] + (self.color1[0] - self.color0[0]) * t,
                    self.color0[1] + (self.color1[1] - self.color0[1]) * t,
                    self.color0[2] + (self.color1[2] - self.color0[2]) * t,
                    self.color0[3] + (self.color1[3] - self.color0[3]) * t,
                ];
                let mut color = if self.raw.color_space == 1 {
                    oklab_to_linear_srgb(mixed)
                } else {
                    srgba_to_linear(mixed)
                };
                let dither = dither_offset(px, py);
                color[0] += dither * (1.0 / 255.0);
                color[1] += dither * (1.0 / 255.0);
                color[2] += dither * (1.0 / 255.0);
                color[3] += dither * (1.5 / 255.0);
                color
            }
            2 => {
                let mut color = self.color0;
                let encoded = self.raw.gradient_angle_or_pattern_height;
                let pattern_width = (encoded / 65535.0) / 255.0;
                let pattern_interval = (encoded % 65535.0) / 255.0;
                let pattern_height = pattern_width + pattern_interval;
                if pattern_height > 0.0 {
                    let cs = std::f32::consts::FRAC_1_SQRT_2;
                    let period = pattern_height * cs;
                    let threshold = period * (pattern_width / pattern_height) * 0.5;
                    let proj = ((px - bounds.origin.x.0) + (py - bounds.origin.y.0)) * cs;
                    let pattern = proj.rem_euclid(period);
                    let distance = pattern.min(period - pattern) - threshold;
                    color[3] *= (0.5 - distance).clamp(0.0, 1.0);
                }
                color
            }
            3 => {
                let mut color = self.color0;
                let cell_size = self.raw.gradient_angle_or_pattern_height;
                if cell_size > 0.0 {
                    let xi = ((px - bounds.origin.x.0) / cell_size).floor();
                    let yi = ((py - bounds.origin.y.0) / cell_size).floor();
                    color[3] *= (xi + yi).rem_euclid(2.0).clamp(0.0, 1.0);
                }
                color
            }
            _ => self.color0,
        }
    }
}

#[inline]
fn dither_offset(px: f32, py: f32) -> f32 {
    let cx = (px.max(0.0) as u32) & 3;
    let cy = (py.max(0.0) as u32) & 3;
    let z = cx ^ cy;
    let threshold = ((z & 1) << 3) | ((cy & 1) << 2) | (z & 2) | ((cy & 2) >> 1);
    (threshold as f32 + 0.5) * (1.0 / 8.0) - 1.0
}

// --- SDF geometry helpers ---

#[inline]
fn has_rounded_corners(radii: Corners<ScaledPixels>) -> bool {
    radii.top_left.0 > 0.0
        || radii.top_right.0 > 0.0
        || radii.bottom_right.0 > 0.0
        || radii.bottom_left.0 > 0.0
}

#[inline]
fn has_border(widths: gpui::Edges<ScaledPixels>) -> bool {
    widths.top.0 > 0.0 || widths.right.0 > 0.0 || widths.bottom.0 > 0.0 || widths.left.0 > 0.0
}

#[inline]
fn pick_corner_radius(cx: f32, cy: f32, radii: Corners<ScaledPixels>) -> f32 {
    if cx < 0.0 {
        if cy < 0.0 {
            radii.top_left.0
        } else {
            radii.bottom_left.0
        }
    } else if cy < 0.0 {
        radii.top_right.0
    } else {
        radii.bottom_right.0
    }
}

#[inline]
fn quad_sdf_impl(cc_x: f32, cc_y: f32, corner_radius: f32) -> f32 {
    if corner_radius <= 0.0 {
        cc_x.max(cc_y)
    } else {
        let ox = cc_x.max(0.0);
        let oy = cc_y.max(0.0);
        ox.hypot(oy) + cc_x.max(cc_y).min(0.0) - corner_radius
    }
}

#[inline]
fn quad_sdf(px: f32, py: f32, bounds: Bounds<ScaledPixels>, radii: Corners<ScaledPixels>) -> f32 {
    let hw = bounds.size.width.0 * 0.5;
    let hh = bounds.size.height.0 * 0.5;
    let cx = px - (bounds.origin.x.0 + hw);
    let cy = py - (bounds.origin.y.0 + hh);
    let r = pick_corner_radius(cx, cy, radii);
    let cc_x = cx.abs() - hw + r;
    let cc_y = cy.abs() - hh + r;
    quad_sdf_impl(cc_x, cc_y, r)
}

#[inline]
fn quarter_ellipse_sdf(px: f32, py: f32, rx: f32, ry: f32) -> f32 {
    if rx <= 0.0 || ry <= 0.0 {
        return -px.hypot(py);
    }
    let unit_sdf = (px / rx).hypot(py / ry) - 1.0;
    unit_sdf * (rx + ry) * -0.5
}

// --- Quads ---

fn draw_quad(canvas: &mut Canvas<'_>, quad: &Quad) {
    let Some(clip) =
        ClipRect::from_bounds_intersected(quad.bounds, quad.content_mask.bounds, canvas.viewport)
    else {
        return;
    };

    let bg = PreparedBackground::new(&quad.background, quad.bounds);
    let rounded = has_rounded_corners(quad.corner_radii);
    let bordered = has_border(quad.border_widths);

    // Fast path 1: unrounded, borderless solid quad.
    if !rounded && !bordered && bg.is_solid() {
        let premul = pack_premul_rgba_f32(bg.color0, 1.0);
        if premul >> 24 == 0 {
            return;
        }
        for y in clip.y0..clip.y1 {
            fill_row_premul(canvas.row_mut(y, clip.x0, clip.x1), premul);
        }
        return;
    }

    // Fast path 2: rounded, borderless solid quad (cards, pills, buttons, modals).
    if rounded && !bordered && bg.is_solid() {
        let solid_premul = pack_premul_rgba_f32(bg.color0, 1.0);
        if solid_premul >> 24 == 0 {
            return;
        }
        let left = quad.bounds.origin.x.0;
        let top = quad.bounds.origin.y.0;
        let right = left + quad.bounds.size.width.0;
        let bottom = top + quad.bounds.size.height.0;
        let top_r = quad
            .corner_radii
            .top_left
            .0
            .max(quad.corner_radii.top_right.0);
        let bot_r = quad
            .corner_radii
            .bottom_left
            .0
            .max(quad.corner_radii.bottom_right.0);

        // Interior x-span where `outer_sdf <= -0.5` is guaranteed on straight rows.
        let inner_straight_x0 = ((left + 0.5 - 0.5).ceil() as i32).max(clip.x0);
        let inner_straight_x1 = ((right - 0.5 - 0.5).floor() as i32 + 1).min(clip.x1);

        for y in clip.y0..clip.y1 {
            let py = y as f32 + 0.5;
            let in_top_corner = py < top + top_r + 0.5;
            let in_bot_corner = py > bottom - bot_r - 0.5;

            if !in_top_corner && !in_bot_corner && inner_straight_x0 < inner_straight_x1 {
                for x in clip.x0..inner_straight_x0 {
                    let sdf = quad_sdf(x as f32 + 0.5, py, quad.bounds, quad.corner_radii);
                    let cov = (0.5 - sdf).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        let row = canvas.row_mut(y, x, x + 1);
                        row[0] = blend_premul_pixel(row[0], pack_premul_rgba_f32(bg.color0, cov));
                    }
                }
                fill_row_premul(
                    canvas.row_mut(y, inner_straight_x0, inner_straight_x1),
                    solid_premul,
                );
                for x in inner_straight_x1..clip.x1 {
                    let sdf = quad_sdf(x as f32 + 0.5, py, quad.bounds, quad.corner_radii);
                    let cov = (0.5 - sdf).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        let row = canvas.row_mut(y, x, x + 1);
                        row[0] = blend_premul_pixel(row[0], pack_premul_rgba_f32(bg.color0, cov));
                    }
                }
            } else {
                let r_row = if in_top_corner && in_bot_corner {
                    top_r.max(bot_r)
                } else if in_top_corner {
                    top_r
                } else {
                    bot_r
                };
                let mid_x0 = ((left + r_row + 0.5 - 0.5).ceil() as i32).max(clip.x0);
                let mid_x1 = ((right - r_row - 0.5 - 0.5).floor() as i32 + 1).min(clip.x1);
                let mid_ok = py >= top + 0.5 && py <= bottom - 0.5 && mid_x0 < mid_x1;

                if mid_ok {
                    for x in clip.x0..mid_x0 {
                        let sdf = quad_sdf(x as f32 + 0.5, py, quad.bounds, quad.corner_radii);
                        let cov = (0.5 - sdf).clamp(0.0, 1.0);
                        if cov > 0.0 {
                            let row = canvas.row_mut(y, x, x + 1);
                            row[0] =
                                blend_premul_pixel(row[0], pack_premul_rgba_f32(bg.color0, cov));
                        }
                    }
                    fill_row_premul(canvas.row_mut(y, mid_x0, mid_x1), solid_premul);
                    for x in mid_x1..clip.x1 {
                        let sdf = quad_sdf(x as f32 + 0.5, py, quad.bounds, quad.corner_radii);
                        let cov = (0.5 - sdf).clamp(0.0, 1.0);
                        if cov > 0.0 {
                            let row = canvas.row_mut(y, x, x + 1);
                            row[0] =
                                blend_premul_pixel(row[0], pack_premul_rgba_f32(bg.color0, cov));
                        }
                    }
                } else {
                    let row = canvas.row_mut(y, clip.x0, clip.x1);
                    for (idx, dst) in row.iter_mut().enumerate() {
                        let px = (clip.x0 + idx as i32) as f32 + 0.5;
                        let sdf = quad_sdf(px, py, quad.bounds, quad.corner_radii);
                        let cov = (0.5 - sdf).clamp(0.0, 1.0);
                        if cov >= 1.0 {
                            *dst = blend_premul_pixel(*dst, solid_premul);
                        } else if cov > 0.0 {
                            *dst = blend_premul_pixel(*dst, pack_premul_rgba_f32(bg.color0, cov));
                        }
                    }
                }
            }
        }
        return;
    }

    // General path: solid/dashed borders, gradients, patterns, and mixed corner radii.
    let border_rgba = hsla_to_rgba(quad.border_color);
    for y in clip.y0..clip.y1 {
        let py = y as f32 + 0.5;
        let row = canvas.row_mut(y, clip.x0, clip.x1);
        for (idx, dst) in row.iter_mut().enumerate() {
            let px = (clip.x0 + idx as i32) as f32 + 0.5;
            let src = eval_quad_fragment(quad, &bg, border_rgba, !rounded, px, py);
            if src >> 24 != 0 {
                *dst = blend_premul_pixel(*dst, src);
            }
        }
    }
}

fn eval_quad_fragment(
    quad: &Quad,
    bg: &PreparedBackground,
    border_rgba: [f32; 4],
    unrounded: bool,
    px: f32,
    py: f32,
) -> u32 {
    let background = bg.sample(quad.bounds, px, py);
    let sw = quad.bounds.size.width.0;
    let sh = quad.bounds.size.height.0;
    let hw = sw * 0.5;
    let hh = sh * 0.5;
    let local_x = px - quad.bounds.origin.x.0;
    let local_y = py - quad.bounds.origin.y.0;
    let cx = local_x - hw;
    let cy = local_y - hh;
    let antialias_threshold = 0.5_f32;

    let corner_radius = pick_corner_radius(cx, cy, quad.corner_radii);
    let border_x = if cx < 0.0 {
        quad.border_widths.left.0
    } else {
        quad.border_widths.right.0
    };
    let border_y = if cy < 0.0 {
        quad.border_widths.top.0
    } else {
        quad.border_widths.bottom.0
    };
    let reduced_x = if border_x == 0.0 {
        -antialias_threshold
    } else {
        border_x
    };
    let reduced_y = if border_y == 0.0 {
        -antialias_threshold
    } else {
        border_y
    };

    let c2p_x = cx.abs() - hw;
    let c2p_y = cy.abs() - hh;
    let cc_x = c2p_x + corner_radius;
    let cc_y = c2p_y + corner_radius;
    let is_near_rounded_corner = cc_x >= 0.0 && cc_y >= 0.0;

    let inner_c_x = c2p_x + reduced_x;
    let inner_c_y = c2p_y + reduced_y;
    let is_beyond_inner_straight = inner_c_x > 0.0 || inner_c_y > 0.0;
    let is_within_inner_straight =
        inner_c_x < -antialias_threshold && inner_c_y < -antialias_threshold;

    if is_within_inner_straight && !is_near_rounded_corner {
        return pack_premul_rgba_f32(background, 1.0);
    }

    let outer_sdf = quad_sdf_impl(cc_x, cc_y, corner_radius);
    if outer_sdf >= antialias_threshold {
        return 0;
    }

    let inner_sdf = if cc_x <= 0.0 || cc_y <= 0.0 {
        -inner_c_x.max(inner_c_y)
    } else if is_beyond_inner_straight {
        -1.0
    } else if (reduced_x - reduced_y).abs() < f32::EPSILON {
        -(outer_sdf + reduced_x)
    } else {
        let rx = (corner_radius - reduced_x).max(0.0);
        let ry = (corner_radius - reduced_y).max(0.0);
        quarter_ellipse_sdf(cc_x, cc_y, rx, ry)
    };

    let border_sdf = inner_sdf.max(outer_sdf);
    let mut color = background;
    if border_sdf < antialias_threshold {
        let mut b_col = border_rgba;
        if quad.border_style == BorderStyle::Dashed {
            b_col[3] *= eval_dashed_border_alpha(
                quad,
                DashedBorderSample {
                    unrounded,
                    is_near_rounded_corner,
                    point: [local_x, local_y],
                    size: [sw, sh],
                    center_offset: [cx, cy],
                    corner_offset: [cc_x, cc_y],
                    corner_radius,
                    antialias_threshold,
                },
            );
        }
        b_col[3] *= (antialias_threshold - inner_sdf).clamp(0.0, 1.0);
        color = over_rgba(background, b_col);
    }

    pack_premul_rgba_f32(color, (antialias_threshold - outer_sdf).clamp(0.0, 1.0))
}

struct DashedBorderSample {
    unrounded: bool,
    is_near_rounded_corner: bool,
    point: [f32; 2],
    size: [f32; 2],
    center_offset: [f32; 2],
    corner_offset: [f32; 2],
    corner_radius: f32,
    antialias_threshold: f32,
}

fn eval_dashed_border_alpha(quad: &Quad, s: DashedBorderSample) -> f32 {
    let DashedBorderSample {
        unrounded,
        is_near_rounded_corner,
        point: [point_x, point_y],
        size: [size_x, size_y],
        center_offset: [cx, cy],
        corner_offset: [cc_x, cc_y],
        corner_radius,
        antialias_threshold,
    } = s;
    const DASH_LEN_PER_W: f32 = 2.0;
    const DASH_GAP_PER_W: f32 = 1.0;
    const DASH_PERIOD_PER_W: f32 = DASH_LEN_PER_W + DASH_GAP_PER_W;
    let dv_num = 1.0 / DASH_PERIOD_PER_W;

    let (t, mut max_t, dash_velocity) = if unrounded {
        let is_horizontal = cc_x < cc_y;
        let db_x = quad.border_widths.bottom.0.max(quad.border_widths.top.0);
        let db_y = quad.border_widths.right.0.max(quad.border_widths.left.0);
        let bw = if is_horizontal { db_x } else { db_y };
        if bw <= 0.0 {
            return 0.0;
        }
        let dv = dv_num / bw;
        let t = (if is_horizontal { point_x } else { point_y }) * dv;
        let max_t = (if is_horizontal { size_x } else { size_y }) * dv;
        (t, max_t, dv)
    } else {
        let r_tr = quad.corner_radii.top_right.0;
        let r_br = quad.corner_radii.bottom_right.0;
        let r_bl = quad.corner_radii.bottom_left.0;
        let r_tl = quad.corner_radii.top_left.0;

        let w_t = quad.border_widths.top.0;
        let w_r = quad.border_widths.right.0;
        let w_b = quad.border_widths.bottom.0;
        let w_l = quad.border_widths.left.0;

        let dv_t = if w_t <= 0.0 { 0.0 } else { dv_num / w_t };
        let dv_r = if w_r <= 0.0 { 0.0 } else { dv_num / w_r };
        let dv_b = if w_b <= 0.0 { 0.0 } else { dv_num / w_b };
        let dv_l = if w_l <= 0.0 { 0.0 } else { dv_num / w_l };

        let s_t = (size_x - r_tl - r_tr) * dv_t;
        let s_r = (size_y - r_tr - r_br) * dv_r;
        let s_b = (size_x - r_br - r_bl) * dv_b;
        let s_l = (size_y - r_bl - r_tl) * dv_l;

        let cdv = |a: f32, b: f32| {
            if a == 0.0 {
                b
            } else if b == 0.0 {
                a
            } else {
                a.min(b)
            }
        };
        let cdv_tr = cdv(dv_t, dv_r);
        let cdv_br = cdv(dv_b, dv_r);
        let cdv_bl = cdv(dv_b, dv_l);
        let cdv_tl = cdv(dv_t, dv_l);

        let half_pi = PI * 0.5;
        let upto_tr = s_t;
        let upto_r = upto_tr + r_tr * half_pi * cdv_tr;
        let upto_br = upto_r + s_r;
        let upto_b = upto_br + r_br * half_pi * cdv_br;
        let upto_bl = upto_b + s_b;
        let upto_l = upto_bl + r_bl * half_pi * cdv_bl;
        let upto_tl = upto_l + s_l;
        let max_t = upto_tl + r_tl * half_pi * cdv_tl;

        let (t, dv) = if is_near_rounded_corner {
            let corner_t = cc_y.atan2(cc_x) * corner_radius;
            if cx >= 0.0 {
                if cy < 0.0 {
                    (upto_r - corner_t * cdv_tr, cdv_tr)
                } else {
                    (upto_br + corner_t * cdv_br, cdv_br)
                }
            } else if cy >= 0.0 {
                (upto_l - corner_t * cdv_bl, cdv_bl)
            } else {
                (upto_tl + corner_t * cdv_tl, cdv_tl)
            }
        } else if cc_x < cc_y {
            if cy < 0.0 {
                ((point_x - r_tl) * dv_t, dv_t)
            } else {
                (upto_bl - (point_x - r_bl) * dv_b, dv_b)
            }
        } else if cx < 0.0 {
            (upto_tl - (point_y - r_tl) * dv_l, dv_l)
        } else {
            (upto_r + (point_y - r_tr) * dv_r, dv_r)
        };
        (t, max_t, dv)
    };

    if dash_velocity <= 0.0 {
        return 0.0;
    }
    let dash_length = DASH_LEN_PER_W / DASH_PERIOD_PER_W;
    if unrounded {
        max_t -= dash_length;
    }
    if max_t >= 1.0 {
        let period = max_t / max_t.floor();
        dash_alpha(t, period, dash_length, dash_velocity, antialias_threshold)
    } else if unrounded {
        let gap = max_t - dash_length;
        if gap > 0.0 {
            dash_alpha(
                t,
                dash_length + gap,
                dash_length,
                dash_velocity,
                antialias_threshold,
            )
        } else {
            1.0
        }
    } else {
        1.0
    }
}

#[inline]
fn dash_alpha(t: f32, period: f32, length: f32, dv: f32, aa: f32) -> f32 {
    let hp = period * 0.5;
    let hl = length * 0.5;
    let arg = t + hp - hl;
    let fmod = arg - period * (arg / period).trunc();
    let centered = fmod - hp;
    let sd = centered.abs() - hl;
    (aa - sd / dv).clamp(0.0, 1.0)
}

// --- Shadows (analytic Gaussian integral over rounded rect) ---

#[derive(Clone, Copy)]
struct PreparedBlur {
    half_adj: [f32; 2],
    s_inv: f32,
    min_edge: f32,
    r1: [f32; 4],
    exponent: [f32; 4],
    inv_exponent: [f32; 4],
    scale: [f32; 4],
}

#[inline]
fn erf7(input: f32) -> f32 {
    let x = input.clamp(-10.0, 10.0) * (2.0 / PI.sqrt());
    let xx = x * x;
    let y = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    y / (1.0 + y * y).sqrt()
}

fn prepare_blurred_rounded_rect(
    size: Size<ScaledPixels>,
    radii: Corners<ScaledPixels>,
    sigma: f32,
) -> PreparedBlur {
    let s = (sigma * std::f32::consts::SQRT_2).max(1e-6);
    let s_inv = 1.0 / s;
    let (sx, sy) = (size.width.0, size.height.0);
    let min_edge = sx.min(sy);
    let r_max = 0.5 * min_edge;
    let raw_r = [
        radii.top_left.0,
        radii.top_right.0,
        radii.bottom_right.0,
        radii.bottom_left.0,
    ];
    let mut r1 = [0.0; 4];
    let mut exponent = [0.0; 4];
    let mut inv_exponent = [0.0; 4];
    let hex = 0.5 * s_inv * sx;
    let hey = 0.5 * s_inv * sy;
    let delta = 1.25 * s * ((-hex * hex).exp() - (-hey * hey).exp());
    let adj_x = sx + delta.min(0.0);
    let adj_y = sy - delta.max(0.0);
    let max_adj = adj_x.max(adj_y);
    let mut scale = [0.0; 4];

    for i in 0..4 {
        let rr = raw_r[i] * raw_r[i];
        let r0_i = (rr + 1.15 * 1.15 * s * s).sqrt().min(r_max).max(1e-6);
        let r1_i = (rr + 4.0 * s * s).sqrt().min(r_max);
        let exp_i = (2.0 * r1_i / r0_i).max(1e-6);
        let peak_i = s_inv * 0.5 * (max_adj - 0.5 * raw_r[i]);
        r1[i] = r1_i;
        exponent[i] = exp_i;
        inv_exponent[i] = 1.0 / exp_i;
        scale[i] = 0.5 * erf7(peak_i);
    }

    PreparedBlur {
        half_adj: [0.5 * adj_x, 0.5 * adj_y],
        s_inv,
        min_edge,
        r1,
        exponent,
        inv_exponent,
        scale,
    }
}

#[inline]
fn corner_quadrant(cx: f32, cy: f32) -> usize {
    if cx < 0.0 {
        if cy < 0.0 { 0 } else { 3 }
    } else if cy < 0.0 {
        1
    } else {
        2
    }
}

#[inline]
fn eval_blurred_rounded_rect(cx: f32, cy: f32, b: &PreparedBlur) -> f32 {
    let q = corner_quadrant(cx, cy);
    let r1 = b.r1[q];
    let p0x = cx.abs() - (b.half_adj[0] - r1);
    let p0y = cy.abs() - (b.half_adj[1] - r1);
    let p1x = p0x.max(0.0);
    let p1y = p0y.max(0.0);
    let d_pos = if p1x > 0.0 && p1y > 0.0 {
        let exp = b.exponent[q];
        (p1x.powf(exp) + p1y.powf(exp)).powf(b.inv_exponent[q])
    } else {
        p1x + p1y
    };
    let d_neg = p0x.max(p0y).min(0.0);
    let d = d_pos + d_neg - r1;
    b.scale[q] * (erf7(b.s_inv * (b.min_edge + d)) - erf7(b.s_inv * d))
}

fn draw_shadow(canvas: &mut Canvas<'_>, shadow: &Shadow) {
    let rgba = hsla_to_rgba(shadow.color);
    if rgba[3] <= 0.0 {
        return;
    }
    let Some(clip) = ClipRect::from_bounds_intersected(
        shadow.bounds,
        shadow.content_mask.bounds,
        canvas.viewport,
    ) else {
        return;
    };

    let inset = shadow.inset.as_bool();
    let blur_sigma = shadow.blur_radius.0;
    let center_x = shadow.shape_bounds.origin.x.0 + shadow.shape_bounds.size.width.0 * 0.5;
    let center_y = shadow.shape_bounds.origin.y.0 + shadow.shape_bounds.size.height.0 * 0.5;

    if blur_sigma <= 0.0 {
        for y in clip.y0..clip.y1 {
            let py = y as f32 + 0.5;
            let row = canvas.row_mut(y, clip.x0, clip.x1);
            for (idx, dst) in row.iter_mut().enumerate() {
                let px = (clip.x0 + idx as i32) as f32 + 0.5;
                let dist = quad_sdf(px, py, shadow.shape_bounds, shadow.shape_corner_radii);
                let mut alpha = (0.5 - dist).clamp(0.0, 1.0);
                if inset {
                    alpha = (1.0 - alpha)
                        * (0.5 - quad_sdf(px, py, shadow.bounds, shadow.corner_radii))
                            .clamp(0.0, 1.0);
                }
                if alpha > 0.0 {
                    *dst = blend_premul_pixel(*dst, pack_premul_rgba_f32(rgba, alpha));
                }
            }
        }
        return;
    }

    let blur = prepare_blurred_rounded_rect(
        shadow.shape_bounds.size,
        shadow.shape_corner_radii,
        blur_sigma,
    );

    // For drop shadows, when `|cx| <= flat_half_w` and `p0y >= p0x` (top/bottom edges) or deep
    // inside the plateau (`s_inv * d <= -4.0`), `alpha` is constant across the horizontal span!
    let max_r1 = blur.r1[0].max(blur.r1[1]).max(blur.r1[2]).max(blur.r1[3]);
    let s_pad = 3.5 / blur.s_inv;
    let plateau_half_w = (blur.half_adj[0] - max_r1 - s_pad).max(0.0);

    for y in clip.y0..clip.y1 {
        let py = y as f32 + 0.5;
        let cy = py - center_y;

        if !inset && plateau_half_w > 1.0 {
            let span_x0 = ((center_x - plateau_half_w - 0.5).ceil() as i32).max(clip.x0);
            let span_x1 = ((center_x + plateau_half_w - 0.5).floor() as i32 + 1).min(clip.x1);
            // Verify symmetric corners (left vs right) share equal parameters before span-filling.
            let q_left = if cy < 0.0 { 0 } else { 3 };
            let q_right = if cy < 0.0 { 1 } else { 2 };
            let sym_lr = (blur.r1[q_left] - blur.r1[q_right]).abs() < 1e-4
                && (blur.scale[q_left] - blur.scale[q_right]).abs() < 1e-4;
            // Inside `|cx| <= half_adj.x - r1`, `p1x == 0`; if additionally `p0x <= p0y`
            // (top/bottom bands) or `s_inv * d <= -3.5` (interior plateau), `alpha` is x-invariant.
            let p0y = cy.abs() - (blur.half_adj[1] - blur.r1[q_left]);
            let p0x_at_edge = plateau_half_w - (blur.half_adj[0] - blur.r1[q_left]);
            if sym_lr && span_x0 < span_x1 && (p0x_at_edge <= p0y || p0y <= -s_pad) {
                for x in clip.x0..span_x0 {
                    let alpha = eval_blurred_rounded_rect((x as f32 + 0.5) - center_x, cy, &blur);
                    if alpha > 0.0 {
                        let row = canvas.row_mut(y, x, x + 1);
                        row[0] = blend_premul_pixel(row[0], pack_premul_rgba_f32(rgba, alpha));
                    }
                }
                let mid_alpha = eval_blurred_rounded_rect(0.0, cy, &blur);
                let mid_premul = pack_premul_rgba_f32(rgba, mid_alpha);
                fill_row_premul(canvas.row_mut(y, span_x0, span_x1), mid_premul);
                for x in span_x1..clip.x1 {
                    let alpha = eval_blurred_rounded_rect((x as f32 + 0.5) - center_x, cy, &blur);
                    if alpha > 0.0 {
                        let row = canvas.row_mut(y, x, x + 1);
                        row[0] = blend_premul_pixel(row[0], pack_premul_rgba_f32(rgba, alpha));
                    }
                }
                continue;
            }
        }

        let row = canvas.row_mut(y, clip.x0, clip.x1);
        for (idx, dst) in row.iter_mut().enumerate() {
            let px = (clip.x0 + idx as i32) as f32 + 0.5;
            let mut alpha = eval_blurred_rounded_rect(px - center_x, cy, &blur);
            if inset {
                alpha = (1.0 - alpha)
                    * (0.5 - quad_sdf(px, py, shadow.bounds, shadow.corner_radii)).clamp(0.0, 1.0);
            }
            if alpha > 0.0 {
                *dst = blend_premul_pixel(*dst, pack_premul_rgba_f32(rgba, alpha));
            }
        }
    }
}

// --- Underlines ---

fn draw_underline(canvas: &mut Canvas<'_>, underline: &Underline) {
    let Some(clip) = ClipRect::from_bounds_intersected(
        underline.bounds,
        underline.content_mask.bounds,
        canvas.viewport,
    ) else {
        return;
    };
    let rgba = hsla_to_rgba(underline.color);
    if rgba[3] <= 0.0 {
        return;
    }

    // Note: in `shaders.wgsl:1345`, `blend_color(input.color, input.color.a)` multiplies
    // `input.color.a` a second time, matching GPUI's native shader behavior.
    if !underline.wavy.as_bool() {
        let premul = pack_premul_rgba_f32(rgba, rgba[3]);
        for y in clip.y0..clip.y1 {
            fill_row_premul(canvas.row_mut(y, clip.x0, clip.x1), premul);
        }
        return;
    }

    let bh = underline.bounds.size.height.0;
    if bh <= 0.0 {
        return;
    }
    const WAVE_FREQUENCY: f32 = 2.0;
    const WAVE_HEIGHT_RATIO: f32 = 0.8;
    let half_thickness = underline.thickness.0 * 0.5;
    let freq = PI * WAVE_FREQUENCY * underline.thickness.0 / bh;
    let amp = (underline.thickness.0 * WAVE_HEIGHT_RATIO) / bh;
    let ox = underline.bounds.origin.x.0;
    let oy = underline.bounds.origin.y.0;

    for y in clip.y0..clip.y1 {
        let py = y as f32 + 0.5;
        let st_y = (py - oy) / bh - 0.5;
        let row = canvas.row_mut(y, clip.x0, clip.x1);
        for (idx, dst) in row.iter_mut().enumerate() {
            let px = (clip.x0 + idx as i32) as f32 + 0.5;
            let st_x = (px - ox) / bh;
            let angle = st_x * freq;
            let sine = angle.sin() * amp;
            let d_sine = angle.cos() * amp * freq;
            let dist_px = ((st_y - sine) / (1.0 + d_sine * d_sine).sqrt()) * bh;
            let d_top = dist_px - half_thickness;
            let d_bot = dist_px + half_thickness;
            let alpha = (0.5 - (-d_bot).max(d_top)).clamp(0.0, 1.0);
            if alpha > 0.0 {
                *dst = blend_premul_pixel(*dst, pack_premul_rgba_f32(rgba, alpha * rgba[3]));
            }
        }
    }
}

// --- Vector Paths (Slug dual-ray analytic winding coverage) ---

#[inline]
fn monotone_quadratic_root(a: f32, b: f32, c: f32, direction: f32) -> f32 {
    let disc = (b * b - 4.0 * a * c).max(0.0);
    let denom = b + direction * disc.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (-2.0 * c / denom).clamp(0.0, 1.0)
    }
}

#[inline]
fn add_curve_winding(
    curve: &PathCurve,
    cx: f32,
    cy: f32,
    wx: &mut f32,
    wy: &mut f32,
    wt_x: &mut f32,
    wt_y: &mut f32,
) {
    let min_x = curve.p0.x.min(curve.p1.x);
    let max_x = curve.p0.x.max(curve.p1.x);

    if curve.p0.y <= cy && cy < curve.p1.y {
        if max_x <= cx - 0.5 {
            *wx += curve.sign;
        } else {
            let t = monotone_quadratic_root(curve.a.y, curve.b.y, curve.p0.y - cy, 1.0);
            let x = (curve.a.x * t + curve.b.x) * t + curve.p0.x;
            let dist = cx - x;
            *wx += curve.sign * (dist + 0.5).clamp(0.0, 1.0);
            *wt_x = wt_x.max((1.0 - 2.0 * dist.abs()).clamp(0.0, 1.0));
        }
    }

    if min_x <= cx && cx < max_x {
        let dir = if curve.p1.x > curve.p0.x { 1.0 } else { -1.0 };
        if curve.p1.y <= cy - 0.5 {
            *wy -= curve.sign * dir;
        } else if curve.p0.y < cy + 0.5 {
            let t = monotone_quadratic_root(curve.a.x, curve.b.x, curve.p0.x - cx, dir);
            let y = (curve.a.y * t + curve.b.y) * t + curve.p0.y;
            let dist = cy - y;
            *wy -= curve.sign * dir * (dist + 0.5).clamp(0.0, 1.0);
            *wt_y = wt_y.max((1.0 - 2.0 * dist.abs()).clamp(0.0, 1.0));
        }
    }
}

#[inline]
fn correct_for_endpoint(
    ep: Point<f32>,
    step: f32,
    ref_pt: Point<f32>,
    cx: f32,
    cy: f32,
    wx: &mut f32,
    wy: &mut f32,
) {
    if ep.x <= ref_pt.x {
        let a = if ep.y <= cy { 1.0 } else { 0.0 };
        let b = if ep.y <= ref_pt.y { 1.0 } else { 0.0 };
        *wx -= step * (a - b);
    }
    if ep.y <= ref_pt.y && ep.x <= cx {
        *wy += step;
    }
}

fn draw_path_tile(
    canvas: &mut Canvas<'_>,
    tile: &PathTile,
    paint: &PathPaint,
    all_curves: &[PathCurve],
) {
    let mask = paint.content_mask.bounds;
    let mask_x0 = mask.origin.x.0;
    let mask_y0 = mask.origin.y.0;
    let mask_x1 = mask_x0 + mask.size.width.0;
    let mask_y1 = mask_y0 + mask.size.height.0;

    let min_x = tile.top_left.x.clamp(mask_x0, mask_x1);
    let min_y = tile.top_left.y.clamp(mask_y0, mask_y1);
    let max_x = tile.bottom_right.x.clamp(min_x, mask_x1);
    let max_y = tile.bottom_right.y.clamp(min_y, mask_y1);

    let Some(clip) = ClipRect::from_raw_f32(min_x, min_y, max_x, max_y, canvas.viewport) else {
        return;
    };

    let bg = PreparedBackground::new(&paint.color, paint.bounds);
    let solid_premul = bg.is_solid().then(|| pack_premul_rgba_f32(bg.color0, 1.0));
    let curve_start = tile.curve_start as usize;
    let curve_end = (curve_start + tile.curve_count as usize).min(all_curves.len());
    let tile_curves = if curve_start <= curve_end {
        &all_curves[curve_start..curve_end]
    } else {
        &[]
    };
    let even_odd = paint.even_odd.as_bool();
    let backdrop = tile.backdrop as f32;

    for y in clip.y0..clip.y1 {
        let cy = y as f32 + 0.5;
        let row = canvas.row_mut(y, clip.x0, clip.x1);
        for (idx, dst) in row.iter_mut().enumerate() {
            let cx = (clip.x0 + idx as i32) as f32 + 0.5;

            if let Some(premul) = solid_premul
                && (cx < tile.curves_top_left.x
                    || cy < tile.curves_top_left.y
                    || cx > tile.curves_bottom_right.x
                    || cy > tile.curves_bottom_right.y)
            {
                *dst = blend_premul_pixel(*dst, premul);
                continue;
            }

            let mut wx = backdrop;
            let mut wy = backdrop;
            let mut wt_x = 0.0_f32;
            let mut wt_y = 0.0_f32;

            for curve in tile_curves {
                if curve.p0.x.min(curve.p1.x) >= cx + 0.5 {
                    break;
                }
                if curve.p0.y < cy + 0.5 {
                    add_curve_winding(curve, cx, cy, &mut wx, &mut wy, &mut wt_x, &mut wt_y);
                    correct_for_endpoint(
                        curve.p0,
                        curve.sign,
                        tile.reference,
                        cx,
                        cy,
                        &mut wx,
                        &mut wy,
                    );
                    correct_for_endpoint(
                        curve.p1,
                        -curve.sign,
                        tile.reference,
                        cx,
                        cy,
                        &mut wx,
                        &mut wy,
                    );
                }
            }

            let weighted = (wx * wt_x + wy * wt_y).abs() / (wt_x + wt_y).max(1.0 / 65536.0);
            let mut coverage = weighted.max(wx.abs().min(wy.abs()));
            if even_odd {
                coverage = 1.0 - (1.0 - (coverage * 0.5).fract() * 2.0).abs();
            } else {
                coverage = coverage.clamp(0.0, 1.0);
            }
            if coverage <= 0.0 {
                continue;
            }

            let src = if let Some(premul) = solid_premul
                && coverage >= 1.0
            {
                premul
            } else {
                let col = bg.sample(paint.bounds, cx, cy);
                pack_premul_rgba_f32(col, coverage)
            };
            *dst = blend_premul_pixel(*dst, src);
        }
    }
}

// --- Text contrast & gamma LUTs + Sprite rasterization ---

#[inline]
fn color_brightness(rgb: [f32; 3]) -> f32 {
    0.30 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2]
}

#[inline]
fn light_on_dark_contrast(factor: f32, rgb: [f32; 3]) -> f32 {
    let multiplier = (4.0 * (0.75 - color_brightness(rgb))).clamp(0.0, 1.0);
    factor * multiplier
}

#[inline]
fn apply_alpha_correction(a: f32, b: f32, g: [f32; 4]) -> f32 {
    let ba = g[0] * b + g[1];
    let corr = ba * a + (g[2] * b + g[3]);
    (a + a * (1.0 - a) * corr).clamp(0.0, 1.0)
}

fn build_mono_lut(rgba: [f32; 4], cfg: &FontGammaConfig, apply_font_gamma: bool) -> [u32; 256] {
    let mut lut = [0u32; 256];
    if !apply_font_gamma {
        for (i, entry) in lut.iter_mut().enumerate().skip(1) {
            let sample = i as f32 * (1.0 / 255.0);
            *entry = pack_premul_rgba_f32(rgba, sample);
        }
        return lut;
    }
    let rgb = [rgba[0], rgba[1], rgba[2]];
    let k = light_on_dark_contrast(cfg.grayscale_enhanced_contrast, rgb);
    let brightness = color_brightness(rgb);
    for (i, entry) in lut.iter_mut().enumerate().skip(1) {
        let sample = i as f32 * (1.0 / 255.0);
        let contrasted = sample * (k + 1.0) / (sample * k + 1.0);
        let alpha_corr = apply_alpha_correction(contrasted, brightness, cfg.gamma_ratios);
        *entry = pack_premul_rgba_f32(rgba, alpha_corr);
    }
    lut
}

fn build_subpixel_channel_lut(color_c: f32, color_a: f32, k: f32, g: [f32; 4]) -> [u8; 256] {
    let mut lut = [0u8; 256];
    for (i, entry) in lut.iter_mut().enumerate().skip(1) {
        let sample = i as f32 * (1.0 / 255.0);
        let contrasted = sample * (k + 1.0) / (sample * k + 1.0);
        let corr = apply_alpha_correction(contrasted, color_c, g);
        *entry = ((color_a * corr).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
    lut
}

#[inline]
fn is_identity_transform(m: &TransformationMatrix) -> bool {
    (m.rotation_scale[0][0] - 1.0).abs() < 1e-5
        && m.rotation_scale[0][1].abs() < 1e-5
        && m.rotation_scale[1][0].abs() < 1e-5
        && (m.rotation_scale[1][1] - 1.0).abs() < 1e-5
        && m.translation[0].abs() < 1e-5
        && m.translation[1].abs() < 1e-5
}

#[inline]
fn sample_mono_bilinear(tile_data: &CpuTileData, tile: &AtlasTile, u: f32, v: f32) -> u8 {
    let tx0 = tile.bounds.origin.x.0.max(0);
    let ty0 = tile.bounds.origin.y.0.max(0);
    let tw = tile.bounds.size.width.0.max(0);
    let th = tile.bounds.size.height.0.max(0);
    if tw == 0 || th == 0 || tile_data.width == 0 || tile_data.height == 0 {
        return 0;
    }
    let max_x = (tx0 + tw - 1).min(tile_data.width as i32 - 1).max(tx0);
    let max_y = (ty0 + th - 1).min(tile_data.height as i32 - 1).max(ty0);

    let sx = tx0 as f32 + u * tw as f32 - 0.5;
    let sy = ty0 as f32 + v * th as f32 - 0.5;
    let ix0 = (sx.floor() as i32).clamp(tx0, max_x) as usize;
    let iy0 = (sy.floor() as i32).clamp(ty0, max_y) as usize;
    let ix1 = ((sx.floor() as i32 + 1).clamp(tx0, max_x)) as usize;
    let iy1 = ((sy.floor() as i32 + 1).clamp(ty0, max_y)) as usize;
    let fx = (sx - sx.floor()).clamp(0.0, 1.0);
    let fy = (sy - sy.floor()).clamp(0.0, 1.0);

    let stride = tile_data.width as usize;
    let p00 = tile_data.pixels[iy0 * stride + ix0] as f32;
    let p10 = tile_data.pixels[iy0 * stride + ix1] as f32;
    let p01 = tile_data.pixels[iy1 * stride + ix0] as f32;
    let p11 = tile_data.pixels[iy1 * stride + ix1] as f32;

    let top = p00 + (p10 - p00) * fx;
    let bot = p01 + (p11 - p01) * fx;
    (top + (bot - top) * fy + 0.5).clamp(0.0, 255.0) as u8
}

#[inline]
fn sample_bgra_bilinear(tile_data: &CpuTileData, tile: &AtlasTile, u: f32, v: f32) -> [u8; 4] {
    let tx0 = tile.bounds.origin.x.0.max(0);
    let ty0 = tile.bounds.origin.y.0.max(0);
    let tw = tile.bounds.size.width.0.max(0);
    let th = tile.bounds.size.height.0.max(0);
    if tw == 0 || th == 0 || tile_data.width == 0 || tile_data.height == 0 {
        return [0; 4];
    }
    let max_x = (tx0 + tw - 1).min(tile_data.width as i32 - 1).max(tx0);
    let max_y = (ty0 + th - 1).min(tile_data.height as i32 - 1).max(ty0);

    let sx = tx0 as f32 + u * tw as f32 - 0.5;
    let sy = ty0 as f32 + v * th as f32 - 0.5;
    let ix0 = (sx.floor() as i32).clamp(tx0, max_x) as usize;
    let iy0 = (sy.floor() as i32).clamp(ty0, max_y) as usize;
    let ix1 = ((sx.floor() as i32 + 1).clamp(tx0, max_x)) as usize;
    let iy1 = ((sy.floor() as i32 + 1).clamp(ty0, max_y)) as usize;
    let wx = ((sx - sx.floor()).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
    let wy = ((sy - sy.floor()).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
    let iwx = 256 - wx;
    let iwy = 256 - wy;

    let stride = tile_data.width as usize * 4;
    let o00 = iy0 * stride + ix0 * 4;
    let o10 = iy0 * stride + ix1 * 4;
    let o01 = iy1 * stride + ix0 * 4;
    let o11 = iy1 * stride + ix1 * 4;

    let w00 = iwx * iwy;
    let w10 = wx * iwy;
    let w01 = iwx * wy;
    let w11 = wx * wy;

    let mut out = [0u8; 4];
    for c in 0..4 {
        let sum = tile_data.pixels[o00 + c] as u32 * w00
            + tile_data.pixels[o10 + c] as u32 * w10
            + tile_data.pixels[o01 + c] as u32 * w01
            + tile_data.pixels[o11 + c] as u32 * w11;
        out[c] = ((sum + 32768) >> 16) as u8;
    }
    out
}

fn transformed_aabb(
    bounds: Bounds<ScaledPixels>,
    m: &TransformationMatrix,
) -> (f32, f32, f32, f32) {
    let x0 = bounds.origin.x.0;
    let y0 = bounds.origin.y.0;
    let x1 = x0 + bounds.size.width.0;
    let y1 = y0 + bounds.size.height.0;
    let [[xx, xy], [yx, yy]] = m.rotation_scale;
    let [tx, ty] = m.translation;
    let pts = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
        .map(|(x, y)| (xx * x + xy * y + tx, yx * x + yy * y + ty));
    let mut min_x = pts[0].0;
    let mut max_x = pts[0].0;
    let mut min_y = pts[0].1;
    let mut max_y = pts[0].1;
    for &(px, py) in &pts[1..] {
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }
    (min_x, min_y, max_x, max_y)
}

fn draw_monochrome_sprite(
    canvas: &mut Canvas<'_>,
    sprite: &MonochromeSprite,
    atlas: &CpuAtlasBackend,
    gamma: &FontGammaConfig,
    apply_font_gamma: bool,
) {
    let rgba = hsla_to_rgba(sprite.color);
    if rgba[3] <= 0.0 || sprite.bounds.size.width.0 <= 0.0 || sprite.bounds.size.height.0 <= 0.0 {
        return;
    }
    let Some(tile_data) = atlas.tile(sprite.tile.tile_id) else {
        return;
    };
    let lut = build_mono_lut(rgba, gamma, apply_font_gamma);

    // Fast path: axis-aligned 1:1 integer-positioned glyph or icon.
    if is_identity_transform(&sprite.transformation) {
        let Some(clip) = ClipRect::from_bounds_intersected(
            sprite.bounds,
            sprite.content_mask.bounds,
            canvas.viewport,
        ) else {
            return;
        };
        let bw = sprite.bounds.size.width.0;
        let bh = sprite.bounds.size.height.0;
        let tw = sprite.tile.bounds.size.width.0;
        let th = sprite.tile.bounds.size.height.0;
        let ox = sprite.bounds.origin.x.0;
        let oy = sprite.bounds.origin.y.0;
        let is_exact_1_to_1 = (bw - tw as f32).abs() < 1e-3
            && (bh - th as f32).abs() < 1e-3
            && (ox - ox.round()).abs() < 1e-3
            && (oy - oy.round()).abs() < 1e-3;

        if is_exact_1_to_1 {
            let base_x = ox.round() as i32;
            let base_y = oy.round() as i32;
            let tx0 = sprite.tile.bounds.origin.x.0;
            let ty0 = sprite.tile.bounds.origin.y.0;
            let stride = tile_data.width as usize;

            for y in clip.y0..clip.y1 {
                let ty = ty0 + (y - base_y);
                if ty < 0 || ty >= tile_data.height as i32 {
                    continue;
                }
                let src_row_start = ty as usize * stride;
                let row = canvas.row_mut(y, clip.x0, clip.x1);
                for (idx, dst) in row.iter_mut().enumerate() {
                    let tx = tx0 + ((clip.x0 + idx as i32) - base_x);
                    if tx >= 0 && tx < tile_data.width as i32 {
                        let sample = tile_data.pixels[src_row_start + tx as usize];
                        if sample != 0 {
                            *dst = blend_premul_pixel(*dst, lut[sample as usize]);
                        }
                    }
                }
            }
            return;
        }

        let inv_bw = 1.0 / bw;
        let inv_bh = 1.0 / bh;
        for y in clip.y0..clip.y1 {
            let v = (y as f32 + 0.5 - oy) * inv_bh;
            let row = canvas.row_mut(y, clip.x0, clip.x1);
            for (idx, dst) in row.iter_mut().enumerate() {
                let u = ((clip.x0 + idx as i32) as f32 + 0.5 - ox) * inv_bw;
                let sample = sample_mono_bilinear(tile_data, &sprite.tile, u, v);
                if sample != 0 {
                    *dst = blend_premul_pixel(*dst, lut[sample as usize]);
                }
            }
        }
        return;
    }

    // General affine-transformed sprite (rotated/scaled icons and animated sprites).
    let [[xx, xy], [yx, yy]] = sprite.transformation.rotation_scale;
    let det = xx * yy - xy * yx;
    if det.abs() < 1e-8 {
        return;
    }
    let inv_det = 1.0 / det;
    let [tx, ty] = sprite.transformation.translation;
    let (bb_x0, bb_y0, bb_x1, bb_y1) = transformed_aabb(sprite.bounds, &sprite.transformation);
    let mask = sprite.content_mask.bounds;
    let Some(clip) = ClipRect::from_raw_f32(
        bb_x0.max(mask.origin.x.0),
        bb_y0.max(mask.origin.y.0),
        bb_x1.min(mask.origin.x.0 + mask.size.width.0),
        bb_y1.min(mask.origin.y.0 + mask.size.height.0),
        canvas.viewport,
    ) else {
        return;
    };

    let ox = sprite.bounds.origin.x.0;
    let oy = sprite.bounds.origin.y.0;
    let inv_bw = 1.0 / sprite.bounds.size.width.0;
    let inv_bh = 1.0 / sprite.bounds.size.height.0;

    for y in clip.y0..clip.y1 {
        let dy = (y as f32 + 0.5) - ty;
        let row = canvas.row_mut(y, clip.x0, clip.x1);
        for (idx, dst) in row.iter_mut().enumerate() {
            let dx = ((clip.x0 + idx as i32) as f32 + 0.5) - tx;
            let lx = (yy * dx - xy * dy) * inv_det;
            let ly = (-yx * dx + xx * dy) * inv_det;
            let u = (lx - ox) * inv_bw;
            let v = (ly - oy) * inv_bh;
            if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
                let sample = sample_mono_bilinear(tile_data, &sprite.tile, u, v);
                if sample != 0 {
                    *dst = blend_premul_pixel(*dst, lut[sample as usize]);
                }
            }
        }
    }
}

fn draw_subpixel_sprite(
    canvas: &mut Canvas<'_>,
    sprite: &SubpixelSprite,
    atlas: &CpuAtlasBackend,
    gamma: &FontGammaConfig,
    is_bgr_display: bool,
) {
    let rgba = hsla_to_rgba(sprite.color);
    if rgba[3] <= 0.0 || sprite.bounds.size.width.0 <= 0.0 || sprite.bounds.size.height.0 <= 0.0 {
        return;
    }
    let Some(tile_data) = atlas.tile(sprite.tile.tile_id) else {
        return;
    };

    let rgb = [rgba[0], rgba[1], rgba[2]];
    let k = light_on_dark_contrast(gamma.subpixel_enhanced_contrast, rgb);
    let lut_r = build_subpixel_channel_lut(rgb[0], rgba[3], k, gamma.gamma_ratios);
    let lut_g = build_subpixel_channel_lut(rgb[1], rgba[3], k, gamma.gamma_ratios);
    let lut_b = build_subpixel_channel_lut(rgb[2], rgba[3], k, gamma.gamma_ratios);

    let fg_r = (rgba[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let fg_g = (rgba[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let fg_b = (rgba[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;

    let blend_subpixel = |dst: u32, bgra_mask: [u8; 4]| -> u32 {
        let (sr, sg, sb) = if is_bgr_display {
            (bgra_mask[0], bgra_mask[1], bgra_mask[2])
        } else {
            (bgra_mask[2], bgra_mask[1], bgra_mask[0])
        };
        if (sr | sg | sb) == 0 {
            return dst;
        }
        let mr = lut_r[sr as usize] as u32;
        let mg = lut_g[sg as usize] as u32;
        let mb = lut_b[sb as usize] as u32;
        let dst_a = dst >> 24;
        if dst_a == 255 {
            let dr = (dst >> 16) & 0xFF;
            let dg = (dst >> 8) & 0xFF;
            let db = dst & 0xFF;
            let or = div255(fg_r * mr + dr * (255 - mr));
            let og = div255(fg_g * mg + dg * (255 - mg));
            let ob = div255(fg_b * mb + db * (255 - mb));
            0xFF00_0000 | (or << 16) | (og << 8) | ob
        } else {
            // Over translucent backgrounds, collapse to luminance coverage so the premultiplied
            // invariant `R, G, B <= A` holds without color fringing on transparent edges.
            let avg_a = (mr + mg + mb + 1) / 3;
            if avg_a == 0 {
                return dst;
            }
            let src = (avg_a << 24)
                | (div255(fg_r * avg_a).min(avg_a) << 16)
                | (div255(fg_g * avg_a).min(avg_a) << 8)
                | div255(fg_b * avg_a).min(avg_a);
            blend_premul_pixel(dst, src)
        }
    };

    if is_identity_transform(&sprite.transformation) {
        let Some(clip) = ClipRect::from_bounds_intersected(
            sprite.bounds,
            sprite.content_mask.bounds,
            canvas.viewport,
        ) else {
            return;
        };
        let bw = sprite.bounds.size.width.0;
        let bh = sprite.bounds.size.height.0;
        let tw = sprite.tile.bounds.size.width.0;
        let th = sprite.tile.bounds.size.height.0;
        let ox = sprite.bounds.origin.x.0;
        let oy = sprite.bounds.origin.y.0;
        let is_exact_1_to_1 = (bw - tw as f32).abs() < 1e-3
            && (bh - th as f32).abs() < 1e-3
            && (ox - ox.round()).abs() < 1e-3
            && (oy - oy.round()).abs() < 1e-3;

        if is_exact_1_to_1 {
            let base_x = ox.round() as i32;
            let base_y = oy.round() as i32;
            let tx0 = sprite.tile.bounds.origin.x.0;
            let ty0 = sprite.tile.bounds.origin.y.0;
            let stride = tile_data.width as usize * 4;

            for y in clip.y0..clip.y1 {
                let ty = ty0 + (y - base_y);
                if ty < 0 || ty >= tile_data.height as i32 {
                    continue;
                }
                let src_row_start = ty as usize * stride;
                let row = canvas.row_mut(y, clip.x0, clip.x1);
                for (idx, dst) in row.iter_mut().enumerate() {
                    let tx = tx0 + ((clip.x0 + idx as i32) - base_x);
                    if tx >= 0 && tx < tile_data.width as i32 {
                        let off = src_row_start + tx as usize * 4;
                        let mask = [
                            tile_data.pixels[off],
                            tile_data.pixels[off + 1],
                            tile_data.pixels[off + 2],
                            tile_data.pixels[off + 3],
                        ];
                        *dst = blend_subpixel(*dst, mask);
                    }
                }
            }
            return;
        }

        let inv_bw = 1.0 / bw;
        let inv_bh = 1.0 / bh;
        for y in clip.y0..clip.y1 {
            let v = (y as f32 + 0.5 - oy) * inv_bh;
            let row = canvas.row_mut(y, clip.x0, clip.x1);
            for (idx, dst) in row.iter_mut().enumerate() {
                let u = ((clip.x0 + idx as i32) as f32 + 0.5 - ox) * inv_bw;
                let mask = sample_bgra_bilinear(tile_data, &sprite.tile, u, v);
                *dst = blend_subpixel(*dst, mask);
            }
        }
        return;
    }

    let [[xx, xy], [yx, yy]] = sprite.transformation.rotation_scale;
    let det = xx * yy - xy * yx;
    if det.abs() < 1e-8 {
        return;
    }
    let inv_det = 1.0 / det;
    let [tx, ty] = sprite.transformation.translation;
    let (bb_x0, bb_y0, bb_x1, bb_y1) = transformed_aabb(sprite.bounds, &sprite.transformation);
    let mask = sprite.content_mask.bounds;
    let Some(clip) = ClipRect::from_raw_f32(
        bb_x0.max(mask.origin.x.0),
        bb_y0.max(mask.origin.y.0),
        bb_x1.min(mask.origin.x.0 + mask.size.width.0),
        bb_y1.min(mask.origin.y.0 + mask.size.height.0),
        canvas.viewport,
    ) else {
        return;
    };
    let ox = sprite.bounds.origin.x.0;
    let oy = sprite.bounds.origin.y.0;
    let inv_bw = 1.0 / sprite.bounds.size.width.0;
    let inv_bh = 1.0 / sprite.bounds.size.height.0;

    for y in clip.y0..clip.y1 {
        let dy = (y as f32 + 0.5) - ty;
        let row = canvas.row_mut(y, clip.x0, clip.x1);
        for (idx, dst) in row.iter_mut().enumerate() {
            let dx = ((clip.x0 + idx as i32) as f32 + 0.5) - tx;
            let lx = (yy * dx - xy * dy) * inv_det;
            let ly = (-yx * dx + xx * dy) * inv_det;
            let u = (lx - ox) * inv_bw;
            let v = (ly - oy) * inv_bh;
            if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
                let sample = sample_bgra_bilinear(tile_data, &sprite.tile, u, v);
                *dst = blend_subpixel(*dst, sample);
            }
        }
    }
}

// --- Polychrome Sprites (images, thumbnails, color emojis) ---

#[inline]
fn sample_bgra_downsampled(
    tile_data: &CpuTileData,
    tile: &AtlasTile,
    uv: [f32; 4],
    taps: [u32; 2],
) -> [u8; 4] {
    let [u0, v0, u1, v1] = uv;
    let [taps_x, taps_y] = taps;
    let mut acc = [0u32; 4];
    let inv_tx = 1.0 / taps_x as f32;
    let inv_ty = 1.0 / taps_y as f32;
    let du = (u1 - u0) * inv_tx;
    let dv = (v1 - v0) * inv_ty;
    for ty in 0..taps_y {
        let v = v0 + (ty as f32 + 0.5) * dv;
        for tx in 0..taps_x {
            let u = u0 + (tx as f32 + 0.5) * du;
            let s = sample_bgra_bilinear(tile_data, tile, u, v);
            acc[0] += s[0] as u32;
            acc[1] += s[1] as u32;
            acc[2] += s[2] as u32;
            acc[3] += s[3] as u32;
        }
    }
    let count = taps_x * taps_y;
    let half = count / 2;
    [
        ((acc[0] + half) / count) as u8,
        ((acc[1] + half) / count) as u8,
        ((acc[2] + half) / count) as u8,
        ((acc[3] + half) / count) as u8,
    ]
}

#[inline]
fn pack_polychrome_bgra(bgra: [u8; 4], alpha_factor: f32, grayscale: bool) -> u32 {
    if bgra[3] == 0 || alpha_factor <= 0.0 {
        return 0;
    }
    let (mut b, mut g, mut r) = (bgra[0] as u32, bgra[1] as u32, bgra[2] as u32);
    if grayscale {
        let lum = (GRAYSCALE_FACTORS[0] * r as f32
            + GRAYSCALE_FACTORS[1] * g as f32
            + GRAYSCALE_FACTORS[2] * b as f32
            + 0.5)
            .clamp(0.0, 255.0) as u32;
        r = lum;
        g = lum;
        b = lum;
    }
    let a = ((bgra[3] as f32 * alpha_factor).clamp(0.0, 255.0) + 0.5) as u32;
    if a == 0 {
        return 0;
    }
    if a == 255 {
        return 0xFF00_0000 | (r << 16) | (g << 8) | b;
    }
    let pr = div255(r * a).min(a);
    let pg = div255(g * a).min(a);
    let pb = div255(b * a).min(a);
    (a << 24) | (pr << 16) | (pg << 8) | pb
}

fn draw_polychrome_sprite(
    canvas: &mut Canvas<'_>,
    sprite: &PolychromeSprite,
    atlas: &CpuAtlasBackend,
) {
    let opacity = sprite.opacity.clamp(0.0, 1.0);
    let bw = sprite.bounds.size.width.0;
    let bh = sprite.bounds.size.height.0;
    if opacity <= 0.0 || bw <= 0.0 || bh <= 0.0 {
        return;
    }
    let Some(tile_data) = atlas.tile(sprite.tile.tile_id) else {
        return;
    };
    let Some(clip) = ClipRect::from_bounds_intersected(
        sprite.bounds,
        sprite.content_mask.bounds,
        canvas.viewport,
    ) else {
        return;
    };

    let rounded = has_rounded_corners(sprite.corner_radii);
    let grayscale = sprite.grayscale.as_bool();
    let ox = sprite.bounds.origin.x.0;
    let oy = sprite.bounds.origin.y.0;
    let tw = sprite.tile.bounds.size.width.0;
    let th = sprite.tile.bounds.size.height.0;
    if tw <= 0 || th <= 0 {
        return;
    }

    let is_exact_1_to_1 = (bw - tw as f32).abs() < 1e-3
        && (bh - th as f32).abs() < 1e-3
        && (ox - ox.round()).abs() < 1e-3
        && (oy - oy.round()).abs() < 1e-3;

    if is_exact_1_to_1 {
        let base_x = ox.round() as i32;
        let base_y = oy.round() as i32;
        let tx0 = sprite.tile.bounds.origin.x.0;
        let ty0 = sprite.tile.bounds.origin.y.0;
        let stride = tile_data.width as usize * 4;

        for y in clip.y0..clip.y1 {
            let ty = ty0 + (y - base_y);
            if ty < 0 || ty >= tile_data.height as i32 {
                continue;
            }
            let py = y as f32 + 0.5;
            let src_row_start = ty as usize * stride;
            let row = canvas.row_mut(y, clip.x0, clip.x1);
            for (idx, dst) in row.iter_mut().enumerate() {
                let x = clip.x0 + idx as i32;
                let tx = tx0 + (x - base_x);
                if tx < 0 || tx >= tile_data.width as i32 {
                    continue;
                }
                let factor = if rounded {
                    opacity
                        * (0.5 - quad_sdf(x as f32 + 0.5, py, sprite.bounds, sprite.corner_radii))
                            .clamp(0.0, 1.0)
                } else {
                    opacity
                };
                if factor <= 0.0 {
                    continue;
                }
                let off = src_row_start + tx as usize * 4;
                let bgra = [
                    tile_data.pixels[off],
                    tile_data.pixels[off + 1],
                    tile_data.pixels[off + 2],
                    tile_data.pixels[off + 3],
                ];
                let src = pack_polychrome_bgra(bgra, factor, grayscale);
                if src >> 24 != 0 {
                    *dst = blend_premul_pixel(*dst, src);
                }
            }
        }
        return;
    }

    let inv_bw = 1.0 / bw;
    let inv_bh = 1.0 / bh;
    let ratio_x = tw as f32 * inv_bw;
    let ratio_y = th as f32 * inv_bh;
    // Use adaptive multi-tap box filtering when downscaling thumbnails > 2x to prevent aliasing.
    let taps_x = if ratio_x > 3.0 {
        4
    } else if ratio_x > 1.75 {
        2
    } else {
        1
    };
    let taps_y = if ratio_y > 3.0 {
        4
    } else if ratio_y > 1.75 {
        2
    } else {
        1
    };
    let multi_tap = taps_x > 1 || taps_y > 1;

    for y in clip.y0..clip.y1 {
        let py = y as f32 + 0.5;
        let v_mid = (py - oy) * inv_bh;
        let v0 = (y as f32 - oy) * inv_bh;
        let v1 = ((y + 1) as f32 - oy) * inv_bh;
        let row = canvas.row_mut(y, clip.x0, clip.x1);
        for (idx, dst) in row.iter_mut().enumerate() {
            let x = clip.x0 + idx as i32;
            let px = x as f32 + 0.5;
            let factor = if rounded {
                opacity
                    * (0.5 - quad_sdf(px, py, sprite.bounds, sprite.corner_radii)).clamp(0.0, 1.0)
            } else {
                opacity
            };
            if factor <= 0.0 {
                continue;
            }
            let bgra = if multi_tap {
                let u0 = (x as f32 - ox) * inv_bw;
                let u1 = ((x + 1) as f32 - ox) * inv_bw;
                sample_bgra_downsampled(
                    tile_data,
                    &sprite.tile,
                    [u0, v0, u1, v1],
                    [taps_x, taps_y],
                )
            } else {
                let u_mid = (px - ox) * inv_bw;
                sample_bgra_bilinear(tile_data, &sprite.tile, u_mid, v_mid)
            };
            let src = pack_polychrome_bgra(bgra, factor, grayscale);
            if src >> 24 != 0 {
                *dst = blend_premul_pixel(*dst, src);
            }
        }
    }
}

#[cfg(test)]
#[path = "rasterizer_tests.rs"]
mod tests;
