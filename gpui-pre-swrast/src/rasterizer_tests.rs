//! Unit and property-based pixel verification tests for [`super::SceneRasterizer`].

use std::borrow::Cow;

use anyhow::Result;
use gpui::{
    AtlasKey, AtlasTile, BorderStyle, Bounds, ColorSpace, ContentMask, Corners, DevicePixels,
    Edges, FontId, GlyphId, Hsla, ImageId, MonochromeSprite, PaintedPath, PathBuilder, Pixels,
    PlatformAtlas, Point, PolychromeSprite, Quad, Radians, RenderGlyphParams, RenderImageParams,
    ScaledPixels, Scene, Shadow, Size, SpriteAnimationId, SubpixelSprite, TransformationMatrix,
    Underline, checkerboard, hsla, linear_color_stop, linear_gradient, pattern_slash, point, px,
    size,
};

use super::*;

fn scaled_bounds(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
    Bounds {
        origin: Point {
            x: ScaledPixels(x),
            y: ScaledPixels(y),
        },
        size: Size {
            width: ScaledPixels(w),
            height: ScaledPixels(h),
        },
    }
}

fn unpack_argb(pixel: u32) -> (u8, u8, u8, u8) {
    (
        ((pixel >> 24) & 0xFF) as u8,
        ((pixel >> 16) & 0xFF) as u8,
        ((pixel >> 8) & 0xFF) as u8,
        (pixel & 0xFF) as u8,
    )
}

fn assert_premultiplied_invariant(fb: &[u32]) {
    for (idx, &px_val) in fb.iter().enumerate() {
        let (a, r, g, b) = unpack_argb(px_val);
        assert!(
            r <= a && g <= a && b <= a,
            "pixel {idx} ({px_val:#010x}) violated premultiplied invariant: A={a}, R={r}, G={g}, B={b}"
        );
    }
}

#[test]
fn raw_background_abi_decodes_solid_linear_gradient_slash_and_checkerboard() {
    let solid_bg: Background = gpui::red().into();
    let raw_solid = decode_background(&solid_bg);
    assert_eq!(raw_solid.tag, 0);
    assert_eq!(raw_solid.solid, gpui::red());

    let stop0 = linear_color_stop(hsla(0.1, 0.5, 0.4, 0.8), 0.15);
    let stop1 = linear_color_stop(hsla(0.6, 0.8, 0.6, 0.9), 0.85);
    let grad = linear_gradient(135.0, stop0, stop1).color_space(ColorSpace::Oklab);
    let raw_grad = decode_background(&grad);
    assert_eq!(raw_grad.tag, 1);
    assert_eq!(raw_grad.color_space, 1);
    assert!((raw_grad.gradient_angle_or_pattern_height - 135.0).abs() < 1e-6);
    assert_eq!(raw_grad.colors[0], stop0);
    assert_eq!(raw_grad.colors[1], stop1);

    let slash = pattern_slash(gpui::blue(), 2.0, 4.0);
    assert_eq!(decode_background(&slash).tag, 2);

    let checker = checkerboard(gpui::green(), 8.0);
    let raw_checker = decode_background(&checker);
    assert_eq!(raw_checker.tag, 3);
    assert!((raw_checker.gradient_angle_or_pattern_height - 8.0).abs() < 1e-6);
}

#[test]
fn transparent_rounded_quad_has_zero_alpha_outside_corners_and_smooth_aa_ring() {
    let mut rasterizer = SceneRasterizer::new();
    let atlas = CpuAtlas::new();
    let mut scene = Scene::default();
    let bounds = scaled_bounds(4.0, 4.0, 40.0, 24.0);
    scene.insert_primitive(Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds,
        content_mask: ContentMask { bounds },
        background: gpui::red().into(),
        border_color: Hsla::default(),
        corner_radii: Corners::all(ScaledPixels(8.0)),
        border_widths: Edges::default(),
    });
    scene.finish();

    let mut fb = vec![0u32; 48 * 32];
    rasterizer.draw_scene(
        &scene,
        &atlas,
        &mut fb,
        Size {
            width: DevicePixels(48),
            height: DevicePixels(32),
        },
        true,
    );

    assert_premultiplied_invariant(&fb);
    // Outside padding and cut-away rounded corners must stay 100% transparent (zero black fringe).
    assert_eq!(fb[0], 0x0000_0000);
    assert_eq!(fb[4 * 48 + 4], 0x0000_0000);
    assert_eq!(fb[4 * 48 + 43], 0x0000_0000);
    assert_eq!(fb[27 * 48 + 4], 0x0000_0000);
    assert_eq!(fb[27 * 48 + 43], 0x0000_0000);
    // Center pixel must be opaque pure red.
    assert_eq!(fb[16 * 48 + 24], 0xFFFF_0000);
    // Corner arc diagonal must contain partial-alpha antialiased pixels.
    let mut saw_partial_aa = false;
    for y in 4..12 {
        for x in 4..12 {
            let (a, r, g, b) = unpack_argb(fb[y * 48 + x]);
            if a > 0 && a < 255 {
                saw_partial_aa = true;
                assert_eq!(r, a);
                assert_eq!(g, 0);
                assert_eq!(b, 0);
            }
        }
    }
    assert!(
        saw_partial_aa,
        "expected antialiased arc pixels on rounded corner"
    );
}

#[test]
fn solid_and_dashed_borders_and_gradients_render_accurately() {
    let mut rasterizer = SceneRasterizer::new();
    let atlas = CpuAtlas::new();
    let mut scene = Scene::default();
    let bounds = scaled_bounds(2.0, 2.0, 60.0, 30.0);
    scene.insert_primitive(Quad {
        order: 0,
        border_style: BorderStyle::Dashed,
        bounds,
        content_mask: ContentMask { bounds },
        background: linear_gradient(
            90.0,
            linear_color_stop(gpui::red(), 0.0),
            linear_color_stop(gpui::blue(), 1.0),
        ),
        border_color: gpui::green(),
        corner_radii: Corners::all(ScaledPixels(6.0)),
        border_widths: Edges::all(ScaledPixels(2.0)),
    });
    scene.finish();

    let mut fb = vec![0u32; 64 * 34];
    rasterizer.draw_scene(
        &scene,
        &atlas,
        &mut fb,
        Size {
            width: DevicePixels(64),
            height: DevicePixels(34),
        },
        false,
    );

    assert_premultiplied_invariant(&fb);
    // Left interior of 90-deg red->blue gradient should be red-dominant; right interior blue-dominant.
    let (_, r_left, _, b_left) = unpack_argb(fb[17 * 64 + 10]);
    let (_, r_right, _, b_right) = unpack_argb(fb[17 * 64 + 54]);
    assert!(r_left > 180 && b_left < 80);
    assert!(b_right > 180 && r_right < 80);

    // Top straight border row (`y = 3`) must alternate between CSS green (`#008000`, G ~= 128)
    // dashes and red->blue gradient gaps (`G ~= 0`, `R + B > 100`).
    let mut dash_pixels = 0;
    let mut gap_pixels = 0;
    for x in 10..54 {
        let (_, r, g, b) = unpack_argb(fb[3 * 64 + x]);
        if g >= 100 && r < 20 && b < 20 {
            dash_pixels += 1;
        } else if g < 20 && (r as u16 + b as u16) > 100 {
            gap_pixels += 1;
        }
    }
    assert!(
        dash_pixels > 15 && gap_pixels > 8,
        "expected alternating green dashes and gradient gaps, got dash={dash_pixels}, gap={gap_pixels}"
    );
}

#[test]
fn drop_shadow_span_optimization_matches_exact_formula_and_fades_monotonically() {
    let mut rasterizer = SceneRasterizer::new();
    let atlas = CpuAtlas::new();
    let mut scene = Scene::default();
    let outer = scaled_bounds(0.0, 0.0, 80.0, 48.0);
    let shape = scaled_bounds(12.0, 12.0, 56.0, 24.0);
    let radii = Corners::all(ScaledPixels(6.0));
    let shadow_color = hsla(0.0, 0.0, 0.0, 0.5);
    scene.insert_primitive(Shadow {
        order: 0,
        blur_radius: ScaledPixels(4.0),
        bounds: outer,
        corner_radii: radii,
        content_mask: ContentMask { bounds: outer },
        color: shadow_color,
        shape_bounds: shape,
        shape_corner_radii: radii,
        inset: false.into(),
        pad: 0,
    });
    scene.finish();

    let mut fb = vec![0u32; 80 * 48];
    rasterizer.draw_scene(
        &scene,
        &atlas,
        &mut fb,
        Size {
            width: DevicePixels(80),
            height: DevicePixels(48),
        },
        true,
    );
    assert_premultiplied_invariant(&fb);

    // Verify horizontal falloff from shape center (`x = 40`) out to left margin (`x = 0`).
    let mut prev_a = 255u8;
    for x in (0..=40).rev() {
        let (a, _, _, _) = unpack_argb(fb[24 * 80 + x]);
        assert!(
            a <= prev_a,
            "shadow alpha not monotonic at x={x}: {a} > {prev_a}"
        );
        prev_a = a;
    }
    assert!(unpack_argb(fb[24 * 80 + 40]).0 > 100);
    assert!(unpack_argb(fb[24 * 80]).0 < 15);

    // Verify the plateau fast-path pixels match per-pixel `eval_blurred_rounded_rect` exactly.
    let blur = prepare_blurred_rounded_rect(shape.size, radii, 4.0);
    let rgba = hsla_to_rgba(shadow_color);
    for y in [8, 12, 24, 36] {
        let cy = (y as f32 + 0.5) - 24.0;
        for x in 0..80 {
            let cx = (x as f32 + 0.5) - 40.0;
            let expected = pack_premul_rgba_f32(rgba, eval_blurred_rounded_rect(cx, cy, &blur));
            assert_eq!(fb[y * 80 + x], expected, "mismatch at ({x}, {y})");
        }
    }
}

#[test]
fn vector_path_fills_triangle_and_respects_content_mask() -> Result<()> {
    let mut builder = PathBuilder::fill();
    builder.move_to(point(px(4.0), px(4.0)));
    builder.line_to(point(px(28.0), px(4.0)));
    builder.line_to(point(px(28.0), px(28.0)));
    builder.close();
    let path = builder.build()?;

    let mask = ContentMask {
        bounds: Bounds {
            origin: point(px(0.0), px(0.0)),
            size: size(px(32.0), px(32.0)),
        },
    };
    let mut scene = Scene::default();
    scene.insert_primitive(PaintedPath::new(path, 1.0, mask, gpui::blue().into()));
    scene.finish();

    let mut rasterizer = SceneRasterizer::new();
    let atlas = CpuAtlas::new();
    let mut fb = vec![0u32; 32 * 32];
    rasterizer.draw_scene(
        &scene,
        &atlas,
        &mut fb,
        Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        },
        true,
    );

    assert_premultiplied_invariant(&fb);
    // Upper-right interior of triangle `(22, 8)` must be opaque blue.
    assert_eq!(fb[8 * 32 + 22], 0xFF00_00FF);
    // Lower-left exterior `(8, 22)` must remain transparent.
    assert_eq!(fb[22 * 32 + 8], 0x0000_0000);
    Ok(())
}

#[test]
fn straight_and_wavy_underlines_render_inside_bounds() {
    let mut scene = Scene::default();
    let b1 = scaled_bounds(2.0, 2.0, 28.0, 2.0);
    scene.insert_primitive(Underline {
        order: 0,
        pad: 0,
        bounds: b1,
        content_mask: ContentMask { bounds: b1 },
        color: gpui::red(),
        thickness: ScaledPixels(2.0),
        wavy: false.into(),
    });
    let b2 = scaled_bounds(2.0, 10.0, 28.0, 6.0);
    scene.insert_primitive(Underline {
        order: 1,
        pad: 0,
        bounds: b2,
        content_mask: ContentMask { bounds: b2 },
        color: gpui::green(),
        thickness: ScaledPixels(2.0),
        wavy: true.into(),
    });
    scene.finish();

    let mut rasterizer = SceneRasterizer::new();
    let atlas = CpuAtlas::new();
    let mut fb = vec![0u32; 32 * 20];
    rasterizer.draw_scene(
        &scene,
        &atlas,
        &mut fb,
        Size {
            width: DevicePixels(32),
            height: DevicePixels(20),
        },
        true,
    );

    assert_premultiplied_invariant(&fb);
    assert_eq!(fb[2 * 32 + 10], 0xFFFF_0000);
    let fb_ref = &fb;
    let wavy_lit = (10..16)
        .flat_map(|y| (2..30).map(move |x| fb_ref[y * 32 + x]))
        .filter(|&p| p >> 24 > 0)
        .count();
    assert!(wavy_lit > 20);
}

#[test]
fn monochrome_and_subpixel_sprites_render_aligned_rotated_and_subpixel_blended() -> Result<()> {
    let atlas = CpuAtlas::new();
    let mono_key = AtlasKey::Glyph(RenderGlyphParams {
        font_id: FontId(0),
        glyph_id: GlyphId(1),
        font_size: Pixels::from(12.0),
        subpixel_variant: Point { x: 0, y: 0 },
        scale_factor: 1.0,
        is_emoji: false,
        subpixel_rendering: false,
        dilation: 0,
    });
    // 4x2 horizontal bar of opaque coverage.
    let mono_tile: AtlasTile = atlas
        .get_or_insert_with(mono_key, &mut || {
            Ok(Some((
                Size {
                    width: DevicePixels(4),
                    height: DevicePixels(2),
                },
                Cow::Owned(vec![255u8; 8]),
            )))
        })?
        .expect("mono tile");

    let sub_key = AtlasKey::Glyph(RenderGlyphParams {
        font_id: FontId(0),
        glyph_id: GlyphId(2),
        font_size: Pixels::from(12.0),
        subpixel_variant: Point { x: 0, y: 0 },
        scale_factor: 1.0,
        is_emoji: false,
        subpixel_rendering: true,
        dilation: 0,
    });
    // 2x2 subpixel mask in BGRA layout (`B=64, G=128, R=255, A=255`).
    let sub_tile: AtlasTile = atlas
        .get_or_insert_with(sub_key, &mut || {
            Ok(Some((
                Size {
                    width: DevicePixels(2),
                    height: DevicePixels(2),
                },
                Cow::Owned([64u8, 128, 255, 255].repeat(4)),
            )))
        })?
        .expect("subpixel tile");

    let full_mask = ContentMask {
        bounds: scaled_bounds(0.0, 0.0, 32.0, 32.0),
    };
    let mut scene = Scene::default();
    // Background card on left half (`x in 0..16`), transparent on right half (`x in 16..32`).
    scene.insert_primitive(Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds: scaled_bounds(0.0, 0.0, 16.0, 32.0),
        content_mask: full_mask,
        background: gpui::white().into(),
        border_color: Hsla::default(),
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
    });
    // 1:1 aligned monochrome glyph at `(2, 2)`.
    scene.insert_primitive(MonochromeSprite {
        order: 1,
        animation: SpriteAnimationId::NONE,
        tile: mono_tile,
        bounds: scaled_bounds(2.0, 2.0, 4.0, 2.0),
        content_mask: full_mask,
        color: gpui::black(),
        transformation: TransformationMatrix::unit(),
    });
    // 90-degree rotated monochrome sprite around origin translated to `(24, 8)`:
    // local `[0..4, 0..2]` rotated +90 deg becomes `x in [-2..0] + 24 = [22..24]`, `y in [0..4] + 8 = [8..12]`.
    let rot = TransformationMatrix::unit()
        .translate(Point::new(ScaledPixels(24.0), ScaledPixels(8.0)))
        .rotate(Radians(std::f32::consts::FRAC_PI_2));
    scene.insert_primitive(MonochromeSprite {
        order: 2,
        animation: SpriteAnimationId::NONE,
        tile: mono_tile,
        bounds: scaled_bounds(0.0, 0.0, 4.0, 2.0),
        content_mask: full_mask,
        color: gpui::red(),
        transformation: rot,
    });
    // Subpixel glyph over opaque white card `(2, 10)` and over transparent background `(20, 20)`.
    scene.insert_primitive(SubpixelSprite {
        order: 3,
        pad: 0,
        tile: sub_tile,
        bounds: scaled_bounds(2.0, 10.0, 2.0, 2.0),
        content_mask: full_mask,
        color: gpui::black(),
        transformation: TransformationMatrix::unit(),
    });
    scene.insert_primitive(SubpixelSprite {
        order: 4,
        pad: 0,
        tile: sub_tile,
        bounds: scaled_bounds(20.0, 20.0, 2.0, 2.0),
        content_mask: full_mask,
        color: gpui::white(),
        transformation: TransformationMatrix::unit(),
    });
    scene.finish();

    let mut rasterizer = SceneRasterizer::new();
    let mut fb = vec![0u32; 32 * 32];
    rasterizer.draw_scene(
        &scene,
        &atlas,
        &mut fb,
        Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        },
        true,
    );

    assert_premultiplied_invariant(&fb);
    // 1:1 black mono glyph over white card -> pure black.
    assert_eq!(fb[2 * 32 + 3], 0xFF00_0000);
    // Rotated 4x2 -> 2x4 vertical red bar at `x=22..24, y=8..12`.
    assert_eq!(fb[10 * 32 + 23], 0xFFFF_0000);
    assert_eq!(fb[9 * 32 + 26], 0x0000_0000);
    // Subpixel black glyph over white (`R_mask=255, G_mask=128, B_mask=64`) attenuates R most, B least.
    let (a_sub, r_sub, g_sub, b_sub) = unpack_argb(fb[10 * 32 + 2]);
    assert_eq!(a_sub, 255);
    assert!(r_sub < g_sub && g_sub < b_sub);
    // Subpixel white glyph over transparent background collapses to neutral gray premultiplied alpha.
    let (a_tr, r_tr, g_tr, b_tr) = unpack_argb(fb[20 * 32 + 20]);
    assert!(a_tr > 80);
    assert_eq!(r_tr, g_tr);
    assert_eq!(g_tr, b_tr);
    Ok(())
}

#[test]
fn polychrome_sprite_supports_subtile_cover_crop_rounded_clip_grayscale_and_downsampling()
-> Result<()> {
    let atlas = CpuAtlas::new();
    // Build an 8x8 BGRA image where the left 4 columns are pure blue and right 4 columns are pure red.
    let mut bgra = Vec::with_capacity(8 * 8 * 4);
    for _y in 0..8 {
        for x in 0..8 {
            if x < 4 {
                bgra.extend_from_slice(&[255, 0, 0, 255]); // Blue in BGRA
            } else {
                bgra.extend_from_slice(&[0, 0, 255, 255]); // Red in BGRA
            }
        }
    }
    let full_tile = atlas
        .get_or_insert_with(
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(99),
                frame_index: 0,
            }),
            &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(8),
                        height: DevicePixels(8),
                    },
                    Cow::Owned(bgra.clone()),
                )))
            },
        )?
        .expect("image tile");

    // Sub-tile cropped to the right red half (`origin.x = 4, width = 4`), simulating `ObjectFit::Cover`.
    let right_sub_tile = AtlasTile {
        bounds: Bounds {
            origin: Point {
                x: DevicePixels(4),
                y: DevicePixels(0),
            },
            size: Size {
                width: DevicePixels(4),
                height: DevicePixels(8),
            },
        },
        ..full_tile
    };

    let mask = ContentMask {
        bounds: scaled_bounds(0.0, 0.0, 32.0, 32.0),
    };
    let mut scene = Scene::default();
    // 1. Sub-tile upscale with rounded corners at `(0, 0, 12, 12)`.
    scene.insert_primitive(PolychromeSprite {
        order: 0,
        pad: 0,
        tile: right_sub_tile,
        grayscale: false.into(),
        opacity: 1.0,
        bounds: scaled_bounds(0.0, 0.0, 12.0, 12.0),
        content_mask: mask,
        corner_radii: Corners::all(ScaledPixels(4.0)),
    });
    // 2. 4x downsampled grayscale thumbnail of full tile (half blue + half red) at `(16, 0, 2, 2)`.
    scene.insert_primitive(PolychromeSprite {
        order: 1,
        pad: 0,
        tile: full_tile,
        grayscale: true.into(),
        opacity: 1.0,
        bounds: scaled_bounds(16.0, 0.0, 2.0, 2.0),
        content_mask: mask,
        corner_radii: Corners::default(),
    });
    scene.finish();

    let mut rasterizer = SceneRasterizer::new();
    let mut fb = vec![0u32; 32 * 32];
    rasterizer.draw_scene(
        &scene,
        &atlas,
        &mut fb,
        Size {
            width: DevicePixels(32),
            height: DevicePixels(32),
        },
        true,
    );

    assert_premultiplied_invariant(&fb);
    // Rounded corner at `(0, 0)` clipped to transparent; center `(6, 6)` is pure red from right sub-tile.
    assert_eq!(fb[0], 0x0000_0000);
    assert_eq!(fb[6 * 32 + 6], 0xFFFF_0000);
    // Grayscale thumbnail has equal R, G, B channels.
    let (ga, gr, gg, gb) = unpack_argb(fb[16]);
    assert_eq!(ga, 255);
    assert_eq!(gr, gg);
    assert_eq!(gg, gb);
    assert!(gr > 10);
    Ok(())
}

#[test]
fn property_premultiplied_alpha_and_clip_mask_invariants_hold_for_arbitrary_scenes() -> Result<()> {
    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 32) as u32
        }
        fn next_f32(&mut self) -> f32 {
            (self.next_u32() as f32) / (u32::MAX as f32)
        }
        fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next_f32()
        }
        fn next_color(&mut self) -> Hsla {
            hsla(
                self.next_f32(),
                self.next_f32(),
                self.next_f32(),
                self.next_f32(),
            )
        }
        fn next_bounds(&mut self, w: i32, h: i32) -> Bounds<ScaledPixels> {
            scaled_bounds(
                self.range_f32(-8.0, w as f32 + 4.0),
                self.range_f32(-8.0, h as f32 + 4.0),
                self.range_f32(1.0, w as f32),
                self.range_f32(1.0, h as f32),
            )
        }
    }

    let mut rng = XorShift64(0xC0FF_EE42_9977_1357);
    let mut rasterizer = SceneRasterizer::new();
    let atlas = CpuAtlas::new();

    let glyph_tile = atlas
        .get_or_insert_with(
            AtlasKey::Glyph(RenderGlyphParams {
                font_id: FontId(0),
                glyph_id: GlyphId(77),
                font_size: Pixels::from(14.0),
                subpixel_variant: Point { x: 0, y: 0 },
                scale_factor: 1.0,
                is_emoji: false,
                subpixel_rendering: true,
                dilation: 0,
            }),
            &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(6),
                        height: DevicePixels(8),
                    },
                    Cow::Owned(
                        (0..6 * 8 * 4)
                            .map(|i| ((i * 37) & 0xFF) as u8)
                            .collect::<Vec<u8>>(),
                    ),
                )))
            },
        )?
        .expect("glyph tile");

    let img_tile = atlas
        .get_or_insert_with(
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(88),
                frame_index: 0,
            }),
            &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(10),
                        height: DevicePixels(10),
                    },
                    Cow::Owned(
                        (0..10 * 10 * 4)
                            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
                            .collect::<Vec<u8>>(),
                    ),
                )))
            },
        )?
        .expect("image tile");

    let mut fb = Vec::new();
    for case_idx in 0..160 {
        let w = 24 + (rng.next_u32() % 48) as i32;
        let h = 24 + (rng.next_u32() % 48) as i32;
        let transparent = (case_idx % 2) == 0;
        rasterizer.set_subpixel_layout((case_idx % 3) == 0);

        // Integer-aligned content mask strictly inside the viewport so exterior pixels must stay untouched.
        let mx0 = (2 + (rng.next_u32() % 6)) as i32;
        let my0 = (2 + (rng.next_u32() % 6)) as i32;
        let mx1 = w - (2 + (rng.next_u32() % 6)) as i32;
        let my1 = h - (2 + (rng.next_u32() % 6)) as i32;
        let mask = ContentMask {
            bounds: scaled_bounds(
                mx0 as f32,
                my0 as f32,
                (mx1 - mx0) as f32,
                (my1 - my0) as f32,
            ),
        };

        let mut scene = Scene::default();
        let shape_b = rng.next_bounds(w, h);
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(rng.range_f32(0.0, 10.0)),
            bounds: rng.next_bounds(w, h),
            corner_radii: Corners::all(ScaledPixels(rng.range_f32(0.0, 8.0))),
            content_mask: mask,
            color: rng.next_color(),
            shape_bounds: shape_b,
            shape_corner_radii: Corners::all(ScaledPixels(rng.range_f32(0.0, 8.0))),
            inset: ((rng.next_u32() & 1) != 0).into(),
            pad: 0,
        });

        for _ in 0..4 {
            let bg = match rng.next_u32() % 4 {
                0 => rng.next_color().into(),
                1 => {
                    let c0 = rng.next_color();
                    let p0 = rng.range_f32(0.0, 0.5);
                    let c1 = rng.next_color();
                    let p1 = rng.range_f32(0.5, 1.0);
                    let g = linear_gradient(
                        rng.range_f32(0.0, 360.0),
                        linear_color_stop(c0, p0),
                        linear_color_stop(c1, p1),
                    );
                    if (rng.next_u32() & 1) == 0 {
                        g
                    } else {
                        g.color_space(ColorSpace::Oklab)
                    }
                }
                2 => {
                    let col = rng.next_color();
                    let pw = rng.range_f32(1.0, 4.0);
                    let pi = rng.range_f32(1.0, 4.0);
                    pattern_slash(col, pw, pi)
                }
                _ => {
                    let col = rng.next_color();
                    checkerboard(col, rng.range_f32(2.0, 8.0))
                }
            };
            scene.insert_primitive(Quad {
                order: 0,
                border_style: if (rng.next_u32() & 1) == 0 {
                    BorderStyle::Solid
                } else {
                    BorderStyle::Dashed
                },
                bounds: rng.next_bounds(w, h),
                content_mask: mask,
                background: bg,
                border_color: rng.next_color(),
                corner_radii: Corners {
                    top_left: ScaledPixels(rng.range_f32(0.0, 10.0)),
                    top_right: ScaledPixels(rng.range_f32(0.0, 10.0)),
                    bottom_right: ScaledPixels(rng.range_f32(0.0, 10.0)),
                    bottom_left: ScaledPixels(rng.range_f32(0.0, 10.0)),
                },
                border_widths: Edges {
                    top: ScaledPixels(rng.range_f32(0.0, 4.0)),
                    right: ScaledPixels(rng.range_f32(0.0, 4.0)),
                    bottom: ScaledPixels(rng.range_f32(0.0, 4.0)),
                    left: ScaledPixels(rng.range_f32(0.0, 4.0)),
                },
            });
        }

        scene.insert_primitive(Underline {
            order: 0,
            pad: 0,
            bounds: rng.next_bounds(w, h),
            content_mask: mask,
            color: rng.next_color(),
            thickness: ScaledPixels(rng.range_f32(1.0, 3.0)),
            wavy: ((rng.next_u32() & 1) != 0).into(),
        });

        scene.insert_primitive(SubpixelSprite {
            order: 0,
            pad: 0,
            tile: glyph_tile,
            bounds: rng.next_bounds(w, h),
            content_mask: mask,
            color: rng.next_color(),
            transformation: TransformationMatrix::unit().rotate(Radians(rng.range_f32(-1.0, 1.0))),
        });

        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            tile: img_tile,
            grayscale: ((rng.next_u32() & 1) != 0).into(),
            opacity: rng.next_f32(),
            bounds: rng.next_bounds(w, h),
            content_mask: mask,
            corner_radii: Corners::all(ScaledPixels(rng.range_f32(0.0, 6.0))),
        });
        scene.finish();

        fb.resize((w * h) as usize, 0);
        rasterizer.draw_scene(
            &scene,
            &atlas,
            &mut fb,
            Size {
                width: DevicePixels(w),
                height: DevicePixels(h),
            },
            transparent,
        );

        // Invariant 1: Every pixel satisfies premultiplied ARGB (`R, G, B <= A`, and `A == 255` when opaque).
        assert_premultiplied_invariant(&fb);
        let clear_expected = if transparent {
            0x0000_0000
        } else {
            0xFF00_0000
        };
        if !transparent {
            assert!(fb.iter().all(|&p| (p >> 24) == 0xFF));
        }

        // Invariant 2: No primitive ever leaks outside `content_mask`.
        for y in 0..h {
            for x in 0..w {
                if x < mx0 || x >= mx1 || y < my0 || y >= my1 {
                    let actual = fb[(y * w + x) as usize];
                    assert_eq!(
                        actual, clear_expected,
                        "case {case_idx}: pixel ({x}, {y}) leaked outside content_mask [{mx0}..{mx1}, {my0}..{my1}]: {actual:#010x}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn strided_framebuffer_preserves_row_padding_and_matches_tight_layout() {
    let mut rasterizer = SceneRasterizer::new();
    let atlas = CpuAtlas::new();
    let mut scene = Scene::default();
    let bounds = scaled_bounds(3.0, 2.0, 21.0, 14.0);
    scene.insert_primitive(Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds,
        content_mask: ContentMask { bounds },
        background: hsla(0.58, 0.85, 0.5, 0.75).into(),
        border_color: gpui::white(),
        corner_radii: Corners::all(ScaledPixels(4.0)),
        border_widths: Edges::all(ScaledPixels(1.5)),
    });
    scene.finish();

    let w = 29usize;
    let h = 20usize;
    let stride = 40usize;
    let size = Size {
        width: DevicePixels(w as i32),
        height: DevicePixels(h as i32),
    };

    for transparent in [true, false] {
        let mut tight = vec![0u32; w * h];
        rasterizer.draw_scene(&scene, &atlas, &mut tight, size, transparent);

        const SENTINEL: u32 = 0xDEAD_BEEF;
        let mut strided = vec![SENTINEL; stride * h];
        rasterizer.draw_scene_strided(&scene, &atlas, &mut strided, size, stride, transparent);

        for y in 0..h {
            for x in 0..w {
                assert_eq!(
                    strided[y * stride + x],
                    tight[y * w + x],
                    "pixel ({x}, {y}) diverged in strided mode (transparent={transparent})"
                );
            }
            for x in w..stride {
                assert_eq!(
                    strided[y * stride + x],
                    SENTINEL,
                    "padding pixel ({x}, {y}) was overwritten"
                );
            }
        }
    }
}

#[test]
fn linear_monochrome_mode_matches_metal_shader_without_gamma_boost() -> Result<()> {
    let atlas = CpuAtlas::new();
    let glyph_tile = atlas
        .get_or_insert_with(
            AtlasKey::Glyph(RenderGlyphParams {
                font_id: FontId(0),
                glyph_id: GlyphId(99),
                font_size: Pixels::from(14.0),
                subpixel_variant: Point { x: 0, y: 0 },
                scale_factor: 2.0,
                is_emoji: false,
                subpixel_rendering: false,
                dilation: 0,
            }),
            &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(4),
                        height: DevicePixels(4),
                    },
                    Cow::Owned(vec![128u8; 16]),
                )))
            },
        )?
        .expect("glyph tile");

    let mut scene = Scene::default();
    let bounds = scaled_bounds(2.0, 2.0, 4.0, 4.0);
    scene.insert_primitive(MonochromeSprite {
        order: 0,
        bounds,
        content_mask: ContentMask { bounds },
        color: gpui::white(),
        tile: glyph_tile,
        transformation: TransformationMatrix::unit(),
        animation: SpriteAnimationId::NONE,
    });
    scene.finish();

    let mut linear = SceneRasterizer::new();
    linear.set_apply_font_gamma(false);
    let mut fb_linear = vec![0u32; 8 * 8];
    linear.draw_scene(
        &scene,
        &atlas,
        &mut fb_linear,
        Size {
            width: DevicePixels(8),
            height: DevicePixels(8),
        },
        true,
    );

    let (a, r, g, b) = unpack_argb(fb_linear[3 * 8 + 3]);
    assert_eq!((a, r, g, b), (128, 128, 128, 128));
    assert_premultiplied_invariant(&fb_linear);

    atlas.clear();
    assert_eq!(atlas.texture_bytes(glyph_tile.texture_id), 0);
    Ok(())
}

#[cfg(feature = "test-support")]
#[test]
fn native_view_batch_erases_underlying_pixels_to_transparent() {
    let mut rasterizer = SceneRasterizer::new();
    let atlas = CpuAtlas::new();
    let mut scene = Scene::default();
    let full = scaled_bounds(0.0, 0.0, 16.0, 16.0);
    scene.insert_primitive(Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds: full,
        content_mask: ContentMask { bounds: full },
        background: gpui::blue().into(),
        border_color: Hsla::default(),
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
    });
    let hole = scaled_bounds(4.0, 4.0, 8.0, 8.0);
    scene.insert_primitive(gpui::PaintNativeView {
        order: 1,
        id: gpui::NativeViewId::for_test(1),
        hitbox_id: gpui::HitboxId::placeholder(),
        bounds: hole,
        content_mask: ContentMask { bounds: full },
        background: Hsla::default(),
    });
    scene.finish();

    let mut fb = vec![0u32; 16 * 16];
    rasterizer.draw_scene(
        &scene,
        &atlas,
        &mut fb,
        Size {
            width: DevicePixels(16),
            height: DevicePixels(16),
        },
        false,
    );

    // Pixels inside the native view rect must be punched out to fully transparent.
    assert_eq!(fb[8 * 16 + 8], 0x0000_0000);
    // Pixels outside remain opaque blue.
    assert_eq!(fb[16 + 1], 0xFF00_00FF);
}

#[test]
fn opaque_blend_preserves_full_alpha_for_all_source_alphas() {
    for sa in 0u32..=255 {
        let src = (sa << 24) | ((sa / 2) << 16) | ((sa / 3) << 8) | (sa / 4);
        let dst = 0xFF33_6699;
        let out = blend_premul_pixel(dst, src);
        assert_eq!(out >> 24, 255, "alpha dropped below 255 for sa={sa}");
    }
}

#[test]
fn bordered_solid_quad_fast_path_is_bit_exact_with_general_fragment_evaluator() {
    let w = 96usize;
    let h = 64usize;
    let viewport = ClipRect {
        x0: 0,
        y0: 0,
        x1: w as i32,
        y1: h as i32,
    };
    let full_mask = ContentMask {
        bounds: scaled_bounds(0.0, 0.0, w as f32, h as f32),
    };

    let cases = [
        // Uniform solid border + rounded corners + opaque background.
        (
            BorderStyle::Solid,
            Corners::all(ScaledPixels(12.0)),
            Edges::all(ScaledPixels(1.5)),
            gpui::hsla(0.6, 0.25, 0.96, 1.0),
        ),
        // Asymmetric border widths + mixed corner radii + translucent background.
        (
            BorderStyle::Solid,
            Corners {
                top_left: ScaledPixels(16.0),
                top_right: ScaledPixels(4.0),
                bottom_right: ScaledPixels(10.0),
                bottom_left: ScaledPixels(0.0),
            },
            Edges {
                top: ScaledPixels(2.0),
                right: ScaledPixels(1.0),
                bottom: ScaledPixels(3.0),
                left: ScaledPixels(0.0),
            },
            gpui::hsla(0.1, 0.5, 0.5, 0.5),
        ),
        // Transparent background + dashed rounded border.
        (
            BorderStyle::Dashed,
            Corners::all(ScaledPixels(8.0)),
            Edges::all(ScaledPixels(2.0)),
            gpui::hsla(0.0, 0.0, 0.0, 0.0),
        ),
    ];

    for (case_idx, (border_style, corner_radii, border_widths, bg_color)) in
        cases.into_iter().enumerate()
    {
        let quad = Quad {
            order: 0,
            border_style,
            bounds: scaled_bounds(6.25, 5.5, 81.5, 51.0),
            content_mask: full_mask,
            background: bg_color.into(),
            border_color: gpui::hsla(0.6, 0.6, 0.45, 0.85),
            corner_radii,
            border_widths,
        };

        let mut fast_fb = vec![0xFF22_3344; w * h];
        let mut fast_canvas = Canvas {
            pixels: &mut fast_fb,
            stride: w,
            viewport,
        };
        draw_quad(&mut fast_canvas, &quad);

        let mut ref_fb = vec![0xFF22_3344; w * h];
        let bg = PreparedBackground::new(&quad.background, quad.bounds);
        let border_rgba = hsla_to_rgba(quad.border_color);
        let unrounded = !has_rounded_corners(quad.corner_radii);
        let clip =
            ClipRect::from_bounds_intersected(quad.bounds, quad.content_mask.bounds, viewport)
                .expect("valid clip");
        for y in clip.y0..clip.y1 {
            let py = y as f32 + 0.5;
            for x in clip.x0..clip.x1 {
                let px = x as f32 + 0.5;
                let src = eval_quad_fragment(&quad, &bg, border_rgba, unrounded, px, py);
                if src >> 24 != 0 {
                    let dst = &mut ref_fb[(y as usize) * w + (x as usize)];
                    *dst = blend_premul_pixel(*dst, src);
                }
            }
        }

        assert_eq!(
            fast_fb, ref_fb,
            "bordered quad fast path diverged from reference evaluator on case {case_idx}"
        );
    }
}

#[test]
fn dirty_rect_incremental_draw_matches_full_redraw_pixel_for_pixel() -> Result<()> {
    let atlas = CpuAtlas::new();
    let img_key = AtlasKey::Image(gpui::RenderImageParams {
        image_id: gpui::ImageId(77),
        frame_index: 0,
    });
    let mut img_pixels = Vec::with_capacity(32 * 24 * 4);
    for y in 0..24u8 {
        for x in 0..32u8 {
            img_pixels.extend_from_slice(&[x * 7, y * 9, 180, 255]);
        }
    }
    let img_tile = atlas
        .get_or_insert_with(img_key.clone(), &mut || {
            Ok(Some((
                Size {
                    width: DevicePixels(32),
                    height: DevicePixels(24),
                },
                Cow::Owned(img_pixels.clone()),
            )))
        })?
        .expect("image tile");

    let w = 240usize;
    let h = 160usize;
    let size = Size {
        width: DevicePixels(w as i32),
        height: DevicePixels(h as i32),
    };
    let full_mask = ContentMask {
        bounds: scaled_bounds(0.0, 0.0, w as f32, h as f32),
    };

    let build_panel = |cursor_on: bool, hovered_row: usize| -> Scene {
        let mut scene = Scene::default();
        // Panel card with rounded border.
        scene.insert_primitive(Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds: scaled_bounds(4.0, 4.0, 232.0, 152.0),
            content_mask: full_mask,
            background: gpui::hsla(0.0, 0.0, 0.98, 1.0).into(),
            border_color: gpui::hsla(0.0, 0.0, 0.85, 1.0),
            corner_radii: Corners::all(ScaledPixels(12.0)),
            border_widths: Edges::all(ScaledPixels(1.0)),
        });
        // Search box + optional blinking cursor.
        scene.insert_primitive(Quad {
            order: 1,
            border_style: BorderStyle::Solid,
            bounds: scaled_bounds(12.0, 12.0, 140.0, 24.0),
            content_mask: full_mask,
            background: gpui::white().into(),
            border_color: gpui::hsla(0.6, 0.7, 0.55, 1.0),
            corner_radii: Corners::all(ScaledPixels(6.0)),
            border_widths: Edges::all(ScaledPixels(1.0)),
        });
        if cursor_on {
            scene.insert_primitive(Quad {
                order: 2,
                border_style: BorderStyle::Solid,
                bounds: scaled_bounds(22.0, 16.0, 2.0, 16.0),
                content_mask: full_mask,
                background: gpui::blue().into(),
                border_color: Hsla::default(),
                corner_radii: Corners::default(),
                border_widths: Edges::default(),
            });
        }
        // Three list rows; one is hovered.
        for row_idx in 0..3usize {
            let y = 44.0 + row_idx as f32 * 32.0;
            let bg = if row_idx == hovered_row {
                gpui::hsla(0.58, 0.8, 0.92, 1.0)
            } else {
                gpui::hsla(0.0, 0.0, 0.95, 1.0)
            };
            scene.insert_primitive(Quad {
                order: 3 + row_idx as u32,
                border_style: BorderStyle::Solid,
                bounds: scaled_bounds(12.0, y, 100.0, 26.0),
                content_mask: full_mask,
                background: bg.into(),
                border_color: gpui::hsla(0.0, 0.0, 0.88, 1.0),
                corner_radii: Corners::all(ScaledPixels(6.0)),
                border_widths: Edges::all(ScaledPixels(1.0)),
            });
        }
        // Rounded preview image on the right pane.
        scene.insert_primitive(PolychromeSprite {
            order: 10,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.0,
            tile: img_tile,
            bounds: scaled_bounds(130.0, 44.0, 96.0, 72.0),
            content_mask: full_mask,
            corner_radii: Corners::all(ScaledPixels(8.0)),
        });
        scene.finish();
        scene
    };

    let mut inc_rast = SceneRasterizer::new();
    let mut ref_rast = SceneRasterizer::new();
    let mut inc_fb = vec![0u32; w * h];
    let mut ref_fb = vec![0u32; w * h];

    let apply_and_verify = |inc_rast: &mut SceneRasterizer,
                            ref_rast: &mut SceneRasterizer,
                            inc_fb: &mut [u32],
                            ref_fb: &mut [u32],
                            scene: &Scene,
                            atlas: &CpuAtlas|
     -> SceneDiff {
        let diff = inc_rast.plan_scene_diff(scene, atlas, size, true);
        match diff {
            SceneDiff::Unchanged => {}
            SceneDiff::Partial(rect) => {
                inc_rast.draw_scene_strided_in_rect(
                    scene,
                    atlas,
                    StridedTarget {
                        pixels: inc_fb,
                        size,
                        stride_pixels: w,
                    },
                    true,
                    rect,
                );
                inc_rast.commit_planned_frame();
            }
            SceneDiff::Full => {
                inc_rast.draw_scene_strided(scene, atlas, inc_fb, size, w, true);
                inc_rast.commit_planned_frame();
            }
        }
        ref_rast.draw_scene_strided(scene, atlas, ref_fb, size, w, true);
        assert_eq!(inc_fb, ref_fb, "incremental draw diverged on diff={diff:?}");
        diff
    };

    // 1. Cold first frame -> Full.
    let s1 = build_panel(true, 0);
    assert_eq!(
        apply_and_verify(&mut inc_rast, &mut ref_rast, &mut inc_fb, &mut ref_fb, &s1, &atlas),
        SceneDiff::Full
    );

    // 2. Identical frame -> Unchanged (zero pixel writes).
    assert_eq!(
        apply_and_verify(&mut inc_rast, &mut ref_rast, &mut inc_fb, &mut ref_fb, &s1, &atlas),
        SceneDiff::Unchanged
    );

    // 3. Cursor blink off -> tiny Partial dirty rect around the 2x16 cursor.
    let s2 = build_panel(false, 0);
    let blink_diff =
        apply_and_verify(&mut inc_rast, &mut ref_rast, &mut inc_fb, &mut ref_fb, &s2, &atlas);
    match blink_diff {
        SceneDiff::Partial(r) => {
            assert!(
                r.width <= 8 && r.height <= 22,
                "expected tiny cursor dirty rect, got {r:?}"
            );
        }
        other => panic!("expected Partial dirty rect for cursor blink, got {other:?}"),
    }

    // 4. Hover moves from row 0 to row 2 -> Partial covering only left list rows.
    let s3 = build_panel(false, 2);
    let hover_diff =
        apply_and_verify(&mut inc_rast, &mut ref_rast, &mut inc_fb, &mut ref_fb, &s3, &atlas);
    match hover_diff {
        SceneDiff::Partial(r) => {
            assert!(
                r.x + r.width <= 120,
                "hover dirty rect must not touch right preview pane: {r:?}"
            );
        }
        other => panic!("expected Partial dirty rect for row hover, got {other:?}"),
    }

    // 5. Atlas eviction bumps generation and forces a safe Full redraw even for identical scene.
    atlas.remove(&img_key);
    assert_eq!(
        apply_and_verify(&mut inc_rast, &mut ref_rast, &mut inc_fb, &mut ref_fb, &s3, &atlas),
        SceneDiff::Full
    );

    Ok(())
}

#[test]
fn retina_2x_panel_incremental_dirty_rect_speedup_sanity() -> Result<()> {
    use std::time::Instant;

    let atlas = CpuAtlas::new();
    let preview_w = 768i32;
    let preview_h = 480i32;
    let preview_bytes = vec![200u8; (preview_w as usize) * (preview_h as usize) * 4];
    let img_tile = atlas
        .get_or_insert_with(
            AtlasKey::Image(gpui::RenderImageParams {
                image_id: gpui::ImageId(909),
                frame_index: 0,
            }),
            &mut || {
                Ok(Some((
                    Size {
                        width: DevicePixels(preview_w),
                        height: DevicePixels(preview_h),
                    },
                    Cow::Borrowed(&preview_bytes),
                )))
            },
        )?
        .expect("preview tile");

    let w = 1520usize;
    let h = 984usize;
    let size = Size {
        width: DevicePixels(w as i32),
        height: DevicePixels(h as i32),
    };
    let full_mask = ContentMask {
        bounds: scaled_bounds(0.0, 0.0, w as f32, h as f32),
    };

    let build_retina_scene = |cursor_on: bool, hovered_row: usize| -> Scene {
        let mut scene = Scene::default();
        // Main bordered rounded container.
        scene.insert_primitive(Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds: scaled_bounds(16.0, 16.0, 1488.0, 952.0),
            content_mask: full_mask,
            background: gpui::hsla(0.0, 0.0, 0.98, 1.0).into(),
            border_color: gpui::hsla(0.0, 0.0, 0.85, 1.0),
            corner_radii: Corners::all(ScaledPixels(28.0)),
            border_widths: Edges::all(ScaledPixels(2.0)),
        });
        // Search box + optional 2x cursor.
        scene.insert_primitive(Quad {
            order: 1,
            border_style: BorderStyle::Solid,
            bounds: scaled_bounds(44.0, 44.0, 680.0, 64.0),
            content_mask: full_mask,
            background: gpui::white().into(),
            border_color: gpui::hsla(0.6, 0.7, 0.55, 1.0),
            corner_radii: Corners::all(ScaledPixels(16.0)),
            border_widths: Edges::all(ScaledPixels(2.0)),
        });
        if cursor_on {
            scene.insert_primitive(Quad {
                order: 2,
                border_style: BorderStyle::Solid,
                bounds: scaled_bounds(88.0, 58.0, 4.0, 36.0),
                content_mask: full_mask,
                background: gpui::blue().into(),
                border_color: Hsla::default(),
                corner_radii: Corners::default(),
                border_widths: Edges::default(),
            });
        }
        // Left list cards (12 bordered rounded cards).
        for row_idx in 0..12usize {
            let y = 140.0 + row_idx as f32 * 68.0;
            let bg = if row_idx == hovered_row {
                gpui::hsla(0.58, 0.8, 0.92, 1.0)
            } else {
                gpui::hsla(0.0, 0.0, 0.96, 1.0)
            };
            scene.insert_primitive(Quad {
                order: 3 + row_idx as u32,
                border_style: BorderStyle::Solid,
                bounds: scaled_bounds(44.0, y, 640.0, 58.0),
                content_mask: full_mask,
                background: bg.into(),
                border_color: gpui::hsla(0.0, 0.0, 0.88, 1.0),
                corner_radii: Corners::all(ScaledPixels(14.0)),
                border_widths: Edges::all(ScaledPixels(2.0)),
            });
        }
        // Right preview pane + rounded 768x480 image.
        scene.insert_primitive(Quad {
            order: 20,
            border_style: BorderStyle::Solid,
            bounds: scaled_bounds(708.0, 140.0, 768.0, 792.0),
            content_mask: full_mask,
            background: gpui::white().into(),
            border_color: gpui::hsla(0.0, 0.0, 0.90, 1.0),
            corner_radii: Corners::all(ScaledPixels(20.0)),
            border_widths: Edges::all(ScaledPixels(2.0)),
        });
        scene.insert_primitive(PolychromeSprite {
            order: 21,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.0,
            tile: img_tile,
            bounds: scaled_bounds(708.0, 220.0, 768.0, 480.0),
            content_mask: full_mask,
            corner_radii: Corners::all(ScaledPixels(16.0)),
        });
        scene.finish();
        scene
    };

    let s_cursor_on = build_retina_scene(true, 0);
    let s_cursor_off = build_retina_scene(false, 0);
    let s_hover_next = build_retina_scene(false, 1);

    let mut rast = SceneRasterizer::new();
    let mut fb = vec![0u32; w * h];

    let t_full = Instant::now();
    assert_eq!(
        rast.plan_scene_diff(&s_cursor_on, &atlas, size, false),
        SceneDiff::Full
    );
    rast.draw_scene_strided(&s_cursor_on, &atlas, &mut fb, size, w, false);
    rast.commit_planned_frame();
    let full_us = t_full.elapsed().as_micros();

    let t_unchanged = Instant::now();
    assert_eq!(
        rast.plan_scene_diff(&s_cursor_on, &atlas, size, false),
        SceneDiff::Unchanged
    );
    let unchanged_us = t_unchanged.elapsed().as_micros();

    let t_cursor = Instant::now();
    let cursor_diff = rast.plan_scene_diff(&s_cursor_off, &atlas, size, false);
    if let SceneDiff::Partial(rect) = cursor_diff {
        rast.draw_scene_strided_in_rect(
            &s_cursor_off,
            &atlas,
            StridedTarget {
                pixels: &mut fb,
                size,
                stride_pixels: w,
            },
            false,
            rect,
        );
        rast.commit_planned_frame();
    } else {
        panic!("expected Partial for cursor blink, got {cursor_diff:?}");
    }
    let cursor_us = t_cursor.elapsed().as_micros();

    let t_hover = Instant::now();
    let hover_diff = rast.plan_scene_diff(&s_hover_next, &atlas, size, false);
    if let SceneDiff::Partial(rect) = hover_diff {
        rast.draw_scene_strided_in_rect(
            &s_hover_next,
            &atlas,
            StridedTarget {
                pixels: &mut fb,
                size,
                stride_pixels: w,
            },
            false,
            rect,
        );
        rast.commit_planned_frame();
    } else {
        panic!("expected Partial for row hover, got {hover_diff:?}");
    }
    let hover_us = t_hover.elapsed().as_micros();

    eprintln!(
        "[RETINA 2X 1520x984 SWRAST] full={full_us}us cursor_blink={cursor_us}us row_hover={hover_us}us unchanged={unchanged_us}us"
    );
    Ok(())
}

