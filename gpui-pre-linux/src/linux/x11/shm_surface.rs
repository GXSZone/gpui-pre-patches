//! X11 MIT-SHM and chunked `PutImage` 2D software surface presenter.

use std::{rc::Rc, sync::Arc, time::Instant};

use anyhow::Result;
use gpui::{DevicePixels, GpuSpecs, PlatformAtlas, Scene, Size};
use gpui_util::ResultExt as _;
use gpui_wgpu::WgpuRenderer;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use x11rb::{
    connection::{Connection, RequestConnection},
    protocol::{
        shm,
        xproto::{self, ConnectionExt as _},
    },
    xcb_ffi::XCBConnection,
};

use crate::linux::{
    rasterizer::SceneRasterizer, renderer::MAX_SHM_TEXTURE_SIZE, shm_atlas::ShmAtlas,
    shm_backing::AnonymousShmMapping, x11::xcb_flush,
};

struct X11ShmSegment {
    xcb: Rc<XCBConnection>,
    seg_id: shm::Seg,
    mapping: AnonymousShmMapping,
}

impl X11ShmSegment {
    fn allocate(xcb: &Rc<XCBConnection>, byte_len: usize) -> Result<Self> {
        let mapping = AnonymousShmMapping::new(byte_len)?;
        let seg_id = xcb.generate_id()?;
        let fd_clone = mapping.try_clone_fd()?;
        shm::attach_fd(&**xcb, seg_id, fd_clone, false)?.check()?;
        Ok(Self {
            xcb: Rc::clone(xcb),
            seg_id,
            mapping,
        })
    }
}

impl Drop for X11ShmSegment {
    fn drop(&mut self) {
        let _ = shm::detach(&*self.xcb, self.seg_id);
    }
}

/// Pure 2D X11 renderer presenting via MIT-SHM 1.2 (`AttachFd`) with automatic fallback to
/// stripe-chunked `xproto::put_image` for remote or SHM-restricted X servers.
pub(crate) struct X11ShmRenderer {
    xcb: Rc<XCBConnection>,
    x_window: xproto::Window,
    gc: xproto::Gcontext,
    visual_depth: u8,
    bits_per_pixel: u8,
    atlas: Arc<ShmAtlas>,
    rasterizer: SceneRasterizer,
    drawable_size: Size<DevicePixels>,
    transparent: bool,
    mit_shm_fd_supported: bool,
    shm_segment: Option<X11ShmSegment>,
    fallback_pixels: Vec<u32>,
    packed_24bpp_scratch: Vec<u8>,
}

impl X11ShmRenderer {
    pub(crate) fn new(
        xcb: Rc<XCBConnection>,
        x_window: xproto::Window,
        visual_depth: u8,
        size: Size<DevicePixels>,
        transparent: bool,
        is_bgr: bool,
    ) -> Result<Self> {
        let started = Instant::now();
        let gc = xcb.generate_id()?;
        xcb.create_gc(
            gc,
            x_window,
            &xproto::CreateGCAux::new().graphics_exposures(0),
        )?
        .check()?;

        let bits_per_pixel = xcb
            .setup()
            .pixmap_formats
            .iter()
            .find(|fmt| fmt.depth == visual_depth)
            .map(|fmt| fmt.bits_per_pixel)
            .unwrap_or(32);

        let mit_shm_fd_supported = bits_per_pixel == 32 && probe_mit_shm_fd(&xcb);
        let mut rasterizer = SceneRasterizer::new();
        rasterizer.set_subpixel_layout(is_bgr);
        let clamped_size = clamp_size(size);

        log::info!(
            "X11ShmRenderer initialized in {}us (size={}x{}, depth={}, bpp={}, mit_shm_fd={})",
            started.elapsed().as_micros(),
            clamped_size.width.0,
            clamped_size.height.0,
            visual_depth,
            bits_per_pixel,
            mit_shm_fd_supported
        );

        Ok(Self {
            xcb,
            x_window,
            gc,
            visual_depth,
            bits_per_pixel,
            atlas: Arc::new(ShmAtlas::new()),
            rasterizer,
            drawable_size: clamped_size,
            transparent,
            mit_shm_fd_supported,
            shm_segment: None,
            fallback_pixels: Vec::new(),
            packed_24bpp_scratch: Vec::new(),
        })
    }

    pub(crate) fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let clamped = clamp_size(size);
        if clamped == self.drawable_size {
            return;
        }
        self.drawable_size = clamped;
        // Release oversized segment immediately when the window shrinks substantially.
        let needed_bytes = (clamped.width.0 as usize)
            .saturating_mul(clamped.height.0 as usize)
            .saturating_mul(4);
        if self
            .shm_segment
            .as_ref()
            .is_some_and(|seg| seg.mapping.byte_len() > needed_bytes.saturating_mul(2))
        {
            self.shm_segment = None;
        }
    }

    pub(crate) fn update_transparency(&mut self, transparent: bool) {
        self.transparent = transparent;
    }

    pub(crate) fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.rasterizer.set_subpixel_layout(is_bgr);
    }

    pub(crate) fn draw(&mut self, scene: &Scene) -> bool {
        let width = self.drawable_size.width.0.clamp(1, u16::MAX as i32) as usize;
        let height = self.drawable_size.height.0.clamp(1, u16::MAX as i32) as usize;
        let Some(pixel_count) = width.checked_mul(height) else {
            return false;
        };
        let Some(byte_len) = pixel_count.checked_mul(4) else {
            return false;
        };
        let target_size = Size {
            width: DevicePixels(width as i32),
            height: DevicePixels(height as i32),
        };
        let effective_transparent = self.transparent && self.visual_depth == 32;

        if self.mit_shm_fd_supported {
            let needs_alloc = self
                .shm_segment
                .as_ref()
                .is_none_or(|seg| seg.mapping.byte_len() < byte_len);
            if needs_alloc {
                self.shm_segment = None;
                match X11ShmSegment::allocate(&self.xcb, byte_len) {
                    Ok(seg) => self.shm_segment = Some(seg),
                    Err(err) => {
                        log::warn!(
                            "X11 MIT-SHM AttachFd unavailable ({err:#}); falling back to chunked PutImage"
                        );
                        self.mit_shm_fd_supported = false;
                    }
                }
            }

            if let Some(seg) = &mut self.shm_segment {
                self.rasterizer.draw_scene(
                    scene,
                    &self.atlas,
                    &mut seg.mapping.pixels_mut()[..pixel_count],
                    target_size,
                    effective_transparent,
                );
                let put_res = shm::put_image(
                    &*self.xcb,
                    self.x_window,
                    self.gc,
                    width as u16,
                    height as u16,
                    0,
                    0,
                    width as u16,
                    height as u16,
                    0,
                    0,
                    self.visual_depth,
                    u8::from(xproto::ImageFormat::Z_PIXMAP),
                    false,
                    seg.seg_id,
                    0,
                );
                match put_res {
                    Ok(_) => {
                        // A lightweight round-trip ensures the X server finishes reading from the
                        // shared segment before the next frame mutates it in place.
                        if let Ok(cookie) = self.xcb.get_input_focus() {
                            let _ = cookie.reply();
                        } else {
                            xcb_flush(&self.xcb);
                        }
                        return true;
                    }
                    Err(err) => {
                        log::warn!(
                            "X11 MIT-SHM PutImage failed ({err}); falling back to chunked PutImage"
                        );
                        self.shm_segment = None;
                        self.mit_shm_fd_supported = false;
                    }
                }
            }
        }

        self.fallback_pixels.resize(pixel_count, 0);
        self.rasterizer.draw_scene(
            scene,
            &self.atlas,
            &mut self.fallback_pixels[..pixel_count],
            target_size,
            effective_transparent,
        );
        self.present_chunked_put_image(width, height)
    }

    fn present_chunked_put_image(&mut self, width: usize, height: usize) -> bool {
        let bytes_per_pixel = if self.bits_per_pixel == 24 { 3 } else { 4 };
        let row_bytes = width * bytes_per_pixel;
        if row_bytes == 0 {
            return false;
        }

        let max_req_bytes = self
            .xcb
            .maximum_request_bytes()
            .saturating_sub(64)
            .max(row_bytes);
        let rows_per_chunk = (max_req_bytes / row_bytes).max(1).min(height);

        if bytes_per_pixel == 3 {
            self.packed_24bpp_scratch
                .resize(rows_per_chunk * row_bytes, 0);
        }

        let mut y = 0usize;
        while y < height {
            let chunk_h = (height - y).min(rows_per_chunk);
            let src_pixels = &self.fallback_pixels[y * width..(y + chunk_h) * width];
            let payload: &[u8] = if bytes_per_pixel == 3 {
                let dst_bytes = &mut self.packed_24bpp_scratch[..chunk_h * row_bytes];
                for (i, &px) in src_pixels.iter().enumerate() {
                    let le = px.to_le_bytes();
                    let off = i * 3;
                    dst_bytes[off] = le[0];
                    dst_bytes[off + 1] = le[1];
                    dst_bytes[off + 2] = le[2];
                }
                dst_bytes
            } else {
                bytemuck::cast_slice(src_pixels)
            };

            if self
                .xcb
                .put_image(
                    xproto::ImageFormat::Z_PIXMAP,
                    self.x_window,
                    self.gc,
                    width as u16,
                    chunk_h as u16,
                    0,
                    y as i16,
                    0,
                    self.visual_depth,
                    payload,
                )
                .log_err()
                .is_none()
            {
                return false;
            }
            y += chunk_h;
        }
        xcb_flush(&self.xcb);
        true
    }
}

impl Drop for X11ShmRenderer {
    fn drop(&mut self) {
        self.shm_segment = None;
        let _ = self.xcb.free_gc(self.gc);
        xcb_flush(&self.xcb);
    }
}

fn probe_mit_shm_fd(xcb: &XCBConnection) -> bool {
    let Ok(Some(_)) = xcb.extension_information(shm::X11_EXTENSION_NAME) else {
        return false;
    };
    let Ok(cookie) = shm::query_version(xcb) else {
        return false;
    };
    let Ok(reply) = cookie.reply() else {
        return false;
    };
    reply.major_version > 1 || (reply.major_version == 1 && reply.minor_version >= 2)
}

#[inline]
fn clamp_size(size: Size<DevicePixels>) -> Size<DevicePixels> {
    let limit = (MAX_SHM_TEXTURE_SIZE as i32).min(u16::MAX as i32);
    Size {
        width: DevicePixels(size.width.0.clamp(1, limit)),
        height: DevicePixels(size.height.0.clamp(1, limit)),
    }
}

/// Unified X11 window renderer dispatching to either `X11ShmRenderer` (default) or `WgpuRenderer`.
pub(crate) enum X11Renderer {
    Shm(X11ShmRenderer),
    Wgpu(WgpuRenderer),
}

impl X11Renderer {
    #[inline]
    pub(crate) fn max_texture_size(&self) -> u32 {
        match self {
            Self::Shm(_) => MAX_SHM_TEXTURE_SIZE,
            Self::Wgpu(r) => r.max_texture_size(),
        }
    }

    #[inline]
    pub(crate) fn set_subpixel_layout(&mut self, is_bgr: bool) {
        match self {
            Self::Shm(r) => r.set_subpixel_layout(is_bgr),
            Self::Wgpu(r) => r.set_subpixel_layout(is_bgr),
        }
    }

    #[inline]
    pub(crate) fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        match self {
            Self::Shm(r) => r.update_drawable_size(size),
            Self::Wgpu(r) => r.update_drawable_size(size),
        }
    }

    #[inline]
    pub(crate) fn update_transparency(&mut self, transparent: bool) {
        match self {
            Self::Shm(r) => r.update_transparency(transparent),
            Self::Wgpu(r) => r.update_transparency(transparent),
        }
    }

    #[inline]
    pub(crate) fn device_lost(&self) -> bool {
        match self {
            Self::Shm(_) => false,
            Self::Wgpu(r) => r.device_lost(),
        }
    }

    pub(crate) fn recover<W>(&mut self, window: &W) -> Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        match self {
            Self::Shm(_) => Ok(()),
            Self::Wgpu(r) => r.recover(window),
        }
    }

    #[inline]
    pub(crate) fn draw(&mut self, scene: &Scene) -> bool {
        match self {
            Self::Shm(r) => r.draw(scene),
            Self::Wgpu(r) => r.draw(scene),
        }
    }

    #[inline]
    pub(crate) fn needs_redraw(&mut self) -> bool {
        match self {
            Self::Shm(_) => false,
            Self::Wgpu(r) => r.needs_redraw(),
        }
    }

    #[inline]
    pub(crate) fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        match self {
            Self::Shm(r) => r.atlas.clone(),
            Self::Wgpu(r) => r.sprite_atlas().clone(),
        }
    }

    #[inline]
    pub(crate) fn supports_subpixel_rendering(&self) -> bool {
        match self {
            Self::Shm(_) => true,
            Self::Wgpu(r) => r.supports_dual_source_blending(),
        }
    }

    pub(crate) fn gpu_specs(&self) -> Option<GpuSpecs> {
        match self {
            Self::Shm(r) => Some(GpuSpecs {
                is_software_emulated: true,
                device_name: "X11 2D Shared-Memory Rasterizer".to_string(),
                driver_name: "gpui-linux-shm".to_string(),
                driver_info: if r.mit_shm_fd_supported {
                    "MIT-SHM AttachFd ZPixmap".to_string()
                } else {
                    "X11 chunked PutImage ZPixmap".to_string()
                },
            }),
            Self::Wgpu(r) => r.gpu_specs(),
        }
    }
}
