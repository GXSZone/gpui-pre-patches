//! Wayland `wl_shm` shared-memory swapchain and renderer wrapper.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, GpuSpecs, PlatformAtlas, Scene, Size};
use gpui_wgpu::WgpuRenderer;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use wayland_client::{
    Proxy, QueueHandle,
    protocol::{wl_buffer, wl_shm, wl_surface},
};

use crate::linux::{
    WaylandClientStatePtr, rasterizer::SceneRasterizer, renderer::MAX_SHM_TEXTURE_SIZE,
    shm_atlas::ShmAtlas, shm_backing::AnonymousShmMapping,
};

const MAX_ACTIVE_SHM_SLOTS: usize = 3;

/// User data attached to `wl_buffer` objects created by [`WaylandShmRenderer`] so the Wayland
/// event queue marks each buffer idle upon `wl_buffer::Event::Release`.
pub(crate) struct ShmBufferUserData {
    busy: Arc<AtomicBool>,
}

impl ShmBufferUserData {
    #[inline]
    pub(crate) fn mark_released(&self) {
        self.busy.store(false, Ordering::Release);
    }
}

struct ShmSlot {
    mapping: AnonymousShmMapping,
    buffer: wl_buffer::WlBuffer,
    busy: Arc<AtomicBool>,
    width: u32,
    height: u32,
    format: wl_shm::Format,
}

impl ShmSlot {
    fn create(
        shm: &wl_shm::WlShm,
        qh: &QueueHandle<WaylandClientStatePtr>,
        width: u32,
        height: u32,
        format: wl_shm::Format,
    ) -> Result<Self> {
        let stride = width
            .checked_mul(4)
            .context("Wayland wl_shm row stride overflow")?;
        let byte_len = (stride as usize)
            .checked_mul(height as usize)
            .context("Wayland wl_shm buffer size overflow")?;
        let pool_size =
            i32::try_from(byte_len).context("Wayland wl_shm buffer exceeds i32 protocol limit")?;
        let w_i32 = i32::try_from(width).context("Wayland wl_shm width exceeds i32")?;
        let h_i32 = i32::try_from(height).context("Wayland wl_shm height exceeds i32")?;
        let stride_i32 = i32::try_from(stride).context("Wayland wl_shm stride exceeds i32")?;

        let mapping = AnonymousShmMapping::new(byte_len)?;
        let busy = Arc::new(AtomicBool::new(false));
        let pool = shm.create_pool(mapping.as_fd(), pool_size, qh, ());
        let buffer = pool.create_buffer(
            0,
            w_i32,
            h_i32,
            stride_i32,
            format,
            qh,
            ShmBufferUserData {
                busy: Arc::clone(&busy),
            },
        );
        // Wayland keeps the underlying shared-memory reference alive on the `wl_buffer` after
        // the `wl_shm_pool` handle is destroyed.
        pool.destroy();

        Ok(Self {
            mapping,
            buffer,
            busy,
            width,
            height,
            format,
        })
    }

    #[inline]
    fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    #[inline]
    fn mark_busy(&self) {
        self.busy.store(true, Ordering::Release);
    }
}

impl Drop for ShmSlot {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

/// Pure 2D Wayland `wl_shm` renderer presenting premultiplied `Argb8888` / `Xrgb8888` buffers.
pub(crate) struct WaylandShmRenderer {
    surface: wl_surface::WlSurface,
    shm: wl_shm::WlShm,
    qh: QueueHandle<WaylandClientStatePtr>,
    atlas: Arc<ShmAtlas>,
    rasterizer: SceneRasterizer,
    drawable_size: Size<DevicePixels>,
    transparent: bool,
    slots: Vec<ShmSlot>,
    retired_slots: Vec<ShmSlot>,
}

impl WaylandShmRenderer {
    pub(crate) fn new(
        surface: wl_surface::WlSurface,
        shm: wl_shm::WlShm,
        qh: QueueHandle<WaylandClientStatePtr>,
        size: Size<DevicePixels>,
        transparent: bool,
    ) -> Self {
        let started = Instant::now();
        let clamped_size = clamp_size(size);
        let this = Self {
            surface,
            shm,
            qh,
            atlas: Arc::new(ShmAtlas::new()),
            rasterizer: SceneRasterizer::new(),
            drawable_size: clamped_size,
            transparent,
            slots: Vec::with_capacity(2),
            retired_slots: Vec::new(),
        };
        log::info!(
            "WaylandShmRenderer initialized in {}us (size={}x{}, transparent={})",
            started.elapsed().as_micros(),
            clamped_size.width.0,
            clamped_size.height.0,
            transparent
        );
        this
    }

    #[inline]
    fn target_format(&self) -> wl_shm::Format {
        if self.transparent {
            wl_shm::Format::Argb8888
        } else {
            wl_shm::Format::Xrgb8888
        }
    }

    fn reap_retired_slots(&mut self) {
        self.retired_slots.retain(ShmSlot::is_busy);
    }

    fn invalidate_active_slots(&mut self) {
        for slot in self.slots.drain(..) {
            if slot.is_busy() {
                self.retired_slots.push(slot);
            }
        }
        self.reap_retired_slots();
    }

    pub(crate) fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let clamped = clamp_size(size);
        if clamped == self.drawable_size {
            return;
        }
        self.drawable_size = clamped;
        self.invalidate_active_slots();
    }

    pub(crate) fn update_transparency(&mut self, transparent: bool) {
        if self.transparent == transparent {
            return;
        }
        self.transparent = transparent;
        self.invalidate_active_slots();
    }

    pub(crate) fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.rasterizer.set_subpixel_layout(is_bgr);
    }

    pub(crate) fn draw(&mut self, scene: &Scene) -> bool {
        self.reap_retired_slots();

        let width = self.drawable_size.width.0.max(1) as u32;
        let height = self.drawable_size.height.0.max(1) as u32;
        let format = self.target_format();

        if self
            .slots
            .first()
            .is_some_and(|s| s.width != width || s.height != height || s.format != format)
        {
            self.invalidate_active_slots();
        }

        let free_idx = self.slots.iter().position(|s| !s.is_busy());
        let slot_idx = match free_idx {
            Some(idx) => idx,
            None => {
                if self.slots.len() >= MAX_ACTIVE_SHM_SLOTS {
                    // All triple-buffered slots are still held by the compositor; defer frame.
                    return false;
                }
                match ShmSlot::create(&self.shm, &self.qh, width, height, format) {
                    Ok(slot) => {
                        self.slots.push(slot);
                        self.slots.len() - 1
                    }
                    Err(err) => {
                        log::error!("Failed to allocate Wayland wl_shm buffer: {err:#}");
                        return false;
                    }
                }
            }
        };

        let size = Size {
            width: DevicePixels(width as i32),
            height: DevicePixels(height as i32),
        };
        let slot = &mut self.slots[slot_idx];
        self.rasterizer.draw_scene(
            scene,
            &self.atlas,
            slot.mapping.pixels_mut(),
            size,
            self.transparent,
        );

        slot.mark_busy();
        self.surface.attach(Some(&slot.buffer), 0, 0);
        if self.surface.version() >= wl_surface::REQ_DAMAGE_BUFFER_SINCE {
            self.surface
                .damage_buffer(0, 0, width as i32, height as i32);
        } else {
            self.surface.damage(0, 0, i32::MAX / 2, i32::MAX / 2);
        }
        self.surface.commit();
        true
    }
}

#[inline]
fn clamp_size(size: Size<DevicePixels>) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(size.width.0.clamp(1, MAX_SHM_TEXTURE_SIZE as i32)),
        height: DevicePixels(size.height.0.clamp(1, MAX_SHM_TEXTURE_SIZE as i32)),
    }
}

/// Unified Wayland window renderer dispatching to either `wl_shm` (default) or `WgpuRenderer`.
pub(crate) enum WaylandRenderer {
    Shm(WaylandShmRenderer),
    Wgpu(WgpuRenderer),
}

impl WaylandRenderer {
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
            Self::Shm(_) => Some(GpuSpecs {
                is_software_emulated: true,
                device_name: "Wayland wl_shm 2D Rasterizer".to_string(),
                driver_name: "gpui-linux-shm".to_string(),
                driver_info: "CPU shared-memory Argb8888".to_string(),
            }),
            Self::Wgpu(r) => r.gpu_specs(),
        }
    }
}
