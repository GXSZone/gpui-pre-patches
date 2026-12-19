//! Native zero-Metal 2D software renderer for Apple platforms.
//!
//! Rasterizes GPUI [`gpui::Scene`] primitives on the CPU directly into BGRA `IOSurface` buffers
//! and presents them zero-copy via `CALayer.contents`. Idle and occluded surfaces are marked
//! `kIOSurfacePurgeableVolatile` so macOS immediately excludes them from physical memory
//! footprint and reclaims them under pressure without loading `MTLDevice` or Apple GPU drivers.

use std::time::Duration;

/// Environment variable selecting the macOS rendering backend (`software` default, `metal` opt-in).
pub const MACOS_RENDERER_ENV: &str = "GPUI_MACOS_RENDERER";

/// Delay after the last frame before extra non-spare offscreen surfaces become purgeable.
pub const PURGEABLE_IDLE: Duration = Duration::from_millis(100);

/// Delay after the last frame before the previous spare surface becomes purgeable.
pub const SPARE_IDLE: Duration = Duration::from_millis(200);

/// Delay after the last frame before an idle non-displayed spare surface is dropped entirely so
/// its kernel backing object stops contributing to unmapped physical footprint while visible.
pub const SPARE_DROP_IDLE: Duration = Duration::from_millis(1_000);

/// Minimum quiet interval since the previous frame presentation before a small partial dirty-rect
/// update (e.g., 500ms text-cursor blink or single-row hover) may update `shown` in place instead
/// of waking a double-buffered `spare` surface.
pub const IN_PLACE_PRESENT_COOLDOWN: Duration = Duration::from_millis(80);

/// Rendering backend selected for Apple windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppleRendererMode {
    Software,
    Metal,
}

/// Parses `GPUI_MACOS_RENDERER` into a concrete [`AppleRendererMode`].
///
/// Defaults to [`AppleRendererMode::Software`] on macOS so tray and overlay apps never initialize
/// Apple Metal drivers unless explicitly requested via `metal` / `gpu` / `hardware`.
pub fn parse_apple_renderer_mode(raw: Option<&str>) -> AppleRendererMode {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("metal" | "gpu" | "hardware") => AppleRendererMode::Metal,
        _ => AppleRendererMode::Software,
    }
}

/// Resolves the active Apple rendering backend for the current target and environment.
pub fn selected_apple_renderer_mode() -> AppleRendererMode {
    if cfg!(target_os = "macos") {
        parse_apple_renderer_mode(std::env::var(MACOS_RENDERER_ENV).ok().as_deref())
    } else {
        AppleRendererMode::Metal
    }
}

/// Maximum surfaces kept in the pool (`shown` + double-buffered `spare` + on-demand `extra`
/// third buffer to absorb multi-display/high-refresh presentation spikes without dropping frames).
/// Extra buffers are marked purgeable after [`PURGEABLE_IDLE`] and dropped after
/// [`SPARE_DROP_IDLE`], keeping idle memory identical to single-buffering.
pub(crate) const MAX_SURFACES: usize = 3;

/// Pure CoreAnimation transaction plan for presenting or clearing a software `CALayer`.
///
/// Software rendering updates `CALayer.contents` directly, which always commits atomically as part
/// of the active `CATransaction`. Calling `CATransaction::flush()` inside a frame callback or
/// `windowDidBecomeKey:` forces a synchronous `NSDisplayCycleFlush` that can re-enter AppKit view
/// callbacks (such as `resetCursorRects`) while the window state mutex or GPUI `AppCell` borrow is
/// still held, causing a main-thread self-deadlock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayerTransactionPlan {
    pub disable_actions: bool,
    pub flush_transaction: bool,
    pub opaque: Option<bool>,
    pub clear_contents_before_set: bool,
    pub set_contents: bool,
}

/// Computes the CoreAnimation commit plan for presenting an `IOSurface` onto the software layer.
pub(crate) const fn plan_software_layer_commit(
    _presents_with_transaction: bool,
    opaque_update: Option<bool>,
) -> LayerTransactionPlan {
    LayerTransactionPlan {
        disable_actions: true,
        flush_transaction: false,
        opaque: opaque_update,
        clear_contents_before_set: true,
        set_contents: true,
    }
}

/// Computes the CoreAnimation commit plan for detaching `CALayer.contents` on occlusion or destroy.
pub(crate) const fn plan_software_clear_commit() -> LayerTransactionPlan {
    LayerTransactionPlan {
        disable_actions: true,
        flush_transaction: false,
        opaque: None,
        clear_contents_before_set: true,
        set_contents: false,
    }
}

/// Pure scheduling decision for deciding which `IOSurface` slots can transition to purgeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotReclaimSnapshot {
    pub is_shown: bool,
    pub is_spare: bool,
    pub purgeable: bool,
    pub in_use: bool,
}

/// Pure outcome of one idle/occlusion purgeability pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotAction {
    Keep,
    MarkPurgeable,
    DropSlot,
    RetryLater,
}

/// Pure slot selection prioritizing the currently shown surface whenever WindowServer has already
/// released it, preventing low-frequency repaints (such as 500ms text-cursor blinks) from waking
/// and dirtying an idle double-buffered spare surface.
pub(crate) fn select_acquire_slot(
    shown: Option<usize>,
    spare: Option<usize>,
    next: usize,
    in_use: &[bool],
) -> Option<usize> {
    let count = in_use.len();
    if count == 0 {
        return None;
    }
    if let Some(k) = shown.filter(|&k| k < count && !in_use[k]) {
        return Some(k);
    }
    if let Some(k) = spare.filter(|&k| k < count && !in_use[k]) {
        return Some(k);
    }
    (0..count)
        .map(|offset| (next + offset) % count)
        .find(|&k| !in_use[k])
}

/// Returns whether a frame may safely reuse the currently displayed `shown` surface in place
/// without allocating or dirtying a double-buffered `spare` slot.
///
/// Always returns `false` during rapid interactive animations (`elapsed < 80ms` while WindowServer
/// holds the surface) so 60fps scrolling/morphing remains double-buffered and tear-free, while
/// allowing low-frequency partial updates (such as 500ms cursor blinks) to leave the spare slot
/// untouched so [`SPARE_DROP_IDLE`] can reclaim it.
pub(crate) fn can_update_shown_in_place(
    shown_pixels_valid: bool,
    shown_in_use: bool,
    elapsed_since_present: Option<Duration>,
    is_partial_dirty: bool,
) -> bool {
    if !shown_pixels_valid {
        return false;
    }
    if !shown_in_use {
        return true;
    }
    is_partial_dirty
        && elapsed_since_present.is_some_and(|elapsed| elapsed >= IN_PLACE_PRESENT_COOLDOWN)
}

/// Computes per-slot purgeability transitions and the next timer delay without OS calls.
pub(crate) fn evaluate_reclaim_pass(
    slots: &[SlotReclaimSnapshot],
    occluded: bool,
    elapsed_since_draw: Option<Duration>,
) -> (Vec<SlotAction>, Option<Duration>) {
    let mut actions = Vec::with_capacity(slots.len());
    let mut need_retry = false;
    let mut next_delay: Option<Duration> = None;

    let mut schedule_at = |delay: Duration| {
        next_delay = Some(match next_delay {
            Some(existing) => existing.min(delay),
            None => delay,
        });
    };

    for slot in slots {
        if occluded {
            if !slot.is_shown {
                if slot.in_use {
                    actions.push(SlotAction::RetryLater);
                    need_retry = true;
                } else {
                    actions.push(SlotAction::DropSlot);
                }
            } else if slot.purgeable {
                actions.push(SlotAction::Keep);
            } else if slot.in_use {
                actions.push(SlotAction::RetryLater);
                need_retry = true;
            } else {
                actions.push(SlotAction::MarkPurgeable);
            }
            continue;
        }
        if slot.is_shown {
            actions.push(SlotAction::Keep);
            continue;
        }
        let required_wait = if slot.is_spare {
            SPARE_IDLE
        } else {
            PURGEABLE_IDLE
        };
        let elapsed = elapsed_since_draw.unwrap_or(SPARE_DROP_IDLE);
        if elapsed >= SPARE_DROP_IDLE {
            if slot.in_use {
                actions.push(SlotAction::RetryLater);
                need_retry = true;
            } else {
                actions.push(SlotAction::DropSlot);
            }
        } else if elapsed < required_wait {
            actions.push(SlotAction::Keep);
            schedule_at(required_wait.saturating_sub(elapsed));
        } else if slot.purgeable {
            actions.push(SlotAction::Keep);
            schedule_at(SPARE_DROP_IDLE.saturating_sub(elapsed));
        } else if slot.in_use {
            actions.push(SlotAction::RetryLater);
            need_retry = true;
        } else {
            actions.push(SlotAction::MarkPurgeable);
            schedule_at(SPARE_DROP_IDLE.saturating_sub(elapsed));
        }
    }

    if need_retry {
        schedule_at(PURGEABLE_IDLE);
    }

    (actions, next_delay)
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod apple_impl {
    use std::{
        ffi::c_void,
        ptr, slice,
        sync::{Arc, Weak},
        time::{Duration, Instant},
    };

    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    use anyhow::Context as _;
    use anyhow::Result;
    use dispatch2::{DispatchQueue, DispatchTime};
    use gpui::{DevicePixels, Scene, Size, size};
    use gpui_swrast::{CpuAtlas, SceneDiff, SceneRasterizer, StridedTarget};
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    use image::RgbaImage;
    use objc2::{rc::Retained, runtime::AnyObject};
    use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString};
    use objc2_core_graphics::{kCGColorSpaceDisplayP3, kCGColorSpaceSRGB};
    use objc2_io_surface::{
        IOSurfaceLockOptions, IOSurfacePurgeabilityState, IOSurfaceRef, kIOSurfaceBytesPerElement,
        kIOSurfaceColorSpace, kIOSurfaceHeight, kIOSurfacePixelFormat, kIOSurfaceWidth,
    };
    use objc2_quartz_core::{CALayer, CATransaction};
    use parking_lot::Mutex;

    use super::{
        MAX_SURFACES, PURGEABLE_IDLE, SlotAction, SlotReclaimSnapshot, can_update_shown_in_place,
        evaluate_reclaim_pass, plan_software_clear_commit, plan_software_layer_commit,
        select_acquire_slot,
    };

    /// `kCVPixelFormatType_32BGRA`, matching little-endian premultiplied `0xAARRGGBB`.
    const PIXEL_FORMAT_BGRA: u32 = u32::from_be_bytes(*b"BGRA");
    /// Maximum surface dimension per axis to guard against pathological allocations.
    const MAX_SURFACE_DIM: u32 = 16_384;
    /// Maximum wait for WindowServer to release an in-use surface before skipping a frame.
    const SURFACE_WAIT: Duration = Duration::from_millis(4);
    /// `<mach/kern_return.h>` `KERN_SUCCESS`.
    const KERN_SUCCESS: i32 = 0;

    enum SoftwareLayerCommitOp {
        Noop,
        SetOpaque {
            layer: Retained<CALayer>,
            opaque: bool,
        },
        Present {
            layer: Retained<CALayer>,
            surface: CFRetained<IOSurfaceRef>,
            opaque_update: Option<bool>,
            presents_with_transaction: bool,
        },
        Clear {
            layer: Retained<CALayer>,
        },
    }

    /// Deferred CoreAnimation commit returned by [`SoftwareRenderer`] so window callers can release
    /// non-reentrant state locks before mutating `CALayer` / `CATransaction` state.
    #[must_use = "deferred CALayer commit must be applied after releasing window locks"]
    pub(crate) struct SoftwareLayerCommit(SoftwareLayerCommitOp);

    impl SoftwareLayerCommit {
        pub(crate) const fn noop() -> Self {
            Self(SoftwareLayerCommitOp::Noop)
        }

        fn set_opaque(layer: Retained<CALayer>, opaque: bool) -> Self {
            Self(SoftwareLayerCommitOp::SetOpaque { layer, opaque })
        }

        fn present(
            layer: Retained<CALayer>,
            surface: CFRetained<IOSurfaceRef>,
            opaque_update: Option<bool>,
            presents_with_transaction: bool,
        ) -> Self {
            Self(SoftwareLayerCommitOp::Present {
                layer,
                surface,
                opaque_update,
                presents_with_transaction,
            })
        }

        fn clear(layer: Retained<CALayer>) -> Self {
            Self(SoftwareLayerCommitOp::Clear { layer })
        }

        pub(crate) const fn is_noop(&self) -> bool {
            matches!(self.0, SoftwareLayerCommitOp::Noop)
        }

        pub(crate) fn commit(self) {
            match self.0 {
                SoftwareLayerCommitOp::Noop => {}
                SoftwareLayerCommitOp::SetOpaque { layer, opaque } => {
                    layer.setOpaque(opaque);
                }
                SoftwareLayerCommitOp::Present {
                    layer,
                    surface,
                    opaque_update,
                    presents_with_transaction,
                } => {
                    let plan = plan_software_layer_commit(presents_with_transaction, opaque_update);
                    if let Some(opaque) = plan.opaque {
                        layer.setOpaque(opaque);
                    }
                    CATransaction::begin();
                    CATransaction::setDisableActions(plan.disable_actions);
                    // Clearing `contents` before re-assigning forces CoreAnimation to commit
                    // refreshed pixel contents even when the same `IOSurface` handle is reused.
                    // SAFETY: `IOSurfaceRef` is toll-free bridged to ObjC `IOSurface`, valid as
                    // `CALayer.contents`, and `surface` stays retained across the call.
                    unsafe {
                        if plan.clear_contents_before_set {
                            layer.setContents(None);
                        }
                        if plan.set_contents {
                            let contents: &AnyObject =
                                &*CFRetained::as_ptr(&surface).as_ptr().cast::<AnyObject>();
                            layer.setContents(Some(contents));
                        }
                    }
                    CATransaction::commit();
                    debug_assert!(
                        !plan.flush_transaction,
                        "software CALayer commits must never call CATransaction::flush()"
                    );
                }
                SoftwareLayerCommitOp::Clear { layer } => {
                    let plan = plan_software_clear_commit();
                    CATransaction::begin();
                    CATransaction::setDisableActions(plan.disable_actions);
                    // SAFETY: Clearing `CALayer.contents` releases WindowServer's reference to
                    // any active `IOSurface` without triggering a synchronous display-cycle flush.
                    unsafe {
                        if plan.clear_contents_before_set {
                            layer.setContents(None);
                        }
                    }
                    CATransaction::commit();
                    debug_assert!(
                        !plan.flush_transaction,
                        "software CALayer clears must never call CATransaction::flush()"
                    );
                }
            }
        }
    }

    struct SendIoSurface(CFRetained<IOSurfaceRef>);

    // SAFETY: `IOSurfaceRef` is a thread-safe Mach/CoreFoundation kernel object; all pool
    // mutations and presentation calls are serialized under `IoSurfacePool`'s mutex on the main
    // thread.
    unsafe impl Send for SendIoSurface {}

    struct IoSurfaceSlot {
        surface: SendIoSurface,
        stride_pixels: usize,
        purgeable: bool,
    }

    impl IoSurfaceSlot {
        fn new(width: u32, height: u32, use_display_p3: bool) -> Option<Self> {
            if width == 0 || height == 0 || width > MAX_SURFACE_DIM || height > MAX_SURFACE_DIM {
                return None;
            }
            let width_num = CFNumber::new_i32(width as i32);
            let height_num = CFNumber::new_i32(height as i32);
            let bpe_num = CFNumber::new_i32(4);
            let format_num = CFNumber::new_i32(PIXEL_FORMAT_BGRA as i32);
            // SAFETY: Constant `CFString` keys exported by `IOSurface.framework`.
            let keys: [&CFString; 4] = unsafe {
                [
                    kIOSurfaceWidth,
                    kIOSurfaceHeight,
                    kIOSurfaceBytesPerElement,
                    kIOSurfacePixelFormat,
                ]
            };
            let values: [&CFNumber; 4] = [&*width_num, &*height_num, &*bpe_num, &*format_num];
            let properties = CFDictionary::from_slices(&keys, &values);
            // SAFETY: All four required IOSurface creation keys are valid CFNumbers and the
            // dictionary remains alive across `IOSurfaceCreate`.
            let surface = unsafe { IOSurfaceRef::new(properties.as_opaque()) }?;
            // Tag the surface color space so wide-gamut displays avoid sRGB oversaturation.
            // SAFETY: Both the color-space key and value are static framework constants.
            unsafe {
                let color_space = if use_display_p3 {
                    kCGColorSpaceDisplayP3
                } else {
                    kCGColorSpaceSRGB
                };
                surface.set_value(kIOSurfaceColorSpace, color_space.as_ref());
            }

            let bytes_per_row = surface.bytes_per_row();
            let stride_pixels = bytes_per_row / 4;
            if !bytes_per_row.is_multiple_of(4) || stride_pixels < width as usize {
                return None;
            }

            Some(Self {
                surface: SendIoSurface(surface),
                stride_pixels,
                purgeable: false,
            })
        }

        fn is_in_use(&self) -> bool {
            self.surface.0.is_in_use()
        }

        /// Transitions purgeability and returns `true` if the kernel had discarded the contents
        /// while volatile.
        fn set_purgeable(&mut self, purgeable: bool) -> bool {
            if self.purgeable == purgeable {
                return false;
            }
            let state = if purgeable {
                IOSurfacePurgeabilityState::PurgeableVolatile
            } else {
                IOSurfacePurgeabilityState::PurgeableNonVolatile
            };
            let mut old_state = 0u32;
            // SAFETY: The surface is valid and `old_state` is writable for the duration of the call.
            unsafe {
                self.surface.0.set_purgeable(state.0, &mut old_state);
            }
            self.purgeable = purgeable;
            !purgeable && old_state == IOSurfacePurgeabilityState::PurgeableEmpty.0
        }
    }

    struct IoSurfacePool {
        surfaces: Vec<IoSurfaceSlot>,
        width: u32,
        height: u32,
        use_display_p3: bool,
        shown: Option<usize>,
        spare: Option<usize>,
        valid_pixel_slot: Option<usize>,
        next: usize,
        occluded: bool,
        idle_since: Option<Instant>,
        last_present: Option<Instant>,
        reclaim_scheduled: bool,
    }

    impl IoSurfacePool {
        fn new(use_display_p3: bool) -> Self {
            Self {
                surfaces: Vec::new(),
                width: 0,
                height: 0,
                use_display_p3,
                shown: None,
                spare: None,
                valid_pixel_slot: None,
                next: 0,
                occluded: false,
                idle_since: None,
                last_present: None,
                reclaim_scheduled: false,
            }
        }

        fn resize(&mut self, width: u32, height: u32) -> bool {
            if (self.width, self.height) == (width, height) {
                return false;
            }
            self.width = width;
            self.height = height;
            self.surfaces.clear();
            self.shown = None;
            self.spare = None;
            self.valid_pixel_slot = None;
            self.next = 0;
            self.idle_since = None;
            self.last_present = None;
            true
        }

        fn clear(&mut self) {
            self.surfaces.clear();
            self.shown = None;
            self.spare = None;
            self.valid_pixel_slot = None;
            self.next = 0;
            self.idle_since = None;
            self.last_present = None;
        }

        fn acquire(&mut self) -> Option<usize> {
            if self.width == 0 || self.height == 0 {
                return None;
            }
            if self.surfaces.iter().all(IoSurfaceSlot::is_in_use) {
                if self.surfaces.len() < MAX_SURFACES {
                    match IoSurfaceSlot::new(self.width, self.height, self.use_display_p3) {
                        Some(slot) => self.surfaces.push(slot),
                        None if self.surfaces.is_empty() => return None,
                        None => self.wait_for_free(),
                    }
                } else {
                    self.wait_for_free();
                }
            }

            let count = self.surfaces.len();
            if count == 0 {
                return None;
            }
            let in_use: [bool; MAX_SURFACES] =
                std::array::from_fn(|i| self.surfaces.get(i).is_some_and(IoSurfaceSlot::is_in_use));
            let index = select_acquire_slot(self.shown, self.spare, self.next, &in_use[..count])?;
            self.next = (index + 1) % count;
            Some(index)
        }

        fn wait_for_free(&self) {
            let deadline = Instant::now() + SURFACE_WAIT;
            while self.surfaces.iter().all(IoSurfaceSlot::is_in_use) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_micros(100));
            }
        }

        fn remove_slot(&mut self, index: usize) {
            if index >= self.surfaces.len() {
                return;
            }
            self.surfaces.remove(index);
            let remap = |slot: Option<usize>| match slot {
                Some(k) if k == index => None,
                Some(k) if k > index => Some(k - 1),
                other => other,
            };
            self.shown = remap(self.shown);
            self.spare = remap(self.spare);
            self.valid_pixel_slot = remap(self.valid_pixel_slot);
            self.next = 0;
        }

        fn reclaim_pass(&mut self) -> Option<Duration> {
            if self.surfaces.is_empty() {
                self.idle_since = None;
                return None;
            }
            let snapshots: Vec<SlotReclaimSnapshot> = self
                .surfaces
                .iter()
                .enumerate()
                .map(|(k, slot)| SlotReclaimSnapshot {
                    is_shown: Some(k) == self.shown,
                    is_spare: Some(k) == self.spare,
                    purgeable: slot.purgeable,
                    in_use: slot.is_in_use(),
                })
                .collect();
            let elapsed = self.idle_since.map(|since| since.elapsed());
            let (actions, next_delay) = evaluate_reclaim_pass(&snapshots, self.occluded, elapsed);
            for (slot, action) in self.surfaces.iter_mut().zip(&actions) {
                if *action == SlotAction::MarkPurgeable {
                    slot.set_purgeable(true);
                }
            }
            for idx in (0..actions.len()).rev() {
                if actions[idx] == SlotAction::DropSlot {
                    self.remove_slot(idx);
                }
            }
            if next_delay.is_none() {
                self.idle_since = None;
            }
            next_delay
        }
    }

    fn schedule_idle_reclaim(pool: &Arc<Mutex<IoSurfacePool>>, delay: Duration) {
        {
            let mut lock = pool.lock();
            if lock.reclaim_scheduled {
                return;
            }
            lock.reclaim_scheduled = true;
        }
        let weak = Arc::downgrade(pool);
        let context = Box::into_raw(Box::new(weak)).cast::<c_void>();
        let nanos = i64::try_from(delay.as_nanos()).unwrap_or(i64::MAX);
        let when = DispatchTime::NOW.time(nanos);
        // SAFETY: `context` owns a heap-allocated `Weak<Mutex<IoSurfacePool>>` consumed once by
        // `reclaim_trampoline` on the main dispatch queue.
        unsafe {
            DispatchQueue::exec_after_f(when, DispatchQueue::main(), context, reclaim_trampoline);
        }
    }

    extern "C" fn reclaim_trampoline(context: *mut c_void) {
        // SAFETY: Matches the `Box::into_raw` allocation in `schedule_idle_reclaim`, called once.
        let weak = unsafe { Box::from_raw(context.cast::<Weak<Mutex<IoSurfacePool>>>()) };
        let Some(pool) = weak.upgrade() else {
            return;
        };
        let next_delay = {
            let mut lock = pool.lock();
            lock.reclaim_scheduled = false;
            lock.reclaim_pass()
        };
        if let Some(delay) = next_delay {
            schedule_idle_reclaim(&pool, delay);
        }
    }

    /// Zero-Metal CPU 2D software renderer backed by a `CALayer` and purgeable `IOSurface` pool.
    pub(crate) struct SoftwareRenderer {
        layer: Retained<CALayer>,
        pool: Arc<Mutex<IoSurfacePool>>,
        rasterizer: SceneRasterizer,
        atlas: Arc<CpuAtlas>,
        opaque: bool,
        shows_native_views: bool,
        presents_with_transaction: bool,
        drawable_size: Size<DevicePixels>,
    }

    impl SoftwareRenderer {
        pub(crate) fn new(transparent: bool, use_display_p3: bool) -> Result<Self> {
            let layer = CALayer::new();
            layer.setOpaque(!transparent);
            layer.setNeedsDisplayOnBoundsChange(true);
            #[cfg(target_os = "macos")]
            layer.setAutoresizingMask(
                objc2_quartz_core::CAAutoresizingMask::LayerWidthSizable
                    | objc2_quartz_core::CAAutoresizingMask::LayerHeightSizable,
            );

            let mut rasterizer = SceneRasterizer::new();
            // CoreText already bakes macOS luminance dilation into monochrome glyph alpha masks;
            // disable Linux-style gamma/contrast LUT curves to match `shaders.metal`.
            rasterizer.set_apply_font_gamma(false);

            log::info!(
                "gpui_apple: initialized native 2D IOSurface software renderer (zero Metal, display_p3={use_display_p3})"
            );

            Ok(Self {
                layer,
                pool: Arc::new(Mutex::new(IoSurfacePool::new(use_display_p3))),
                rasterizer,
                atlas: Arc::new(CpuAtlas::new()),
                opaque: !transparent,
                shows_native_views: false,
                presents_with_transaction: false,
                drawable_size: size(DevicePixels(0), DevicePixels(0)),
            })
        }

        pub(crate) fn layer_ptr(&self) -> *mut CALayer {
            Retained::as_ptr(&self.layer).cast_mut()
        }

        pub(crate) fn layer_metrics(&self) -> ([f64; 2], f64) {
            let resolved = self.resolved_drawable_size();
            (
                [resolved.width.0 as f64, resolved.height.0 as f64],
                self.layer.contentsScale(),
            )
        }

        pub(crate) fn sprite_atlas(&self) -> &Arc<CpuAtlas> {
            &self.atlas
        }

        pub(crate) fn presents_with_transaction(&self) -> bool {
            self.presents_with_transaction
        }

        pub(crate) fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
            self.presents_with_transaction = presents_with_transaction;
        }

        pub(crate) fn update_drawable_size(&mut self, new_size: Size<DevicePixels>) {
            self.drawable_size = new_size;
            let width = new_size.width.0.max(0) as u32;
            let height = new_size.height.0.max(0) as u32;
            if self.pool.lock().resize(width, height) {
                self.rasterizer.reset_frame_cache();
            }
        }

        pub(crate) fn update_transparency(&mut self, transparent: bool) {
            self.opaque = !transparent;
            self.layer
                .setOpaque(self.opaque && !self.shows_native_views);
        }

        /// Detaches `CALayer.contents` and drops all `IOSurface` backing buffers immediately when
        /// occluded (window hidden or covered), returning `true` upon becoming visible again so the
        /// window immediately paints a fresh frame without keeping hidden surfaces resident.
        pub(crate) fn set_occluded(&mut self, occluded: bool) -> bool {
            let (needs_redraw, commit) = self.set_occluded_deferred(occluded);
            commit.commit();
            needs_redraw
        }

        /// Performs occlusion pool/cache updates without touching CoreAnimation directly, returning
        /// a deferred [`SoftwareLayerCommit`] to execute after releasing window locks.
        pub(crate) fn set_occluded_deferred(
            &mut self,
            occluded: bool,
        ) -> (bool, SoftwareLayerCommit) {
            if occluded {
                {
                    let mut pool = self.pool.lock();
                    pool.occluded = true;
                    pool.clear();
                }
                self.rasterizer.reset_frame_cache();
                let _ = self
                    .atlas
                    .trim_shared_glyphs(gpui_swrast::OCCLUDED_SHARED_GLYPH_TARGET_BYTES);
                return (false, SoftwareLayerCommit::clear(self.layer.clone()));
            }

            let lost_shown = {
                let mut pool = self.pool.lock();
                pool.occluded = false;
                match pool.shown {
                    Some(idx) => pool
                        .surfaces
                        .get_mut(idx)
                        .is_none_or(|slot| slot.set_purgeable(false)),
                    None => true,
                }
            };
            if lost_shown {
                self.rasterizer.reset_frame_cache();
            }
            (lost_shown, SoftwareLayerCommit::noop())
        }

        pub(crate) fn destroy(&mut self) {
            self.destroy_deferred().commit();
        }

        /// Clears backing pools and caches without touching CoreAnimation directly, returning a
        /// deferred [`SoftwareLayerCommit`] to detach `CALayer.contents` outside window locks.
        pub(crate) fn destroy_deferred(&mut self) -> SoftwareLayerCommit {
            self.pool.lock().clear();
            self.rasterizer.reset_frame_cache();
            self.atlas.clear();
            SoftwareLayerCommit::clear(self.layer.clone())
        }

        fn resolved_drawable_size(&self) -> Size<DevicePixels> {
            if self.drawable_size.width.0 > 0 && self.drawable_size.height.0 > 0 {
                return self.drawable_size;
            }
            let bounds = self.layer.bounds();
            let scale = self.layer.contentsScale().max(1.0);
            size(
                DevicePixels((bounds.size.width * scale).round().max(0.0) as i32),
                DevicePixels((bounds.size.height * scale).round().max(0.0) as i32),
            )
        }

        pub(crate) fn draw(&mut self, scene: &Scene) {
            self.draw_deferred(scene).commit();
        }

        /// Rasterizes `scene` into an `IOSurface` and returns a deferred [`SoftwareLayerCommit`]
        /// so the caller can release window state locks before updating `CALayer` / `CATransaction`.
        pub(crate) fn draw_deferred(&mut self, scene: &Scene) -> SoftwareLayerCommit {
            let viewport_size = self.resolved_drawable_size();
            let width = viewport_size.width.0.max(0) as u32;
            let height = viewport_size.height.0.max(0) as u32;
            if width == 0 || height == 0 {
                return SoftwareLayerCommit::noop();
            }

            let shows_native_views = !scene.native_views.is_empty();
            let opaque_update = if shows_native_views != self.shows_native_views {
                self.shows_native_views = shows_native_views;
                Some(self.opaque && !shows_native_views)
            } else {
                None
            };
            let early_commit = |layer: &Retained<CALayer>| match opaque_update {
                Some(opaque) => SoftwareLayerCommit::set_opaque(layer.clone(), opaque),
                None => SoftwareLayerCommit::noop(),
            };
            let transparent = !self.opaque || shows_native_views;

            let diff =
                self.rasterizer
                    .plan_scene_diff(scene, &self.atlas, viewport_size, transparent);

            let (surface_ref, stride_pixels, index, effective_dirty) = {
                let mut pool = self.pool.lock();
                pool.occluded = false;
                if pool.resize(width, height) {
                    self.rasterizer.reset_frame_cache();
                }

                let shown_valid = pool.shown.is_some()
                    && pool.valid_pixel_slot == pool.shown
                    && pool
                        .shown
                        .and_then(|idx| pool.surfaces.get(idx))
                        .is_some_and(|slot| !slot.purgeable);

                if diff == SceneDiff::Unchanged && shown_valid {
                    return early_commit(&self.layer);
                }

                let elapsed_since_present = pool.last_present.map(|t| t.elapsed());
                let partial_rect = match diff {
                    SceneDiff::Partial(rect) => Some(rect),
                    SceneDiff::Unchanged | SceneDiff::Full => None,
                };

                let reuse_shown = pool.shown.filter(|&shown_idx| {
                    let shown_in_use = pool
                        .surfaces
                        .get(shown_idx)
                        .is_some_and(IoSurfaceSlot::is_in_use);
                    can_update_shown_in_place(
                        shown_valid,
                        shown_in_use,
                        elapsed_since_present,
                        partial_rect.is_some(),
                    )
                });

                let (index, used_in_place_shown) = if let Some(shown_idx) = reuse_shown {
                    (shown_idx, true)
                } else {
                    let Some(acquired) = pool.acquire() else {
                        log::warn!("gpui_apple: unable to acquire IOSurface ({width}x{height})");
                        return early_commit(&self.layer);
                    };
                    (acquired, false)
                };

                let discarded = pool.surfaces[index].set_purgeable(false);
                let effective_dirty = if used_in_place_shown && !discarded {
                    partial_rect
                } else {
                    None
                };
                let stride_pixels = pool.surfaces[index].stride_pixels;
                let surface_ref = pool.surfaces[index].surface.0.clone();
                (surface_ref, stride_pixels, index, effective_dirty)
            };

            // SAFETY: `surface_ref` is retained locally and `seed` may be null.
            let lock_status =
                unsafe { surface_ref.lock(IOSurfaceLockOptions::empty(), ptr::null_mut()) };
            if lock_status != KERN_SUCCESS {
                log::warn!(
                    "gpui_apple: IOSurfaceLock failed (kern_return={lock_status}); dropping slot"
                );
                self.pool.lock().remove_slot(index);
                self.rasterizer.reset_frame_cache();
                return early_commit(&self.layer);
            }

            let base_ptr = surface_ref.base_address().as_ptr().cast::<u32>();
            let Some(pixel_len) = stride_pixels.checked_mul(height as usize) else {
                // SAFETY: Matches the successful `lock` above.
                unsafe {
                    surface_ref.unlock(IOSurfaceLockOptions::empty(), ptr::null_mut());
                }
                return early_commit(&self.layer);
            };
            if !base_ptr.is_aligned() {
                // SAFETY: Matches the successful `lock` above.
                unsafe {
                    surface_ref.unlock(IOSurfaceLockOptions::empty(), ptr::null_mut());
                }
                log::error!("gpui_apple: IOSurface base address is not u32-aligned");
                return early_commit(&self.layer);
            }

            // SAFETY: The surface is locked for CPU writes, `base_ptr` is aligned and valid for
            // `stride_pixels * height` `u32` pixels (`bytes_per_row * height` bytes), and the slice
            // does not outlive `unlock`.
            let pixels = unsafe { slice::from_raw_parts_mut(base_ptr, pixel_len) };
            if let Some(dirty) = effective_dirty {
                self.rasterizer.draw_scene_strided_in_rect(
                    scene,
                    &self.atlas,
                    StridedTarget {
                        pixels,
                        size: viewport_size,
                        stride_pixels,
                    },
                    transparent,
                    dirty,
                );
            } else {
                self.rasterizer.draw_scene_strided(
                    scene,
                    &self.atlas,
                    pixels,
                    viewport_size,
                    stride_pixels,
                    transparent,
                );
            }

            // SAFETY: Matches the successful `lock` above.
            unsafe {
                surface_ref.unlock(IOSurfaceLockOptions::empty(), ptr::null_mut());
            }

            self.rasterizer.commit_planned_frame();
            {
                let mut pool = self.pool.lock();
                if index < pool.surfaces.len() {
                    let now = Instant::now();
                    pool.last_present = Some(now);
                    pool.valid_pixel_slot = Some(index);
                    if pool.shown != Some(index) {
                        pool.spare = pool.shown;
                        pool.shown = Some(index);
                        pool.idle_since = Some(now);
                    } else if pool.idle_since.is_none() && pool.surfaces.len() > 1 {
                        pool.idle_since = Some(now);
                    }
                }
            }
            schedule_idle_reclaim(&self.pool, PURGEABLE_IDLE);

            SoftwareLayerCommit::present(
                self.layer.clone(),
                surface_ref,
                opaque_update,
                self.presents_with_transaction,
            )
        }

        #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
        pub(crate) fn render_to_image(&mut self, scene: &Scene) -> Result<RgbaImage> {
            let viewport_size = self.drawable_size;
            if viewport_size.width.0 <= 0 || viewport_size.height.0 <= 0 {
                anyhow::bail!("Invalid drawable size for render_to_image: {viewport_size:?}");
            }
            let width = viewport_size.width.0 as u32;
            let height = viewport_size.height.0 as u32;
            let transparent = !self.opaque || !scene.native_views.is_empty();
            let mut pixels = vec![0u32; (width as usize) * (height as usize)];
            self.rasterizer
                .draw_scene(scene, &self.atlas, &mut pixels, viewport_size, transparent);

            let mut rgba = vec![0u8; pixels.len() * 4];
            for (idx, &argb) in pixels.iter().enumerate() {
                let a = ((argb >> 24) & 0xFF) as u8;
                let r = ((argb >> 16) & 0xFF) as u8;
                let g = ((argb >> 8) & 0xFF) as u8;
                let b = (argb & 0xFF) as u8;
                let (ur, ug, ub) = if a == 0 || a == 255 {
                    (r, g, b)
                } else {
                    let a32 = u32::from(a);
                    (
                        ((u32::from(r) * 255 + a32 / 2) / a32).min(255) as u8,
                        ((u32::from(g) * 255 + a32 / 2) / a32).min(255) as u8,
                        ((u32::from(b) * 255 + a32 / 2) / a32).min(255) as u8,
                    )
                };
                let off = idx * 4;
                rgba[off] = ur;
                rgba[off + 1] = ug;
                rgba[off + 2] = ub;
                rgba[off + 3] = a;
            }
            RgbaImage::from_raw(width, height, rgba)
                .context("constructing RgbaImage from software framebuffer")
        }
    }

    impl Drop for SoftwareRenderer {
        fn drop(&mut self) {
            self.destroy();
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) use apple_impl::{SoftwareLayerCommit, SoftwareRenderer};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_mode_parser_defaults_to_software_and_honors_explicit_metal_opt_in() {
        assert_eq!(parse_apple_renderer_mode(None), AppleRendererMode::Software);
        assert_eq!(
            parse_apple_renderer_mode(Some("")),
            AppleRendererMode::Software
        );
        assert_eq!(
            parse_apple_renderer_mode(Some("software")),
            AppleRendererMode::Software
        );
        assert_eq!(
            parse_apple_renderer_mode(Some("2d")),
            AppleRendererMode::Software
        );
        assert_eq!(
            parse_apple_renderer_mode(Some("iosurface")),
            AppleRendererMode::Software
        );
        assert_eq!(
            parse_apple_renderer_mode(Some("metal")),
            AppleRendererMode::Metal
        );
        assert_eq!(
            parse_apple_renderer_mode(Some("  GPU  ")),
            AppleRendererMode::Metal
        );
        assert_eq!(
            parse_apple_renderer_mode(Some("Hardware")),
            AppleRendererMode::Metal
        );
        assert_eq!(
            parse_apple_renderer_mode(Some("unknown")),
            AppleRendererMode::Software
        );
    }

    #[test]
    fn idle_reclaim_stages_extra_surface_at_100ms_and_spare_at_200ms() {
        let slots = [
            SlotReclaimSnapshot {
                is_shown: true,
                is_spare: false,
                purgeable: false,
                in_use: true,
            },
            SlotReclaimSnapshot {
                is_shown: false,
                is_spare: true,
                purgeable: false,
                in_use: false,
            },
            SlotReclaimSnapshot {
                is_shown: false,
                is_spare: false,
                purgeable: false,
                in_use: false,
            },
        ];

        // At 120ms: extra surface becomes purgeable immediately, spare waits for 200ms.
        let (actions, next) =
            evaluate_reclaim_pass(&slots, false, Some(Duration::from_millis(120)));
        assert_eq!(
            actions,
            vec![
                SlotAction::Keep,
                SlotAction::Keep,
                SlotAction::MarkPurgeable,
            ]
        );
        assert_eq!(next, Some(Duration::from_millis(80)));

        // At 220ms: spare becomes purgeable and schedules final drop at 1000ms.
        let after_extra = [
            slots[0],
            slots[1],
            SlotReclaimSnapshot {
                purgeable: true,
                ..slots[2]
            },
        ];
        let (actions, next) =
            evaluate_reclaim_pass(&after_extra, false, Some(Duration::from_millis(220)));
        assert_eq!(
            actions,
            vec![
                SlotAction::Keep,
                SlotAction::MarkPurgeable,
                SlotAction::Keep,
            ]
        );
        assert_eq!(next, Some(Duration::from_millis(780)));

        // At 1050ms: both non-displayed surfaces are dropped completely and timer stops.
        let after_spare = [
            slots[0],
            SlotReclaimSnapshot {
                purgeable: true,
                ..slots[1]
            },
            SlotReclaimSnapshot {
                purgeable: true,
                ..slots[2]
            },
        ];
        let (actions, next) =
            evaluate_reclaim_pass(&after_spare, false, Some(Duration::from_millis(1050)));
        assert_eq!(
            actions,
            vec![SlotAction::Keep, SlotAction::DropSlot, SlotAction::DropSlot]
        );
        assert_eq!(next, None);
    }

    #[test]
    fn occluded_window_drops_free_spares_and_reclaims_shown_surface() {
        let slots = [
            SlotReclaimSnapshot {
                is_shown: true,
                is_spare: false,
                purgeable: false,
                in_use: true,
            },
            SlotReclaimSnapshot {
                is_shown: false,
                is_spare: true,
                purgeable: false,
                in_use: false,
            },
        ];

        let (actions, next) = evaluate_reclaim_pass(&slots, true, None);
        assert_eq!(actions, vec![SlotAction::RetryLater, SlotAction::DropSlot]);
        assert_eq!(next, Some(PURGEABLE_IDLE));

        let released = [SlotReclaimSnapshot {
            in_use: false,
            ..slots[0]
        }];
        let (actions, next) = evaluate_reclaim_pass(&released, true, None);
        assert_eq!(actions, vec![SlotAction::MarkPurgeable]);
        assert_eq!(next, None);
    }

    #[test]
    fn acquire_reuses_idle_shown_surface_and_uses_spare_only_while_shown_is_in_use() {
        // Low-frequency repaint (e.g., cursor blink): shown slot is no longer held by WindowServer,
        // so reuse it in place and keep the spare untouched for idle drop.
        assert_eq!(
            select_acquire_slot(Some(0), Some(1), 1, &[false, false]),
            Some(0)
        );
        // Interactive 60fps repaint: shown slot is still held by WindowServer -> acquire spare.
        assert_eq!(
            select_acquire_slot(Some(0), Some(1), 0, &[true, false]),
            Some(1)
        );
        // Both busy -> none available.
        assert_eq!(
            select_acquire_slot(Some(0), Some(1), 0, &[true, true]),
            None
        );
    }

    #[test]
    fn in_place_shown_update_allows_low_frequency_partial_and_keeps_60fps_double_buffered() {
        // Invalid shown pixels -> must never update in place.
        assert!(!can_update_shown_in_place(
            false,
            false,
            Some(Duration::from_millis(500)),
            true
        ));
        // Rapid 60fps animation (~16ms) with WindowServer holding shown -> use spare (double-buffer).
        assert!(!can_update_shown_in_place(
            true,
            true,
            Some(Duration::from_millis(16)),
            true
        ));
        // Full redraw while WindowServer holds shown -> stay double-buffered even after cooldown.
        assert!(!can_update_shown_in_place(
            true,
            true,
            Some(Duration::from_millis(500)),
            false
        ));
        // 500ms cursor blink / low-frequency partial update after 80ms cooldown -> reuse shown
        // in place so spare stays idle and gets dropped at SPARE_DROP_IDLE.
        assert!(can_update_shown_in_place(
            true,
            true,
            Some(Duration::from_millis(500)),
            true
        ));
        // Already released by WindowServer -> always safe to reuse shown in place.
        assert!(can_update_shown_in_place(
            true,
            false,
            Some(Duration::from_millis(10)),
            false
        ));
    }

    #[test]
    fn counterexample_presents_with_transaction_never_flushes_catransaction() {
        // Reproduces the windowDidBecomeKey:/displayLayer: path where `presents_with_transaction`
        // is true while AppKit holds display-cycle cursor tracking state. Calling
        // `CATransaction::flush()` here synchronously re-entered `resetCursorRects` and
        // self-deadlocked on `MacWindowState`'s non-reentrant mutex.
        let plan = plan_software_layer_commit(true, None);
        assert!(!plan.flush_transaction);
        assert!(plan.disable_actions);
        assert!(plan.clear_contents_before_set);
        assert!(plan.set_contents);
        assert_eq!(plan.opaque, None);

        let clear = plan_software_clear_commit();
        assert!(!clear.flush_transaction);
        assert!(clear.disable_actions);
        assert!(clear.clear_contents_before_set);
        assert!(!clear.set_contents);
    }

    #[test]
    fn counterexample_triple_buffer_avoids_frame_drop_when_two_surfaces_in_use() {
        assert!(MAX_SURFACES >= 3);
        // When both shown (0) and spare (1) are still held by WindowServer during rapid
        // multi-display wake/redraw bursts, an on-demand 3rd slot (2) avoids dropping frames.
        assert_eq!(
            select_acquire_slot(Some(0), Some(1), 0, &[true, true, false]),
            Some(2)
        );

        let slots = [
            SlotReclaimSnapshot {
                is_shown: true,
                is_spare: false,
                purgeable: false,
                in_use: true,
            },
            SlotReclaimSnapshot {
                is_shown: false,
                is_spare: true,
                purgeable: false,
                in_use: false,
            },
            SlotReclaimSnapshot {
                is_shown: false,
                is_spare: false,
                purgeable: false,
                in_use: false,
            },
        ];
        let (actions, _) = evaluate_reclaim_pass(&slots, false, Some(PURGEABLE_IDLE));
        assert_eq!(actions[2], SlotAction::MarkPurgeable);

        let (actions, next) = evaluate_reclaim_pass(&slots, false, Some(SPARE_DROP_IDLE));
        assert_eq!(
            actions,
            vec![SlotAction::Keep, SlotAction::DropSlot, SlotAction::DropSlot]
        );
        assert_eq!(next, None);
    }

    #[test]
    fn property_software_layer_commit_plan_never_flushes_across_all_state_combinations() {
        for presents_with_transaction in [false, true] {
            for opaque_update in [None, Some(false), Some(true)] {
                let plan = plan_software_layer_commit(presents_with_transaction, opaque_update);
                assert!(
                    !plan.flush_transaction,
                    "flush_transaction must remain false for presents={presents_with_transaction}, opaque={opaque_update:?}"
                );
                assert!(plan.disable_actions);
                assert!(plan.clear_contents_before_set);
                assert!(plan.set_contents);
                assert_eq!(plan.opaque, opaque_update);
            }
        }
    }

    #[test]
    fn property_reclaim_and_acquire_preserve_idle_memory_and_never_return_in_use_slot() {
        let mut seed: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for _ in 0..512 {
            let count = (next_u64() as usize) % (MAX_SURFACES + 1);
            let mut in_use = Vec::with_capacity(count);
            let mut slots = Vec::with_capacity(count);

            let shown = if count > 0 && (next_u64() & 1) == 1 {
                Some((next_u64() as usize) % count)
            } else {
                None
            };
            let spare = if count > 1 && (next_u64() & 1) == 1 {
                let candidate = (next_u64() as usize) % count;
                (Some(candidate) != shown).then_some(candidate)
            } else {
                None
            };
            let next_cursor = if count > 0 {
                (next_u64() as usize) % count
            } else {
                0
            };

            for idx in 0..count {
                let busy = (next_u64() & 1) == 1;
                let purgeable = !busy && (next_u64() & 1) == 1;
                in_use.push(busy);
                slots.push(SlotReclaimSnapshot {
                    is_shown: Some(idx) == shown,
                    is_spare: Some(idx) == spare,
                    purgeable,
                    in_use: busy,
                });
            }

            let selected = select_acquire_slot(shown, spare, next_cursor, &in_use);
            let any_free = in_use.iter().any(|&busy| !busy);
            assert_eq!(selected.is_some(), any_free);
            if let Some(idx) = selected {
                assert!(idx < count);
                assert!(!in_use[idx]);
                if let Some(shown_idx) = shown
                    && !in_use[shown_idx]
                {
                    assert_eq!(idx, shown_idx);
                }
            }

            let occluded = (next_u64() & 1) == 1;
            let elapsed = if (next_u64() & 3) == 0 {
                None
            } else {
                Some(Duration::from_millis(next_u64() % 1_500))
            };
            let (actions, next_delay) = evaluate_reclaim_pass(&slots, occluded, elapsed);
            assert_eq!(actions.len(), count);
            for (slot, action) in slots.iter().zip(&actions) {
                if slot.in_use {
                    assert!(
                        !matches!(action, SlotAction::MarkPurgeable | SlotAction::DropSlot),
                        "must never purge or drop an in-use IOSurface"
                    );
                }
            }

            if !occluded
                && elapsed.is_none_or(|d| d >= SPARE_DROP_IDLE)
                && slots.iter().all(|s| s.is_shown || !s.in_use)
            {
                for (slot, action) in slots.iter().zip(&actions) {
                    if slot.is_shown {
                        assert_eq!(*action, SlotAction::Keep);
                    } else {
                        assert_eq!(*action, SlotAction::DropSlot);
                    }
                }
                assert_eq!(next_delay, None);
            }
        }
    }
}
