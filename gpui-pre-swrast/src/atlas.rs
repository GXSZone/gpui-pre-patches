//! CPU-backed sprite atlas for software rasterization.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, ensure};
use gpui::{
    AtlasBackend, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind, AtlasTile, Bounds,
    DevicePixels, PlatformAtlas, Point, Size, TileId,
};
use parking_lot::{Mutex, RwLock, RwLockReadGuard};

/// Default soft ceiling for shared non-image tiles (glyphs, SVGs, and color emojis) before LRU
/// eviction trims cold entries (`3 MiB`).
pub const DEFAULT_SHARED_GLYPH_MAX_BYTES: usize = 3 * 1024 * 1024;
/// Target watermark after an LRU eviction pass to avoid per-glyph thrashing (`2 MiB`).
pub const DEFAULT_SHARED_GLYPH_TARGET_BYTES: usize = 2 * 1024 * 1024;
/// Tighter glyph/emoji budget enforced when a window becomes hidden or occluded (`256 KiB`).
pub const OCCLUDED_SHARED_GLYPH_TARGET_BYTES: usize = 256 * 1024;

/// Pixel payload stored for a single tile in the CPU sprite atlas.
pub struct CpuTileData {
    pub width: u32,
    pub height: u32,
    pub kind: AtlasTextureKind,
    pub pixels: Box<[u8]>,
}

/// CPU memory backing store implementing [`AtlasBackend`] without GPU textures.
///
/// Glyphs, SVGs, and color emojis share texture index `0` per [`AtlasTextureKind`] so
/// `Scene::batches()` coalesces adjacent text and icon runs into a single batch, while
/// standalone images receive dedicated texture indices so GPUI's `WindowImageAtlasCache`
/// tracks and evicts inactive image memory per image.
#[derive(Default)]
pub struct CpuAtlasBackend {
    tiles: Vec<Option<CpuTileData>>,
    free_tile_indices: Vec<u32>,
    shared_kind_bytes: [usize; 3],
    image_texture_bytes: Vec<usize>,
    free_image_texture_indices: Vec<u32>,
}

impl CpuAtlasBackend {
    #[inline]
    pub fn tile(&self, id: TileId) -> Option<&CpuTileData> {
        self.tiles.get(id.0 as usize)?.as_ref()
    }

    /// Returns total resident pixel bytes across shared non-image tiles (glyphs, SVGs, emojis).
    #[inline]
    pub fn total_shared_bytes(&self) -> usize {
        self.shared_kind_bytes.iter().copied().sum()
    }

    pub(crate) fn compact_trailing_empty_slots(&mut self) {
        let mut popped = false;
        while matches!(self.tiles.last(), Some(None)) {
            self.tiles.pop();
            popped = true;
        }
        if popped {
            let len = self.tiles.len() as u32;
            self.free_tile_indices.retain(|&idx| idx < len);
            if self.tiles.capacity() > self.tiles.len().saturating_mul(2).saturating_add(64) {
                self.tiles.shrink_to_fit();
                self.free_tile_indices.shrink_to_fit();
            }
        }
        let mut popped_img = false;
        while matches!(self.image_texture_bytes.last(), Some(&0)) {
            self.image_texture_bytes.pop();
            popped_img = true;
        }
        if popped_img {
            let img_len = self.image_texture_bytes.len() as u32;
            self.free_image_texture_indices
                .retain(|&idx| idx <= img_len);
            if self.image_texture_bytes.capacity()
                > self
                    .image_texture_bytes
                    .len()
                    .saturating_mul(2)
                    .saturating_add(16)
            {
                self.image_texture_bytes.shrink_to_fit();
                self.free_image_texture_indices.shrink_to_fit();
            }
        }
    }

    pub(crate) fn shrink_if_empty(&mut self) {
        if self.tiles.iter().all(Option::is_none) {
            self.tiles.clear();
            self.tiles.shrink_to_fit();
            self.free_tile_indices.clear();
            self.free_tile_indices.shrink_to_fit();
            self.image_texture_bytes.clear();
            self.image_texture_bytes.shrink_to_fit();
            self.free_image_texture_indices.clear();
            self.free_image_texture_indices.shrink_to_fit();
            self.shared_kind_bytes = [0; 3];
        }
    }

    #[inline]
    fn kind_slot(kind: AtlasTextureKind) -> usize {
        match kind {
            AtlasTextureKind::Monochrome => 0,
            AtlasTextureKind::Polychrome => 1,
            AtlasTextureKind::Subpixel => 2,
        }
    }

    #[inline]
    fn bytes_per_pixel(kind: AtlasTextureKind) -> usize {
        match kind {
            AtlasTextureKind::Monochrome => 1,
            AtlasTextureKind::Polychrome | AtlasTextureKind::Subpixel => 4,
        }
    }
}

impl AtlasBackend for CpuAtlasBackend {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        ensure!(
            size.width.0 >= 0 && size.height.0 >= 0,
            "negative atlas tile dimensions: {size:?}"
        );
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;
        let bpp = Self::bytes_per_pixel(kind);
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(bpp))
            .ok_or_else(|| anyhow::anyhow!("atlas tile byte size overflow for {size:?}"))?;

        let mut stored = vec![0u8; expected_len];
        let copy_len = bytes.len().min(expected_len);
        stored[..copy_len].copy_from_slice(&bytes[..copy_len]);

        let tile_index = if let Some(reused) = self.free_tile_indices.pop() {
            self.tiles[reused as usize] = Some(CpuTileData {
                width,
                height,
                kind,
                pixels: stored.into_boxed_slice(),
            });
            reused
        } else {
            let index = u32::try_from(self.tiles.len())
                .map_err(|_| anyhow::anyhow!("CPU atlas tile count exceeded u32::MAX"))?;
            self.tiles.push(Some(CpuTileData {
                width,
                height,
                kind,
                pixels: stored.into_boxed_slice(),
            }));
            index
        };

        let texture_id = if is_image {
            let tex_index = if let Some(reused_tex) = self.free_image_texture_indices.pop() {
                self.image_texture_bytes[(reused_tex - 1) as usize] = expected_len;
                reused_tex
            } else {
                let next = u32::try_from(self.image_texture_bytes.len() + 1)
                    .map_err(|_| anyhow::anyhow!("CPU atlas image count exceeded u32::MAX"))?;
                self.image_texture_bytes.push(expected_len);
                next
            };
            AtlasTextureId {
                index: tex_index,
                kind,
            }
        } else {
            let slot = Self::kind_slot(kind);
            self.shared_kind_bytes[slot] =
                self.shared_kind_bytes[slot].saturating_add(expected_len);
            AtlasTextureId { index: 0, kind }
        };

        Ok(AtlasTile {
            texture_id,
            tile_id: TileId(tile_index),
            padding: 0,
            bounds: Bounds {
                origin: Point::default(),
                size,
            },
        })
    }

    fn remove(&mut self, tile: AtlasTile) {
        let Some(slot) = self.tiles.get_mut(tile.tile_id.0 as usize) else {
            return;
        };
        let Some(removed) = slot.take() else {
            return;
        };
        self.free_tile_indices.push(tile.tile_id.0);

        if tile.texture_id.index == 0 {
            let kind_idx = Self::kind_slot(removed.kind);
            self.shared_kind_bytes[kind_idx] =
                self.shared_kind_bytes[kind_idx].saturating_sub(removed.pixels.len());
        } else if let Some(bytes_slot) = self
            .image_texture_bytes
            .get_mut((tile.texture_id.index - 1) as usize)
        {
            *bytes_slot = 0;
            self.free_image_texture_indices.push(tile.texture_id.index);
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        if texture_id.index == 0 {
            self.shared_kind_bytes[Self::kind_slot(texture_id.kind)]
        } else {
            self.image_texture_bytes
                .get((texture_id.index - 1) as usize)
                .copied()
                .unwrap_or(0)
        }
    }
}

#[derive(Default)]
struct SharedGlyphLru {
    clock: u64,
    entries: HashMap<AtlasKey, (u64, usize)>,
}

impl SharedGlyphLru {
    fn touch(&mut self, key: AtlasKey, byte_len: usize) {
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(key, (self.clock, byte_len));
    }

    fn remove(&mut self, key: &AtlasKey) {
        self.entries.remove(key);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.entries.shrink_to_fit();
    }

    fn collect_victims(
        &mut self,
        current_bytes: usize,
        target_bytes: usize,
        protected: Option<&AtlasKey>,
    ) -> Vec<AtlasKey> {
        if current_bytes <= target_bytes || self.entries.is_empty() {
            return Vec::new();
        }
        let mut candidates: Vec<(u64, usize, AtlasKey)> = self
            .entries
            .iter()
            .filter(|(k, _)| protected.is_none_or(|p| *k != p))
            .map(|(k, &(tick, bytes))| (tick, bytes, k.clone()))
            .collect();
        candidates.sort_unstable_by_key(|(tick, _, _)| *tick);

        let mut remaining = current_bytes;
        let mut victims = Vec::new();
        for (_, bytes, key) in candidates {
            if remaining <= target_bytes {
                break;
            }
            self.entries.remove(&key);
            remaining = remaining.saturating_sub(bytes);
            victims.push(key);
        }
        victims
    }
}

/// Thread-safe sprite atlas backed by [`CpuAtlasBackend`] with bounded LRU eviction for shared
/// glyphs, SVGs, and color emojis.
pub struct CpuAtlas {
    state: RwLock<AtlasState<CpuAtlasBackend>>,
    glyph_lru: Mutex<SharedGlyphLru>,
    max_shared_glyph_bytes: usize,
    target_shared_glyph_bytes: usize,
    eviction_generation: AtomicU64,
}

impl Default for CpuAtlas {
    fn default() -> Self {
        Self::with_shared_glyph_budget(
            DEFAULT_SHARED_GLYPH_MAX_BYTES,
            DEFAULT_SHARED_GLYPH_TARGET_BYTES,
        )
    }
}

impl CpuAtlas {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`CpuAtlas`] with explicit soft ceiling and post-eviction target watermarks
    /// for shared non-image tiles (glyphs, SVGs, and color emojis).
    pub fn with_shared_glyph_budget(max_bytes: usize, target_bytes: usize) -> Self {
        let clamped_max = max_bytes.max(1);
        let clamped_target = target_bytes.min(clamped_max);
        Self {
            state: RwLock::new(AtlasState::default()),
            glyph_lru: Mutex::new(SharedGlyphLru::default()),
            max_shared_glyph_bytes: clamped_max,
            target_shared_glyph_bytes: clamped_target,
            eviction_generation: AtomicU64::new(0),
        }
    }

    /// Monotonically incremented whenever tiles are removed or cleared so frame caches can detect
    /// potential `TileId` reuse or texture eviction.
    #[inline]
    pub fn eviction_generation(&self) -> u64 {
        self.eviction_generation.load(Ordering::Acquire)
    }

    #[inline]
    pub fn read_state(&self) -> RwLockReadGuard<'_, AtlasState<CpuAtlasBackend>> {
        self.state.read()
    }

    /// Returns total resident CPU pixel bytes across shared non-image tiles.
    pub fn shared_glyph_bytes(&self) -> usize {
        self.state.read().backend.total_shared_bytes()
    }

    /// Evicts the coldest shared non-image tiles (glyphs, SVGs, color emojis) down to
    /// `target_bytes` without disturbing standalone `AtlasKey::Image` entries, returning the
    /// number of bytes reclaimed.
    pub fn trim_shared_glyphs(&self, target_bytes: usize) -> usize {
        let mut state = self.state.write();
        let before = state.backend.total_shared_bytes();
        if before <= target_bytes {
            return 0;
        }
        let victims = self
            .glyph_lru
            .lock()
            .collect_victims(before, target_bytes, None);
        for victim in victims {
            state.remove(&victim);
        }
        state.backend.compact_trailing_empty_slots();
        self.eviction_generation.fetch_add(1, Ordering::Release);
        let after = state.backend.total_shared_bytes();
        before.saturating_sub(after)
    }

    /// Evicts every cached tile and shrinks internal slot buffers to release CPU memory.
    pub fn clear(&self) {
        let mut guard = self.state.write();
        guard.remove_where(&mut |_: &AtlasKey| true);
        guard.backend.shrink_if_empty();
        self.glyph_lru.lock().clear();
        self.eviction_generation.fetch_add(1, Ordering::Release);
    }
}

impl PlatformAtlas for CpuAtlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        let is_image = matches!(key, AtlasKey::Image(_));
        let mut state = self.state.write();
        let tile = state.get_or_insert_with(key.clone(), build)?;
        if !is_image && let Some(ref allocated) = tile {
            let byte_len = state
                .backend
                .tile(allocated.tile_id)
                .map_or(0, |t| t.pixels.len());
            let total_shared = state.backend.total_shared_bytes();
            let mut lru = self.glyph_lru.lock();
            lru.touch(key.clone(), byte_len);
            if total_shared > self.max_shared_glyph_bytes {
                let victims =
                    lru.collect_victims(total_shared, self.target_shared_glyph_bytes, Some(&key));
                drop(lru);
                if !victims.is_empty() {
                    for victim in victims {
                        state.remove(&victim);
                    }
                    state.backend.compact_trailing_empty_slots();
                    self.eviction_generation.fetch_add(1, Ordering::Release);
                }
            }
        }
        Ok(tile)
    }

    fn remove(&self, key: &AtlasKey) {
        let mut state = self.state.write();
        state.remove(key);
        state.backend.compact_trailing_empty_slots();
        if !matches!(key, AtlasKey::Image(_)) {
            self.glyph_lru.lock().remove(key);
        }
        self.eviction_generation.fetch_add(1, Ordering::Release);
    }

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
        let mut state = self.state.write();
        let mut removed_any = false;
        let mut removed_keys = Vec::new();
        state.remove_where(&mut |k: &AtlasKey| {
            let drop_it = predicate(k);
            if drop_it {
                removed_any = true;
                if !matches!(k, AtlasKey::Image(_)) {
                    removed_keys.push(k.clone());
                }
            }
            drop_it
        });
        state.backend.compact_trailing_empty_slots();
        if !removed_keys.is_empty() {
            let mut lru = self.glyph_lru.lock();
            for key in &removed_keys {
                lru.remove(key);
            }
        }
        if removed_any {
            self.eviction_generation.fetch_add(1, Ordering::Release);
        }
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.state.read().texture_bytes(texture_id)
    }

    #[cfg(feature = "test-support")]
    fn contains(&self, key: &AtlasKey) -> bool {
        self.state.read().contains(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{GlyphId, ImageId, Pixels, Point, RenderGlyphParams, RenderImageParams};

    fn glyph_key(id: u32, subpixel: bool) -> AtlasKey {
        AtlasKey::Glyph(RenderGlyphParams {
            font_id: gpui::FontId(0),
            glyph_id: GlyphId(id),
            font_size: Pixels::from(14.0),
            subpixel_variant: Point { x: 0, y: 0 },
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: subpixel,
            dilation: 0,
        })
    }

    fn image_key(id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(id),
            frame_index: 0,
        })
    }

    #[test]
    fn coalesces_glyph_textures_and_isolates_image_texture_budgets_with_slot_reuse() -> Result<()> {
        let atlas = CpuAtlas::new();
        let glyph_size = Size {
            width: DevicePixels(8),
            height: DevicePixels(12),
        };
        let t1 = atlas
            .get_or_insert_with(glyph_key(1, false), &mut || {
                Ok(Some((glyph_size, Cow::Owned(vec![128u8; 96]))))
            })?
            .expect("glyph 1 allocated");
        let t2 = atlas
            .get_or_insert_with(glyph_key(2, false), &mut || {
                Ok(Some((glyph_size, Cow::Owned(vec![255u8; 96]))))
            })?
            .expect("glyph 2 allocated");
        assert_eq!(t1.texture_id, t2.texture_id);
        assert_eq!(t1.texture_id.index, 0);
        assert_ne!(t1.tile_id, t2.tile_id);
        assert_eq!(atlas.texture_bytes(t1.texture_id), 192);

        let img_size = Size {
            width: DevicePixels(16),
            height: DevicePixels(16),
        };
        let img1 = atlas
            .get_or_insert_with(image_key(10), &mut || {
                Ok(Some((img_size, Cow::Owned(vec![0xAA; 16 * 16 * 4]))))
            })?
            .expect("image 1 allocated");
        let img2 = atlas
            .get_or_insert_with(image_key(20), &mut || {
                Ok(Some((img_size, Cow::Owned(vec![0xBB; 16 * 16 * 4]))))
            })?
            .expect("image 2 allocated");
        assert_ne!(img1.texture_id, img2.texture_id);
        assert!(img1.texture_id.index >= 1);
        assert_eq!(atlas.texture_bytes(img1.texture_id), 1024);

        atlas.remove(&image_key(10));
        assert_eq!(atlas.texture_bytes(img1.texture_id), 0);
        assert!(atlas.read_state().backend.tile(img1.tile_id).is_none());

        let img3 = atlas
            .get_or_insert_with(image_key(30), &mut || {
                Ok(Some((img_size, Cow::Owned(vec![0xCC; 16 * 16 * 4]))))
            })?
            .expect("image 3 reuses freed slot");
        assert_eq!(img3.tile_id, img1.tile_id);
        assert_eq!(img3.texture_id, img1.texture_id);
        Ok(())
    }

    #[test]
    fn evicts_coldest_shared_glyphs_above_budget_without_disturbing_images() -> Result<()> {
        let atlas = CpuAtlas::with_shared_glyph_budget(256, 160);
        let glyph_size = Size {
            width: DevicePixels(10),
            height: DevicePixels(10),
        };
        let img_size = Size {
            width: DevicePixels(16),
            height: DevicePixels(16),
        };

        let img = atlas
            .get_or_insert_with(image_key(99), &mut || {
                Ok(Some((img_size, Cow::Owned(vec![0xEE; 16 * 16 * 4]))))
            })?
            .expect("image allocated");

        // Insert 2 glyphs (200 bytes <= 256 ceiling), touch glyph 1 so glyph 2 becomes coldest.
        let g1 = atlas
            .get_or_insert_with(glyph_key(1, false), &mut || {
                Ok(Some((glyph_size, Cow::Owned(vec![1u8; 100]))))
            })?
            .expect("g1");
        let g2 = atlas
            .get_or_insert_with(glyph_key(2, false), &mut || {
                Ok(Some((glyph_size, Cow::Owned(vec![2u8; 100]))))
            })?
            .expect("g2");
        let _ = atlas.get_or_insert_with(glyph_key(1, false), &mut || unreachable!())?;

        // Third glyph pushes shared total to 300 > 256 -> evicts coldest (g2, then g1) down to <= 160.
        let g3 = atlas
            .get_or_insert_with(glyph_key(3, false), &mut || {
                Ok(Some((glyph_size, Cow::Owned(vec![3u8; 100]))))
            })?
            .expect("g3");

        assert!(atlas.shared_glyph_bytes() <= 160);
        assert!(atlas.read_state().backend.tile(g3.tile_id).is_some());
        assert!(atlas.read_state().backend.tile(g2.tile_id).is_none());
        assert!(atlas.read_state().backend.tile(g1.tile_id).is_none());
        // Standalone image tile must remain untouched.
        assert!(atlas.read_state().backend.tile(img.tile_id).is_some());
        assert_eq!(atlas.texture_bytes(img.texture_id), 1024);

        let reclaimed = atlas.trim_shared_glyphs(0);
        assert_eq!(reclaimed, 100);
        assert_eq!(atlas.shared_glyph_bytes(), 0);
        assert!(atlas.read_state().backend.tile(img.tile_id).is_some());
        Ok(())
    }
}
