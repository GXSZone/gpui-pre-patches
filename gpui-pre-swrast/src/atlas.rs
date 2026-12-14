//! CPU-backed sprite atlas for software rasterization.

use std::borrow::Cow;

use anyhow::{Result, ensure};
use gpui::{
    AtlasBackend, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind, AtlasTile, Bounds,
    DevicePixels, PlatformAtlas, Point, Size, TileId,
};
use parking_lot::{RwLock, RwLockReadGuard};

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

/// Thread-safe sprite atlas backed by [`CpuAtlasBackend`].
#[derive(Default)]
pub struct CpuAtlas(RwLock<AtlasState<CpuAtlasBackend>>);

impl CpuAtlas {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn read_state(&self) -> RwLockReadGuard<'_, AtlasState<CpuAtlasBackend>> {
        self.0.read()
    }

    /// Evicts every cached tile and shrinks internal slot buffers to release CPU memory.
    pub fn clear(&self) {
        let mut guard = self.0.write();
        guard.remove_where(&mut |_: &AtlasKey| true);
        guard.backend.shrink_if_empty();
    }
}

impl PlatformAtlas for CpuAtlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        self.0.write().get_or_insert_with(key, build)
    }

    fn remove(&self, key: &AtlasKey) {
        self.0.write().remove(key);
    }

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
        self.0.write().remove_where(predicate);
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.0.read().texture_bytes(texture_id)
    }

    #[cfg(feature = "test-support")]
    fn contains(&self, key: &AtlasKey) -> bool {
        self.0.read().contains(key)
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
}
