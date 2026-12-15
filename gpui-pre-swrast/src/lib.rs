//! Platform-independent CPU 2D software rasterizer and sprite atlas for GPUI [`gpui::Scene`].
//!
//! Renders premultiplied ARGB8888 (`0xAA_RR_GG_BB`, little-endian `[B, G, R, A]`) framebuffers
//! shared across Linux (`wl_shm` / X11 MIT-SHM) and Apple (`IOSurface` + `CALayer`) backends.

pub mod atlas;
pub mod rasterizer;

pub use atlas::{
    CpuAtlas, CpuAtlasBackend, CpuTileData, DEFAULT_SHARED_GLYPH_MAX_BYTES,
    DEFAULT_SHARED_GLYPH_TARGET_BYTES, OCCLUDED_SHARED_GLYPH_TARGET_BYTES,
};
pub use rasterizer::{DirtyRect, SceneDiff, SceneRasterizer, StridedTarget};
