//! Linux renderer backend selection (`shm` 2D shared-memory default vs `wgpu` GPU opt-in).

/// Maximum drawable dimension supported by the software shared-memory renderer.
pub(crate) const MAX_SHM_TEXTURE_SIZE: u32 = 16_384;

/// Active rendering backend for Linux windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinuxRendererMode {
    /// Pure 2D CPU rasterizer presenting via Wayland `wl_shm` or X11 MIT-SHM / `PutImage`.
    /// Avoids loading Vulkan, OpenGL, Mesa/LLVM, or waking discrete GPUs.
    Shm,
    /// Hardware-accelerated `WgpuRenderer` (Vulkan / GL), enabled via `GPUI_LINUX_RENDERER=wgpu`.
    Wgpu,
}

/// Parses `GPUI_LINUX_RENDERER` with `Shm` as the zero-config default.
pub(crate) fn parse_linux_renderer_mode(raw: Option<&str>) -> LinuxRendererMode {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return LinuxRendererMode::Shm;
    };
    if trimmed.eq_ignore_ascii_case("shm")
        || trimmed.eq_ignore_ascii_case("cpu")
        || trimmed.eq_ignore_ascii_case("software")
        || trimmed.eq_ignore_ascii_case("2d")
    {
        LinuxRendererMode::Shm
    } else if trimmed.eq_ignore_ascii_case("wgpu")
        || trimmed.eq_ignore_ascii_case("vulkan")
        || trimmed.eq_ignore_ascii_case("gpu")
        || trimmed.eq_ignore_ascii_case("gl")
    {
        LinuxRendererMode::Wgpu
    } else {
        log::warn!(
            "Unrecognized GPUI_LINUX_RENDERER={trimmed:?}; defaulting to native 2D shm renderer"
        );
        LinuxRendererMode::Shm
    }
}

/// Returns the configured [`LinuxRendererMode`] for this process.
#[inline]
pub(crate) fn linux_renderer_mode() -> LinuxRendererMode {
    parse_linux_renderer_mode(std::env::var("GPUI_LINUX_RENDERER").ok().as_deref())
}

/// Returns `true` only when the user explicitly opted into the `wgpu` GPU backend.
#[inline]
pub(crate) fn use_wgpu_renderer() -> bool {
    linux_renderer_mode() == LinuxRendererMode::Wgpu
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_shm_and_honors_explicit_wgpu_or_shm_values() {
        assert_eq!(parse_linux_renderer_mode(None), LinuxRendererMode::Shm);
        assert_eq!(parse_linux_renderer_mode(Some("")), LinuxRendererMode::Shm);
        assert_eq!(
            parse_linux_renderer_mode(Some("  ")),
            LinuxRendererMode::Shm
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("shm")),
            LinuxRendererMode::Shm
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("SHM")),
            LinuxRendererMode::Shm
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("cpu")),
            LinuxRendererMode::Shm
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("2d")),
            LinuxRendererMode::Shm
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("wgpu")),
            LinuxRendererMode::Wgpu
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("WGPU")),
            LinuxRendererMode::Wgpu
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("vulkan")),
            LinuxRendererMode::Wgpu
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("gpu")),
            LinuxRendererMode::Wgpu
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("gl")),
            LinuxRendererMode::Wgpu
        );
        assert_eq!(
            parse_linux_renderer_mode(Some("unknown")),
            LinuxRendererMode::Shm
        );
    }
}
