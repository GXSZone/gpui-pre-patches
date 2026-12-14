# gpui-pre-patches

Minimal, auditable patchset on top of `gpui-pre-wgpu 0.3.16`, `gpui-pre-linux 0.3.16`,
`gpui-pre-apple 0.3.16`, and `gpui-pre-macos 0.3.16` (upstream snapshot `zed@344bcda`, Apache-2.0)
consumed via Cargo `[patch.crates-io]` by [ClipboardX](https://github.com/GXSZone/ClipboardX)
while waiting for upstream fixes to land and propagate through `gpui-pre` / `gpui-kit`.

## Patches Included

1. **`gpui-pre-swrast` (Shared CPU 2D Software Rasterizer & Sprite Atlas)**:
   - Platform-independent CPU 2D rasterizer (`SceneRasterizer`) and CPU sprite atlas (`CpuAtlas`)
     supporting arbitrary aligned row strides (`stride_pixels`), optional monochrome gamma/contrast
     LUTs (enabled for Linux FreeType/swash, linear for macOS CoreText to match `shaders.metal`),
     rounded/bordered/gradient quads, analytic Gaussian shadows, Slug vector paths, straight/wavy
     underlines, monochrome/subpixel/polychrome sprites, and `NativeViews` cutout punches.

2. **`gpui-pre-apple` & `gpui-pre-macos` (Native Zero-Metal 2D `IOSurface` Renderer Default)**:
   - Defaults macOS rendering to a zero-Metal CPU 2D backend backed by `gpui-pre-swrast` and
     zero-copy BGRA `IOSurfaceRef` presentation via `CALayer.contents`, completely bypassing
     `MTLDevice`, Apple GPU driver initialization, shader pipelines, and `CAMetalLayer` drawables
     while retaining `GPUI_MACOS_RENDERER=metal` opt-in for hardware Metal rendering;
   - Reclaims offscreen surfaces via `IOSurfaceSetPurgeable(kIOSurfacePurgeableVolatile)` on
     main-queue GCD timers (100 ms for extra buffers, 2 s for the spare buffer) and marks all
     surfaces purgeable immediately when the window is occluded/hidden, restoring and triggering a
     redraw if macOS discarded the surface while hidden.

3. **`gpui-pre-linux` (Native 2D Shared-Memory Software Renderer Default)**:
   - Presents `gpui-pre-swrast` frames via Wayland `wl_shm` (`Argb8888`/`Xrgb8888`) memfd pools and
     X11 MIT-SHM 1.2 `AttachFd` (with chunked `PutImage` fallback) so opening UI windows never loads
     `libvulkan`, Mesa/LLVM, DRM nodes, or `/dev/nvidiactl` (retaining `GPUI_LINUX_RENDERER=wgpu`);
   - Supports optional `GPUI_IDLE_GPU_RELEASE_MS=<ms>` idle `WgpuContext` release when running in
     `GPUI_LINUX_RENDERER=wgpu` mode (https://github.com/zed-industries/gpui/issues/375).

4. **`gpui-pre-wgpu`**:
   - Probes `Backends::VULKAN` before lazy `Backends::GL` fallback (`GPUI_WGPU_BACKENDS=vulkan|gl|all`)
     when the `wgpu` renderer is explicitly selected;
   - Expands 1-bpp `swash::scale::image::Content::Mask` monochrome fallback glyphs to 4-bpp
     straight-alpha BGRA when `params.is_emoji == true` (https://github.com/zed-industries/gpui/issues/388);
   - Logs intentional `DeviceLostReason::Destroyed` callbacks at `debug` instead of `error`.
