# gpui-pre-patches

Minimal, auditable patchset on top of `gpui-pre-wgpu 0.3.16` and `gpui-pre-linux 0.3.16`
(upstream snapshot `zed@344bcda`, Apache-2.0) consumed via Cargo `[patch.crates-io]` by
[ClipboardX](https://github.com/GXSZone/ClipboardX) while waiting for upstream fixes to land
and propagate through `gpui-pre` / `gpui-kit`.

## Patches Included

1. **`gpui-pre-linux` (Native 2D Shared-Memory Software Renderer Default)**:
   - Implements a zero-GPU, pure 2D shared-memory software renderer (`WaylandShmRenderer` via
     `wl_shm` `Argb8888`/`Xrgb8888` memfd pools and `X11ShmRenderer` via MIT-SHM 1.2 `AttachFd`
     with automatic stripe-chunked `PutImage` fallback) backed by a CPU sprite atlas (`ShmAtlas`)
     and full `SceneRasterizer` covering rounded/bordered/gradient quads, analytic Gaussian shadows,
     Slug vector paths, straight/wavy underlines, monochrome/subpixel glyphs, and polychrome images;
   - Defaults Linux rendering to `shm` so opening UI windows never loads `libvulkan`, Mesa/LLVM,
     DRM nodes, or `/dev/nvidiactl` (eliminating 2.6s+ suspended/VFIO dGPU wakeup stalls on hybrid
     laptops while retaining `GPUI_LINUX_RENDERER=wgpu` opt-in for hardware Vulkan/GL rendering).

2. **`gpui-pre-wgpu`**:
   - Probes `Backends::VULKAN` before lazy `Backends::GL` fallback (`GPUI_WGPU_BACKENDS=vulkan|gl|all`)
     when the `wgpu` renderer is explicitly selected;
   - Expands 1-bpp `swash::scale::image::Content::Mask` monochrome fallback glyphs to 4-bpp
     straight-alpha BGRA when `params.is_emoji == true`, preventing `wgpu` `Queue::write_texture`
     buffer-overrun validation errors (`396` vs `99` bytes) (https://github.com/zed-industries/gpui/issues/388);
   - Logs intentional `DeviceLostReason::Destroyed` callbacks at `debug` instead of `error`.

3. **`gpui-pre-linux` (Opt-in Idle `WgpuContext` Teardown)**:
   - Supports optional `GPUI_IDLE_GPU_RELEASE_MS=<ms>` idle `WgpuContext` release when running in
     `GPUI_LINUX_RENDERER=wgpu` mode (https://github.com/zed-industries/gpui/issues/375).
