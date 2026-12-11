# gpui-pre-patches

Minimal, auditable patchset on top of `gpui-pre-wgpu 0.3.16` and `gpui-pre-linux 0.3.16`
(upstream snapshot `zed@344bcda`, Apache-2.0) consumed via Cargo `[patch.crates-io]` by
[ClipboardX](https://github.com/GXSZone/ClipboardX) while waiting for upstream fixes to land
and propagate through `gpui-pre` / `gpui-kit`.

## Patches Included

1. **`gpui-pre-wgpu`**: Expand 1-bpp `swash::scale::image::Content::Mask` monochrome fallback
   glyphs to 4-bpp straight-alpha BGRA when `params.is_emoji == true`, preventing repeated
   `wgpu` `Queue::write_texture` buffer-overrun validation errors (`396` vs `99` bytes).
   Also log intentional `DeviceLostReason::Destroyed` callbacks at `debug` instead of `error`.
   - Upstream issue: https://github.com/zed-industries/gpui/issues/388

2. **`gpui-pre-linux`**: Release the shared `WgpuContext` after all Wayland or X11 windows
   remain closed for `GPUI_IDLE_GPU_RELEASE_MS` (default `2000` ms; set `off`/`none`/`never`
   to disable), and preserve `compositor_gpu` across window reopen cycles so recreated GPU
   contexts still target the compositor adapter.
   - Upstream issue: https://github.com/zed-industries/gpui/issues/375

## Exit Plan

Once upstream GPUI merges both fixes and `gpui-kit` / `gpui-pre` releases include them,
remove the two `[patch.crates-io]` lines in ClipboardX's root `Cargo.toml` and archive this
repository.