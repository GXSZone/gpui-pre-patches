#![cfg_attr(not(any(target_os = "macos", target_os = "ios")), allow(dead_code))]
//! Shared Apple rendering, task dispatch, and system services for GPUI.
//!
//! Renders GPUI scenes via the native zero-Metal 2D `IOSurface` software backend by default on
//! macOS (with `GPUI_MACOS_RENDERER=metal` opt-in), alongside text rendering, Keychain access,
//! and thermal notifications.

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod dispatcher;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod display_link;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod keychain;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod metal_atlas;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod metal_renderer;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod process_info;
#[cfg(any(target_os = "macos", target_os = "ios", test))]
pub mod software_renderer;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "font-kit"))]
mod open_type;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "font-kit"))]
mod text_system;

#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2::MainThreadMarker;

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use dispatcher::{AppleActivity, AppleDispatcher};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "font-kit"))]
pub use text_system::AppleTextSystem;

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[inline]
pub fn main_thread_marker() -> Option<MainThreadMarker> {
    thread_local! {
        static MAIN_THREAD_MARKER: Option<MainThreadMarker> = MainThreadMarker::new();
    }
    MAIN_THREAD_MARKER.with(|marker| *marker)
}

#[cfg(all(test, any(target_os = "macos", target_os = "ios")))]
mod tests {
    use super::main_thread_marker;

    #[test]
    fn main_thread_marker_rejects_background_threads() {
        std::thread::spawn(|| {
            assert_eq!(main_thread_marker(), None);
            assert_eq!(main_thread_marker(), None);
        })
        .join()
        .expect("background thread panicked");
    }
}
