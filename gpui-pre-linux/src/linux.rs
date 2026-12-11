mod dispatcher;
mod display_connection;
mod headless;
mod keyboard;
mod platform;
#[cfg(any(feature = "wayland", feature = "x11"))]
mod power;
mod system_notifications;
#[cfg(any(feature = "wayland", feature = "x11"))]
mod text_system;
#[cfg(feature = "wayland")]
mod wayland;
#[cfg(feature = "x11")]
mod x11;

#[cfg(any(feature = "wayland", feature = "x11"))]
mod xdg_desktop_portal;

pub use dispatcher::*;
pub(crate) use display_connection::{Backend, DisplayConnection, select_backend};
pub(crate) use headless::*;
pub(crate) use keyboard::*;
pub(crate) use platform::*;
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) use text_system::*;
#[cfg(feature = "wayland")]
pub(crate) use wayland::*;
#[cfg(feature = "x11")]
pub(crate) use x11::*;

use std::rc::Rc;

use gpui::WindowingModes;

/// Returns the default platform implementation for the current OS.
///
/// A windowed platform connects to the display server the process environment names, or starts
/// headless when it names none, and can switch between those modes later. A headless platform
/// stays headless.
pub fn current_platform(headless: bool) -> Rc<dyn gpui::Platform> {
    if headless || std::env::var_os("ZED_HEADLESS").is_some() {
        linux_platform(WindowingModes::HEADLESS)
    } else {
        linux_platform(WindowingModes::all())
    }
}

/// Returns a platform that may switch among `allowed_modes`.
///
/// It starts windowed in the process's own environment, or headless if that names no allowed
/// display server. Set another initial mode with [`gpui::Application::with_windowing`].
pub fn linux_platform(allowed_modes: WindowingModes) -> Rc<dyn gpui::Platform> {
    Rc::new(LinuxPlatform::new(allowed_modes))
}

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) const DEFAULT_IDLE_GPU_RELEASE_MS: u64 = 2_000;

/// Returns the idle grace period before releasing the shared `WgpuContext` after the last
/// Linux window closes, configurable via `GPUI_IDLE_GPU_RELEASE_MS` (`off`/`none`/`never` disables).
#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) fn idle_gpu_release_delay() -> Option<std::time::Duration> {
    parse_idle_gpu_release_delay(std::env::var("GPUI_IDLE_GPU_RELEASE_MS").ok().as_deref())
}

#[cfg(any(feature = "wayland", feature = "x11"))]
pub(crate) fn parse_idle_gpu_release_delay(raw: Option<&str>) -> Option<std::time::Duration> {
    match raw.map(str::trim) {
        None | Some("") => Some(std::time::Duration::from_millis(DEFAULT_IDLE_GPU_RELEASE_MS)),
        Some(val)
            if val.eq_ignore_ascii_case("off")
                || val.eq_ignore_ascii_case("none")
                || val.eq_ignore_ascii_case("never") =>
        {
            None
        }
        Some(val) => match val.parse::<u64>() {
            Ok(ms) => Some(std::time::Duration::from_millis(ms)),
            Err(_) => Some(std::time::Duration::from_millis(DEFAULT_IDLE_GPU_RELEASE_MS)),
        },
    }
}

#[cfg(all(test, any(feature = "wayland", feature = "x11")))]
mod idle_gpu_release_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn parse_idle_gpu_release_delay_handles_default_custom_zero_and_disable() {
        assert_eq!(
            parse_idle_gpu_release_delay(None),
            Some(Duration::from_millis(DEFAULT_IDLE_GPU_RELEASE_MS))
        );
        assert_eq!(
            parse_idle_gpu_release_delay(Some("")),
            Some(Duration::from_millis(DEFAULT_IDLE_GPU_RELEASE_MS))
        );
        assert_eq!(
            parse_idle_gpu_release_delay(Some("0")),
            Some(Duration::from_millis(0))
        );
        assert_eq!(
            parse_idle_gpu_release_delay(Some("50")),
            Some(Duration::from_millis(50))
        );
        assert_eq!(parse_idle_gpu_release_delay(Some("off")), None);
        assert_eq!(parse_idle_gpu_release_delay(Some("NEVER")), None);
        assert_eq!(parse_idle_gpu_release_delay(Some("none")), None);
        assert_eq!(
            parse_idle_gpu_release_delay(Some("invalid")),
            Some(Duration::from_millis(DEFAULT_IDLE_GPU_RELEASE_MS))
        );
    }
}
