#[cfg(any(target_os = "linux", target_os = "freebsd"))]
mod linux;

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
pub use linux::{current_platform, linux_platform};

#[cfg(all(test, not(any(target_os = "linux", target_os = "freebsd"))))]
#[allow(dead_code)]
mod linux {
    pub(crate) mod rasterizer;
    pub(crate) mod renderer;
    pub(crate) mod shm_atlas;
}
