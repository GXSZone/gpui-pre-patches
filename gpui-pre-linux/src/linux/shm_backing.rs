//! Anonymous POSIX shared memory mappings used by Wayland `wl_shm` and X11 MIT-SHM surfaces.

use std::{
    ffi::CString,
    io,
    os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
    ptr::NonNull,
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::{Context as _, Result, ensure};

static FALLBACK_SHM_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Page-aligned anonymous shared memory mapping backed by an unlinked file descriptor.
pub(crate) struct AnonymousShmMapping {
    fd: OwnedFd,
    ptr: NonNull<u8>,
    byte_len: usize,
}

impl AnonymousShmMapping {
    /// Allocates and maps a zero-initialized shared memory region of `byte_len` bytes.
    pub(crate) fn new(byte_len: usize) -> Result<Self> {
        ensure!(byte_len > 0, "shared memory mapping size must be positive");
        ensure!(
            byte_len.is_multiple_of(std::mem::size_of::<u32>()),
            "shared memory mapping size ({byte_len}) must be a multiple of 4 bytes"
        );
        let raw_size = libc::off_t::try_from(byte_len)
            .context("shared memory mapping size exceeds off_t range")?;

        let (fd, is_memfd) = create_anonymous_fd()?;
        resize_fd(fd.as_raw_fd(), raw_size)?;

        #[cfg(target_os = "linux")]
        if is_memfd {
            // Seal against shrinking so Wayland compositors can safely map the buffer
            // without risking SIGBUS from client-side truncation.
            // SAFETY: `fd` is a valid memfd created with `MFD_ALLOW_SEALING` when supported.
            let _ = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) };
        }
        #[cfg(not(target_os = "linux"))]
        let _ = is_memfd;

        // SAFETY: `fd` has been sized to `byte_len` bytes via `ftruncate`; mapping with
        // `MAP_SHARED` returns a page-aligned region owned exclusively until `munmap` in `Drop`.
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                byte_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(io::Error::last_os_error()).context("mmap failed for shared memory buffer");
        }
        let ptr = NonNull::new(mapped.cast::<u8>())
            .context("mmap returned a null pointer for shared memory buffer")?;

        Ok(Self { fd, ptr, byte_len })
    }

    #[inline]
    pub(crate) fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    #[inline]
    pub(crate) fn try_clone_fd(&self) -> io::Result<OwnedFd> {
        self.fd.try_clone()
    }

    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub(crate) fn pixels_mut(&mut self) -> &mut [u32] {
        debug_assert_eq!(self.ptr.as_ptr() as usize % std::mem::align_of::<u32>(), 0);
        // SAFETY: `mmap` guarantees page alignment (>= 4 bytes), `byte_len` is validated to be a
        // multiple of 4, and `&mut self` ensures exclusive Rust access while writing the frame.
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<u32>(), self.byte_len / 4)
        }
    }
}

impl Drop for AnonymousShmMapping {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.byte_len` originate from a successful `mmap` in `Self::new`.
        unsafe {
            let _ = libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.byte_len);
        }
    }
}

fn create_anonymous_fd() -> Result<(OwnedFd, bool)> {
    #[cfg(target_os = "linux")]
    {
        for flags in [
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            libc::MFD_CLOEXEC,
        ] {
            // SAFETY: `c"gpui-shm"` is a static NUL-terminated string.
            let raw = unsafe { libc::memfd_create(c"gpui-shm".as_ptr(), flags) };
            if raw >= 0 {
                // SAFETY: `memfd_create` returned a fresh owned file descriptor.
                return Ok((unsafe { OwnedFd::from_raw_fd(raw) }, true));
            }
        }
    }

    let base_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|dir| !dir.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let seq = FALLBACK_SHM_COUNTER.fetch_add(1, Ordering::Relaxed);
    let template_path = base_dir.join(format!("gpui-shm-{}-{seq}-XXXXXX", std::process::id()));
    let c_path = CString::new(template_path.to_string_lossy().into_owned())
        .context("temporary shared memory path contained interior NUL")?;
    let mut raw_bytes = c_path.into_bytes_with_nul();

    // SAFETY: `raw_bytes` is a mutable NUL-terminated buffer ending in `XXXXXX`.
    let raw_fd = unsafe {
        libc::mkostemp(
            raw_bytes.as_mut_ptr().cast::<libc::c_char>(),
            libc::O_CLOEXEC,
        )
    };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error()).context("mkostemp failed for shared memory buffer");
    }
    // SAFETY: `raw_bytes` now holds the created file path; unlinking immediately keeps the inode
    // anonymous while the descriptor remains open.
    unsafe {
        let _ = libc::unlink(raw_bytes.as_ptr().cast::<libc::c_char>());
        Ok((OwnedFd::from_raw_fd(raw_fd), false))
    }
}

fn resize_fd(raw_fd: libc::c_int, size: libc::off_t) -> Result<()> {
    loop {
        // SAFETY: `raw_fd` is a valid open writable file descriptor.
        let ret = unsafe { libc::ftruncate(raw_fd, size) };
        if ret == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err).context("ftruncate failed for shared memory buffer");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anonymous_shm_mapping_allocates_writes_and_shares_memory_across_cloned_fd() -> Result<()> {
        let mut mapping = AnonymousShmMapping::new(64 * 4)?;
        assert_eq!(mapping.byte_len(), 256);
        let pixels = mapping.pixels_mut();
        assert_eq!(pixels.len(), 64);
        pixels[0] = 0xFF11_2233;
        pixels[63] = 0x8040_2010;

        let cloned_fd = mapping.try_clone_fd()?;
        // SAFETY: mapping the cloned descriptor read-only verifies both descriptors share pages.
        let view = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                256,
                libc::PROT_READ,
                libc::MAP_SHARED,
                cloned_fd.as_raw_fd(),
                0,
            )
        };
        assert_ne!(view, libc::MAP_FAILED);
        // SAFETY: `view` maps 64 `u32` words initialized above.
        let shared_slice = unsafe { std::slice::from_raw_parts(view.cast::<u32>(), 64) };
        assert_eq!(shared_slice[0], 0xFF11_2233);
        assert_eq!(shared_slice[63], 0x8040_2010);
        // SAFETY: unmap temporary read view.
        unsafe {
            let _ = libc::munmap(view, 256);
        }
        Ok(())
    }

    #[test]
    fn rejects_zero_or_unaligned_shm_sizes() {
        assert!(AnonymousShmMapping::new(0).is_err());
        assert!(AnonymousShmMapping::new(7).is_err());
    }
}
