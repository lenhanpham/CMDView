//! Xử lý báo lỗi theo hệ điều hành (ghi file log; trên Windows hiện thêm hộp thoại).

/// Ghi lỗi ra file log; trên Windows còn hiện hộp thoại vì không có cửa sổ dòng lệnh
pub(crate) fn report(error: &str) {
    let log = std::env::temp_dir().join("cmdview-error.log");
    let _ = std::fs::write(&log, error);
    eprintln!("{error}");
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn MessageBoxW(
                window: *mut core::ffi::c_void,
                text: *const u16,
                title: *const u16,
                kind: u32,
            ) -> i32;
        }
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let text = wide(&format!("{error}\n\nSaved to: {}", log.display()));
        let title = wide("CMDView Error");
        // 0x10: biểu tượng lỗi
        unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), 0x10) };
    }
}

/// Append a non-fatal diagnostic message to `cmdview-error.log` without blocking UI popups.
#[allow(dead_code)]
pub(crate) fn log_error(msg: &str) {
    use std::io::Write;
    let log = std::env::temp_dir().join("cmdview-error.log");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&log) {
        let _ = writeln!(f, "{msg}");
    }
    eprintln!("[CMDView] {msg}");
}

/// Platform configuration directory (`%APPDATA%\CMDView`, `$XDG_CONFIG_HOME/cmdview`, or `~/Library/Application Support/CMDView`).
pub(crate) fn config_dir() -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("APPDATA").map(|p| std::path::PathBuf::from(p).join("CMDView"))
    }
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(|p| {
            std::path::PathBuf::from(p)
                .join("Library")
                .join("Application Support")
                .join("CMDView")
        })
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            Some(std::path::PathBuf::from(xdg).join("cmdview"))
        } else {
            std::env::var_os("HOME").map(|p| std::path::PathBuf::from(p).join(".config").join("cmdview"))
        }
    }
}

/// Detect whether the current display session is likely remote (Windows RDP or forwarded X11).
#[allow(dead_code)]
pub(crate) fn is_remote_session() -> bool {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetSystemMetrics(index: i32) -> i32;
        }
        // SM_REMOTESESSION = 0x1000
        return unsafe { GetSystemMetrics(0x1000) } != 0;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Ok(display) = std::env::var("DISPLAY") {
            return display_has_remote_host(&display);
        }
        false
    }
    #[cfg(target_os = "macos")]
    {
        false
    }
}

/// Pure helper: returns true when an X11 `DISPLAY` string specifies a non-local host (e.g. `localhost:10.0`).
#[allow(dead_code)]
pub(crate) fn display_has_remote_host(display: &str) -> bool {
    let trimmed = display.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') || trimmed.starts_with('/') {
        return false;
    }
    trimmed.contains(':')
}
