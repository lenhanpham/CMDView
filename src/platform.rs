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
