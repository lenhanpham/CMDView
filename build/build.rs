// Nhúng icon vào file .exe khi biên dịch trên Windows

#[cfg(windows)]
use std::path::PathBuf;

fn main() {
    #[cfg(windows)]
    {
        println!("cargo:rerun-if-changed=assets/icon.ico");
        let manifest_dir = PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").unwrap()
        );

        let icon_path = manifest_dir.join("assets").join("icon.ico");

        if !icon_path.exists() {
            panic!("Icon file not found: {}", icon_path.display());
        }

        if let Err(e) = winresource::WindowsResource::new()
            .set_icon(icon_path.to_str().unwrap())
            .set("CompanyName", "Le Nhan Pham")
            .set("LegalCopyright", "Copyright (c) Le Nhan Pham")
            .compile()
        {
            panic!("Failed to embed Windows icon: {e}");
        }
    }
}

