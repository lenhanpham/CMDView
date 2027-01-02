// Embed icon into .exe file when compiling on Windows

#[cfg(windows)]
use std::path::PathBuf;

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        // Reserve an 8 MiB main-thread stack on Windows (matching Linux/macOS defaults; MinGW
        // defaults to 1 MiB, which Shell file dialogs + GPU pipeline compilation can overflow).
        match std::env::var("CARGO_CFG_TARGET_ENV").as_deref() {
            Ok("msvc") => println!("cargo:rustc-link-arg=/STACK:8388608"),
            _ => println!("cargo:rustc-link-arg=-Wl,--stack,8388608"),
        }
    }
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

