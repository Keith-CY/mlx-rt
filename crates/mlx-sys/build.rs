//! Builds MLX and mlx-c from the sources pinned in `vendor/` and generates the raw bindings.
//!
//! MLX_METAL_JIT is on: MLX compiles its templated Metal kernels the first time each is used and the
//! system caches them, so the shader library built here stays small.
use std::env;
use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.join("../..").canonicalize().unwrap();
    let mlx = root.join("vendor/mlx");
    let mlx_c = root.join("vendor/mlx-c");
    for dir in [&mlx, &mlx_c] {
        assert!(
            dir.join("CMakeLists.txt").exists(),
            "{} is empty: run `git submodule update --init`",
            dir.display()
        );
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", mlx_c.join("mlx/c").display());
    println!("cargo:rerun-if-env-changed=MLX_RS_METAL_JIT");

    let jit = env::var("MLX_RS_METAL_JIT").map(|v| v != "0").unwrap_or(true);
    let dst = cmake::Config::new(&mlx_c)
        // mlx-c fetches MLX by tag; point it at the pinned checkout instead
        .define("FETCHCONTENT_SOURCE_DIR_MLX", &mlx)
        .define("FETCHCONTENT_FULLY_DISCONNECTED", "OFF")
        .define("MLX_C_BUILD_EXAMPLES", "OFF")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("MLX_BUILD_METAL", "ON")
        .define("MLX_METAL_JIT", if jit { "ON" } else { "OFF" })
        .define("MLX_BUILD_GGUF", "OFF")
        .define("MLX_BUILD_PYTHON_STUBS", "OFF")
        .define("MLX_USE_CCACHE", "OFF")
        .define("CMAKE_OSX_DEPLOYMENT_TARGET", "14.0")
        .profile("Release")
        .build();

    println!("cargo:rustc-link-search=native={}", dst.join("lib").display());
    println!("cargo:rustc-link-lib=static=mlxc");
    println!("cargo:rustc-link-lib=static=mlx");
    println!("cargo:rustc-link-lib=c++");
    for framework in ["Metal", "Foundation", "QuartzCore", "Accelerate"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    // where the shader library ended up, for crates above to pass to mlx_metal_set_metallib_path
    println!("cargo:root={}", dst.display());

    let bindings = bindgen::Builder::default()
        .header(mlx_c.join("mlx/c/mlx.h").to_str().unwrap())
        .clang_arg(format!("-I{}", mlx_c.display()))
        .allowlist_function("mlx_.*")
        .allowlist_function("_mlx_.*")
        .allowlist_type("mlx_.*")
        .allowlist_var("MLX_.*")
        .default_enum_style(bindgen::EnumVariation::Rust { non_exhaustive: false })
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("bindgen over mlx/c/mlx.h");
    bindings
        .write_to_file(PathBuf::from(env::var("OUT_DIR").unwrap()).join("bindings.rs"))
        .unwrap();
}
