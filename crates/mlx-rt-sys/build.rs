//! Builds MLX and mlx-c from the sources pinned in `vendor/`, with this library's runtime layer
//! (`runtime/`) compiled into the mlx-c library, and generates the raw bindings of both.
//!
//! The runtime layer is C++ and Objective-C++ with a C interface of its own (`mlx/rt/*.h`), for what
//! mlx-c does not offer: wrapping memory MLX does not own with a report of whether it was copied,
//! and, with the `coreml` feature, Core ML models whose inputs and outputs are MLX arrays. That
//! feature links the Core ML, CoreVideo and IOSurface frameworks.
//!
//! With the `coreai` feature, Core AI models on MLX arrays too (`runtime/src/coreai.swift`). Core
//! AI's interface is in Swift only, so that file is Swift, behind C functions (`mlx/rt/coreai.h`).
//! CMake's Makefile generator, which builds the rest, does not compile Swift: this script runs
//! `swiftc -emit-library -static` itself. The feature needs the macOS 27 SDK (Xcode 27); with an
//! older one the build stops here and says so. The deployment target stays macOS 14: every Core AI
//! call is behind `#available(macOS 27, *)`, its symbols are imported weakly, and so is the
//! framework, so that one binary runs on older systems and reports Core AI unavailable there.
//!
//! Without the `cpu` feature MLX is built without its CPU backend (`MLX_BUILD_CPU=OFF`): about 10 MB
//! less in a program; an operation on a CPU stream is an error, except reading a safetensors file.
//!
//! MLX_METAL_JIT is on: MLX compiles its templated Metal kernels the first time each is used and the
//! system caches them, so the shader library built here stays small.
//!
//! The core can also come prebuilt, from the archives of a GitHub release or a directory: see
//! `prebuilt.rs` for how they are named, where this script looks, which of a release's archives
//! (built for macOS 14.0 and for 26.2) a build takes, and when it builds from source instead.
//!
//! The macOS the core in use was built for is this crate's `CORE_MACOS_TARGET`
//! (`MLX_RT_CORE_MACOS_TARGET` for rustc).
//!
//! MLX and mlx-c are built from copies with the patches of `patches/` applied, so that the
//! submodules' working trees stay clean. The shader library (`mlx.metallib`) ends up in
//! `$OUT_DIR/lib`; with the `embed-metallib` feature this crate has its bytes as
//! [`MLX_METALLIB`], for `mlx-rt` to give MLX at run time instead of a file.
//!
//! `vendor/`, `patches/` and `runtime/` are directories of this crate: in the repository, links
//! to the directories of the same names at its root; in the published package, copies of what
//! the build reads in them (`include` in Cargo.toml).
//!
//! On docs.rs (`DOCS_RS` set) nothing is built: see [`docs_rs`].
use std::env;
use std::path::{Path, PathBuf};

#[path = "prebuilt.rs"]
mod prebuilt;

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=prebuilt.rs");
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var_os("DOCS_RS").is_some() {
        docs_rs(&manifest);
        println!("cargo:rustc-env=MLX_RT_CORE_MACOS_TARGET=14.0");
        return;
    }
    // the directories the links lead to, for `cp` and `rerun-if-changed`
    let source = |name: &str| {
        let path = manifest.join(name);
        path.canonicalize().unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    };
    let mlx = source("vendor/mlx");
    let mlx_c = source("vendor/mlx-c");
    let patches = source("patches");
    let runtime = source("runtime");
    for dir in [&mlx, &mlx_c] {
        assert!(dir.join("CMakeLists.txt").exists(), "{} is empty: run `git submodule update --init`", dir.display());
    }
    println!("cargo:rerun-if-changed={}", patches.display());
    println!("cargo:rerun-if-changed={}", runtime.display());
    let coreml = env::var_os("CARGO_FEATURE_COREML").is_some();
    let coreai = env::var_os("CARGO_FEATURE_COREAI").is_some();
    let cpu = env::var_os("CARGO_FEATURE_CPU").is_some();
    // before MLX is built, so that a missing SDK stops the build at once
    if coreai {
        require_sdk(27);
        println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
        let target = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_default();
        let major = target.split('.').next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        if major < 14 {
            println!(
                "cargo:warning=the `coreai` feature links Swift's runtime from /usr/lib/swift: link the program with \
                 MACOSX_DEPLOYMENT_TARGET=14.0 and -C link-arg=-Wl,-rpath,/usr/lib/swift (see mlx_rt::coreai)"
            );
        }
    }

    // MLX and mlx-c where they come from: what is built, and mlx-c's headers, which the bindings
    // are made of. Nothing under `$OUT_DIR` is named to Cargo: this script writes its copies
    // there on every run, so Cargo would find them newer than the run that made them and run the
    // script again every time.
    println!("cargo:rerun-if-changed={}", mlx.display());
    println!("cargo:rerun-if-changed={}", mlx_c.display());
    // mlx-c is built from a patched copy, so the submodule's working tree stays clean
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mlx_c = patched_copy(&mlx_c, &patches.join("mlx-c"), &out.join("mlx-c"));
    // and MLX too: the shader library from memory (patches/mlx)
    let mlx = patched_copy(&mlx, &patches.join("mlx"), &out.join("mlx"));
    with_runtime(&runtime, &mlx_c);
    println!("cargo:rerun-if-env-changed=MLX_RS_METAL_JIT");

    let deployment = deployment_target();
    let jit = env::var("MLX_RS_METAL_JIT").map(|v| v != "0").unwrap_or(true);
    println!("cargo:rerun-if-changed={}", manifest.join("prebuilt.txt").display());
    println!("cargo:rerun-if-env-changed=MLX_RT_PREBUILT_TABLE");
    let mut table = prebuilt::Table::read(&manifest.join("prebuilt.txt"));
    if let Some(other) = env::var_os("MLX_RT_PREBUILT_TABLE").filter(|t| !t.is_empty()) {
        println!("cargo:rerun-if-changed={}", Path::new(&other).display());
        table.replace_archives(Path::new(&other));
    }
    let files = prebuilt::core_files(&manifest, &table);
    let key = prebuilt::Key {
        mlx_commit: table.mlx_commit.clone(),
        mlx_c_commit: table.mlx_c_commit.clone(),
        coreml,
        cpu,
        digest: prebuilt::core_digest(&files),
        deployment: deployment.clone(),
    };
    // for tools/pack_core.sh, which writes the first into the archive and names it by the second;
    // the third is what the digest is of
    std::fs::write(out.join("MANIFEST"), key.manifest()).unwrap();
    std::fs::write(out.join("ARCHIVE"), key.archive()).unwrap();
    std::fs::write(out.join("core-files.txt"), files).unwrap();
    let prebuilt = prebuilt::find(&key, &table, jit, sdk_version().and_then(|sdk| prebuilt::version(&sdk)));
    // what the core in use is built for: the archive's macOS, or this build's from source
    let built_for = prebuilt.as_ref().map_or(&deployment, |(_, built_for)| built_for);
    println!("cargo:rustc-env=MLX_RT_CORE_MACOS_TARGET={built_for}");
    let prebuilt = prebuilt.as_ref().map(|(dir, _)| dir);

    let lib = match prebuilt {
        Some(dir) => {
            // the shader library where the source build leaves it, for `MLX_METALLIB`
            std::fs::create_dir_all(out.join("lib")).unwrap();
            std::fs::copy(dir.join("lib/mlx.metallib"), out.join("lib/mlx.metallib")).unwrap();
            println!("cargo:rerun-if-changed={}", dir.join("MANIFEST").display());
            dir.join("lib")
        }
        None => {
            let dst = cmake::Config::new(&mlx_c)
                // mlx-c fetches MLX by tag; point it at the pinned checkout instead
                .define("FETCHCONTENT_SOURCE_DIR_MLX", &mlx)
                .define("FETCHCONTENT_FULLY_DISCONNECTED", "OFF")
                .define("MLX_C_BUILD_EXAMPLES", "OFF")
                .define("BUILD_SHARED_LIBS", "OFF")
                .define("MLX_BUILD_METAL", "ON")
                .define("MLX_METAL_JIT", if jit { "ON" } else { "OFF" })
                .define("MLX_BUILD_GGUF", "OFF")
                .define("MLX_BUILD_CPU", if cpu { "ON" } else { "OFF" })
                .define("MLX_BUILD_PYTHON_STUBS", "OFF")
                .define("MLX_USE_CCACHE", "OFF")
                .define("CMAKE_OSX_DEPLOYMENT_TARGET", &deployment)
                .define("MLX_RT_COREML", if coreml { "ON" } else { "OFF" })
                .define("MLX_RT_COREAI", if coreai { "ON" } else { "OFF" })
                .profile("Release")
                .build();
            dst.join("lib")
        }
    };

    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=mlxc");
    println!("cargo:rustc-link-lib=static=mlx");
    println!("cargo:rustc-link-lib=c++");
    compiler_runtime();
    // IOKit: the quantized kernels ask it how many cores the GPU has
    for framework in ["Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    // the Core ML bridge; CoreVideo and IOSurface are for Float16 buffers that Core ML hands to the
    // Neural Engine without a copy
    if coreml {
        for framework in ["CoreML", "CoreVideo", "IOSurface"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }
    if coreai {
        swift_library(&runtime.join("src/coreai.swift"), &out, "mlxrt_coreai");
    }
    // the directory of the static libraries and the shader library
    println!("cargo:root={}", lib.display());

    // the archive's bindings, made for the same headers and features, unless the Core AI bridge
    // adds its own (the archives are built without it)
    if let (Some(dir), false) = (prebuilt, coreai) {
        std::fs::copy(dir.join("bindings.rs"), out.join("bindings.rs")).unwrap();
        return;
    }

    let mut bridges = Vec::new();
    if coreml {
        bridges.push("MLX_RT_COREML");
    }
    if coreai {
        bridges.push("MLX_RT_COREAI");
    }
    bindings(&mlx_c, &bridges).write_to_file(out.join("bindings.rs")).unwrap();
    // what docs.rs takes instead (docs-bindings.rs, see `docs_rs`): every bridge declared
    bindings(&mlx_c, &["MLX_RT_COREML", "MLX_RT_COREAI"]).write_to_file(out.join("docs-bindings.rs")).unwrap();
}

/// The bindings of mlx-c and the runtime layer, from the patched copy of mlx-c at `mlx_c`, with
/// the bridges of the runtime layer that `defines` names (`MLX_RT_COREML`, `MLX_RT_COREAI`).
fn bindings(mlx_c: &Path, defines: &[&str]) -> bindgen::Bindings {
    let mut builder = bindgen::Builder::default()
        // mlx-c's header, and the runtime layer's
        .header(mlx_c.join("runtime/mlx/rt/rt.h").to_str().unwrap())
        .clang_arg(format!("-I{}", mlx_c.display()))
        .clang_arg(format!("-I{}", mlx_c.join("runtime").display()));
    for define in defines {
        builder = builder.clang_arg(format!("-D{define}"));
    }
    builder
        .allowlist_function("mlx_.*")
        .allowlist_function("_mlx_.*")
        .allowlist_type("mlx_.*")
        .allowlist_var("MLX_.*")
        .default_enum_style(bindgen::EnumVariation::Rust { non_exhaustive: false })
        .parse_callbacks(Box::new(Watched { out: PathBuf::from(env::var("OUT_DIR").unwrap()) }))
        .generate()
        .expect("bindgen over mlx/rt/rt.h")
}

/// Tells Cargo to run this script again when a header the bindings were made of changes, or a
/// variable bindgen read: what `bindgen::CargoCallbacks` does, but for the headers under
/// `$OUT_DIR`. Those are this script's own copies, written anew on every run and so always newer
/// than the run; what they are copied from (`vendor/mlx-c`, `runtime`, `patches`) is named to
/// Cargo in `main`.
#[derive(Debug)]
struct Watched {
    out: PathBuf,
}

impl Watched {
    fn watch(&self, file: &str) {
        if !Path::new(file).starts_with(&self.out) {
            println!("cargo:rerun-if-changed={file}");
        }
    }
}

impl bindgen::callbacks::ParseCallbacks for Watched {
    fn header_file(&self, filename: &str) {
        self.watch(filename);
    }

    fn include_file(&self, filename: &str) {
        self.watch(filename);
    }

    fn read_env_var(&self, key: &str) {
        println!("cargo:rerun-if-env-changed={key}");
    }
}

/// The build on docs.rs, which documents this crate and the crates on it on Linux, without the
/// macOS SDK, Metal, CMake or the network: nothing is built or linked. The bindings are
/// `docs-bindings.rs`, what bindgen makes of the headers with every bridge of the runtime layer
/// declared; a source build writes the same into `$OUT_DIR/docs-bindings.rs`, and CI checks that
/// the two are equal. The shader library of `MLX_METALLIB` is empty.
fn docs_rs(manifest: &Path) {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let bindings = manifest.join("docs-bindings.rs");
    println!("cargo:rerun-if-changed={}", bindings.display());
    std::fs::copy(&bindings, out.join("bindings.rs")).unwrap_or_else(|e| panic!("{}: {e}", bindings.display()));
    std::fs::create_dir_all(out.join("lib")).unwrap();
    std::fs::write(out.join("lib/mlx.metallib"), b"").unwrap();
    println!("cargo:root={}", out.join("lib").display());
}

/// Links clang's runtime library (`libclang_rt.osx.a`), for what MLX's objects call in it
/// (`__isPlatformVersionAtLeast`, behind `@available`). Rust's own builtins provide that symbol
/// in most builds, but not to native code after fat LTO, which internalizes them; the program
/// then does not link. Not bundled into the rlib: given to the final link, where only the
/// members still undefined are taken.
fn compiler_runtime() {
    use std::process::Command;
    let Ok(output) = Command::new("xcrun").args(["clang", "-print-resource-dir"]).output() else {
        println!("cargo:warning=xcrun clang -print-resource-dir failed: not linking libclang_rt.osx.a");
        return;
    };
    let dir = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim()).join("lib/darwin");
    if dir.join("libclang_rt.osx.a").is_file() {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static:-bundle=clang_rt.osx");
    } else {
        println!("cargo:warning={} has no libclang_rt.osx.a: not linking it", dir.display());
    }
}

/// The version of the macOS SDK that `xcrun` finds, such as `26.5`; `None` when `xcrun` fails.
fn sdk_version() -> Option<String> {
    use std::process::Command;
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-env-changed=SDKROOT");
    let output = Command::new("xcrun").args(["--sdk", "macosx", "--show-sdk-version"]).output();
    match output {
        Ok(output) if output.status.success() => Some(String::from_utf8_lossy(&output.stdout).trim().to_string()),
        _ => None,
    }
}

/// Stops the build unless the macOS SDK that `xcrun` finds is version `major` or later.
fn require_sdk(major: u32) {
    let version = sdk_version().unwrap_or_else(|| String::from("unknown (xcrun failed)"));
    let found = version.split('.').next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    if found < major {
        panic!(
            "the `coreai` feature needs the macOS {major} SDK (Xcode {major} or later); the SDK found is \
             {version}. Select a newer Xcode (DEVELOPER_DIR or xcode-select), or build without the feature."
        );
    }
}

/// The macOS the build is for: `MACOSX_DEPLOYMENT_TARGET` when it names 14.0 or later, 14.0
/// otherwise. MLX built from source is built for it; a prebuilt core is one built for it or for
/// an earlier macOS (`prebuilt.rs`).
///
/// MLX builds its kernels for the neural accelerators of the GPU (Apple M5 and later; MLX calls
/// them NAX) only for a target of 26.2 or later, with an SDK of 26.2 or later: at 14.0 a large
/// matrix product, and with it the reading of a prompt, runs on the GPU's ordinary cores, two to
/// three times slower on such a chip. A program built for 26.2 starts only on macOS 26.2 or later;
/// on an older chip MLX picks the ordinary kernels at run time.
///
/// The variable is the one the linker reads for the program itself, so the core never asks for
/// a later macOS than the program says it runs on (above this library's own floor of 14.0).
/// Nothing else is looked at: not the macOS or the chip of the machine that builds, which is not
/// where every program runs.
fn deployment_target() -> String {
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    let asked = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_default();
    match prebuilt::version(&asked) {
        Some((major, minor)) if major >= 14 => format!("{major}.{minor}"),
        _ => "14.0".to_string(),
    }
}

/// Compiles the Swift file `source` into the static library `lib<name>.a` in `out` and links it,
/// with the Swift runtime of the OS.
///
/// The library names the Core AI frameworks for the linker itself (Swift's autolinking). Their
/// symbols, newer than the deployment target, are imported weakly, and the linker links weakly a
/// library all of whose symbols are weak, so the program starts on systems without Core AI. CI
/// checks that with `otool`.
fn swift_library(source: &std::path::Path, out: &std::path::Path, name: &str) {
    use std::process::Command;
    let library = out.join(format!("lib{name}.a"));
    let module_cache = out.join("swift-module-cache");
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86_64") => "x86_64",
        _ => "arm64",
    };
    let status = Command::new("xcrun")
        .args(["--sdk", "macosx", "swiftc"])
        .args(["-parse-as-library", "-emit-library", "-static", "-O", "-whole-module-optimization"])
        .args(["-swift-version", "5", "-module-name", "MlxRtCoreAI"])
        .arg("-target")
        .arg(format!("{arch}-apple-macos14.0"))
        .arg("-module-cache-path")
        .arg(&module_cache)
        .arg("-o")
        .arg(&library)
        .arg(source)
        .status()
        .expect("xcrun swiftc");
    assert!(status.success(), "swiftc failed on {}", source.display());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static={name}");
    // the Swift runtime and its back-deployment libraries, which the library names for the linker
    println!("cargo:rustc-link-search=native=/usr/lib/swift");
    let swiftc = Command::new("xcrun").args(["--sdk", "macosx", "--find", "swiftc"]).output().expect("xcrun --find");
    let swiftc = PathBuf::from(String::from_utf8_lossy(&swiftc.stdout).trim());
    if let Some(toolchain) = swiftc.parent().and_then(|bin| bin.parent()) {
        println!("cargo:rustc-link-search=native={}", toolchain.join("lib/swift/macosx").display());
    }
    let sdk =
        Command::new("xcrun").args(["--sdk", "macosx", "--show-sdk-path"]).output().expect("xcrun --show-sdk-path");
    let sdk = PathBuf::from(String::from_utf8_lossy(&sdk.stdout).trim());
    println!("cargo:rustc-link-search=native={}", sdk.join("usr/lib/swift").display());
    println!("cargo:rustc-link-search=framework={}", sdk.join("System/Library/Frameworks").display());
}

/// Puts the runtime layer into the copy of mlx-c at `mlx_c`, built into its library by
/// `runtime/runtime.cmake`.
fn with_runtime(runtime: &std::path::Path, mlx_c: &std::path::Path) {
    use std::io::Write;
    use std::process::Command;
    let copied = Command::new("cp").arg("-R").arg(runtime).arg(mlx_c.join("runtime")).status().expect("cp");
    assert!(copied.success(), "copying {} failed", runtime.display());
    let mut lists = std::fs::OpenOptions::new().append(true).open(mlx_c.join("CMakeLists.txt")).unwrap();
    writeln!(lists, "\ninclude(${{CMAKE_CURRENT_LIST_DIR}}/runtime/runtime.cmake)").unwrap();
}

/// Copies `source` to `target` and applies every `*.patch` in `patches`, in name order.
/// These are the places where mlx-c has not caught up with the pinned MLX.
fn patched_copy(source: &std::path::Path, patches: &std::path::Path, target: &std::path::Path) -> PathBuf {
    use std::process::Command;
    let _ = std::fs::remove_dir_all(target);
    let copied = Command::new("cp").arg("-R").arg(source).arg(target).status().expect("cp");
    assert!(copied.success(), "copying {} failed", source.display());
    let _ = std::fs::remove_file(target.join(".git"));
    let mut files: Vec<PathBuf> = std::fs::read_dir(patches)
        .map(|dir| dir.filter_map(|e| e.ok()).map(|e| e.path()).collect())
        .unwrap_or_default();
    files.retain(|p| p.extension().is_some_and(|e| e == "patch"));
    files.sort();
    for patch in files {
        let applied = Command::new("patch")
            .args(["-p1", "--forward", "--silent", "-i"])
            .arg(&patch)
            .current_dir(target)
            .status()
            .expect("patch");
        assert!(applied.success(), "{} does not apply to the pinned mlx-c", patch.display());
    }
    target.to_path_buf()
}
