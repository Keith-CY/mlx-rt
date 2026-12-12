//! The prebuilt core: MLX and mlx-c with the runtime layer, built by the release workflow
//! (`.github/workflows/release.yml`) and attached to the GitHub release as archives, so that a
//! program on this library builds without a Metal toolchain and without compiling MLX.
//!
//! An archive holds `lib/libmlx.a`, `lib/libmlxc.a`, `lib/mlx.metallib`, the generated
//! `bindings.rs` and `MANIFEST`. It is named by this library's version, MLX's commit, the
//! features it was built with and the deployment target (14.0 unless `MACOSX_DEPLOYMENT_TARGET`
//! says otherwise): `mlx-rt-core-0.0.1-mlx-cfc675e9e59c-coreml-macos14.0-arm64.tar.gz`. Its `MANIFEST` also has a
//! digest of what the build of the core depends on in this repository (`patches/`, `runtime/`
//! and the build script), which must equal the digest of the source being built: an archive of
//! the same version built from other patches is not used.
//!
//! Where the build script looks, in this order:
//! 1. `MLX_RT_PREBUILT_DIR`: a directory with an archive's contents (unpacked).
//! 2. With the `prebuilt` feature: the archive, downloaded once into
//!    `$CARGO_HOME/mlx-rt-prebuilt` and checked against the SHA-256 recorded for its name in
//!    `prebuilt.txt`. The download address is the release of this version on GitHub, or
//!    `MLX_RT_PREBUILT_URL` (a directory URL, `file://` too) when that is set.
//! 3. Otherwise, or when either of the above fails, the core is built from `vendor/`; a
//!    `cargo:warning` says why when 1 or 2 was asked for. Without the feature nothing is
//!    downloaded, so offline and sandboxed builds work as before.
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// What an archive must match to be used for this build.
pub struct Key {
    pub version: String,
    pub mlx_commit: String,
    pub coreml: bool,
    /// Built with MLX's CPU backend (the `cpu` feature)
    pub cpu: bool,
    pub digest: String,
    /// The macOS the core is built for, such as `14.0`
    pub deployment: String,
}

impl Key {
    /// The features of the archive's name and `MANIFEST`. The release publishes the core with
    /// the CPU backend only (`coreml`, `nocoreml`): a build without it comes from source.
    pub fn features(&self) -> &'static str {
        match (self.coreml, self.cpu) {
            (true, true) => "coreml",
            (false, true) => "nocoreml",
            (true, false) => "coreml-nocpu",
            (false, false) => "nocoreml-nocpu",
        }
    }

    /// The target of the archive's name and `MANIFEST`: `macos14.0-arm64`.
    pub fn target(&self) -> String {
        format!("macos{}-arm64", self.deployment)
    }

    /// The archive's file name.
    pub fn archive(&self) -> String {
        format!(
            "mlx-rt-core-{}-mlx-{}-{}-{}.tar.gz",
            self.version,
            &self.mlx_commit[..12.min(self.mlx_commit.len())],
            self.features(),
            self.target()
        )
    }

    /// The archive's `MANIFEST`, one `name value` per line.
    pub fn manifest(&self) -> String {
        format!(
            "version {}\nmlx {}\nfeatures {}\ntarget {}\ndigest {}\n",
            self.version,
            self.mlx_commit,
            self.features(),
            self.target(),
            self.digest
        )
    }
}

/// `prebuilt.txt`: MLX's pinned commit, and the SHA-256 of each published archive.
pub struct Table {
    pub mlx_commit: String,
    hashes: Vec<(String, String)>,
}

impl Table {
    pub fn read(path: &Path) -> Table {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut mlx_commit = String::new();
        let mut hashes = Vec::new();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let mut words = line.split_whitespace();
            match (words.next(), words.next()) {
                (Some("mlx"), Some(commit)) => mlx_commit = commit.to_string(),
                (Some(hash), Some(name)) if hash.len() == 64 => hashes.push((name.to_string(), hash.to_lowercase())),
                _ => panic!("{}: cannot read the line `{line}`", path.display()),
            }
        }
        assert!(mlx_commit.len() == 40, "{}: no `mlx <commit>` line", path.display());
        Table { mlx_commit, hashes }
    }

    fn hash(&self, archive: &str) -> Option<&str> {
        self.hashes.iter().find(|(name, _)| name == archive).map(|(_, hash)| hash.as_str())
    }
}

/// The directory of a usable prebuilt core for `key`, or `None` to build from source.
pub fn find(key: &Key, table: &Table, jit: bool) -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=MLX_RT_PREBUILT_DIR");
    println!("cargo:rerun-if-env-changed=MLX_RT_PREBUILT_URL");
    let dir = env::var_os("MLX_RT_PREBUILT_DIR").filter(|d| !d.is_empty()).map(PathBuf::from);
    let feature = env::var_os("CARGO_FEATURE_PREBUILT").is_some();
    if dir.is_none() && !feature {
        return None;
    }
    if !jit {
        warn("the prebuilt core is built with MLX_METAL_JIT on; MLX_RS_METAL_JIT=0 builds the core from source");
        return None;
    }
    if let Some(dir) = dir {
        match check_dir(&dir, key) {
            Ok(()) => return Some(dir),
            Err(why) => warn(&format!("MLX_RT_PREBUILT_DIR={} is not used: {why}", dir.display())),
        }
    }
    if feature {
        match download(key, table) {
            Ok(dir) => return Some(dir),
            Err(why) => warn(&format!("the prebuilt core {} is not used: {why}", key.archive())),
        }
    }
    warn("building MLX from source (several minutes)");
    None
}

fn warn(message: &str) {
    println!("cargo:warning={message}");
}

/// That `dir` has every file of an archive and that its `MANIFEST` is `key`'s.
fn check_dir(dir: &Path, key: &Key) -> Result<(), String> {
    for file in ["lib/libmlx.a", "lib/libmlxc.a", "lib/mlx.metallib", "bindings.rs", "MANIFEST"] {
        if !dir.join(file).is_file() {
            return Err(format!("{file} is missing"));
        }
    }
    let found = std::fs::read_to_string(dir.join("MANIFEST")).map_err(|e| format!("MANIFEST: {e}"))?;
    let wanted = key.manifest();
    if found != wanted {
        let differs: Vec<&str> = found
            .lines()
            .zip(wanted.lines())
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a.split_whitespace().next().unwrap_or(""))
            .collect();
        return Err(format!("its MANIFEST differs from this build's in: {}", differs.join(", ")));
    }
    Ok(())
}

/// The unpacked archive in Cargo's home, downloaded and checked first if it is not there yet.
fn download(key: &Key, table: &Table) -> Result<PathBuf, String> {
    let archive = key.archive();
    let hash = table.hash(&archive).ok_or_else(|| format!("prebuilt.txt has no SHA-256 for {archive}"))?;
    let home = env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")))
        .ok_or("neither CARGO_HOME nor HOME is set")?;
    let cache = home.join("mlx-rt-prebuilt");
    let dir = cache.join(archive.trim_end_matches(".tar.gz"));
    if check_dir(&dir, key).is_ok() {
        return Ok(dir);
    }
    std::fs::create_dir_all(&cache).map_err(|e| format!("{}: {e}", cache.display()))?;
    let base = env::var("MLX_RT_PREBUILT_URL")
        .ok()
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| format!("https://github.com/Keith-CY/mlx-rt/releases/download/v{}", key.version));
    let url = format!("{}/{archive}", base.trim_end_matches('/'));
    let file = cache.join(format!("{archive}.part"));
    let fetched = Command::new("curl")
        .args(["--fail", "--location", "--silent", "--show-error", "--retry", "2", "--output"])
        .arg(&file)
        .arg(&url)
        .status()
        .map_err(|e| format!("curl: {e}"))?;
    if !fetched.success() {
        let _ = std::fs::remove_file(&file);
        return Err(format!("downloading {url} failed"));
    }
    let got = sha256(&file)?;
    if got != hash {
        let _ = std::fs::remove_file(&file);
        return Err(format!("its SHA-256 is {got}, where prebuilt.txt has {hash}"));
    }
    let staging = cache.join(format!("{}.unpacking", archive.trim_end_matches(".tar.gz")));
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
    let unpacked =
        Command::new("tar").arg("-xzf").arg(&file).arg("-C").arg(&staging).status().map_err(|e| format!("tar: {e}"))?;
    let _ = std::fs::remove_file(&file);
    if !unpacked.success() {
        let _ = std::fs::remove_dir_all(&staging);
        return Err("unpacking it failed".into());
    }
    check_dir(&staging, key)?;
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::rename(&staging, &dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(dir)
}

/// The SHA-256 of a file, by the system's `shasum`, in lower-case hex.
pub fn sha256(file: &Path) -> Result<String, String> {
    let output = Command::new("shasum").args(["-a", "256"]).arg(file).output().map_err(|e| format!("shasum: {e}"))?;
    if !output.status.success() {
        return Err(format!("shasum {} failed", file.display()));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    Ok(text.split_whitespace().next().unwrap_or("").to_lowercase())
}

/// A digest of what the core's build depends on in this repository besides `vendor/`: every
/// file under `patches/` and `runtime/`, and this crate's build scripts, by path and content.
///
/// The paths are those of the repository (`patches/...`, `runtime/...`,
/// `crates/mlx-rt-sys/build.rs`), whether `crate_dir`, this crate's directory, is in a checkout,
/// where its `patches` and `runtime` are links to the repository's, or is the published package,
/// where they are copies: a build from crates.io has the digest of the release's archives.
pub fn core_digest(crate_dir: &Path) -> String {
    let mut found = Vec::new();
    for dir in ["patches", "runtime"] {
        collect(&crate_dir.join(dir), &mut found);
    }
    let mut files: Vec<(PathBuf, PathBuf)> =
        found.into_iter().map(|path| (path.strip_prefix(crate_dir).unwrap().to_path_buf(), path)).collect();
    for file in ["build.rs", "prebuilt.rs"] {
        files.push((Path::new("crates/mlx-rt-sys").join(file), crate_dir.join(file)));
    }
    files.sort();
    let mut listing = String::new();
    for (name, file) in &files {
        let hash = sha256(file).unwrap_or_else(|e| panic!("{e}"));
        listing.push_str(&format!("{hash}  {}\n", name.display()));
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("core-files.txt");
    std::fs::write(&out, &listing).unwrap();
    sha256(&out).unwrap_or_else(|e| panic!("{e}"))
}

fn collect(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, files);
        } else if !path.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')) {
            files.push(path);
        }
    }
}
