//! The prebuilt core: MLX and mlx-c with the runtime layer, built by the release workflow
//! (`.github/workflows/release.yml`) and attached to a GitHub release as archives, so that a
//! program on this library builds without a Metal toolchain and without compiling MLX.
//!
//! An archive holds `lib/libmlx.a`, `lib/libmlxc.a`, `lib/mlx.metallib`, the generated
//! `bindings.rs` and `MANIFEST`. It is named by what it is built from, not by this library's
//! version: `mlx-rt-core-3f2a9c81d0b7-coreml-macos14.0-arm64.tar.gz` is the first 12 digits of
//! the core's digest ([`core_digest`]: the pinned commits of MLX and mlx-c, `patches/`,
//! `runtime/` and the build scripts), the features it was built with, and the macOS it was
//! built for. A change to any of those gives another name; versions of this library with the
//! same core use the same archives. Its `MANIFEST` has the whole digest, which must equal that
//! of the source being built.
//!
//! A release has each core built for the versions of macOS in [`RELEASED`]: 14.0, which runs
//! everywhere this library does, and 26.2, the first for which MLX builds its kernels for the
//! neural accelerators of the GPU (Apple M5 and later), where a prompt is read two to three
//! times faster. A program linked with the core for 26.2 starts only on macOS 26.2 or later, so
//! which one a build takes follows the one thing that already says where the program must run,
//! `MACOSX_DEPLOYMENT_TARGET`, which the linker reads too: the archive built for the latest
//! macOS that is not later than the target (14.0 when it is unset or below 26.2, 26.2 from there
//! on), and never one built for a later macOS than the SDK that links it. The machine the build
//! runs on does not decide: a program built on macOS 26 without a target is still one that may
//! be shipped to macOS 14. See `docs/build.md`.
//!
//! The archives of one core are attached to a GitHub release of their own, `core-3f2a9c81d0b7`,
//! made once and not changed afterwards. `prebuilt.txt` lists, for each archive, its SHA-256 and
//! the address it is downloaded from; a version of this library is tagged and published from a
//! commit whose `prebuilt.txt` already lists the archives of its core (`docs/release.md`).
//!
//! Where the build script looks, in this order:
//! 1. `MLX_RT_PREBUILT_DIR`: a directory with an archive's contents (unpacked), of this source's
//!    core and features and built for the build's target or an earlier macOS.
//! 2. With the `prebuilt` feature: the archive, downloaded once into
//!    `$CARGO_HOME/mlx-rt-prebuilt` and checked against the SHA-256 recorded for its name in
//!    `prebuilt.txt`. It is downloaded from the address recorded there, or from
//!    `MLX_RT_PREBUILT_URL` (a directory URL, `file://` too, the archive's name is added) when
//!    that is set.
//! 3. Otherwise, or when either of the above fails, the core is built from `vendor/`; a
//!    `cargo:warning` says why when 1 or 2 was asked for. Without the feature nothing is
//!    downloaded, so offline and sandboxed builds work as before.
//!
//! `MLX_RT_PREBUILT_TABLE` names a file whose archive lines are used instead of those of
//! `prebuilt.txt`: for archives that are not published, as in the release workflow's tests of
//! archives it has just built, and for a mirror with archives of its own.
use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// What an archive must match to be used for this build.
pub struct Key {
    pub mlx_commit: String,
    pub mlx_c_commit: String,
    pub coreml: bool,
    /// Built with MLX's CPU backend (the `cpu` feature)
    pub cpu: bool,
    /// [`core_digest`]
    pub digest: String,
    /// The macOS the build is for, such as `14.0`: what a core built from source is built for,
    /// and the latest macOS a prebuilt one may be built for
    pub deployment: String,
}

/// The versions of macOS a release has the archives of a core built for (`docs/release.md`),
/// earliest first.
#[allow(dead_code)]
pub const RELEASED: [&str; 2] = ["14.0", "26.2"];

/// `14`, `14.0` or `26.2.1` as (major, minor).
pub fn version(text: &str) -> Option<(u32, u32)> {
    let mut parts = text.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().map(|m| m.parse().ok()).unwrap_or(Some(0))?;
    Some((major, minor))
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

    /// The first 12 digits of the digest, which name the core's archives and their release
    /// (`core-<those digits>`).
    pub fn core(&self) -> &str {
        &self.digest[..12.min(self.digest.len())]
    }

    /// The archive's file name.
    pub fn archive(&self) -> String {
        format!("mlx-rt-core-{}-{}-{}.tar.gz", self.core(), self.features(), self.target())
    }

    /// This key for a core built for the macOS `deployment`.
    pub fn built_for(&self, deployment: &str) -> Key {
        Key {
            mlx_commit: self.mlx_commit.clone(),
            mlx_c_commit: self.mlx_c_commit.clone(),
            coreml: self.coreml,
            cpu: self.cpu,
            digest: self.digest.clone(),
            deployment: deployment.to_string(),
        }
    }

    /// The macOS an archive of this key's core and features named `name` is built for:
    /// `26.2` of `mlx-rt-core-<core>-<features>-macos26.2-arm64.tar.gz`. `None` for the name of
    /// another core or of other features.
    pub fn built_for_in(&self, name: &str) -> Option<String> {
        let prefix = format!("mlx-rt-core-{}-{}-macos", self.core(), self.features());
        let deployment = name.strip_prefix(&prefix)?.strip_suffix("-arm64.tar.gz")?;
        version(deployment).map(|_| deployment.to_string())
    }

    /// Whether a core built for the macOS `deployment` can be linked into this build: not later
    /// than the build's target, where the program must start, and not later than the SDK
    /// (`sdk`, `None` when it is not known), which must have what the core calls.
    pub fn takes(&self, deployment: &str, sdk: Option<(u32, u32)>) -> Result<(), String> {
        let built_for = version(deployment).ok_or_else(|| format!("`{deployment}` is not a version of macOS"))?;
        let target = version(&self.deployment).unwrap_or((14, 0));
        if built_for > target {
            return Err(format!(
                "it is built for macOS {deployment}, and this build is for {} (MACOSX_DEPLOYMENT_TARGET)",
                self.deployment
            ));
        }
        match sdk {
            Some(sdk) if built_for > sdk => {
                Err(format!("it is built for macOS {deployment}, and the SDK is {}.{}", sdk.0, sdk.1))
            }
            _ => Ok(()),
        }
    }

    /// The archive's `MANIFEST`, one `name value` per line.
    pub fn manifest(&self) -> String {
        format!(
            "mlx {}\nmlx-c {}\nfeatures {}\ntarget {}\ndigest {}\n",
            self.mlx_commit,
            self.mlx_c_commit,
            self.features(),
            self.target(),
            self.digest
        )
    }
}

/// A line of `prebuilt.txt` for one archive.
pub struct Archive {
    pub name: String,
    /// In lower-case hex
    pub sha256: String,
    /// The address of the archive itself
    pub url: String,
}

/// `prebuilt.txt`: the pinned commits of MLX and mlx-c, and each published archive.
pub struct Table {
    pub mlx_commit: String,
    pub mlx_c_commit: String,
    archives: Vec<Archive>,
}

impl Table {
    /// Reads the crate's `prebuilt.txt`, which must name both commits.
    pub fn read(path: &Path) -> Table {
        let (mlx_commit, mlx_c_commit, archives) = Table::parse(path);
        for (name, commit) in [("mlx", &mlx_commit), ("mlx-c", &mlx_c_commit)] {
            assert!(commit.len() == 40, "{}: no `{name} <commit>` line", path.display());
        }
        Table { mlx_commit, mlx_c_commit, archives }
    }

    /// Takes the archive lines of the file at `path` (`MLX_RT_PREBUILT_TABLE`) instead of this
    /// table's. The commits stay: they are the source's.
    pub fn replace_archives(&mut self, path: &Path) {
        self.archives = Table::parse(path).2;
    }

    /// The lines of a table: `mlx <commit>`, `mlx-c <commit>`, and for an archive
    /// `<SHA-256> <name> <address>`. A name listed twice is an error: which bytes it stands for
    /// would depend on the order of the lines.
    fn parse(path: &Path) -> (String, String, Vec<Archive>) {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (mut mlx_commit, mut mlx_c_commit) = (String::new(), String::new());
        let mut archives: Vec<Archive> = Vec::new();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let words: Vec<&str> = line.split_whitespace().collect();
            match words[..] {
                ["mlx", commit] => mlx_commit = commit.to_string(),
                ["mlx-c", commit] => mlx_c_commit = commit.to_string(),
                [sha256, name, url] if sha256.len() == 64 => {
                    assert!(
                        archives.iter().all(|a| a.name != name),
                        "{}: {name} is listed more than once",
                        path.display()
                    );
                    archives.push(Archive {
                        name: name.to_string(),
                        sha256: sha256.to_lowercase(),
                        url: url.to_string(),
                    });
                }
                _ => panic!("{}: cannot read the line `{line}`", path.display()),
            }
        }
        (mlx_commit, mlx_c_commit, archives)
    }

    /// The line of the archive named `name`.
    #[allow(dead_code)]
    pub fn archive(&self, name: &str) -> Option<&Archive> {
        self.archives.iter().find(|a| a.name == name)
    }

    /// The listed archive `key`'s build takes: of its core and features, built for the latest
    /// macOS that [`Key::takes`] allows, with that macOS. `Err` says why none is taken.
    pub fn archive_for(&self, key: &Key, sdk: Option<(u32, u32)>) -> Result<(&Archive, String), String> {
        let mut best: Option<(&Archive, String)> = None;
        let mut refused = Vec::new();
        for archive in &self.archives {
            let Some(deployment) = key.built_for_in(&archive.name) else { continue };
            match key.takes(&deployment, sdk) {
                Ok(()) if best.as_ref().is_none_or(|(_, held)| version(held) < version(&deployment)) => {
                    best = Some((archive, deployment))
                }
                Ok(()) => {}
                Err(why) => refused.push(format!("{}: {why}", archive.name)),
            }
        }
        best.ok_or_else(|| match refused.is_empty() {
            true => format!(
                "prebuilt.txt lists no archive of the core {} with the features `{}`",
                key.core(),
                key.features()
            ),
            false => refused.join("; "),
        })
    }
}

/// The directory of a usable prebuilt core for `key` and the macOS it is built for, or `None` to
/// build from source. `sdk` is the version of the macOS SDK the program is linked with, `None`
/// when it is not known.
pub fn find(key: &Key, table: &Table, jit: bool, sdk: Option<(u32, u32)>) -> Option<(PathBuf, String)> {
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
        match check_dir(&dir, key, sdk) {
            Ok(deployment) => return Some((dir, deployment)),
            Err(why) => warn(&format!("MLX_RT_PREBUILT_DIR={} is not used: {why}", dir.display())),
        }
    }
    if feature {
        match download(key, table, sdk) {
            Ok(found) => return Some(found),
            Err(why) => warn(&format!("the prebuilt core is not used: {why}")),
        }
    }
    warn("building MLX from source (several minutes)");
    None
}

fn warn(message: &str) {
    println!("cargo:warning={message}");
}

/// That `dir` has every file of an archive, that its `MANIFEST` is `key`'s but for the macOS it
/// is built for, and that `key`'s build takes a core built for that macOS, which is returned.
fn check_dir(dir: &Path, key: &Key, sdk: Option<(u32, u32)>) -> Result<String, String> {
    for file in ["lib/libmlx.a", "lib/libmlxc.a", "lib/mlx.metallib", "bindings.rs", "MANIFEST"] {
        if !dir.join(file).is_file() {
            return Err(format!("{file} is missing"));
        }
    }
    let found = std::fs::read_to_string(dir.join("MANIFEST")).map_err(|e| format!("MANIFEST: {e}"))?;
    // `target macos14.0-arm64`
    let deployment = found
        .lines()
        .find_map(|line| line.strip_prefix("target macos")?.strip_suffix("-arm64"))
        .ok_or("its MANIFEST names no target")?
        .to_string();
    let wanted = key.built_for(&deployment).manifest();
    if found != wanted {
        let differs: Vec<&str> = found
            .lines()
            .zip(wanted.lines())
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a.split_whitespace().next().unwrap_or(""))
            .collect();
        return Err(format!("its MANIFEST differs from this build's in: {}", differs.join(", ")));
    }
    key.takes(&deployment, sdk)?;
    Ok(deployment)
}

/// Where the SHA-256 of the archive an unpacked directory came from is kept, beside its files.
const UNPACKED_FROM: &str = "ARCHIVE-SHA256";

/// The archive the table lists for `key`'s build ([`Table::archive_for`]), unpacked in Cargo's
/// home, downloaded and checked first if it is not there yet, and the macOS it is built for. One
/// that is there is used only if it was unpacked from the archive the table lists.
fn download(key: &Key, table: &Table, sdk: Option<(u32, u32)>) -> Result<(PathBuf, String), String> {
    let (listed, deployment) = table.archive_for(key, sdk)?;
    let name = listed.name.clone();
    let key = &key.built_for(&deployment);
    let hash = listed.sha256.as_str();
    let home = env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")))
        .ok_or("neither CARGO_HOME nor HOME is set")?;
    let cache = home.join("mlx-rt-prebuilt");
    let dir = cache.join(name.trim_end_matches(".tar.gz"));
    let from = |dir: &Path| std::fs::read_to_string(dir.join(UNPACKED_FROM)).unwrap_or_default();
    if check_dir(&dir, key, sdk).is_ok() && from(&dir).trim() == hash {
        return Ok((dir, deployment));
    }
    std::fs::create_dir_all(&cache).map_err(|e| format!("{}: {e}", cache.display()))?;
    let url = match env::var("MLX_RT_PREBUILT_URL").ok().filter(|u| !u.is_empty()) {
        Some(base) => format!("{}/{name}", base.trim_end_matches('/')),
        None => listed.url.clone(),
    };
    let file = cache.join(format!("{name}.part"));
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
        return Err(format!("{name}: its SHA-256 is {got}, where prebuilt.txt has {hash}"));
    }
    let staging = cache.join(format!("{}.unpacking", name.trim_end_matches(".tar.gz")));
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
    let unpacked =
        Command::new("tar").arg("-xzf").arg(&file).arg("-C").arg(&staging).status().map_err(|e| format!("tar: {e}"))?;
    let _ = std::fs::remove_file(&file);
    if !unpacked.success() {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(format!("unpacking {name} failed"));
    }
    check_dir(&staging, key, sdk)?;
    std::fs::write(staging.join(UNPACKED_FROM), format!("{hash}\n")).map_err(|e| format!("{UNPACKED_FROM}: {e}"))?;
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::rename(&staging, &dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok((dir, deployment))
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

/// The SHA-256 of a text, as [`sha256`] gives it for a file with that content.
fn sha256_text(text: &str) -> Result<String, String> {
    let mut child = Command::new("shasum")
        .args(["-a", "256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("shasum: {e}"))?;
    child.stdin.take().unwrap().write_all(text.as_bytes()).map_err(|e| format!("shasum: {e}"))?;
    let output = child.wait_with_output().map_err(|e| format!("shasum: {e}"))?;
    if !output.status.success() {
        return Err("shasum failed".into());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    Ok(text.split_whitespace().next().unwrap_or("").to_lowercase())
}

/// What the core is built from, one line each: the pinned commits of MLX and mlx-c (`table`'s,
/// which CI checks against the submodules), then every file under `patches/` and `runtime/` and
/// this crate's build scripts, by SHA-256 and path. The features and the deployment target,
/// which also decide what is built, are in the archive's name beside the digest of this.
///
/// The paths are those of the repository (`patches/...`, `runtime/...`,
/// `crates/mlx-rt-sys/build.rs`), whether `crate_dir`, this crate's directory, is in a checkout,
/// where its `patches` and `runtime` are links to the repository's, or is the published package,
/// where they are copies: a build from crates.io has the digest of the checkout it was published
/// from, and so the same archives.
pub fn core_files(crate_dir: &Path, table: &Table) -> String {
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
    let mut listing = format!("mlx {}\nmlx-c {}\n", table.mlx_commit, table.mlx_c_commit);
    for (name, file) in &files {
        let hash = sha256(file).unwrap_or_else(|e| panic!("{e}"));
        listing.push_str(&format!("{hash}  {}\n", name.display()));
    }
    listing
}

/// The digest that names the core: the SHA-256 of `files`, which is [`core_files`].
pub fn core_digest(files: &str) -> String {
    sha256_text(files).unwrap_or_else(|e| panic!("{e}"))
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
