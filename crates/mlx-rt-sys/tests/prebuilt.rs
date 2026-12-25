//! Which prebuilt archive a build takes (`prebuilt.rs`, the build script's own code): the one of
//! its core and features built for the latest macOS that is not later than the build's target
//! nor than the SDK.
#[allow(dead_code)]
#[path = "../prebuilt.rs"]
mod prebuilt;

use prebuilt::{Key, Table};

const DIGEST: &str = "3f2a9c81d0b7aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn key(coreml: bool, deployment: &str) -> Key {
    Key {
        mlx_commit: "1".repeat(40),
        mlx_c_commit: "2".repeat(40),
        coreml,
        cpu: true,
        digest: DIGEST.to_string(),
        deployment: deployment.to_string(),
    }
}

/// A table with the four archives of a release, one of another core and one without the CPU
/// backend.
fn table() -> Table {
    let mut lines = format!("mlx {}\nmlx-c {}\n", "1".repeat(40), "2".repeat(40));
    for deployment in prebuilt::RELEASED {
        for coreml in [true, false] {
            let name = key(coreml, deployment).archive();
            lines.push_str(&format!("{}  {name}  https://example.invalid/{name}\n", "a".repeat(64)));
        }
    }
    for name in [
        "mlx-rt-core-000000000000-coreml-macos26.2-arm64.tar.gz",
        "mlx-rt-core-3f2a9c81d0b7-coreml-nocpu-macos26.2-arm64.tar.gz",
    ] {
        lines.push_str(&format!("{}  {name}  https://example.invalid/{name}\n", "b".repeat(64)));
    }
    // the tests run on threads of one process: a file for each call
    static CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("mlx-rt-sys-prebuilt-test-{}-{call}.txt", std::process::id()));
    std::fs::write(&path, lines).unwrap();
    let table = Table::read(&path);
    std::fs::remove_file(&path).unwrap();
    table
}

/// The macOS of the archive taken for a build for `deployment` with the SDK `sdk`.
fn taken(coreml: bool, deployment: &str, sdk: Option<(u32, u32)>) -> String {
    let table = table();
    let key = key(coreml, deployment);
    let (archive, built_for) = table.archive_for(&key, sdk).unwrap();
    assert_eq!(archive.name, key.built_for(&built_for).archive());
    built_for
}

#[test]
fn a_release_has_archives_for_14_0_and_26_2() {
    assert_eq!(prebuilt::RELEASED, ["14.0", "26.2"]);
    assert_eq!(key(true, "14.0").archive(), "mlx-rt-core-3f2a9c81d0b7-coreml-macos14.0-arm64.tar.gz");
    assert_eq!(key(false, "26.2").archive(), "mlx-rt-core-3f2a9c81d0b7-nocoreml-macos26.2-arm64.tar.gz");
    assert_eq!(key(true, "14.0").built_for_in(&key(true, "26.2").archive()).as_deref(), Some("26.2"));
    // another core, other features
    assert_eq!(key(true, "14.0").built_for_in(&key(false, "14.0").archive()), None);
    assert_eq!(key(true, "14.0").built_for_in("mlx-rt-core-000000000000-coreml-macos14.0-arm64.tar.gz"), None);
}

#[test]
fn the_target_decides_and_the_sdk_limits() {
    let new = Some((26, 5));
    for coreml in [true, false] {
        // 14.0 is what the build script makes of an unset or earlier target
        for target in ["14.0", "15.0", "15.5", "26.0", "26.1"] {
            assert_eq!(taken(coreml, target, new), "14.0", "target {target}");
        }
        for target in ["26.2", "26.4", "27.0"] {
            assert_eq!(taken(coreml, target, new), "26.2", "target {target}");
            assert_eq!(taken(coreml, target, Some((26, 2))), "26.2", "target {target}");
            // an SDK that cannot link the core for 26.2
            assert_eq!(taken(coreml, target, Some((15, 5))), "14.0", "target {target}");
            assert_eq!(taken(coreml, target, Some((26, 1))), "14.0", "target {target}");
            // an SDK that is not known does not limit
            assert_eq!(taken(coreml, target, None), "26.2", "target {target}");
        }
    }
}

#[test]
fn nothing_is_taken_from_another_core_or_for_a_later_macos() {
    let table = table();
    let mut other = key(true, "26.2");
    other.digest = "9".repeat(64);
    let why = table.archive_for(&other, None).err().unwrap();
    assert!(why.contains("lists no archive of the core 999999999999"), "{why}");
    // without the CPU backend only an archive for 26.2 is listed: not for a build for 14.0
    let mut bare = key(true, "14.0");
    bare.cpu = false;
    let why = table.archive_for(&bare, None).err().unwrap();
    assert!(why.contains("built for macOS 26.2, and this build is for 14.0"), "{why}");
    bare.deployment = "26.2".to_string();
    assert_eq!(table.archive_for(&bare, None).unwrap().1, "26.2");
    let why = table.archive_for(&bare, Some((15, 5))).err().unwrap();
    assert!(why.contains("the SDK is 15.5"), "{why}");
}
