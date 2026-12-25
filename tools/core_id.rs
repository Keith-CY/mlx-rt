//! Prints what names the prebuilt core of the source in a directory of the mlx-rt-sys crate (a
//! checkout's `crates/mlx-rt-sys` or the unpacked package), computed by the code the build script
//! uses (`crates/mlx-rt-sys/prebuilt.rs`). Run by `tools/core_id.sh`.
//!
//! ```text
//! digest <the core's digest>
//! release core-<its first 12 digits>          the tag of the GitHub release of its archives
//! mlx <commit>
//! mlx-c <commit>
//! archive <name> <SHA-256> <address>          one for each archive a release has, as
//! archive <name> - -                          prebuilt.txt lists it, or `- -` where it does not
//! ```
//!
//! With `--files` as the second argument, what the digest is of instead (`core_files`).
use std::path::PathBuf;

#[allow(dead_code)]
#[path = "../crates/mlx-rt-sys/prebuilt.rs"]
mod prebuilt;

fn main() {
    let mut args = std::env::args().skip(1);
    let crate_dir = PathBuf::from(args.next().expect("the directory of the mlx-rt-sys crate"));
    let crate_dir = crate_dir.canonicalize().unwrap_or_else(|e| panic!("{}: {e}", crate_dir.display()));
    let table = prebuilt::Table::read(&crate_dir.join("prebuilt.txt"));
    let files = prebuilt::core_files(&crate_dir, &table);
    if args.next().as_deref() == Some("--files") {
        print!("{files}");
        return;
    }
    let digest = prebuilt::core_digest(&files);
    println!("digest {digest}");
    println!("release core-{}", &digest[..12]);
    println!("mlx {}", table.mlx_commit);
    println!("mlx-c {}", table.mlx_c_commit);
    // what a release has: built for each macOS of `RELEASED`, with and without the Core ML bridge,
    // with the CPU backend
    for deployment in prebuilt::RELEASED {
        for coreml in [true, false] {
            let key = prebuilt::Key {
                mlx_commit: table.mlx_commit.clone(),
                mlx_c_commit: table.mlx_c_commit.clone(),
                coreml,
                cpu: true,
                digest: digest.clone(),
                deployment: deployment.to_string(),
            };
            let name = key.archive();
            match table.archive(&name) {
                Some(listed) => println!("archive {name} {} {}", listed.sha256, listed.url),
                None => println!("archive {name} - -"),
            }
        }
    }
}
