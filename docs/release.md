# How to release

A release is a version of the five published crates (`mlx-rt-sys`, `mlx-rt`, `mlx-rt-chat`,
`mlx-rt-models`, `mlx-rt-server`, one version for all: `[workspace.package]` in `Cargo.toml`), a tag `v<version>`
on the commit they are published from, and, for the `prebuilt` feature, the archives of that
commit's core on a GitHub release of their own.

## The prebuilt core and its name

The core is MLX, mlx-c and the runtime layer as static libraries, with the shader library and the
generated bindings (`crates/mlx-rt-sys/prebuilt.rs`). Its archives are named by what they are
built from, not by the version:

```
mlx-rt-core-<digest, 12 digits>-<coreml|nocoreml>-macos14.0-arm64.tar.gz
```

The digest is over the pinned commits of MLX and mlx-c (`crates/mlx-rt-sys/prebuilt.txt`, which CI
checks against the submodules), every file of `patches/` and `runtime/`, and
`crates/mlx-rt-sys/build.rs` and `prebuilt.rs`. `tools/core_id.sh` prints it, with the archives'
names and what `prebuilt.txt` lists for them; `tools/core_id.sh <directory> --files` prints what it
is a digest of. The package on crates.io gives the same digest as the commit it was packaged from
(CI compares them).

The two archives of a core belong to the GitHub release `core-<digest, 12 digits>`, which is made
once and never changed: `prebuilt.txt` of every version with that core names their SHA-256. A
commit that changes nothing of the above has the same core as the one before it and needs no new
archives, whatever its version.

`prebuilt.txt` has one line for each archive of the core its source builds:

```
<SHA-256>  <archive's name>  <address it is downloaded from>
```

A build with the `prebuilt` feature looks up the name it computes from its own source; a name that
is not listed is not downloaded, and the build is from source, with a warning.

## The order

The tag is put on a commit that already lists its core, so that the tag, the GitHub release and
the crates on crates.io are one commit.

1. **Find out whether the core is published.** On main, at the commit to release (the version
   bump may come later: the version is not part of the digest):

   ```sh
   tools/core_id.sh
   ```

   If both `archive` lines end in a SHA-256 and an address, `prebuilt.txt` lists this core: go to
   step 4.

2. **Publish the core.** Start the Release workflow by hand on main with `publish` checked:

   ```sh
   gh workflow run release.yml --ref main -f publish=true
   ```

   It builds the two archives, runs the tests on them (below), makes the release `core-<digest>`
   on that commit with the archives attached, and prints the two lines for `prebuilt.txt` in the
   run's summary (job "the core's release"). If the release exists already with both archives,
   it builds nothing and prints the lines from what the release holds (job "which core"). Without
   `publish` (the default) it builds and tests and attaches nothing: a dry run, on any branch.
   The lines such a run prints are of archives that are not published, and not for
   `prebuilt.txt`.

3. **List the archives.** Add the two lines to `crates/mlx-rt-sys/prebuilt.txt`, delete the lines
   of an earlier core, and merge that as an ordinary pull request. It may be the pull request that
   sets the version. `prebuilt.txt` is not part of the digest: the core stays the one just
   published, unless something else that the digest covers changed in between, which step 1 on
   the merged commit shows.

4. **Set the version** in `[workspace.package]` of `Cargo.toml` and in the crates' dependencies
   on each other (`crates/mlx-rt/Cargo.toml`, `crates/mlx-rt-chat/Cargo.toml`,
   `crates/mlx-rt-models/Cargo.toml`, `crates/mlx-rt-server/Cargo.toml`), if step 3 did
   not. On a Mac, at the commit to tag:

   ```sh
   cargo publish --workspace --dry-run
   ```

   which packages the crates and builds MLX from the packages.

5. **Tag** that commit `v<version>` and push the tag. The Release workflow then builds nothing.
   It fails unless the tag is the version in `Cargo.toml`, `prebuilt.txt` lists both archives of
   the tag's core at their release, and the release holds them. It builds with the `prebuilt`
   feature as a user does, which downloads both archives from the release and checks them
   against the listed SHA-256, runs the library's tests on the downloaded core, and makes the
   GitHub release of the version: notes with a pointer to the core's release, no files. If it
   fails, nothing is published yet: delete the tag, fix main, tag again.

6. **Publish to crates.io** from the tagged commit, in the order of their dependencies:

   ```sh
   git checkout v<version>
   cargo publish -p mlx-rt-sys
   cargo publish -p mlx-rt
   cargo publish -p mlx-rt-chat
   cargo publish -p mlx-rt-models
   cargo publish -p mlx-rt-server
   ```

   `cargo publish` builds each package before it uploads it; `mlx-rt-sys` builds MLX from the
   package (several minutes).

## What the workflow tests, and when

`.github/workflows/release.yml`:

| Started by | Archives | Tests | Publishes |
|---|---|---|---|
| A pull request that touches the core, the build scripts, `tools/pack_core.sh`, `tools/core_id.*` or the workflow | built | all below | nothing (the archives are the run's artifacts for a week) |
| By hand, without `publish` | built, unless the core's release has them | all below, if built | nothing |
| By hand on main, with `publish` | built, unless the core's release has them | all below, if built | the release `core-<digest>` with the archives |
| A tag `v*` | downloaded from the core's release | the first two | the version's release, without files |

- The `prebuilt` feature: both archives are downloaded, checked and unpacked, and nothing of MLX
  is built.
- The library's tests on the core that this downloaded (`MLX_RT_PREBUILT_DIR`).
- A wrong SHA-256: the archive is not used, and the build falls back to the source with a
  warning.

On archives just built, these use a table written by the run (`MLX_RT_PREBUILT_TABLE`), with the
archives' own SHA-256 and local addresses, in place of the lines of `prebuilt.txt`: the result
does not depend on what `prebuilt.txt` lists, for this core or any other. On a tag they use
`prebuilt.txt` itself and the addresses in it.

## Archives of one's own

`tools/pack_core.sh <directory> [coreml|nocoreml]` builds and packs an archive and prints its
SHA-256 and name. To build on it: `MLX_RT_PREBUILT_DIR` set to the unpacked archive; or the
`prebuilt` feature with `MLX_RT_PREBUILT_TABLE` naming a file with a line for it, as in
`prebuilt.txt`, whose address may be a `file://` URL.
