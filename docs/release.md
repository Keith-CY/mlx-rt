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
mlx-rt-core-<digest, 12 digits>-<coreml|nocoreml>-macos<14.0|26.2>-arm64.tar.gz
```

Four archives for a core: with the Core ML bridge and without, each built for macOS 14.0 and for
macOS 26.2. The one for 14.0 runs wherever the library does. The one for 26.2 has MLX's kernels
for the neural accelerators of the GPU (Apple M5 and later), which read a prompt two to three
times faster there, and a program linked with it is for macOS 26.2 or later only; a build
takes it when its `MACOSX_DEPLOYMENT_TARGET` is 26.2 or later and its SDK can link it, and the
one for 14.0 otherwise ([build.md](build.md#the-deployment-target) has the rule and the reasons).
The two give different bits on M5 and later, as different kernels do; on earlier chips the same.

The digest is over the pinned commits of MLX and mlx-c (`crates/mlx-rt-sys/prebuilt.txt`, which CI
checks against the submodules), every file of `patches/` and `runtime/`, and
`crates/mlx-rt-sys/build.rs` and `prebuilt.rs`. `tools/core_id.sh` prints it, with the four archives'
names and what `prebuilt.txt` lists for them; `tools/core_id.sh <directory> --files` prints what it
is a digest of. The package on crates.io gives the same digest as the commit it was packaged from
(CI compares them).

The four archives of a core belong to the GitHub release `core-<digest, 12 digits>`, which is made
once and never changed: `prebuilt.txt` of every version with that core names their SHA-256. A
commit that changes nothing of the above has the same core as the one before it and needs no new
archives, whatever its version.

`prebuilt.txt` has one line for each archive of the core its source builds:

```
<SHA-256>  <archive's name>  <address it is downloaded from>
```

A build with the `prebuilt` feature looks among the listed archives of its own source's core and
features for the one built for the latest macOS that its target and SDK allow; if none is
listed, nothing is downloaded, and the build is from source, with a warning.

## The order

The tag is put on a commit that already lists its core, so that the tag, the GitHub release and
the crates on crates.io are one commit.

1. **Find out whether the core is published.** On main, at the commit to release (the version
   bump may come later: the version is not part of the digest):

   ```sh
   tools/core_id.sh
   ```

   If all four `archive` lines end in a SHA-256 and an address, `prebuilt.txt` lists this core:
   go to step 4.

2. **Publish the core.** Start the Release workflow by hand on main with `publish` checked:

   ```sh
   gh workflow run release.yml --ref main -f publish=true
   ```

   It builds the four archives (those for 14.0 on the `macos-15` image, those for 26.2 on
   `macos-26`, whose SDK has what the accelerator kernels need), checks that the objects of each
   are built for its macOS and that the accelerator kernels are in the ones for 26.2 and not in
   the others, runs the tests on them (below), makes the release `core-<digest>` on that commit
   with the archives attached, and prints the four lines for `prebuilt.txt` in the run's summary
   (job "the core's release"). If the release exists already with all four archives,
   it builds nothing and prints the lines from what the release holds (job "which core"). Without
   `publish` (the default) it builds and tests and attaches nothing: a dry run, on any branch.
   The lines such a run prints are of archives that are not published, and not for
   `prebuilt.txt`.

3. **List the archives.** Add the four lines to `crates/mlx-rt-sys/prebuilt.txt`, delete the lines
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
   It fails unless the tag is the version in `Cargo.toml`, `prebuilt.txt` lists all four archives
   of the tag's core at their release, and the release holds them. It builds with the `prebuilt`
   feature as a user does, without a deployment target on `macos-15` and for 26.2 on `macos-26`,
   which downloads all four archives from the release and checks them
   against the listed SHA-256, runs the library's tests on each downloaded core, and makes the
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

7. **Measure the release** on each machine of [numbers.md](numbers.md), from the tagged commit,
   with mlx-lm's environment and the Swift server built as in [bench.md](bench.md#setup), and
   nothing else running that can be stopped:

   ```sh
   MACOSX_DEPLOYMENT_TARGET=26.2 cargo build --profile size -p serve
   py/bin/python tools/bench/release_numbers.py run --model <Qwen3.5-9B-4bit directory> \
     --model-name mlx-community/Qwen3.5-9B-4bit --serve target/size/mlx-rt-serve \
     --swift <dd>/Build/Products/Release/swift-server
   ```

   About an hour and a half a machine: five settings of serve and the two other servers, two rounds
   of workloads 1 to 4, each executable launched once beforehand, and a round run again, five
   minutes later, where something else on the machine slowed it (its rates more than 3 % below the
   other round's; `holds.txt` beside the results says which). Where three tries did not agree, the
   page says so; running the same command again later tries again. It writes
   `docs/numbers/<version>/<machine>.json`, every run's values beside it, `docs/numbers.md` and the
   README's table; merge them as an ordinary pull request. `release_numbers.py compare <last
   version> <version>` lists what moved since the last release.

## What the workflow tests, and when

`.github/workflows/release.yml`:

| Started by | Archives | Tests | Publishes |
|---|---|---|---|
| A pull request that touches the core, the build scripts, `tools/pack_core.sh`, `tools/core_id.*` or the workflow | built | all below | nothing (the archives are the run's artifacts for a week) |
| By hand, without `publish` | built, unless the core's release has them | all below, if built | nothing |
| By hand on main, with `publish` | built, unless the core's release has them | all below, if built | the release `core-<digest>` with the archives |
| A tag `v*` | downloaded from the core's release | the first three | the version's release, without files |

Each archive as it is built (`tools/pack_core.sh`): every object of its libraries is built for
the archive's macOS (`minos`), and MLX's accelerator kernels are in the libraries for 26.2 and
not in those for 14.0, so an image whose SDK is too old for them fails the build instead of
publishing a 26.2 archive without them.

Then, once for the archives of each macOS, on the image that builds them (`macos-15` for 14.0
with no deployment target set, `macos-26` for 26.2 with `MACOSX_DEPLOYMENT_TARGET=26.2`):

- The `prebuilt` feature: both archives of that macOS are downloaded, checked and unpacked,
  nothing of MLX is built, and the core in use is the one built for that macOS.
- Which archive other targets take: 14.0 for an unset target and for 11.0, 15.0 and 26.1; for
  26.2 and 27.0 the one for 26.2 where the SDK is 26.2 or later, and the one for 14.0 where it
  is older (as on `macos-15`).
- The library's tests on the core that this downloaded (`MLX_RT_PREBUILT_DIR`). For 26.2 the
  test executables are themselves built for 26.2 (their `minos` is checked) and run on the
  image's macOS, which must be 26.2 or later.
- A wrong SHA-256 (once, on `macos-15`): the archive is not used, and the build falls back to
  the source with a warning.

On archives just built, these use a table written by the run (`MLX_RT_PREBUILT_TABLE`), with the
archives' own SHA-256 and local addresses, in place of the lines of `prebuilt.txt`: the result
does not depend on what `prebuilt.txt` lists, for this core or any other. On a tag they use
`prebuilt.txt` itself and the addresses in it.

## Archives of one's own

`tools/pack_core.sh <directory> [coreml|nocoreml] [macOS, 14.0 unless given]` builds and packs an
archive and prints its SHA-256 and name; a build takes one made for its target or for an earlier
macOS. To build on it: `MLX_RT_PREBUILT_DIR` set to the unpacked archive; or the
`prebuilt` feature with `MLX_RT_PREBUILT_TABLE` naming a file with a line for it, as in
`prebuilt.txt`, whose address may be a `file://` URL.
