#!/bin/bash
# Builds the core (MLX, mlx-c and the runtime layer) as crates/mlx-rt-sys/build.rs does and packs
# it as a prebuilt archive (see crates/mlx-rt-sys/prebuilt.rs): lib/libmlx.a, lib/libmlxc.a,
# lib/mlx.metallib, bindings.rs and MANIFEST. The build script names the archive, by the digest
# of what the core is built from (tools/core_id.sh prints it without building). Prints the
# archive's SHA-256 and name; a line of prebuilt.txt has the address it is published at after them.
#
#   tools/pack_core.sh <output directory> [coreml|nocoreml] [macOS the core is built for]
#
# The third argument is 14.0 unless given, whatever MACOSX_DEPLOYMENT_TARGET is. The release
# workflow runs it for each value of the second argument, for 14.0 and for 26.2. For 26.2 or
# later the SDK must be 26.2 or later too: MLX then builds its kernels for the neural accelerators
# of the GPU (Apple M5 and later), and the script fails if they are not in the library.
#
# Checked before packing: every object of the two libraries is built for that macOS (`minos` in
# `otool -l`), and the accelerator kernels are in libmlx.a from 26.2 on and not before.
set -euo pipefail

out=${1:?output directory}
features=${2:-coreml}
target=${3:-14.0}
case "$features" in
  coreml) flags=(--features coreml,cpu) ;;
  nocoreml) flags=(--features embed-metallib,cpu) ;;
  *) echo "the second argument is coreml or nocoreml" >&2; exit 2 ;;
esac
[[ "$target" =~ ^[0-9]+\.[0-9]+$ ]] || { echo "the third argument is a version of macOS, as 14.0 or 26.2" >&2; exit 2; }

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p "$out"
out=$(cd "$out" && pwd)

# never from an archive: this is what makes them
unset MLX_RT_PREBUILT_DIR MLX_RS_METAL_JIT
# what the build script builds MLX for, and names the archive by
export MACOSX_DEPLOYMENT_TARGET=$target

# the build script's output directory, from Cargo's messages
out_dir=$(cargo build -p mlx-rt-sys --release --no-default-features "${flags[@]}" --message-format=json \
  | jq -r 'select(.reason == "build-script-executed" and (.package_id | contains("mlx-rt-sys"))) | .out_dir' \
  | tail -1)
test -d "$out_dir" || { echo "no output directory for mlx-rt-sys" >&2; exit 1; }

name=$(cat "$out_dir/ARCHIVE")
grep -q "^features $features\$" "$out_dir/MANIFEST" || { echo "MANIFEST is not for $features" >&2; exit 1; }
grep -q "^target macos$target-arm64\$" "$out_dir/MANIFEST" || { echo "MANIFEST is not for macOS $target" >&2; exit 1; }

# Every object is built for that macOS: a program linked with a later one would not start on it
for lib in libmlx.a libmlxc.a; do
  built_for=$(otool -l "$out_dir/lib/$lib" | awk '$1 == "minos" { print $2 }' | sort -u | tr '\n' ' ')
  echo "$lib: minos ${built_for% }"
  [ "$built_for" = "$target " ] || { echo "$lib has objects built for ${built_for% }, not all for $target" >&2; exit 1; }
done
# MLX's kernels for the neural accelerators (their sources are objects of the library, compiled
# at first use): from 26.2 on with an SDK of 26.2 or later, and not for an earlier macOS
accelerators=$(ar -t "$out_dir/lib/libmlx.a" | grep -c "_nax\.cpp\.o$" || true)
if [ "$(printf '%s\n' 26.2 "$target" | sort -V | head -1)" = 26.2 ]; then
  [ "$accelerators" -gt 0 ] || {
    echo "libmlx.a for macOS $target is without MLX's accelerator kernels: the SDK is $(xcrun --sdk macosx --show-sdk-version), and 26.2 or later is needed" >&2
    exit 1
  }
  echo "libmlx.a: with the accelerator kernels"
else
  [ "$accelerators" -eq 0 ] || { echo "libmlx.a for macOS $target has MLX's accelerator kernels" >&2; exit 1; }
  echo "libmlx.a: without the accelerator kernels"
fi

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/lib"
cp "$out_dir/lib/libmlx.a" "$out_dir/lib/libmlxc.a" "$out_dir/lib/mlx.metallib" "$stage/lib/"
cp "$out_dir/bindings.rs" "$out_dir/MANIFEST" "$stage/"

tar -czf "$out/$name" -C "$stage" MANIFEST bindings.rs lib
cd "$out"
shasum -a 256 "$name"
ls -l "$name"
for file in lib/libmlx.a lib/libmlxc.a lib/mlx.metallib; do
  printf '%s\t%s\n' "$(stat -f %z "$stage/$file")" "$file"
done
