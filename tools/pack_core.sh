#!/bin/bash
# Builds the core (MLX, mlx-c and the runtime layer) as crates/mlx-rt-sys/build.rs does and packs
# it as a prebuilt archive (see crates/mlx-rt-sys/prebuilt.rs): lib/libmlx.a, lib/libmlxc.a,
# lib/mlx.metallib, bindings.rs and MANIFEST. The build script names the archive, by the digest
# of what the core is built from (tools/core_id.sh prints it without building). Prints the
# archive's SHA-256 and name; a line of prebuilt.txt has the address it is published at after them.
#
#   tools/pack_core.sh <output directory> [coreml|nocoreml]
#
# The release workflow runs it once for each value of the second argument.
set -euo pipefail

out=${1:?output directory}
features=${2:-coreml}
case "$features" in
  coreml) flags=(--features coreml,cpu) ;;
  nocoreml) flags=(--features embed-metallib,cpu) ;;
  *) echo "the second argument is coreml or nocoreml" >&2; exit 2 ;;
esac

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p "$out"
out=$(cd "$out" && pwd)

# never from an archive: this is what makes them
unset MLX_RT_PREBUILT_DIR MLX_RS_METAL_JIT

# the build script's output directory, from Cargo's messages
out_dir=$(cargo build -p mlx-rt-sys --release --no-default-features "${flags[@]}" --message-format=json \
  | jq -r 'select(.reason == "build-script-executed" and (.package_id | contains("mlx-rt-sys"))) | .out_dir' \
  | tail -1)
test -d "$out_dir" || { echo "no output directory for mlx-rt-sys" >&2; exit 1; }

name=$(cat "$out_dir/ARCHIVE")
grep -q "^features $features\$" "$out_dir/MANIFEST" || { echo "MANIFEST is not for $features" >&2; exit 1; }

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
