#!/bin/bash
# Prints the digest that names the prebuilt core of this source, the tag of the GitHub release
# its archives belong to, and the archives with what crates/mlx-rt-sys/prebuilt.txt lists for
# them (see tools/core_id.rs for the lines).
#
#   tools/core_id.sh [directory of the mlx-rt-sys crate] [--files]
#
# The directory is this checkout's crates/mlx-rt-sys unless given: an unpacked mlx-rt-sys package
# has the same digest as the checkout it was packaged from. Needs rustc and shasum, nothing else.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
dir=${1:-$root/crates/mlx-rt-sys}
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
rustc --edition 2021 -o "$build/core-id" "$root/tools/core_id.rs"
"$build/core-id" "$dir" "${@:2}"
