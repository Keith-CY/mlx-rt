#!/bin/bash
# Runs crates/mlx-rt/examples/kernel_cache_bench.rs in the orders that show what of a custom
# kernel's compilation outlives the process: Metal compiles a kernel's source to a library and
# the library's function to a pipeline, and keeps some of that on disk.
#
#   tools/kernel_cache.sh <kernel_cache_bench> [<another build of it>] [series]
#
# The first argument is the built example (target/release/examples/kernel_cache_bench); the
# second, if given, another executable with the same kernel source (the debug build, say). Each
# series takes a kernel source this machine has not compiled (a random number in it) and prints
# one line of JSON per process, with the step in front:
#
#   new               the first process to ask for the source
#   next-process      the same executable again, the same source
#   one-character     the same executable, one digit of the source changed
#   copy-elsewhere    a copy of the executable under another name in another directory, the
#                     first source
#   other-executable  the second executable, the first source
#   one-character-again  the changed source once more
#
# In each line `kernel_first` is the kernel of the step; `other_source` is the kernel with the
# number one higher, which every later process of the series asks for too. Afterwards it lists
# what Metal wrote into the user's cache directory during the runs (names and sizes only).
set -euo pipefail

bin=${1:?the built kernel_cache_bench}
other=${2:-}
series=${3:-3}
test -x "$bin"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/elsewhere"
cp "$bin" "$work/elsewhere/another_name"
touch "$work/stamp"

step() {
  local name=$1; shift
  "$@" | sed "s/^{/{\"step\": \"$name\", /"
}

for _ in $(seq "$series"); do
  # six digits ending in 0: adding 5 changes one character
  salt=$(( (RANDOM * 32768 + RANDOM) % 80000 * 10 + 100000 ))
  step new "$bin" --salt "$salt"
  step next-process "$bin" --salt "$salt"
  step one-character "$bin" --salt $((salt + 5))
  step copy-elsewhere "$work/elsewhere/another_name" --salt "$salt"
  if [ -n "$other" ]; then step other-executable "$other" --salt "$salt"; fi
  step one-character-again "$bin" --salt $((salt + 5))
done

cache=$(getconf DARWIN_USER_CACHE_DIR)
echo "# written under the user's cache directory during the runs (bytes, path below it):" >&2
find "$cache" -newer "$work/stamp" -type f 2>/dev/null | grep -i metal | while IFS= read -r file; do
  printf '# %s\t%s\n' "$(stat -f %z "$file")" "${file#"$cache"}"
done >&2 || true
