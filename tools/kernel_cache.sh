#!/bin/bash
# Runs crates/mlx-rt/examples/kernel_cache_bench.rs in the orders that show what of a custom
# kernel's compilation outlives the process, and for whom: Metal compiles a kernel's source to a
# library and the library's function to a pipeline, and keeps both on disk.
#
#   tools/kernel_cache.sh <kernel_cache_bench> [<another build of it>] [series] [<metal_stages>]
#
# The first argument is the built example (target/release/examples/kernel_cache_bench); the
# second, if not empty, another executable with the same kernel source (the debug build, say);
# the fourth, the built tools/metal_stages.swift, which times the two stages apart. The
# executables are copied into three new directories: `a`, `b`, whose path is as long as `a`'s,
# and `longer`. Each series takes a kernel source this machine has not compiled (a random number
# in it) and prints one line of JSON per process, with the step in front:
#
#   new                    a/bench, the first process to ask for the source
#   next-process           a/bench again, the same source
#   one-character          a/bench, one digit of the source changed
#   other-name             a/other_name, a copy of the executable, the first source
#   other-executable       a/second, the second executable, the first source
#   same-length-directory  b/bench, a copy of the executable, the first source
#   other-directory        longer/bench, a copy of the executable, the first source
#   other-directory-again  longer/bench once more
#   one-character-again    a/bench, the changed source once more
#
# In each line `kernel_first` is the kernel of the step; `other_source` is the kernel with the
# number one higher, which every process of the series with the same source asks for too. With
# metal_stages, each series goes on with a source of its own in five processes: stages-new and
# stages-next-process in `a`, stages-same-length-directory in `b`, stages-other-directory and
# stages-other-directory-again in `longer`. Afterwards the script lists what Metal wrote into
# the user's cache directory during the runs (sizes and names only), on standard error.
set -euo pipefail

bin=${1:?the built kernel_cache_bench}
second=${2:-}
series=${3:-3}
stages=${4:-}
test -x "$bin"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/a" "$work/b" "$work/longer"
cp "$bin" "$work/a/bench"
cp "$bin" "$work/a/other_name"
cp "$bin" "$work/b/bench"
cp "$bin" "$work/longer/bench"
if [ -n "$second" ]; then cp "$second" "$work/a/second"; fi
if [ -n "$stages" ]; then for dir in a b longer; do cp "$stages" "$work/$dir/stages"; done; fi
touch "$work/stamp"

step() {
  local name=$1; shift
  "$@" | sed "s/^{/{\"step\": \"$name\", /"
}

# six digits ending in 0: adding 5 changes one character
fresh() {
  echo $(( (RANDOM * 32768 + RANDOM) % 80000 * 10 + 100000 ))
}

for _ in $(seq "$series"); do
  salt=$(fresh)
  step new "$work/a/bench" --salt "$salt"
  step next-process "$work/a/bench" --salt "$salt"
  step one-character "$work/a/bench" --salt $((salt + 5))
  step other-name "$work/a/other_name" --salt "$salt"
  if [ -n "$second" ]; then step other-executable "$work/a/second" --salt "$salt"; fi
  step same-length-directory "$work/b/bench" --salt "$salt"
  step other-directory "$work/longer/bench" --salt "$salt"
  step other-directory-again "$work/longer/bench" --salt "$salt"
  step one-character-again "$work/a/bench" --salt $((salt + 5))
  if [ -n "$stages" ]; then
    salt=$(fresh)
    step stages-new "$work/a/stages" "$salt"
    step stages-next-process "$work/a/stages" "$salt"
    step stages-same-length-directory "$work/b/stages" "$salt"
    step stages-other-directory "$work/longer/stages" "$salt"
    step stages-other-directory-again "$work/longer/stages" "$salt"
  fi
done

cache=$(getconf DARWIN_USER_CACHE_DIR)
echo "# written under the user's cache directory during the runs (bytes, path below it):" >&2
find "$cache" -newer "$work/stamp" -type f 2>/dev/null | grep -i metal | while IFS= read -r file; do
  printf '# %s\t%s\n' "$(stat -f %z "$file")" "${file#"$cache"}"
done >&2 || true
