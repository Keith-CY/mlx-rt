#!/bin/bash
# Which directories share a library compiled from source: the built tools/metal_stages.swift is
# copied into directories whose paths have the same length as the first one's and into others,
# compiles a new source in the first, and then asks for the same source from each. Prints the
# time of the source-to-library stage in ms for each directory, in the order run.
#
#   docs/bench/kernel-cache/directories.sh <metal_stages> [<an empty directory to work in>]
set -euo pipefail

stages=${1:?the built metal_stages}
made=""
if [ -n "${2:-}" ]; then work=$2; else work=$(mktemp -d); made=$work; fi
trap 'if [ -n "$made" ]; then rm -rf "$made"; fi' EXIT

# q/x1 first; then the same length (another last letter, another first letter, another parent,
# a shorter name under a longer parent), then one letter more, and a directory below
dirs="q/x1 q/x2 q/z1 r/x1 qq/x q/x12 q/x1/sub"
for dir in $dirs; do
  mkdir -p "$work/$dir"
  cp "$stages" "$work/$dir/stages"
done

library() {
  "$1" "$2" | sed -E 's/.*"library_first": ([0-9.]+).*/\1/'
}

for first in q/x1 q/x12; do
  salt=$(( (RANDOM * 32768 + RANDOM) % 80000 * 10 + 100000 ))
  printf 'compiled in %s: %s ms; then' "$first" "$(library "$work/$first/stages" "$salt")"
  for dir in $dirs; do
    printf ' | %s %s' "$dir" "$(library "$work/$dir/stages" "$salt")"
  done
  echo
done
