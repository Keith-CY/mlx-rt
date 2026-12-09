#!/bin/bash
# What the directory costs a whole forward pass: examples/size (the small model, one forward
# pass, the time from the program's start to the first token) run from copies in new
# directories whose paths have lengths that are unlikely to have been used by an executable
# before, so that MLX's own kernels compiled at run time are not found as libraries.
#
#   docs/bench/kernel-cache/first-token.sh <size> <the model's safetensors> <a directory to work in>
#
# The directory to work in must not exist; it is removed at the end. Run it once per machine:
# a second run finds what the first compiled.
set -euo pipefail

size=${1:?the built examples/size}
model=${2:?examples/qwen35/tests/reference/tiny_bf16.safetensors}
work=${3:?a directory to work in, not existing yet}
mkdir "$work"
trap 'rm -rf "$work"' EXIT

run() {
  mkdir -p "$work/$1"
  cp "$size" "$work/$1/size"
  printf '%-66s %s\n' "$1:" "$("$work/$1/size" "$model" | sed -E 's/next token [0-9]+ after ([0-9.]+ ms).*/\1/')"
}

first=first_directory_with_a_path_of_a_length_unused
same=other_directory_with_a_path_as_long_as_the_one
third=third_directory_with_a_path_of_yet_another_length_not_used_before
test ${#first} = ${#same}
run $first
run $first
run $same
run $third
run $third
run $first
