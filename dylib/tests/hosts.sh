#!/bin/bash
# Whose directory Metal's on-disk kernel cache goes by when the kernels are compiled inside a
# dynamic library: the host executable's or the library's. Section 10 of docs/design.md found
# that a process finds a kernel's compiled source only if its executable lies in a directory
# whose path is as long as that of the executable that compiled it. Here the host
# (dylib/tests/load_time, which opens the library by path and adds two arrays on the GPU) and
# the library are moved apart:
#
#   dylib/tests/hosts.sh <load_time executable> <libmlxrt dylib> <work directory, made new> <n>
#
# <n> pads the directory names, so that a run can use path lengths the machine has not seen
# (two runs with the same <n> and work directory path find each other's kernels). Prints one
# line per process: what was moved, and load_time's line.
set -euo pipefail

host=${1:?the load_time executable}
library=${2:?the dylib}
work=${3:?a work directory}
n=${4:?a number of padding characters}
test ! -e "$work" || { echo "$work exists already" >&2; exit 1; }
mkdir -p "$work"
work=$(cd "$work" && pwd)
pad() { printf "%${1}s" "" | tr ' ' x; }

h1=$work/h$(pad "$n")
h2=$work/i$(pad "$n")
h3=$work/h$(pad $((n + 7)))
l1=$work/l$(pad $((n + 3)))
l2=$work/l$(pad $((n + 11)))
mkdir "$h1" "$h2" "$h3" "$l1" "$l2"
cp "$host" "$h1/load_time"
cp "$host" "$h2/load_time"
cp "$host" "$h3/load_time"
cp "$library" "$l1/libmlxrt.dylib"
cp "$library" "$l2/libmlxrt.dylib"

run() {
  printf '%-78s' "$1"
  "$2" "$3"
}
echo "host directory: ${#h1} characters; library directory: ${#l1} characters"
run "first process: host and library in new directories" "$h1/load_time" "$l1/libmlxrt.dylib"
run "the same again" "$h1/load_time" "$l1/libmlxrt.dylib"
run "the same again" "$h1/load_time" "$l1/libmlxrt.dylib"
run "same host, the library's copy in a directory with a path of another length" "$h1/load_time" "$l2/libmlxrt.dylib"
run "the same again" "$h1/load_time" "$l2/libmlxrt.dylib"
run "another host directory of the same length, first library" "$h2/load_time" "$l1/libmlxrt.dylib"
run "a host directory with a path of another length, first library" "$h3/load_time" "$l1/libmlxrt.dylib"
run "the same again" "$h3/load_time" "$l1/libmlxrt.dylib"
