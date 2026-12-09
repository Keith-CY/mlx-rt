#!/bin/bash
# The dynamic library from C, Python and Swift, as a program outside this repository would use
# it: from an unpacked package (tools/pack_dylib.sh), with nothing of the build beside it.
#
#   dylib/tests/run.sh <unpacked package directory> <work directory, made new>
#
# The library is copied alone into an empty directory and every program loads that copy: the C
# and Swift programs by their run path, Python by the file's path. Then the same three at once,
# and the time from dlopen to the first array in three processes after each other. Needs cc,
# swiftc, python3 and pkg-config; with cmake on the PATH, test.c is also built through the
# package's CMake config file. The three programs in README.md's section on the library are
# built and run too.
set -euo pipefail

package=$(cd "${1:?the unpacked package directory}" && pwd)
work=${2:?a work directory}
tests=$(cd "$(dirname "$0")" && pwd)
test ! -e "$work" || { echo "$work exists already" >&2; exit 1; }
mkdir -p "$work/alone" "$work/bin"
work=$(cd "$work" && pwd)

version=$(sed -n 's/^version //p' "$package/MANIFEST")
dylib=libmlxrt.$version.dylib
cp "$package/lib/$dylib" "$work/alone/"
ls -la "$work/alone"
python3 "$tests/make_weights.py" "$work/weights.safetensors"

# C, with what pkg-config says
export PKG_CONFIG_PATH="$package/lib/pkgconfig"
pkg-config --exact-version="$version" mlxrt
echo "pkg-config: $(pkg-config --cflags --libs mlxrt)"
# shellcheck disable=SC2046
cc -Wall -Werror -O1 "$tests/test.c" $(pkg-config --cflags --libs mlxrt) -Wl,-rpath,"$work/alone" -o "$work/bin/test_c"
otool -L "$work/bin/test_c" | grep mlxrt

# Swift, through the module map
xcrun swiftc -swift-version 5 -O -I "$package/include" -L "$package/lib" \
  -Xlinker -rpath -Xlinker "$work/alone" -module-cache-path "$work/swift-module-cache" \
  "$tests/test.swift" -o "$work/bin/test_swift"

# the programs that only open it by path
cc -Wall -Werror -O1 -I "$package/include" "$tests/load_time.c" -o "$work/bin/load_time"

# the three programs README.md shows, built the same ways
mkdir "$work/readme"
python3 "$tests/readme_snippets.py" "$tests/../../README.md" "$work/readme" "$work/alone/$dylib"
# shellcheck disable=SC2046
cc -Wall -O1 "$work/readme/demo.c" $(pkg-config --cflags --libs mlxrt) -Wl,-rpath,"$work/alone" -o "$work/bin/demo_c"
xcrun swiftc -swift-version 5 -I "$package/include" -L "$package/lib" \
  -Xlinker -rpath -Xlinker "$work/alone" -module-cache-path "$work/swift-module-cache" \
  "$work/readme/demo.swift" -o "$work/bin/demo_swift"

# no file of the build is needed from here on: the package is moved away while the tests run
mv "$package" "$package.away"
trap 'mv "$package.away" "$package"' EXIT
cd "$work/bin"

echo "--- C"
./test_c "$work/weights.safetensors" "$work/c.mlxfn"
echo "--- Python (ctypes)"
python3 -I "$tests/test.py" "$work/alone/$dylib" "$work/weights.safetensors" "$work/python.mlxfn"
echo "--- Swift"
./test_swift "$work/weights.safetensors" "$work/swift.mlxfn"

echo "--- README.md's three programs"
./demo_c | tee "$work/readme/out.txt"
python3 -I "$work/readme/demo.py" | tee -a "$work/readme/out.txt"
./demo_swift | tee -a "$work/readme/out.txt"
test "$(grep -c '14.*32.*32.*77' "$work/readme/out.txt")" = 3

echo "--- the three at once"
./test_c "$work/weights.safetensors" "$work/c2.mlxfn" > "$work/at-once-c.txt" 2>&1 &
c=$!
python3 -I "$tests/test.py" "$work/alone/$dylib" "$work/weights.safetensors" "$work/python2.mlxfn" > "$work/at-once-python.txt" 2>&1 &
python=$!
./test_swift "$work/weights.safetensors" "$work/swift2.mlxfn" > "$work/at-once-swift.txt" 2>&1 &
swift=$!
failed=0
wait "$c" || failed=1
wait "$python" || failed=1
wait "$swift" || failed=1
tail -n 1 "$work"/at-once-*.txt
test "$failed" = 0 || { cat "$work"/at-once-*.txt; echo "FAILED: the three at once"; exit 1; }
test "$(cat "$work"/at-once-*.txt | grep -c '^passed: ')" = 3

echo "--- dlopen to the first array, three processes"
for _ in 1 2 3; do ./load_time "$work/alone/$dylib"; done

mv "$package.away" "$package"
trap - EXIT

if command -v cmake > /dev/null; then
  echo "--- C through the CMake config file"
  cmake -S "$tests" -B "$work/cmake" -DCMAKE_PREFIX_PATH="$package" -DMLXRT_WANTED="$version" \
    -DCMAKE_BUILD_TYPE=Release > "$work/cmake.txt" 2>&1 || { cat "$work/cmake.txt"; exit 1; }
  grep "mlxrt $version" "$work/cmake.txt"
  cmake --build "$work/cmake" >> "$work/cmake.txt" 2>&1 || { cat "$work/cmake.txt"; exit 1; }
  "$work/cmake/test_cmake" "$work/weights.safetensors" "$work/cmake.mlxfn" | tail -n 1
  # a version other than the package's is not found
  if cmake -S "$tests" -B "$work/cmake-other" -DCMAKE_PREFIX_PATH="$package" -DMLXRT_WANTED=99.0.0 > "$work/cmake-other.txt" 2>&1; then
    echo "FAILED: the CMake config file offered itself as version 99.0.0"; exit 1
  fi
  echo "ok: another version is not found"
else
  echo "--- skipped: cmake is not on the PATH, test.c was not built through the CMake config file"
fi
echo "passed: all"
