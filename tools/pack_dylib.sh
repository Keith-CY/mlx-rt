#!/bin/bash
# Links the prebuilt core (tools/pack_core.sh: MLX, mlx-c and the runtime layer as static
# libraries, with the shader library) into one dynamic library for programs in other languages,
# and packs it with its headers:
#
#   tools/pack_dylib.sh <unpacked core archive, built with coreml> <output directory>
#
# Nothing of MLX is compiled here: the only source is dylib/init.c. The result is
# mlx-rt-dylib-<version>-mlx-<commit>-macos14.0-arm64.tar.gz, one directory of that name with
#
#   lib/libmlxrt.<version>.dylib   install name @rpath/libmlxrt.<version>.dylib, arm64, for
#                                  macOS 14.0, ad-hoc signed; the shader library is inside it
#   lib/libmlxrt.dylib             a symbolic link to it, for -lmlxrt
#   lib/pkgconfig/mlxrt.pc         pkg-config
#   lib/cmake/mlxrt/               find_package(mlxrt): the target mlxrt::mlxrt
#   include/mlxrt.h                the one header to include; mlx/c/*.h and mlx/rt/*.h under it
#   include/module.modulemap       the module MlxRt, for Swift
#   share/mlxrt/exported_symbols.txt   every symbol the library exports
#   MANIFEST, licenses/
#
# The library exports the C functions its headers declare and nothing else: the list is made
# from the headers (tools/dylib_symbols.py), the linker fails on a listed function that is not
# defined, and the check after the link fails on any other exported symbol and on a difference
# from the functions bindgen found in the same headers (the core's bindings.rs).
#
# The headers are the repository's (vendor/mlx-c with patches/mlx-c applied, and runtime/): the
# core must have been built from this checkout. Prints the archive's SHA-256 and the sizes.
set -euo pipefail

core=${1:?the directory of an unpacked core archive}
out=${2:?output directory}

root=$(cd "$(dirname "$0")/.." && pwd)
core=$(cd "$core" && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)

for file in lib/libmlx.a lib/libmlxc.a lib/mlx.metallib bindings.rs MANIFEST; do
  test -f "$core/$file" || { echo "$core/$file is missing" >&2; exit 1; }
done
field() { sed -n "s/^$1 //p" "$core/MANIFEST"; }
version=$(field version)
mlx_commit=$(field mlx)
target=$(field target)
test "$(field features)" = coreml || { echo "the core is not the one built with coreml" >&2; exit 1; }
test "$target" = macos14.0-arm64 || { echo "the core is built for $target, not macos14.0-arm64" >&2; exit 1; }
grep -q "^version = \"$version\"\$" "$root/Cargo.toml" \
  || { echo "the core is version $version, which is not this checkout's" >&2; exit 1; }
for file in vendor/mlx-c/mlx/c/mlx.h vendor/mlx/LICENSE; do
  test -f "$root/$file" || { echo "$file is missing: run git submodule update --init" >&2; exit 1; }
done

name=mlx-rt-dylib-$version-mlx-${mlx_commit:0:12}-$target
dylib=libmlxrt.$version.dylib
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
stage=$work/$name
mkdir -p "$stage/lib/pkgconfig" "$stage/lib/cmake/mlxrt" "$stage/include/mlx" "$stage/share/mlxrt" "$stage/licenses"

# The headers: mlx-c's as the core was built from them (patched as crates/mlx-rt-sys/build.rs
# does), without its private C++ ones, and the runtime layer's without the Core AI bridge's,
# which this library does not have
cp -R "$root/vendor/mlx-c" "$work/mlx-c"
rm -f "$work/mlx-c/.git"
for patch in "$root"/patches/mlx-c/*.patch; do
  test -f "$patch" || continue
  (cd "$work/mlx-c" && patch -p1 --forward --silent -i "$patch") \
    || { echo "$patch does not apply to the pinned mlx-c" >&2; exit 1; }
done
mkdir "$stage/include/mlx/c" "$stage/include/mlx/rt"
cp "$work"/mlx-c/mlx/c/*.h "$stage/include/mlx/c/"
for header in "$root"/runtime/mlx/rt/*.h; do
  test "$(basename "$header")" = coreai.h || cp "$header" "$stage/include/mlx/rt/"
done
fill() { sed -e "s/@VERSION@/$version/g" -e "s/@MLX_COMMIT@/$mlx_commit/g" "$1" > "$2"; }
fill "$root/dylib/mlxrt.h.in" "$stage/include/mlxrt.h"
cp "$root/dylib/module.modulemap" "$stage/include/"
fill "$root/dylib/mlxrt.pc.in" "$stage/lib/pkgconfig/mlxrt.pc"
fill "$root/dylib/mlxrtConfig.cmake.in" "$stage/lib/cmake/mlxrt/mlxrtConfig.cmake"
fill "$root/dylib/mlxrtConfigVersion.cmake.in" "$stage/lib/cmake/mlxrt/mlxrtConfigVersion.cmake"

symbols=$stage/share/mlxrt/exported_symbols.txt
python3 "$root/tools/dylib_symbols.py" list "$stage/include" --header mlxrt.h > "$symbols"

# One image: every object of mlx-c and the runtime layer (-force_load: nothing else refers to
# them), what they reach of MLX, and the shader library as a section. Only the listed C
# functions are exported; MLX's C++ symbols, weak ones included, stay inside the image. The
# frameworks are those crates/mlx-rt-sys/build.rs links. `-x` leaves out the local symbols.
xcrun clang -c -O2 -arch arm64 -mmacosx-version-min=14.0 "$root/dylib/init.c" -o "$work/init.o"
xcrun clang++ -dynamiclib -arch arm64 -mmacosx-version-min=14.0 \
  -o "$stage/lib/$dylib" \
  -install_name "@rpath/$dylib" \
  -current_version "$version" -compatibility_version "$version" \
  "$work/init.o" \
  -Wl,-force_load,"$core/lib/libmlxc.a" "$core/lib/libmlx.a" \
  -Wl,-sectcreate,__TEXT,__mlx_metallib,"$core/lib/mlx.metallib" \
  -Wl,-exported_symbols_list,"$symbols" \
  -Wl,-dead_strip -Wl,-x \
  -Wl,-map,"$work/dylib.map" \
  -framework Metal -framework Foundation -framework QuartzCore -framework Accelerate -framework IOKit \
  -framework CoreML -framework CoreVideo -framework IOSurface
(cd "$stage/lib" && ln -s "$dylib" libmlxrt.dylib)
# the linker signs arm64 output ad hoc already; signed again here so that the signature is the
# last thing done to the file. Not notarized.
codesign --force --sign - "$stage/lib/$dylib"

python3 "$root/tools/dylib_symbols.py" check "$stage/lib/$dylib" "$symbols" --bindings "$core/bindings.rs"

# what the file is, checked rather than assumed
lipo -archs "$stage/lib/$dylib" | grep -qx arm64 || { echo "not arm64 alone" >&2; exit 1; }
vtool -show-build "$stage/lib/$dylib" | grep -q "minos 14.0" || { echo "not built for macOS 14.0" >&2; exit 1; }
test "$(otool -D "$stage/lib/$dylib" | tail -1)" = "@rpath/$dylib" || { echo "wrong install name" >&2; exit 1; }
outside=$(otool -L "$stage/lib/$dylib" | tail -n +3 | awk '{print $1}' | grep -v -E '^/(System|usr/lib)/' || true)
test -z "$outside" || { echo "linked outside the system: $outside" >&2; exit 1; }
codesign --verify --strict "$stage/lib/$dylib"
size -m "$stage/lib/$dylib" | grep -q "__mlx_metallib" || { echo "the shader library is not in the image" >&2; exit 1; }

{
  cat "$core/MANIFEST"
  echo "dylib $dylib"
  echo "install_name @rpath/$dylib"
  echo "functions $(wc -l < "$symbols" | tr -d ' ')"
} > "$stage/MANIFEST"
cp "$root/LICENSE-MIT" "$root/LICENSE-APACHE" "$stage/licenses/"
cp "$root/vendor/mlx-c/LICENSE" "$stage/licenses/mlx-c-LICENSE"
cp "$root/vendor/mlx-c/ACKNOWLEDGMENTS.md" "$stage/licenses/mlx-c-ACKNOWLEDGMENTS.md"
cp "$root/vendor/mlx/LICENSE" "$stage/licenses/mlx-LICENSE"
cp "$root/vendor/mlx/ACKNOWLEDGMENTS.md" "$stage/licenses/mlx-ACKNOWLEDGMENTS.md"

tar -czf "$out/$name.tar.gz" -C "$work" "$name"
cp "$work/dylib.map" "$out/$name.map"
cd "$out"
shasum -a 256 "$name.tar.gz"
ls -l "$name.tar.gz"
printf '%s\t%s\n' "$(stat -f %z "$stage/lib/$dylib")" "lib/$dylib"
printf '%s\t%s\n' "$(stat -f %z "$core/lib/mlx.metallib")" "the shader library inside it"
printf '%s\t%s\n' "$(wc -l < "$symbols" | tr -d ' ')" "exported C functions"
otool -L "$stage/lib/$dylib"
