/*
 * The dynamic library's only code of its own: when the library is loaded, it gives MLX the
 * shader library that the linker put into this image (the section __TEXT,__mlx_metallib, see
 * tools/pack_dylib.sh), so that no mlx.metallib file has to sit beside the library or the
 * program that loads it. MLX loads it from those bytes at the first operation on the GPU.
 *
 * A program that wants another shader library calls mlx_rt_metal_set_library_data again before
 * its first operation on the GPU: with other bytes, or with (NULL, 0) to have MLX look for a
 * file as it does without this library (mlx_metal_set_metallib_path).
 */
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>
#include <stddef.h>

int mlx_rt_metal_set_library_data(const void* data, size_t size);

__attribute__((constructor)) static void mlxrt_register_shader_library(void) {
  unsigned long size = 0;
  /* this image's own header: the section is found wherever the library was loaded from */
  const void* data = getsectiondata(&_mh_dylib_header, "__TEXT", "__mlx_metallib", &size);
  if (data != NULL && size != 0) {
    mlx_rt_metal_set_library_data(data, size);
  }
}
