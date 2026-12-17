// The runtime layer's use of MLX's classes: reading an array's layout, making an array ready to
// be read in place, and arrays over memory MLX does not own. See mlx/rt/array.h.
#include <unistd.h>

#include <cstdint>
#include <cstring>

#include "internal.h"
#include "mlx/c/private/array.h"
#include "mlx/c/private/enums.h"
#include "mlx/backend/metal/device.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace mlx_rt {

size_t page_size() {
  static const size_t page = static_cast<size_t>(getpagesize());
  return page;
}

bool page_aligned(const void* pointer) {
  return reinterpret_cast<uintptr_t>(pointer) % page_size() == 0;
}

size_t item_size(mlx_dtype dtype) {
  return mx::size_of(mlx_dtype_to_cpp(dtype));
}

std::string shape_text(const std::vector<int>& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    text += (i ? ", " : "") + std::to_string(shape[i]);
  }
  return text + "]";
}

Layout layout(const mlx_array handle) {
  mx::array& array = mlx_array_get_(handle);
  Layout layout;
  layout.dtype = mlx_dtype_to_c(array.dtype());
  layout.shape.assign(array.shape().begin(), array.shape().end());
  layout.available = array.is_available();
  if (layout.available) {
    layout.row_contiguous = array.flags().row_contiguous;
    layout.data = array.data<void>();
  }
  return layout;
}

mlx_array prepare(const mlx_array handle, mlx_dtype dtype, const std::vector<int>& shape, mlx_rt_copied* copied) {
  mx::array array = mlx_array_get_(handle);
  std::vector<int> given(array.shape().begin(), array.shape().end());
  if (given != shape) {
    throw Failure("the array has shape " + shape_text(given) + ", the input takes " + shape_text(shape));
  }
  auto target = mlx_dtype_to_cpp(dtype);
  // MLX computes in float64 on the CPU only
  mx::StreamOrDevice where = {};
  if (target == mx::float64) {
    where = mx::Device(mx::Device::cpu);
  }
  *copied = MLX_RT_COPIED_NO;
  if (array.dtype() != target) {
    array = mx::astype(array, target, where);
    *copied = MLX_RT_COPIED_CONVERTED;
  }
  array.eval();
  // the layout is known once the array is computed
  if (!array.flags().row_contiguous) {
    array = mx::contiguous(array, false, where);
    array.eval();
    if (*copied == MLX_RT_COPIED_NO) {
      *copied = MLX_RT_COPIED_CONTIGUOUS;
    }
  }
  return mlx_array_new_(array);
}

mlx_array wrap(
    void* data,
    size_t length,
    const std::vector<int>& shape,
    mlx_dtype dtype,
    const std::shared_ptr<ReleaseOnce>& release,
    bool* copied) {
  auto type = mlx_dtype_to_cpp(dtype);
  size_t bytes = mx::size_of(type);
  for (int size : shape) {
    if (size < 0) {
      throw Failure("a negative size in shape " + shape_text(shape));
    }
    bytes *= static_cast<size_t>(size);
  }
  if (bytes == 0) {
    throw Failure("an array of shape " + shape_text(shape) + " has no memory to take");
  }
  if (length < bytes) {
    throw Failure(
        "an array of shape " + shape_text(shape) + " needs " + std::to_string(bytes) + " bytes, " +
        std::to_string(length) + " were given");
  }
  mx::Shape sizes(shape.begin(), shape.end());
  // what mx::array(void*, Shape, Dtype, deleter) does, except that a copy is reported, and the
  // length given to Metal is the caller's (a whole number of pages) rather than the array's size
  // Apple documents a page-aligned address for a buffer without a copy; Metal does not always
  // refuse another one (it took an address 64 bytes past a page boundary in a virtual machine), so
  // that is checked here, and so is that the buffer reads at `data`
  mx::allocator::Buffer buffer{nullptr};
  if (page_aligned(data)) {
    buffer = mx::allocator::make_buffer(data, length);
    if (buffer.ptr() != nullptr && buffer.raw_ptr() != data) {
      mx::allocator::release(buffer);
      buffer = mx::allocator::Buffer{nullptr};
    }
  }
  if (buffer.ptr() != nullptr) {
    *copied = false;
    auto deleter = [release](mx::allocator::Buffer buffer) {
      mx::allocator::release(buffer);
      release->fire();
    };
    return mlx_array_new_(mx::array(mx::allocator::Data(buffer, std::move(deleter)), std::move(sizes), type));
  }
  *copied = true;
  auto owned = mx::allocator::malloc(bytes);
  std::memcpy(owned.buffer().raw_ptr(), data, bytes);
  release->fire();
  return mlx_array_new_(mx::array(std::move(owned), std::move(sizes), type));
}

} // namespace mlx_rt

extern "C" size_t mlx_rt_page_size(void) {
  return mlx_rt::page_size();
}

extern "C" int mlx_rt_array_new_external(
    mlx_array* res,
    bool* copied,
    void* data,
    size_t length,
    const int* shape,
    int dim,
    mlx_dtype dtype,
    void* payload,
    void (*release)(void* payload)) {
  // fires on every path: when MLX lets go, after a copy, or when this function fails
  auto once = std::make_shared<mlx_rt::ReleaseOnce>([payload, release]() {
    if (release) {
      release(payload);
    }
  });
  try {
    if (dim < 0 || (dim > 0 && shape == nullptr)) {
      throw mlx_rt::Failure("no shape was given");
    }
    std::vector<int> sizes(shape, shape + dim);
    bool was_copied = false;
    mlx_array array = mlx_rt::wrap(data, length, sizes, dtype, once, &was_copied);
    mlx_array_free(*res);
    *res = array;
    if (copied) {
      *copied = was_copied;
    }
    return 0;
  } catch (const std::exception& e) {
    MLX_RT_REPORT(e.what());
    return 1;
  }
}

extern "C" int mlx_rt_array_new_part(
    mlx_array* res,
    const mlx_array whole,
    size_t offset,
    const int* shape,
    int dim,
    mlx_dtype dtype) {
  try {
    if (dim < 0 || (dim > 0 && shape == nullptr)) {
      throw mlx_rt::Failure("no shape was given");
    }
    mx::array& of = mlx_array_get_(whole);
    if (!of.is_available()) {
      throw mlx_rt::Failure("a part of an array that is not computed");
    }
    auto type = mlx_dtype_to_cpp(dtype);
    size_t item = mx::size_of(type);
    size_t count = 1;
    for (int i = 0; i < dim; ++i) {
      if (shape[i] < 0) {
        throw mlx_rt::Failure("a negative size in the shape of a part");
      }
      count *= static_cast<size_t>(shape[i]);
    }
    if (count == 0 || offset % item != 0 || offset + count * item > of.nbytes()) {
      throw mlx_rt::Failure("a part that does not lie within its array");
    }
    mx::array part(mx::Shape(shape, shape + dim), type, std::shared_ptr<mx::Primitive>(), std::vector<mx::array>());
    // as an array made over memory is described: row-major without gaps
    mx::array::Flags flags{};
    flags.contiguous = true;
    flags.row_contiguous = true;
    int longest = 1;
    for (int i = 0; i < dim; ++i) {
      longest = std::max(longest, shape[i]);
    }
    flags.col_contiguous = count <= 1 || count == static_cast<size_t>(longest);
    part.copy_shared_buffer(of, part.strides(), flags, count, static_cast<int64_t>(offset / item));
    part.set_status(mx::array::Status::available);
    mlx_array_free(*res);
    *res = mlx_array_new_(part);
    return 0;
  } catch (const std::exception& e) {
    MLX_RT_REPORT(e.what());
    return 1;
  }
}

namespace {

// Runs `body`, turning an exception into a reported error.
template <typename Body>
int reported(Body&& body) {
  try {
    body();
    return 0;
  } catch (const std::exception& e) {
    MLX_RT_REPORT(e.what());
    return 1;
  }
}

} // namespace

extern "C" int mlx_rt_array_prepare(
    mlx_array* res,
    mlx_rt_copied* copied,
    const mlx_array array,
    mlx_dtype dtype,
    const int* shape,
    int dim) {
  return reported([&] {
    if (dim < 0 || (dim > 0 && shape == nullptr)) {
      throw mlx_rt::Failure("no shape was given");
    }
    mlx_rt_copied how = MLX_RT_COPIED_NO;
    mlx_array ready = mlx_rt::prepare(array, dtype, std::vector<int>(shape, shape + dim), &how);
    mlx_array_free(*res);
    *res = ready;
    *copied = how;
  });
}

extern "C" int mlx_rt_array_metal_buffer(void** buffer, size_t* offset, const mlx_array handle) {
  return reported([&] {
    mx::array& array = mlx_array_get_(handle);
    if (!array.is_available()) {
      throw mlx_rt::Failure("the array is not evaluated");
    }
    void* ptr = array.buffer().ptr();
    if (ptr == nullptr) {
      throw mlx_rt::Failure("the array has no Metal buffer");
    }
    *buffer = ptr;
    *offset = static_cast<size_t>(array.offset());
  });
}

extern "C" int mlx_rt_array_new_unwritten(mlx_array* res, const int* shape, int dim, mlx_dtype dtype) {
  return reported([&] {
    if (dim < 0 || (dim > 0 && shape == nullptr)) {
      throw mlx_rt::Failure("no shape was given");
    }
    auto type = mlx_dtype_to_cpp(dtype);
    size_t bytes = mx::size_of(type);
    for (int d = 0; d < dim; ++d) {
      if (shape[d] < 0) {
        throw mlx_rt::Failure("a negative size in shape " + mlx_rt::shape_text(std::vector<int>(shape, shape + dim)));
      }
      bytes *= static_cast<size_t>(shape[d]);
    }
    mx::Shape sizes(shape, shape + dim);
    mlx_array made = mlx_array_new_(mx::array(mx::allocator::malloc(bytes), std::move(sizes), type));
    mlx_array_free(*res);
    *res = made;
  });
}

extern "C" int mlx_rt_array_new_unshared(mlx_array* res, const mlx_array handle) {
  return reported([&] {
    mx::array array = mlx_array_get_(handle);
    std::vector<int> shape(array.shape().begin(), array.shape().end());
    mlx_rt_copied how = MLX_RT_COPIED_NO;
    mlx_array prepared = mlx_rt::prepare(handle, mlx_dtype_to_c(array.dtype()), shape, &how);
    mx::array ready = mlx_array_get_(prepared);
    mlx_array_free(prepared);
    size_t bytes = ready.nbytes();
    auto owned = mx::allocator::malloc(bytes);
    if (bytes > 0) {
      std::memcpy(owned.buffer().raw_ptr(), ready.data<void>(), bytes);
    }
    mlx_array made = mlx_array_new_(mx::array(std::move(owned), ready.shape(), ready.dtype()));
    mlx_array_free(*res);
    *res = made;
  });
}

extern "C" int mlx_rt_gpu_queue(void** queue) {
  return reported([&] {
    auto stream = mx::default_stream(mx::Device::gpu);
    mx::synchronize(stream);
    auto* buffer = mx::metal::get_command_encoder(stream).get_command_buffer();
    if (buffer == nullptr) {
      throw mlx_rt::Failure("the GPU stream has no command buffer");
    }
    *queue = buffer->commandQueue();
  });
}

// For the Swift side of the runtime layer (coreai.swift), which cannot call mlx-c's variadic error
// function: reports `message` through mlx-c's error handler.
extern "C" void mlx_rt_report_error(const char* message) {
  MLX_RT_REPORT(message ? message : "an error without a message");
}
