// What the runtime layer's sources share. No MLX header is included here, so that the
// Objective-C++ source does not see MLX's C++ headers: the parts that need MLX's classes are in
// array.cpp.
#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/c/array.h"
#include "mlx/c/error.h"
#include "mlx/rt/array.h"

// Reports `message` through mlx-c's error handler, with this file's name and line.
#define MLX_RT_REPORT(message) _mlx_error(__FILE_NAME__, __LINE__, "%s", (message))

namespace mlx_rt {

// A failure with a message for the caller.
struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

size_t page_size();
bool page_aligned(const void* pointer);

// Calls a function once: at the first `fire`, or when the last reference goes. For the release
// callbacks of the C interface, which are called exactly once whatever path a call takes.
class ReleaseOnce {
 public:
  explicit ReleaseOnce(std::function<void()> release) : release_(std::move(release)) {}
  ReleaseOnce(const ReleaseOnce&) = delete;
  ReleaseOnce& operator=(const ReleaseOnce&) = delete;
  ~ReleaseOnce() {
    fire();
  }
  void fire() noexcept {
    if (!fired_.exchange(true)) {
      auto release = std::move(release_);
      try {
        if (release) {
          release();
        }
      } catch (...) {
      }
    }
  }

 private:
  std::function<void()> release_;
  std::atomic<bool> fired_{false};
};

// An array as another framework would read it.
struct Layout {
  void* data = nullptr;
  mlx_dtype dtype = MLX_FLOAT32;
  std::vector<int> shape;
  // computed and ready to be read
  bool available = false;
  // row-major without gaps (only known once available)
  bool row_contiguous = false;
};

Layout layout(const mlx_array array);

// A handle to `array` made ready to be read in place: of `dtype`, evaluated, row-major without
// gaps; converted or made contiguous by MLX where needed, as `*copied` says. Throws if the shape
// is not `shape`.
mlx_array prepare(const mlx_array array, mlx_dtype dtype, const std::vector<int>& shape, mlx_rt_copied* copied);

// An array over memory the caller owns, without a copy if MLX can take it (`*copied` false).
// `release` fires when MLX no longer needs the memory: at once after a copy.
mlx_array wrap(
    void* data,
    size_t length,
    const std::vector<int>& shape,
    mlx_dtype dtype,
    const std::shared_ptr<ReleaseOnce>& release,
    bool* copied);

// The bytes one element of `dtype` takes.
size_t item_size(mlx_dtype dtype);

std::string shape_text(const std::vector<int>& shape);

} // namespace mlx_rt
