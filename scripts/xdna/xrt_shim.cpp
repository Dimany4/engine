// C ABI over the XRT C++ API for the engine's `xdna` executor.
//
// Build (needs g++, uuid-dev, and the XRT development files — e.g. on Ubuntu 24.04:
//   sudo apt install g++ uuid-dev libxrt2 libxrt-npu2 libxrt-dev libxrt-utils libxrt-utils-npu):
//   g++ -std=c++17 -O2 -fPIC -shared xrt_shim.cpp -o libhanzo_xdna.so -lxrt_coreutil
//
// XRT exposes hardware contexts only in C++; the engine loads this library at
// run time so it needs no XRT at build time.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>

namespace {

struct Context {
  xrt::device device;
  xrt::xclbin xclbin;
  xrt::hw_context hw;
  xrt::kernel kernel;
  std::vector<std::unique_ptr<xrt::bo>> buffers;
  // Set once any command times out or fails so subsequent calls fail closed
  // instead of reading/writing buffers that a hung hardware op may still touch.
  bool poisoned = false;
};

void report(char *err, size_t len, const char *what) {
  if (err && len) {
    std::strncpy(err, what, len - 1);
    err[len - 1] = '\0';
  }
}

template <typename F> int guarded(char *err, size_t len, F &&body) {
  try {
    body();
    return 0;
  } catch (const std::exception &e) {
    report(err, len, e.what());
  } catch (...) {
    report(err, len, "unknown XRT error");
  }
  return 1;
}

} // namespace

extern "C" {

// Bumped when a signature below changes.
uint32_t hanzo_xdna_abi() { return 1; }

// Write the name of device 0 to `name`.
int hanzo_xdna_device(char *name, size_t name_len, char *err, size_t len) {
  return guarded(err, len, [&] {
    xrt::device device(0);
    report(name, name_len, device.get_info<xrt::info::device::name>().c_str());
  });
}

int hanzo_xdna_open(const char *xclbin, void **out, char *err, size_t len) {
  return guarded(err, len, [&] {
    auto ctx = std::make_unique<Context>();
    ctx->device = xrt::device(0);
    ctx->xclbin = xrt::xclbin(std::string(xclbin));
    std::string name;
    for (auto &k : ctx->xclbin.get_kernels())
      if (k.get_name().rfind("MLIR_AIE", 0) == 0)
        name = k.get_name();
    if (name.empty())
      throw std::runtime_error("xclbin has no MLIR_AIE kernel");
    ctx->device.register_xclbin(ctx->xclbin);
    ctx->hw = xrt::hw_context(ctx->device, ctx->xclbin.get_uuid());
    ctx->kernel = xrt::kernel(ctx->hw, name);
    *out = ctx.release();
  });
}

void hanzo_xdna_close(void *handle) {
  try {
    delete static_cast<Context *>(handle);
  } catch (...) {
  }
}

// Allocate `size` bytes for kernel argument `arg` (1: instructions, 3: A,
// 4: B, 5: C). Returns the buffer's index and its host mapping.
int hanzo_xdna_alloc(void *handle, int arg, size_t size, uint32_t *index,
                     void **host, char *err, size_t len) {
  return guarded(err, len, [&] {
    auto *ctx = static_cast<Context *>(handle);
    auto flags = arg == 1 ? xrt::bo::flags::cacheable : xrt::bo::flags::host_only;
    auto bo = std::make_unique<xrt::bo>(ctx->device, size, flags,
                                        ctx->kernel.group_id(arg));
    *host = bo->map<void *>();
    ctx->buffers.push_back(std::move(bo));
    *index = static_cast<uint32_t>(ctx->buffers.size() - 1);
  });
}

// Flush the first `size` bytes to the device, or fetch them from it.
int hanzo_xdna_sync(void *handle, uint32_t index, int from_device, size_t size,
                    char *err, size_t len) {
  return guarded(err, len, [&] {
    auto *ctx = static_cast<Context *>(handle);
    if (ctx->poisoned)
      throw std::runtime_error(
          "NPU context poisoned after prior timeout/failure; reopen before continuing");
    ctx->buffers.at(index)->sync(from_device ? XCL_BO_SYNC_BO_FROM_DEVICE
                                             : XCL_BO_SYNC_BO_TO_DEVICE,
                                 size, 0);
  });
}

// Run one instruction stream of `words` 32-bit words over A, B and C.
int hanzo_xdna_run(void *handle, uint32_t insts, uint32_t words, uint32_t a,
                   uint32_t b, uint32_t c, uint32_t timeout_ms, char *err,
                   size_t len) {
  return guarded(err, len, [&] {
    auto *ctx = static_cast<Context *>(handle);
    if (ctx->poisoned)
      throw std::runtime_error(
          "NPU context poisoned after prior timeout/failure; reopen before continuing");
    constexpr unsigned opcode = 3;
    auto run = ctx->kernel(opcode, *ctx->buffers.at(insts), words,
                           *ctx->buffers.at(a), *ctx->buffers.at(b),
                           *ctx->buffers.at(c));
    // state 0: the wait itself timed out.
    auto state = run.wait(std::chrono::milliseconds(timeout_ms));
    if (state != ERT_CMD_STATE_COMPLETED) {
      ctx->poisoned = true;
      // Best-effort abort and bounded drain so a timed-out command cannot keep
      // mutating DMA buffers after we report the failure.
      try {
        run.abort();
        (void)run.wait(std::chrono::milliseconds(500));
      } catch (...) {
      }
      throw std::runtime_error("NPU command ended in state " +
                               std::to_string(static_cast<int>(state)) +
                               " (aborted; context poisoned)");
    }
  });
}

} // extern "C"
