// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Portable CPU-only mock CUDA Runtime API for host ASan/LSan lifecycle and
// fault-injection tests (NO libcudart, NO GPU required).
// Include this header in exactly one translation unit per test executable.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <utility>

namespace yskn_mock_cuda {

enum class Kind { stream, event, graph, exec, pinned, device };

struct Resource {
  Kind kind;
  int device;
  bool drained = false;
  bool capturing = false;
  size_t bytes = 0;
};

enum class Fault { none, begin, end, instantiate };

using ErrorCallback = const char* (*)();

inline std::mutex mu;
inline std::map<void*, Resource> live;
inline int device = 0;
inline int device_count = 2;
inline int acquisition = 0;
inline int fail_acquisition = 0;
inline bool fail_device_allocs = false;
inline bool fail_drains = true;
inline bool check_device_owner = true;
inline int graph_launches = 0;
inline bool draining = false;
inline Fault fault = Fault::none;
inline bool fail_set_device = false;
inline int sm_major = 12;
inline int sm_minor = 0;
inline int mp_count = 64;
inline int max_smem_optin = 101376;
inline int can_map_host_override = -1;  // -1 = auto (!fail_acquisition)
inline cudaStream_t launch_stream = nullptr;
inline ErrorCallback error_cb = nullptr;

inline void require(bool ok, const char* message) {
  if (!ok) {
    const char* err = error_cb ? error_cb() : "";
    std::fprintf(stderr, "%s (CUDA device %d, acquisition %d, engine error: %s)\n",
                 message, device, acquisition, err ? err : "");
    std::abort();
  }
}

inline Resource& resource_locked(void* handle, Kind kind) {
  const auto it = live.find(handle);
  require(it != live.end() && it->second.kind == kind, "unknown or already destroyed handle");
  if (check_device_owner) {
    require(it->second.device == device, "CUDA call on the wrong owning device");
  }
  return it->second;
}

inline void watch_teardown() {
  std::lock_guard<std::mutex> lk(mu);
  draining = true;
  for (auto& [handle, entry] : live) {
    (void)handle;
    if (entry.kind == Kind::stream) entry.drained = false;
  }
}

inline void require_drained_locked() {
  if (!draining) return;
  for (const auto& [handle, entry] : live) {
    (void)handle;
    if (entry.kind == Kind::stream) {
      require(entry.drained && !entry.capturing, "resource released before all ranks drained");
    }
  }
}

template <class T>
inline cudaError_t create(T** handle, Kind kind, size_t bytes = 1) {
  std::lock_guard<std::mutex> lk(mu);
  const bool inject_kind =
      (kind == Kind::stream || kind == Kind::event || kind == Kind::pinned ||
       (fail_device_allocs && kind == Kind::device));
  if (inject_kind && ++acquisition == fail_acquisition) {
    if (fail_drains) {
      draining = true;
      for (auto& [h, entry] : live) {
        (void)h;
        if (entry.kind == Kind::stream) entry.drained = false;
      }
    }
    if (handle) *handle = nullptr;
    return cudaErrorMemoryAllocation;
  }
  const size_t alloc_bytes = (kind == Kind::pinned) ? std::max<size_t>(bytes, 1) : 1u;
  void* p = std::malloc(alloc_bytes);
  require(p != nullptr, "host shim allocation failed");
  if (kind == Kind::pinned) std::memset(p, 0, alloc_bytes);
  *handle = static_cast<T*>(p);
  live.emplace(p, Resource{kind, device, false, false, bytes});
  return cudaSuccess;
}

inline cudaError_t destroy(void* handle, Kind kind) {
  std::lock_guard<std::mutex> lk(mu);
  if (kind == Kind::pinned || kind == Kind::device || kind == Kind::exec) {
    require_drained_locked();
  }
  auto& entry = resource_locked(handle, kind);
  if (kind == Kind::stream) {
    require(entry.drained && !entry.capturing, "stream destroyed before draining");
  }
  live.erase(handle);
  std::free(handle);
  return cudaSuccess;
}

inline int live_count(Kind kind) {
  std::lock_guard<std::mutex> lk(mu);
  return static_cast<int>(std::count_if(
      live.begin(), live.end(),
      [=](const auto& item) { return item.second.kind == kind; }));
}

inline int total_live() {
  std::lock_guard<std::mutex> lk(mu);
  return static_cast<int>(live.size());
}

inline void reset(int fail_at = 0, bool fail_dev = false) {
  std::lock_guard<std::mutex> lk(mu);
  if (!live.empty()) {
    for (const auto& [h, entry] : live) {
      (void)h;
      std::fprintf(stderr, "  leaked handle: kind=%d dev=%d bytes=%zu capturing=%d drained=%d\n",
                   static_cast<int>(entry.kind), entry.device, entry.bytes,
                   entry.capturing ? 1 : 0, entry.drained ? 1 : 0);
    }
  }
  require(live.empty(), "CUDA handles or allocations leaked");
  acquisition = 0;
  graph_launches = 0;
  fail_acquisition = fail_at;
  fail_device_allocs = fail_dev;
  draining = false;
  fault = Fault::none;
  fail_set_device = false;
}

inline void set_env(const char* name, const char* value) {
#if defined(_WIN32)
  _putenv_s(name, value ? value : "");
#else
  if (value) ::setenv(name, value, 1);
  else ::unsetenv(name);
#endif
}

inline std::filesystem::path make_temp_dir(const char* prefix) {
  const auto base = std::filesystem::current_path();
  std::random_device rd;
  for (int attempt = 0; attempt < 64; ++attempt) {
    const unsigned long long r = (static_cast<unsigned long long>(rd()) << 32) ^ rd();
    auto dir = base / (std::string(prefix) + "-" + std::to_string(r));
    std::error_code ec;
    if (std::filesystem::create_directory(dir, ec) && !ec) {
      return dir;
    }
  }
  require(false, "could not create temporary fixture directory");
  return base;
}

}  // namespace yskn_mock_cuda

// Supply the CUDA Runtime API to engine objects linked without libcudart.
// Kernels are discarded; pinned pointers refer to real writable host memory.
extern "C" {
cudaError_t cudaGetDevice(int* current) {
  if (current) *current = yskn_mock_cuda::device;
  return cudaSuccess;
}
cudaError_t cudaGetDeviceCount(int* count) {
  if (count) *count = yskn_mock_cuda::device_count;
  return cudaSuccess;
}
cudaError_t cudaSetDevice(int next) {
  if (yskn_mock_cuda::fail_set_device) return cudaErrorInvalidDevice;
  yskn_mock_cuda::device = next;
  return cudaSuccess;
}
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* props, int) {
  if (!props) return cudaErrorInvalidValue;
  *props = {};
  props->major = yskn_mock_cuda::sm_major;
  props->minor = yskn_mock_cuda::sm_minor;
  props->multiProcessorCount = yskn_mock_cuda::mp_count;
  props->sharedMemPerBlock = 49152;
  props->sharedMemPerBlockOptin = static_cast<size_t>(yskn_mock_cuda::max_smem_optin);
  props->warpSize = 32;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr key, int) {
  if (!value) return cudaErrorInvalidValue;
  switch (key) {
    case cudaDevAttrMultiProcessorCount:
      *value = yskn_mock_cuda::mp_count;
      break;
    case cudaDevAttrCanMapHostMemory:
      *value = (yskn_mock_cuda::can_map_host_override >= 0)
                   ? yskn_mock_cuda::can_map_host_override
                   : (!yskn_mock_cuda::fail_acquisition ? 1 : 0);
      break;
    case cudaDevAttrComputeCapabilityMajor:
      *value = yskn_mock_cuda::sm_major;
      break;
    case cudaDevAttrComputeCapabilityMinor:
      *value = yskn_mock_cuda::sm_minor;
      break;
    case cudaDevAttrMaxSharedMemoryPerBlock:
      *value = 49152;
      break;
    case cudaDevAttrMaxSharedMemoryPerBlockOptin:
      *value = yskn_mock_cuda::max_smem_optin;
      break;
    case cudaDevAttrMaxAccessPolicyWindowSize:
      *value = 0;
      break;
    default:
      *value = 0;
      break;
  }
  return cudaSuccess;
}
cudaError_t cudaDeviceGetLimit(size_t* value, cudaLimit) {
  if (value) *value = 0;
  return cudaSuccess;
}
cudaError_t cudaDeviceCanAccessPeer(int* access, int, int) {
  if (access) *access = 0;
  return cudaSuccess;
}
cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaSuccess; }
cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
cudaError_t cudaDeviceGetStreamPriorityRange(int* low, int* high) {
  if (low) *low = 0;
  if (high) *high = 0;
  return cudaSuccess;
}
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void*) {
  if (!attr) return cudaErrorInvalidValue;
  *attr = {};
  attr->binaryVersion = attr->ptxVersion = yskn_mock_cuda::sm_major * 10 + yskn_mock_cuda::sm_minor;
  attr->maxThreadsPerBlock = 1024;
  return cudaSuccess;
}
cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, const void*, int, size_t) {
  if (blocks) *blocks = 1;
  return cudaSuccess;
}
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* blocks, const void*, int, size_t, unsigned) {
  if (blocks) *blocks = 1;
  return cudaSuccess;
}
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
const char* cudaGetErrorName(cudaError_t) { return "injected CUDA error"; }
const char* cudaGetErrorString(cudaError_t) { return "injected CUDA error"; }
cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
  if (free_b) *free_b = 0;
  if (total_b) *total_b = 0;
  return cudaSuccess;
}
cudaError_t cudaMalloc(void** ptr, size_t bytes) {
  return yskn_mock_cuda::create(ptr, yskn_mock_cuda::Kind::device, bytes);
}
cudaError_t cudaMallocHost(void** ptr, size_t bytes) {
  return yskn_mock_cuda::create(ptr, yskn_mock_cuda::Kind::pinned, bytes);
}
cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned int) {
  return yskn_mock_cuda::create(ptr, yskn_mock_cuda::Kind::pinned, bytes);
}
cudaError_t cudaHostGetDevicePointer(void** device_ptr, void* host_ptr, unsigned int) {
  std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
  const auto it = yskn_mock_cuda::live.find(host_ptr);
  yskn_mock_cuda::require(
      it != yskn_mock_cuda::live.end() && it->second.kind == yskn_mock_cuda::Kind::pinned,
      "mapped pointer lost its pinned backing");
  if (device_ptr) *device_ptr = host_ptr;
  return cudaSuccess;
}
cudaError_t cudaFree(void* ptr) {
  return ptr ? yskn_mock_cuda::destroy(ptr, yskn_mock_cuda::Kind::device) : cudaSuccess;
}
cudaError_t cudaFreeHost(void* ptr) {
  return ptr ? yskn_mock_cuda::destroy(ptr, yskn_mock_cuda::Kind::pinned) : cudaSuccess;
}
cudaError_t cudaMemset(void*, int, size_t) { return cudaSuccess; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpy2DAsync(
    void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
  return cudaSuccess;
}
cudaError_t cudaMemcpyPeerAsync(void*, int, const void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpyToSymbolAsync(
    const void*, const void*, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
  return cudaSuccess;
}
cudaError_t cudaStreamCreate(cudaStream_t* stream) {
  return yskn_mock_cuda::create(stream, yskn_mock_cuda::Kind::stream);
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned) {
  return yskn_mock_cuda::create(stream, yskn_mock_cuda::Kind::stream);
}
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned, int) {
  return yskn_mock_cuda::create(stream, yskn_mock_cuda::Kind::stream);
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
  if (!stream) return cudaSuccess;
  auto& entry = yskn_mock_cuda::resource_locked(stream, yskn_mock_cuda::Kind::stream);
  yskn_mock_cuda::require(!entry.capturing, "attempted synchronization during capture");
  entry.drained = true;
  return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  return yskn_mock_cuda::destroy(stream, yskn_mock_cuda::Kind::stream);
}
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t, unsigned) {
  std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
  yskn_mock_cuda::resource_locked(stream, yskn_mock_cuda::Kind::stream);
  return cudaSuccess;
}
cudaError_t cudaEventCreate(cudaEvent_t* event) {
  return yskn_mock_cuda::create(event, yskn_mock_cuda::Kind::event);
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned) {
  return yskn_mock_cuda::create(event, yskn_mock_cuda::Kind::event);
}
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
  if (ms) *ms = 0.0f;
  return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t) {
  std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
  yskn_mock_cuda::resource_locked(event, yskn_mock_cuda::Kind::event);
  return cudaSuccess;
}
cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t, unsigned) {
  std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
  yskn_mock_cuda::resource_locked(event, yskn_mock_cuda::Kind::event);
  return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
  yskn_mock_cuda::resource_locked(event, yskn_mock_cuda::Kind::event);
  return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event) {
  return yskn_mock_cuda::destroy(event, yskn_mock_cuda::Kind::event);
}
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode) {
  std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
  auto& entry = yskn_mock_cuda::resource_locked(stream, yskn_mock_cuda::Kind::stream);
  yskn_mock_cuda::require(!entry.capturing, "previous capture was left active");
  if (yskn_mock_cuda::fault == yskn_mock_cuda::Fault::begin) {
    yskn_mock_cuda::fault = yskn_mock_cuda::Fault::none;
    return cudaErrorUnknown;
  }
  entry.capturing = true;
  return cudaSuccess;
}
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) {
  {
    std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
    yskn_mock_cuda::require(
        std::exchange(yskn_mock_cuda::resource_locked(stream, yskn_mock_cuda::Kind::stream).capturing, false),
        "ended an inactive capture");
    if (yskn_mock_cuda::fault == yskn_mock_cuda::Fault::end) {
      yskn_mock_cuda::fault = yskn_mock_cuda::Fault::none;
      if (graph) *graph = nullptr;
      return cudaErrorStreamCaptureInvalidated;
    }
  }
  return yskn_mock_cuda::create(graph, yskn_mock_cuda::Kind::graph);
}
cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* status) {
  std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
  if (status) {
    *status = yskn_mock_cuda::resource_locked(stream, yskn_mock_cuda::Kind::stream).capturing
                  ? cudaStreamCaptureStatusActive
                  : cudaStreamCaptureStatusNone;
  }
  return cudaSuccess;
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long) {
  {
    std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
    yskn_mock_cuda::resource_locked(graph, yskn_mock_cuda::Kind::graph);
    if (yskn_mock_cuda::fault == yskn_mock_cuda::Fault::instantiate) {
      yskn_mock_cuda::fault = yskn_mock_cuda::Fault::none;
      if (exec) *exec = nullptr;
      return cudaErrorMemoryAllocation;
    }
  }
  return yskn_mock_cuda::create(exec, yskn_mock_cuda::Kind::exec);
}
cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
  return yskn_mock_cuda::destroy(graph, yskn_mock_cuda::Kind::graph);
}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) {
  return yskn_mock_cuda::destroy(exec, yskn_mock_cuda::Kind::exec);
}
cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(yskn_mock_cuda::mu);
  yskn_mock_cuda::resource_locked(exec, yskn_mock_cuda::Kind::exec);
  yskn_mock_cuda::resource_locked(stream, yskn_mock_cuda::Kind::stream).drained = false;
  ++yskn_mock_cuda::graph_launches;
  return cudaSuccess;
}
cudaError_t cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) {
  return cudaSuccess;
}
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**) {
  return cudaSuccess;
}
unsigned __cudaPushCallConfiguration(dim3, dim3, size_t, cudaStream_t stream) {
  yskn_mock_cuda::launch_stream = stream;
  return 0;
}
cudaError_t __cudaPopCallConfiguration(dim3*, dim3*, size_t* shared, void* stream) {
  if (shared) *shared = 0;
  if (stream) *static_cast<cudaStream_t*>(stream) = yskn_mock_cuda::launch_stream;
  return cudaSuccess;
}
cudaError_t __cudaGetKernel(cudaKernel_t*, const void*) { return cudaSuccess; }
cudaError_t __cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t) {
  return cudaSuccess;
}
void** __cudaRegisterFatBinary(void*) { return nullptr; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterFunction(
    void**, const char*, char*, const char*, int, uint3*, uint3*, dim3*, dim3*, int*) {}
void __cudaRegisterVar(void**, char*, char*, const char*, int, size_t, int, int) {}
}  // extern "C"
