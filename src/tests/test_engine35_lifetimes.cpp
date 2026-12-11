// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include "yskn_abi.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>

extern "C" int yskn_load_bdraft(yskn_engine*, const char*);
extern "C" int yskn_bdraft_step(yskn_engine*, int, int, int, int);
extern "C" int yskn_prefill_rows_k20(yskn_engine*, const int32_t*, int, int32_t*, int32_t*, int32_t*, float*);

namespace {
enum class Kind { stream, event, graph, exec, pinned, device };
struct Resource {
  Kind kind;
  int device;
  bool drained = false;
  bool capturing = false;
};
enum class Fault { none, begin, end, instantiate };
std::map<void*, Resource> live;
int device = 0;
int acquisition = 0;
int fail_acquisition = 0;
int graph_launches = 0;
bool draining = false;
Fault fault = Fault::none;
cudaStream_t launch_stream = nullptr;

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s (CUDA device %d, acquisition %d, engine error: %s)\n",
                 message, device, acquisition, yskn_last_error());
    std::abort();
  }
}

Resource& resource(void* handle, Kind kind) {
  const auto it = live.find(handle);
  require(it != live.end() && it->second.kind == kind, "unknown or already destroyed handle");
  require(it->second.device == device, "CUDA call on the wrong owning device");
  return it->second;
}

void watch_teardown() {
  draining = true;
  for (auto& [handle, entry] : live)
    if (entry.kind == Kind::stream) entry.drained = false;
}

void require_drained() {
  if (!draining) return;
  for (const auto& [handle, entry] : live)
    if (entry.kind == Kind::stream)
      require(entry.drained && !entry.capturing, "resource released before all ranks drained");
}

template<class T>
cudaError_t create(T** handle, Kind kind, size_t bytes = 1) {
  // CUDA allocation failure leaves no handle for the caller to own.
  if ((kind == Kind::stream || kind == Kind::event || kind == Kind::pinned) &&
      ++acquisition == fail_acquisition) {
    watch_teardown();
    return cudaErrorMemoryAllocation;
  }
  *handle = static_cast<T*>(std::malloc(std::max<size_t>(bytes, 1)));
  require(*handle != nullptr, "host shim allocation failed");
  live.emplace(*handle, Resource{kind, device});
  return cudaSuccess;
}

cudaError_t destroy(void* handle, Kind kind) {
  if (kind == Kind::pinned || kind == Kind::device || kind == Kind::exec) require_drained();
  auto& entry = resource(handle, kind);
  if (kind == Kind::stream)
    require(entry.drained && !entry.capturing, "stream destroyed before draining");
  live.erase(handle);
  std::free(handle);
  return cudaSuccess;
}

int live_count(Kind kind) {
  return std::count_if(live.begin(), live.end(), [=](const auto& item) { return item.second.kind == kind; });
}

void reset(int fail_at = 0) {
  require(live.empty(), "CUDA handles or allocations leaked");
  acquisition = graph_launches = 0;
  fail_acquisition = fail_at;
  draining = false;
  fault = Fault::none;
}

using nlohmann::json;
struct Container {
  static constexpr int payload = 16384;
  json model = {{"arch", "qwen3_5"}, {"layers", 0}, {"hidden", 5120}, {"ffn", 512},
                {"heads", 24}, {"kv_heads", 4}, {"head_dim", 256}, {"vocab", 128},
                {"eps", 1e-6}, {"rope_theta", 10000.0}, {"layer_types", json::array()}};
  json tensors = json::array();
  json vectors = json::array();

  void tensor(const std::string& name, int rows) {
    tensors.push_back({{"name", name}, {"role", "head"}, {"rows", rows}, {"cols", 512},
                       {"bits", 4}, {"lut_off", payload}, {"scale_off", payload},
                       {"stream_off", payload}, {"stream_bytes", rows * 128}});
  }

  void vector(const std::string& name, int n) {
    vectors.push_back({{"name", name}, {"dtype", "bf16"}, {"off", payload}, {"n", n}});
  }

  void write(const char* path) {
    const std::string metadata = json{{"model", model}, {"tensors", tensors}, {"vectors", vectors}}.dump();
    require(metadata.size() + 32 <= payload, "test container header exceeds payload offset");
    std::array<char, payload> header{};
    const uint32_t version = 1;
    const uint64_t length = metadata.size();
    std::memcpy(header.data(), "YSKN", 4);
    std::memcpy(header.data() + 4, &version, 4);
    std::memcpy(header.data() + 8, &length, 8);
    std::memcpy(header.data() + 32, metadata.data(), metadata.size());
    std::ofstream out(path, std::ios::binary);
    out.write(header.data(), header.size());
    // The host loader reads the LUT and scales. Kernel inputs share a zero-filled payload.
    std::array<uint16_t, 8192> lut;
    lut.fill(0x3c00);
    out.write(reinterpret_cast<const char*>(lut.data()), sizeof(lut));
    out.seekp(payload + 2 * 256 * 5120 - 1);
    out.put(0);
    require(out.good(), "could not write test container");
  }
};

void write_containers() {
  Container model;
  model.tensor("lm_head", 128);
  model.vector("norm", 5120);
  model.vector("embed_tokens", 128 * 5120);
  model.write("model.yskn");
  model.model["hidden"] = 256;
  model.write("wrong-shape.yskn");

  Container draft;
  draft.model["arch"] = "bdraft2";
  draft.tensor("bdraft2.fc", 64);
  draft.vector("bdraft2.hidden_norm", 5120);
  draft.vector("bdraft2.norm", 5120);
  draft.vector("bdraft2.sel.hp", 256 * 5120);
  draft.vector("bdraft2.sel.pred", 128 * 256);
  draft.vector("bdraft2.sel.succ", 128 * 256);
  for (int i = 0; i < 5; ++i) {
    const std::string prefix = "bdraft2.layers." + std::to_string(i) + ".";
    for (const char* name : {"q", "k", "v", "o", "gate", "up", "down", "akp", "mkp"})
      draft.tensor(prefix + name, 64);
    for (const char* name : {"ln1", "ln2"}) draft.vector(prefix + name, 5120);
    for (const char* name : {"q_norm", "k_norm"}) draft.vector(prefix + name, 128);
    for (const char* name : {"abase", "mbase"}) draft.vector(prefix + name, 4 * 5120);
  }
  draft.write("draft.yskn");
}

yskn_engine* open(const char* path, bool tp) {
  const int32_t devices[] = {0, 1};
  return tp ? yskn_open_tp(path, 64, devices, 2, 0) : yskn_open(path, 64, 0, 0);
}

void test_open(bool tp) {
  reset();
  require(open("wrong-shape.yskn", tp) == nullptr, "wrong-shape open succeeded");
  require(std::strstr(yskn_last_error(), "27B shapes"), "wrong-shape error was lost");
  reset();

  auto* engine = open("model.yskn", tp);
  require(engine, "valid mock model did not open");
  require(live_count(Kind::stream) == (tp ? 10 : 3), "expected Engine35 streams were not acquired");
  const int count = acquisition;
  watch_teardown();
  yskn_close(engine);
  require(device == 0, "close left the peer device selected");

  for (int i = 1; i <= count; ++i) {
    reset(i);
    require(open("model.yskn", tp) == nullptr, "injected acquisition failure did not fail open");
    require(acquisition == i, "open continued acquiring after failure");
    require(device == 0, "failed open left the peer device selected");
  }
  reset();
  std::printf("TP=%d: wrong shape, %d failed acquisitions, and normal close passed\n", tp ? 2 : 1, count);
}

void test_graphs() {
  auto* engine = open("model.yskn", false);
  require(engine && yskn_load_bdraft(engine, "draft.yskn") == 0, "could not load mock B-draft");
  for (auto failure : {Fault::begin, Fault::end, Fault::instantiate}) {
    fault = failure;
    require(yskn_bdraft_step(engine, 1, 0, 0, 1) == -1, "injected graph failure did not propagate");
    require(live_count(Kind::graph) == 0 && live_count(Kind::exec) == 0, "failed graph was retained");
    require(graph_launches == 0, "failed graph was launched");
  }

  require(yskn_bdraft_step(engine, 1, 0, 0, 1) == 0, "capture could not be retried");
  require(yskn_bdraft_step(engine, 1, 0, 0, 1) == 0, "cache could not be reused");
  require(live_count(Kind::exec) == 1 && graph_launches == 2, "B-draft cache did not reuse executable");
  const int32_t layer = 0;
  require(yskn_set_capture(engine, &layer, 1) == 0, "could not invalidate captured passes");
  require(live_count(Kind::exec) == 0, "graph invalidation retained B-draft executable");
  require(yskn_set_opt(engine, 10, 1000) == 0, "could not enable sampling");
  const int allocations = live_count(Kind::device);
  int32_t first = 0;
  require(yskn_prefill_rows_k20(engine, nullptr, 0, &first, nullptr, nullptr, nullptr) == -1 &&
          std::strstr(yskn_last_error(), "context overflow"), "top-20 scratch path was not reached");
  require(live_count(Kind::device) == allocations + 2, "top-20 scratch was not acquired");
  require(yskn_bdraft_step(engine, 1, 0, 0, 1) == 0, "could not repopulate B-draft cache");
  watch_teardown();
  yskn_close(engine);
  reset();

  engine = open("model.yskn", true);
  require(engine && yskn_load_bdraft(engine, "draft.yskn") == 0, "could not load TP mock B-draft");
  // A sharded head without a drafter sub-head throws inside the capture body.
  require(yskn_bdraft_step(engine, 0, 0, 1, 1) == -1, "B-draft capture body should have thrown");
  require(std::strstr(yskn_last_error(), "sharded lm_head"), "capture body error was lost");
  require(live_count(Kind::graph) == 0, "aborted capture retained its temporary graph");
  require(yskn_bdraft_step(engine, 1, 0, 0, 1) == 0, "capture remained active after body exception");
  watch_teardown();
  yskn_close(engine);
  reset();
}
}  // namespace

// Supply the Runtime API to the engine objects linked without libcudart.
// Kernels are discarded. Pinned pointers still refer to writable host memory.
extern "C" {
cudaError_t cudaGetDevice(int* current) { *current = device; return cudaSuccess; }
cudaError_t cudaGetDeviceCount(int* count) { *count = 2; return cudaSuccess; }
cudaError_t cudaSetDevice(int next) { device = next; return cudaSuccess; }
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* props, int) {
  *props = {};
  props->major = 12;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr key, int) {
  *value = key == cudaDevAttrMultiProcessorCount || (key == cudaDevAttrCanMapHostMemory && !fail_acquisition);
  return cudaSuccess;
}
cudaError_t cudaDeviceCanAccessPeer(int* access, int, int) { *access = 0; return cudaSuccess; }
cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaSuccess; }
cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
cudaError_t cudaDeviceGetStreamPriorityRange(int* low, int* high) { *low = *high = 0; return cudaSuccess; }
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void*) {
  *attr = {};
  attr->binaryVersion = attr->ptxVersion = 120;
  return cudaSuccess;
}
cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* blocks, const void*, int, size_t, unsigned) {
  *blocks = 1;
  return cudaSuccess;
}
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
const char* cudaGetErrorName(cudaError_t) { return "injected CUDA error"; }
const char* cudaGetErrorString(cudaError_t) { return "injected CUDA error"; }
cudaError_t cudaMemGetInfo(size_t* free, size_t* total) { *free = *total = 0; return cudaSuccess; }
cudaError_t cudaMalloc(void** ptr, size_t) { return create(ptr, Kind::device); }
cudaError_t cudaMallocHost(void** ptr, size_t bytes) { return create(ptr, Kind::pinned, bytes); }
cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned int) { return create(ptr, Kind::pinned, bytes); }
cudaError_t cudaHostGetDevicePointer(void** device_ptr, void* host_ptr, unsigned int) {
  const auto it = live.find(host_ptr);
  require(it != live.end() && it->second.kind == Kind::pinned, "mapped pointer lost its pinned backing");
  *device_ptr = host_ptr;
  return cudaSuccess;
}
cudaError_t cudaFree(void* ptr) { return ptr ? destroy(ptr, Kind::device) : cudaSuccess; }
cudaError_t cudaFreeHost(void* ptr) { return destroy(ptr, Kind::pinned); }
cudaError_t cudaMemset(void*, int, size_t) { return cudaSuccess; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
  return cudaSuccess;
}
cudaError_t cudaMemcpyPeerAsync(void*, int, const void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpyToSymbolAsync(const void*, const void*, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
  return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned) { return create(stream, Kind::stream); }
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned, int) { return create(stream, Kind::stream); }
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  auto& entry = resource(stream, Kind::stream);
  require(!entry.capturing, "attempted synchronization during capture");
  entry.drained = true;
  return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) { return destroy(stream, Kind::stream); }
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t, unsigned) {
  resource(stream, Kind::stream);
  return cudaSuccess;
}
cudaError_t cudaEventCreate(cudaEvent_t* event) { return create(event, Kind::event); }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned) { return create(event, Kind::event); }
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0; return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t) { resource(event, Kind::event); return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t event) { resource(event, Kind::event); return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t event) { return destroy(event, Kind::event); }
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode) {
  auto& entry = resource(stream, Kind::stream);
  require(!entry.capturing, "previous capture was left active");
  if (fault == Fault::begin) { fault = Fault::none; return cudaErrorUnknown; }
  entry.capturing = true;
  return cudaSuccess;
}
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) {
  require(std::exchange(resource(stream, Kind::stream).capturing, false), "ended an inactive capture");
  if (fault == Fault::end) { fault = Fault::none; return cudaErrorStreamCaptureInvalidated; }
  return create(graph, Kind::graph);
}
cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* status) {
  *status = resource(stream, Kind::stream).capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long) {
  resource(graph, Kind::graph);
  if (fault == Fault::instantiate) { fault = Fault::none; return cudaErrorMemoryAllocation; }
  return create(exec, Kind::exec);
}
cudaError_t cudaGraphDestroy(cudaGraph_t graph) { return destroy(graph, Kind::graph); }
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) { return destroy(exec, Kind::exec); }
cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
  resource(exec, Kind::exec);
  resource(stream, Kind::stream).drained = false;
  ++graph_launches;
  return cudaSuccess;
}
cudaError_t cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**) { return cudaSuccess; }
unsigned __cudaPushCallConfiguration(dim3, dim3, size_t, cudaStream_t stream) {
  launch_stream = stream;
  return 0;
}
cudaError_t __cudaPopCallConfiguration(dim3*, dim3*, size_t* shared, void* stream) {
  *shared = 0;
  *static_cast<cudaStream_t*>(stream) = launch_stream;
  return cudaSuccess;
}
cudaError_t __cudaGetKernel(cudaKernel_t*, const void*) { return cudaSuccess; }
cudaError_t __cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t) { return cudaSuccess; }
void** __cudaRegisterFatBinary(void*) { return nullptr; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterFunction(void**, const char*, char*, const char*, int, uint3*, uint3*, dim3*, dim3*, int*) {}
void __cudaRegisterVar(void**, char*, char*, const char*, int, size_t, int, int) {}
}  // extern "C"

int main() {
  setenv("YSKN_Q35_XSUM", "1", 1);
  const auto build_dir = std::filesystem::current_path();
  char fixture_dir[] = "engine35-fixtures-XXXXXX";
  require(mkdtemp(fixture_dir), "could not create fixture directory");
  std::filesystem::current_path(fixture_dir);
  write_containers();
  test_open(false);
  test_open(true);
  test_graphs();
  for (const char* path : {"model.yskn", "wrong-shape.yskn", "draft.yskn"}) std::filesystem::remove(path);
  std::filesystem::current_path(build_dir);
  std::filesystem::remove(fixture_dir);
  std::puts("Engine35 failed open, graph capture, and two-device close passed");
}
