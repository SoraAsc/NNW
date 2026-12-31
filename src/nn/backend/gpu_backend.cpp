#include "nn/backend/gpu_backend.h"

#ifndef NNW_ENABLE_WEBGPU

// Builds without WebGPU: nothing is ever available and every operation declines.
namespace nnw::backend::gpu {

bool available() { return false; }
std::string device_name() { return {}; }
bool enabled() { return false; }
void set_enabled(bool) {}
void set_blocking_allowed(bool) {}
bool worth_it(double) { return false; }

std::size_t DeviceArray::size() const { return 0; }
DeviceArray upload(const float *, std::size_t) { return {}; }
void schedule_download(const DeviceArray &, float *, std::size_t) {}
bool flush_downloads() { return false; }
bool download(const DeviceArray &, float *, std::size_t) { return false; }

DeviceArray gemm(const DeviceArray &, const DeviceArray &, const DeviceArray *, std::size_t,
                 std::size_t, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t,
                 Act) {
  return {};
}
DeviceArray column_sums(const DeviceArray &, std::size_t, std::size_t) { return {}; }
DeviceArray activation_backward(const DeviceArray &, const DeviceArray &, std::size_t, Act) {
  return {};
}
DeviceArray conv2d_forward(const DeviceArray &, const DeviceArray &, const DeviceArray &,
                           const Conv2DShape &, Act) {
  return {};
}
bool conv2d_backward(const DeviceArray &, const DeviceArray &, const DeviceArray &,
                     const Conv2DShape &, DeviceArray *, DeviceArray &, DeviceArray &) {
  return false;
}
MaxPool2DResult max_pool2d_forward(const DeviceArray &, const MaxPool2DShape &) { return {}; }
DeviceArray max_pool2d_backward(const DeviceArray &, const DeviceArray &, const MaxPool2DShape &) {
  return {};
}
LayerNormResult layer_norm_forward(const DeviceArray &, const DeviceArray &, const DeviceArray &,
                                   std::size_t, std::size_t, float) {
  return {};
}
bool layer_norm_backward(const DeviceArray &, const DeviceArray &, const DeviceArray &,
                         const DeviceArray &, std::size_t, std::size_t, DeviceArray *,
                         DeviceArray &, DeviceArray &) {
  return false;
}

LossResult loss(const DeviceArray &, const DeviceArray &, std::size_t, LossKind, float) {
  return {};
}
bool sgd_step(std::vector<TrainedArray> &, float) { return false; }
bool adamw_step(std::vector<TrainedArray> &, const AdamWSettings &) { return false; }
bool matmul(const float *, const float *, float *, std::size_t, std::size_t, std::size_t) {
  return false;
}
bool conv2d_forward(const float *, const float *, const float *, float *, const Conv2DShape &) {
  return false;
}
bool conv2d_backward(const float *, const float *, const float *, float *, float *, float *,
                     const Conv2DShape &) {
  return false;
}

} // namespace nnw::backend::gpu

#else // NNW_ENABLE_WEBGPU

#include "gpu_kernels.h"

#include <webgpu/webgpu.h>
#ifndef __EMSCRIPTEN__
#include <webgpu/wgpu.h> // wgpuDevicePoll: wgpu-native has no timed WaitAny
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace nnw::backend::gpu {
namespace {

// Work smaller than this (multiply-adds) is not worth the transfers to the GPU and back. The
// thresholds only matter when the GPU is enabled; NNW_GPU=force ignores them (used by tests).
constexpr double kMinMacsNetwork = 4e6;
constexpr double kMinMacsConv = 8e6;
constexpr double kMinMacsMatmul = 16e6;

// Largest number of workgroups WebGPU allows along one dispatch dimension.
constexpr uint32_t kMaxWorkgroupsPerDimension = 65535;

// The uniform block of every kernel. The layout must match `Params` in gpu_kernels.h.
struct KernelParams {
  uint32_t b = 0, c = 0, h = 0, w = 0;
  uint32_t f = 0, kh = 0, kw = 0, oh = 0;
  uint32_t ow = 0, sh = 0, sw = 0, ph = 0;
  uint32_t pw = 0;
  uint32_t row_stride = 0;
  uint32_t m = 0, k = 0, n = 0;
  uint32_t cy = 0, cx = 0;
  uint32_t padding = 0;
  uint32_t sam = 0, sak = 0, sbk = 0, sbn = 0;
  uint32_t act = 0, has_bias = 0;
  uint32_t spare0 = 0, spare1 = 0;
  float learning_rate = 0, beta1 = 0, beta2 = 0, epsilon = 0;
  float weight_decay = 0, inverse_bias1 = 0, inverse_bias2 = 0, spare2 = 0;
};
static_assert(sizeof(KernelParams) == 36 * sizeof(uint32_t), "KernelParams must match the shader");
static_assert(sizeof(KernelParams) % 16 == 0, "uniform blocks are 16-byte aligned");

// One kernel dispatch. `buffers` indexes into the buffer list passed to Device::dispatch and
// are bound from @binding(1) upwards (binding 0 is the uniform block built from `params`).
struct Launch {
  const char *name;
  const char *source;
  KernelParams params;
  std::vector<int> buffers;
  uint32_t groups_x;
  uint32_t groups_y;
  uint32_t groups_z = 1;
};

// Result slot filled by a WebGPU completion callback.
template <class T> struct Slot {
  T value{};
  bool done = false;
  WGPUFuture future{};
};

// In the browser completion callbacks fire inside wgpuInstanceWaitAny (which suspends the
// module); wgpu-native fires them as soon as the work finishes.
#ifdef __EMSCRIPTEN__
constexpr WGPUCallbackMode kCallbackMode = WGPUCallbackMode_WaitAnyOnly;
#else
constexpr WGPUCallbackMode kCallbackMode = WGPUCallbackMode_AllowSpontaneous;
#endif

// See set_blocking_allowed().
#ifdef __EMSCRIPTEN__
bool g_blocking_allowed = false;
#else
bool g_blocking_allowed = true;
#endif

// ---- The WebGPU device ---------------------------------------------------------------------

// Owns the adapter/device connection, the compiled kernels and a pool of GPU buffers. It is
// created lazily and never destroyed: arrays held by layers can outlive static destruction.
class Device {
public:
  static Device &get() {
    static Device *device = new Device;
    return *device;
  }

  // The user's switch (NNW_GPU=1 turns it on at startup, set_enabled() at any time).
  bool enabled = false;
  // NNW_GPU=force: skip the minimum-work thresholds.
  bool force = false;

  // True once a GPU device exists. The first call connects to the GPU, so callers should check
  // `enabled` first and never pay for initialisation when the GPU is off.
  bool ready() {
    initialise_once();
    return device_ != nullptr;
  }

  const std::string &name() const { return name_; }

  // ---- Buffer pool ----

  // Training reuses the same buffer sizes every step, so buffers are pooled by (size, usage).
  WGPUBuffer acquire(size_t bytes, WGPUBufferUsage usage) {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    auto &free_buffers = pool_[{bytes, static_cast<uint64_t>(usage)}];
    if (!free_buffers.empty()) {
      WGPUBuffer buffer = free_buffers.back();
      free_buffers.pop_back();
      return buffer;
    }
    WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
    descriptor.size = bytes;
    descriptor.usage = usage;
    return wgpuDeviceCreateBuffer(device_, &descriptor);
  }

  void release(WGPUBuffer buffer) {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    const size_t bytes = wgpuBufferGetSize(buffer);
    const uint64_t usage = wgpuBufferGetUsage(buffer);
    pool_[{bytes, usage}].push_back(buffer);
  }

  static constexpr WGPUBufferUsage kStorageUsage =
      WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;

  // WebGPU wants buffer sizes in multiples of 4; we use 16 so every binding is aligned.
  static size_t padded(size_t bytes) { return std::max<size_t>(16, (bytes + 15) / 16 * 16); }

  // ---- Uploading and running kernels ----

  void write(WGPUBuffer buffer, const void *data, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    wgpuQueueWriteBuffer(queue_, buffer, 0, data, (bytes + 3) / 4 * 4);
  }

  // Encodes the launches into one compute pass and submits it without waiting: the queue keeps
  // submissions in order, so later work sees these results. Uniform buffers and bind groups can
  // be released right away because the command buffer keeps them alive.
  bool dispatch(const std::vector<Launch> &launches, const std::vector<WGPUBuffer> &buffers,
                const std::vector<size_t> &byte_sizes) {
    std::lock_guard<std::mutex> lock(mutex_);
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device_, nullptr);
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);

    std::vector<WGPUBuffer> uniforms;
    std::vector<WGPUBindGroup> bind_groups;
    std::vector<WGPUBindGroupLayout> layouts;
    for (const Launch &launch : launches) {
      WGPUComputePipeline pipeline = pipeline_for(launch.name, launch.source);
      WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
      layouts.push_back(layout);

      WGPUBuffer uniform =
          acquire(sizeof(KernelParams), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
      uniforms.push_back(uniform);
      wgpuQueueWriteBuffer(queue_, uniform, 0, &launch.params, sizeof(KernelParams));

      std::vector<WGPUBindGroupEntry> entries;
      entries.push_back(bind_entry(0, uniform, sizeof(KernelParams)));
      uint32_t binding = 1;
      for (int index : launch.buffers)
        entries.push_back(bind_entry(binding++, buffers[index], padded(byte_sizes[index])));

      WGPUBindGroupDescriptor descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
      descriptor.layout = layout;
      descriptor.entryCount = entries.size();
      descriptor.entries = entries.data();
      WGPUBindGroup bind_group = wgpuDeviceCreateBindGroup(device_, &descriptor);
      bind_groups.push_back(bind_group);

      wgpuComputePassEncoderSetPipeline(pass, pipeline);
      wgpuComputePassEncoderSetBindGroup(pass, 0, bind_group, 0, nullptr);
      wgpuComputePassEncoderDispatchWorkgroups(pass, launch.groups_x, launch.groups_y,
                                               launch.groups_z);
    }
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);

    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(queue_, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);

    for (WGPUBindGroup bind_group : bind_groups) wgpuBindGroupRelease(bind_group);
    for (WGPUBindGroupLayout layout : layouts) wgpuBindGroupLayoutRelease(layout);
    for (WGPUBuffer uniform : uniforms) release(uniform);
    return true;
  }

  // ---- Reading results back ----

  struct PendingDownload {
    std::shared_ptr<DeviceArray::Impl> keep_alive; // keeps `buffer` out of the pool
    WGPUBuffer buffer;
    float *destination;
    size_t bytes;
  };

  // Downloads queued by schedule_download(), performed together by flush().
  std::vector<PendingDownload> pending_downloads;

  // Copies every queued buffer into mappable staging buffers with one submission, waits for all
  // of them and copies the data to the host destinations.
  bool flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_downloads.empty()) return true;

    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device_, nullptr);
    std::vector<WGPUBuffer> staging;
    for (const PendingDownload &download : pending_downloads) {
      const size_t bytes = padded(download.bytes);
      WGPUBuffer buffer = acquire(bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
      staging.push_back(buffer);
      wgpuCommandEncoderCopyBufferToBuffer(encoder, download.buffer, 0, buffer, 0, bytes);
    }
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(queue_, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);

    std::vector<Slot<WGPUMapAsyncStatus>> mapped(pending_downloads.size());
    for (size_t i = 0; i < pending_downloads.size(); ++i)
      map_for_read(staging[i], padded(pending_downloads[i].bytes), mapped[i]);
    for (size_t i = 0; i < pending_downloads.size(); ++i) wait(mapped[i].future);

    bool success = true;
    for (size_t i = 0; i < pending_downloads.size(); ++i) {
      if (!mapped[i].done || mapped[i].value != WGPUMapAsyncStatus_Success) {
        success = false;
        continue;
      }
      const size_t bytes = padded(pending_downloads[i].bytes);
      const void *data = wgpuBufferGetConstMappedRange(staging[i], 0, bytes);
      std::memcpy(pending_downloads[i].destination, data, pending_downloads[i].bytes);
      wgpuBufferUnmap(staging[i]);
    }
    for (WGPUBuffer buffer : staging) release(buffer);
    pending_downloads.clear();
    return success;
  }

private:
  Device() {
    const char *setting = std::getenv("NNW_GPU");
    const std::string value = setting ? setting : "";
    enabled = value == "1" || value == "force";
    force = value == "force";
  }

  static WGPUBindGroupEntry bind_entry(uint32_t binding, WGPUBuffer buffer, size_t bytes) {
    WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
    entry.binding = binding;
    entry.buffer = buffer;
    entry.size = bytes;
    return entry;
  }

  // Connects to the GPU on first use. Requesting an adapter and a device waits for the browser
  // or driver, which is only possible where blocking is allowed; until then the GPU simply
  // reports itself as unavailable and a later call tries again.
  void initialise_once() {
    if (initialised_ || !g_blocking_allowed) return;
    initialised_ = true;
    connect();
  }

  void connect() {
#ifdef __EMSCRIPTEN__
    // Waiting with a timeout (and so suspending) must be requested when the instance is created.
    WGPUInstanceFeatureName features[] = {WGPUInstanceFeatureName_TimedWaitAny};
    WGPUInstanceDescriptor instance_descriptor = WGPU_INSTANCE_DESCRIPTOR_INIT;
    instance_descriptor.requiredFeatureCount = 1;
    instance_descriptor.requiredFeatures = features;
    instance_ = wgpuCreateInstance(&instance_descriptor);
#else
    // Restrict wgpu-native to primary backends (Vulkan, Metal, DX12). Probing the secondary
    // GL/EGL backend can panic inside wgpu-hal when another library (e.g. libretro/OpenCV)
    // already holds an EGL/GL context in the same process.
    WGPUInstanceExtras extras{};
    extras.chain.sType = static_cast<WGPUSType>(WGPUSType_InstanceExtras);
    extras.backends = WGPUInstanceBackend_Primary;
    WGPUInstanceDescriptor instance_descriptor = WGPU_INSTANCE_DESCRIPTOR_INIT;
    instance_descriptor.nextInChain = &extras.chain;
    instance_ = wgpuCreateInstance(&instance_descriptor);
#endif
    if (!instance_) return;

    WGPUAdapter adapter = request_adapter();
    if (!adapter) return;
    if (!describe_adapter(adapter)) return;

    WGPULimits limits = WGPU_LIMITS_INIT;
    wgpuAdapterGetLimits(adapter, &limits);
    WGPUDeviceDescriptor descriptor = WGPU_DEVICE_DESCRIPTOR_INIT;
    descriptor.requiredLimits = &limits;

    Slot<WGPUDevice> device;
    WGPURequestDeviceCallbackInfo callback = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    callback.mode = kCallbackMode;
    callback.callback = [](WGPURequestDeviceStatus status, WGPUDevice result, WGPUStringView,
                           void *slot_pointer, void *) {
      auto *slot = static_cast<Slot<WGPUDevice> *>(slot_pointer);
      slot->value = status == WGPURequestDeviceStatus_Success ? result : nullptr;
      slot->done = true;
    };
    callback.userdata1 = &device;
    wait(wgpuAdapterRequestDevice(adapter, &descriptor, callback));
    if (!device.done || !device.value) return;

    device_ = device.value;
    queue_ = wgpuDeviceGetQueue(device_);
  }

  WGPUAdapter request_adapter() {
    Slot<WGPUAdapter> adapter;
    WGPURequestAdapterCallbackInfo callback = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    callback.mode = kCallbackMode;
    callback.callback = [](WGPURequestAdapterStatus status, WGPUAdapter result, WGPUStringView,
                           void *slot_pointer, void *) {
      auto *slot = static_cast<Slot<WGPUAdapter> *>(slot_pointer);
      slot->value = status == WGPURequestAdapterStatus_Success ? result : nullptr;
      slot->done = true;
    };
    callback.userdata1 = &adapter;

    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.powerPreference = WGPUPowerPreference_HighPerformance;
    wait(wgpuInstanceRequestAdapter(instance_, &options, callback));
    return adapter.done ? adapter.value : nullptr;
  }

  // Records the adapter's name. Returns false for software adapters (llvmpipe and the like),
  // which are slower than the CPU kernels and must not be used.
  bool describe_adapter(WGPUAdapter adapter) {
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    wgpuAdapterGetInfo(adapter, &info);
    name_.assign(info.device.data ? info.device.data : "", info.device.length);
    if (name_.empty()) {
      // Browsers may hide the device name; fall back to the vendor and architecture.
      name_.assign(info.vendor.data ? info.vendor.data : "", info.vendor.length);
      if (info.architecture.data && info.architecture.length) {
        if (!name_.empty()) name_ += ' ';
        name_.append(info.architecture.data, info.architecture.length);
      }
    }
    const bool software = info.adapterType == WGPUAdapterType_CPU;
    wgpuAdapterInfoFreeMembers(info);
    if (software) name_.clear();
    return !software;
  }

  // Blocks until `future` completes.
  bool wait(WGPUFuture future) {
    if (!instance_) return false;
#ifdef __EMSCRIPTEN__
    // Suspends the WebAssembly stack (JSPI) while the browser finishes the operation.
    WGPUFutureWaitInfo info = WGPU_FUTURE_WAIT_INFO_INIT;
    info.future = future;
    return wgpuInstanceWaitAny(instance_, 1, &info, UINT64_MAX) == WGPUWaitStatus_Success;
#else
    (void)future;
    if (device_) {
      wgpuDevicePoll(device_, true, nullptr);
    } else {
      wgpuInstanceProcessEvents(instance_);
    }
    return true;
#endif
  }

  static void map_for_read(WGPUBuffer buffer, size_t bytes, Slot<WGPUMapAsyncStatus> &slot) {
    WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    callback.mode = kCallbackMode;
    callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *slot_pointer, void *) {
      auto *result = static_cast<Slot<WGPUMapAsyncStatus> *>(slot_pointer);
      result->value = status;
      result->done = true;
    };
    callback.userdata1 = &slot;
    slot.future = wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0, bytes, callback);
  }

  // Compiles each kernel once. All kernels share the declarations in kCommon.
  WGPUComputePipeline pipeline_for(const char *name, const char *source) {
    auto cached = pipelines_.find(name);
    if (cached != pipelines_.end()) return cached->second;

    const std::string code = std::string(kCommon) + source;
    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = {code.data(), code.size()};
    WGPUShaderModuleDescriptor module_descriptor = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    module_descriptor.nextInChain = &wgsl.chain;
#ifdef __EMSCRIPTEN__
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(device_, &module_descriptor);
#else
    // Every loop in gpu_kernels.h has a fixed bound, so skip the iteration counter wgpu adds to
    // each loop: it stops the driver from unrolling the inner products. Bounds checks stay on.
    WGPUShaderModule module = wgpuDeviceCreateShaderModuleTrusted(
        device_, &module_descriptor, WGPUShaderRuntimeChecks_BoundsChecks);
#endif

    WGPUComputePipelineDescriptor descriptor = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    descriptor.compute.module = module;
    descriptor.compute.entryPoint = {"main", 4};
    WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(device_, &descriptor);
    wgpuShaderModuleRelease(module);

    pipelines_[name] = pipeline;
    return pipeline;
  }

  bool initialised_ = false;
  WGPUInstance instance_ = nullptr;
  WGPUDevice device_ = nullptr;
  WGPUQueue queue_ = nullptr;
  std::string name_;

  std::mutex mutex_;      // serialises encoding, submission and readback
  std::mutex pool_mutex_; // the pool is also used while mutex_ is held
  std::map<std::string, WGPUComputePipeline> pipelines_;
  std::map<std::pair<size_t, uint64_t>, std::vector<WGPUBuffer>> pool_;
};

// ---- Helpers ------------------------------------------------------------------------------

// The GPU may be used right now for work of this size.
bool usable(double macs, double minimum_macs) {
  Device &device = Device::get();
  if (!device.enabled || !g_blocking_allowed || !device.ready()) return false;
  return device.force || macs >= minimum_macs;
}

// The GPU may be used right now, regardless of the amount of work.
bool usable() {
  Device &device = Device::get();
  return device.enabled && g_blocking_allowed && device.ready();
}

// Dispatch dimensions for `workgroups` workgroups of `threads` threads each, spread over two
// dimensions when one is not enough. `row_width` is the number of threads in one row.
struct Grid {
  uint32_t x;
  uint32_t y;
  uint32_t row_width;
};

Grid grid_for(size_t workgroups, size_t threads) {
  workgroups = std::max<size_t>(1, workgroups);
  const uint32_t x =
      static_cast<uint32_t>(std::min<size_t>(workgroups, kMaxWorkgroupsPerDimension));
  const uint32_t y = static_cast<uint32_t>((workgroups + x - 1) / x);
  return {x, y, static_cast<uint32_t>(x * threads)};
}

// Number of 32-wide blocks needed to cover `items`.
uint32_t blocks_for(size_t items) { return static_cast<uint32_t>((items + 31) / 32); }

KernelParams conv_params(const Conv2DShape &shape) {
  KernelParams p;
  p.b = shape.batch;
  p.c = shape.channels;
  p.h = shape.height;
  p.w = shape.width;
  p.f = shape.filters;
  p.kh = shape.kernel_height;
  p.kw = shape.kernel_width;
  p.oh = shape.output_height;
  p.ow = shape.output_width;
  p.sh = shape.stride_height;
  p.sw = shape.stride_width;
  p.ph = shape.padding_height;
  p.pw = shape.padding_width;
  return p;
}

} // namespace

// ---- Status -----------------------------------------------------------------------------------

bool available() { return Device::get().ready(); }

std::string device_name() { return Device::get().ready() ? Device::get().name() : std::string(); }

bool enabled() { return Device::get().enabled && Device::get().ready(); }

void set_enabled(bool on) { Device::get().enabled = on; }

void set_blocking_allowed(bool allowed) { g_blocking_allowed = allowed; }

bool worth_it(double macs) { return usable(macs, kMinMacsNetwork); }

// ---- Buffers on the GPU
// --------------------------------------------------------------------------

struct DeviceArray::Impl {
  WGPUBuffer buffer = nullptr;
  size_t count = 0;

  ~Impl() {
    if (buffer) Device::get().release(buffer);
  }
};

std::size_t DeviceArray::size() const { return impl_ ? impl_->count : 0; }

namespace {

DeviceArray make_array(size_t count) {
  auto impl = std::make_shared<DeviceArray::Impl>();
  impl->buffer =
      Device::get().acquire(Device::padded(count * sizeof(float)), Device::kStorageUsage);
  impl->count = count;
  DeviceArray array;
  array.impl_ = std::move(impl);
  return array;
}

// A one-float placeholder for kernels whose bias binding is unused.
DeviceArray placeholder_array() {
  static thread_local DeviceArray placeholder;
  if (!placeholder.valid()) placeholder = make_array(4);
  return placeholder;
}

// Runs one kernel over `arrays`, which are bound in order after the uniform block.
bool launch(const char *name, const char *source, const KernelParams &params,
            const std::vector<const DeviceArray *> &arrays, uint32_t groups_x, uint32_t groups_y,
            uint32_t groups_z = 1) {
  std::vector<WGPUBuffer> buffers;
  std::vector<size_t> byte_sizes;
  std::vector<int> indices;
  for (const DeviceArray *array : arrays) {
    if (!array || !array->valid()) return false;
    indices.push_back(static_cast<int>(buffers.size()));
    buffers.push_back(array->impl_->buffer);
    byte_sizes.push_back(array->impl_->count * sizeof(float));
  }
  return Device::get().dispatch({{name, source, params, indices, groups_x, groups_y, groups_z}},
                                buffers, byte_sizes);
}

} // namespace

DeviceArray upload(const float *data, std::size_t count) {
  if (!usable() || count == 0) return {};
  DeviceArray array = make_array(count);
  Device::get().write(array.impl_->buffer, data, count * sizeof(float));
  return array;
}

void schedule_download(const DeviceArray &array, float *destination, std::size_t count) {
  if (!array.valid()) return;
  Device::get().pending_downloads.push_back(
      {array.impl_, array.impl_->buffer, destination, count * sizeof(float)});
}

bool flush_downloads() {
  if (!g_blocking_allowed) {
    // Never keep destinations we cannot fill.
    Device::get().pending_downloads.clear();
    return false;
  }
  return Device::get().flush();
}

bool download(const DeviceArray &array, float *destination, std::size_t count) {
  if (!array.valid() || !g_blocking_allowed) return false;
  schedule_download(array, destination, count);
  return flush_downloads();
}

// ---- Operations on GPU buffers
// --------------------------------------------------------------------

DeviceArray gemm(const DeviceArray &a, const DeviceArray &b, const DeviceArray *bias, std::size_t m,
                 std::size_t n, std::size_t k, std::size_t sam, std::size_t sak, std::size_t sbk,
                 std::size_t sbn, Act act) {
  if (!usable() || blocks_for(m) > kMaxWorkgroupsPerDimension) return {};
  KernelParams p;
  p.m = m;
  p.n = n;
  p.k = k;
  p.sam = sam;
  p.sak = sak;
  p.sbk = sbk;
  p.sbn = sbn;
  p.act = static_cast<uint32_t>(act);
  p.has_bias = bias ? 1 : 0;

  const DeviceArray no_bias = bias ? DeviceArray() : placeholder_array();
  DeviceArray c = make_array(m * n);
  if (!launch("gemm", kGemm, p, {&a, &b, bias ? bias : &no_bias, &c}, blocks_for(n), blocks_for(m)))
    return {};
  return c;
}

DeviceArray column_sums(const DeviceArray &values, std::size_t rows, std::size_t cols) {
  if (!usable()) return {};
  KernelParams p;
  p.m = rows;
  p.n = cols;
  DeviceArray sums = make_array(cols);
  const uint32_t workgroups = static_cast<uint32_t>((cols + 63) / 64);
  if (!launch("column_sums", kColumnSums, p, {&values, &sums}, workgroups, 1)) return {};
  return sums;
}

DeviceArray activation_backward(const DeviceArray &grad, const DeviceArray &output,
                                std::size_t count, Act act) {
  if (!usable()) return {};
  const Grid grid = grid_for((count + 63) / 64, 64);
  KernelParams p;
  p.m = count;
  p.row_stride = grid.row_width;
  p.act = static_cast<uint32_t>(act);

  DeviceArray result = make_array(count);
  if (!launch("activation_backward", kActivationBackward, p, {&grad, &output, &result}, grid.x,
              grid.y))
    return {};
  return result;
}

DeviceArray conv2d_forward(const DeviceArray &input, const DeviceArray &weights,
                           const DeviceArray &bias, const Conv2DShape &shape, Act act) {
  const size_t rows = shape.batch * shape.output_height * shape.output_width;
  if (!usable() || blocks_for(rows) > kMaxWorkgroupsPerDimension) return {};
  KernelParams p = conv_params(shape);
  p.act = static_cast<uint32_t>(act);

  DeviceArray output = make_array(rows * shape.filters);
  if (!launch("conv_forward", kConvForward, p, {&input, &weights, &bias, &output},
              blocks_for(shape.filters), blocks_for(rows)))
    return {};
  return output;
}

bool conv2d_backward(const DeviceArray &input, const DeviceArray &weights,
                     const DeviceArray &grad_output, const Conv2DShape &shape,
                     DeviceArray *grad_input, DeviceArray &grad_weights, DeviceArray &grad_bias) {
  if (!usable()) return false;
  const KernelParams p = conv_params(shape);

  if (grad_input) {
    // One dispatch per parity class of the input pixels (see kConvBackwardInput).
    *grad_input = make_array(shape.batch * shape.channels * shape.height * shape.width);
    for (size_t cy = 0; cy < shape.stride_height; ++cy) {
      for (size_t cx = 0; cx < shape.stride_width; ++cx) {
        const size_t pixels_y =
            cy < shape.height ? (shape.height - cy + shape.stride_height - 1) / shape.stride_height
                              : 0;
        const size_t pixels_x =
            cx < shape.width ? (shape.width - cx + shape.stride_width - 1) / shape.stride_width : 0;
        const size_t rows = shape.batch * pixels_y * pixels_x;
        if (blocks_for(rows) > kMaxWorkgroupsPerDimension) return false;

        KernelParams class_params = p;
        class_params.cy = cy;
        class_params.cx = cx;
        const uint32_t row_blocks = std::max<uint32_t>(1, blocks_for(rows));
        if (!launch("conv_backward_input", kConvBackwardInput, class_params,
                    {&grad_output, &weights, grad_input}, blocks_for(shape.channels), row_blocks))
          return false;
      }
    }
  }

  const size_t weight_count =
      shape.filters * shape.channels * shape.kernel_height * shape.kernel_width;
  grad_weights = make_array(weight_count);
  grad_bias = make_array(shape.filters);

  // Slices keep the GPU busy when there are few weights and bound the work of one workgroup, but
  // each one needs its own copy of the weights; very large layers get fewer, longer slices.
  constexpr size_t kBlocksPerSlice = 8;
  constexpr size_t kMaxPartialCount = size_t(16) << 20; // floats, 64 MiB
  const size_t depth = shape.channels * shape.kernel_height * shape.kernel_width;
  const size_t blocks = blocks_for(shape.batch * shape.output_height * shape.output_width);
  const size_t max_slices = std::max<size_t>(
      1, std::min<size_t>(kMaxWorkgroupsPerDimension, kMaxPartialCount / weight_count));
  const size_t slices = std::min(max_slices, (blocks + kBlocksPerSlice - 1) / kBlocksPerSlice);

  KernelParams weight_params = p;
  weight_params.m = static_cast<uint32_t>(slices);
  weight_params.k = static_cast<uint32_t>((blocks + slices - 1) / slices);
  DeviceArray partial = make_array(slices * weight_count);
  if (!launch("conv_backward_weights", kConvBackwardWeights, weight_params,
              {&grad_output, &input, &partial}, blocks_for(depth), blocks_for(shape.filters),
              static_cast<uint32_t>(slices)))
    return false;

  const Grid grid = grid_for((weight_count + 63) / 64, 64);
  KernelParams sum_params;
  sum_params.m = static_cast<uint32_t>(slices);
  sum_params.n = static_cast<uint32_t>(weight_count);
  sum_params.row_stride = grid.row_width;
  return launch("sum_slices", kSumSlices, sum_params, {&partial, &grad_weights}, grid.x, grid.y) &&
         launch("conv_backward_bias", kConvBackwardBias, p, {&grad_output, &grad_bias},
                static_cast<uint32_t>(shape.filters), 1);
}

// ---- Training on GPU buffers
// ---------------------------------------------------------------------

LossResult loss(const DeviceArray &predicted, const DeviceArray &expected, std::size_t count,
                LossKind kind, float epsilon) {
  constexpr size_t kValuesPerWorkgroup = 4096; // as in kLoss
  const size_t workgroups = (count + kValuesPerWorkgroup - 1) / kValuesPerWorkgroup;
  if (!usable() || count == 0 || workgroups > kMaxWorkgroupsPerDimension) return {};
  KernelParams p;
  p.n = static_cast<uint32_t>(count);
  p.act = static_cast<uint32_t>(kind);
  p.epsilon = epsilon;
  LossResult result{make_array(count), make_array(workgroups)};
  if (!launch("loss", kLoss, p, {&predicted, &expected, &result.gradient, &result.partial_sums},
              static_cast<uint32_t>(workgroups), 1))
    return {};
  return result;
}

MaxPool2DResult max_pool2d_forward(const DeviceArray &input, const MaxPool2DShape &shape) {
  if (!usable()) return {};
  const size_t total = shape.batch * shape.channels * shape.output_height * shape.output_width;
  const Grid grid = grid_for((total + 63) / 64, 64);
  if (grid.y > kMaxWorkgroupsPerDimension) return {};
  KernelParams p;
  p.b = static_cast<uint32_t>(shape.batch);
  p.c = static_cast<uint32_t>(shape.channels);
  p.h = static_cast<uint32_t>(shape.height);
  p.w = static_cast<uint32_t>(shape.width);
  p.kh = static_cast<uint32_t>(shape.kernel_height);
  p.kw = static_cast<uint32_t>(shape.kernel_width);
  p.oh = static_cast<uint32_t>(shape.output_height);
  p.ow = static_cast<uint32_t>(shape.output_width);
  p.sh = static_cast<uint32_t>(shape.stride_height);
  p.sw = static_cast<uint32_t>(shape.stride_width);
  p.row_stride = grid.row_width;
  DeviceArray output = make_array(total);
  DeviceArray winners = make_array(total);
  if (!launch("max_pool2d_forward", kMaxPool2DForward, p, {&input, &output, &winners}, grid.x,
              grid.y))
    return {};
  return {output, winners};
}

DeviceArray max_pool2d_backward(const DeviceArray &grad_output, const DeviceArray &winners,
                                const MaxPool2DShape &shape) {
  if (!usable()) return {};
  const size_t total = shape.batch * shape.channels * shape.height * shape.width;
  const Grid grid = grid_for((total + 63) / 64, 64);
  if (grid.y > kMaxWorkgroupsPerDimension) return {};
  KernelParams p;
  p.b = static_cast<uint32_t>(shape.batch);
  p.c = static_cast<uint32_t>(shape.channels);
  p.h = static_cast<uint32_t>(shape.height);
  p.w = static_cast<uint32_t>(shape.width);
  p.kh = static_cast<uint32_t>(shape.kernel_height);
  p.kw = static_cast<uint32_t>(shape.kernel_width);
  p.oh = static_cast<uint32_t>(shape.output_height);
  p.ow = static_cast<uint32_t>(shape.output_width);
  p.sh = static_cast<uint32_t>(shape.stride_height);
  p.sw = static_cast<uint32_t>(shape.stride_width);
  p.row_stride = grid.row_width;
  DeviceArray grad_input = make_array(total);
  if (!launch("max_pool2d_backward", kMaxPool2DBackward, p, {&grad_output, &winners, &grad_input},
              grid.x, grid.y))
    return {};
  return grad_input;
}

LayerNormResult layer_norm_forward(const DeviceArray &input, const DeviceArray &gamma,
                                   const DeviceArray &beta, std::size_t batch, std::size_t features,
                                   float epsilon) {
  if (!usable() || batch > kMaxWorkgroupsPerDimension) return {};
  KernelParams p;
  p.m = static_cast<uint32_t>(batch);
  p.n = static_cast<uint32_t>(features);
  p.epsilon = epsilon;
  DeviceArray output = make_array(batch * features);
  DeviceArray normalized = make_array(batch * features);
  DeviceArray inv_std = make_array(batch);
  if (!launch("layer_norm_forward", kLayerNormForward, p,
              {&input, &gamma, &beta, &output, &normalized, &inv_std}, static_cast<uint32_t>(batch),
              1))
    return {};
  return {output, normalized, inv_std};
}

bool layer_norm_backward(const DeviceArray &grad_output, const DeviceArray &normalized,
                         const DeviceArray &gamma, const DeviceArray &inv_std, std::size_t batch,
                         std::size_t features, DeviceArray *grad_input, DeviceArray &grad_gamma,
                         DeviceArray &grad_beta) {
  if (!usable() || batch > kMaxWorkgroupsPerDimension) return false;
  KernelParams p;
  p.m = static_cast<uint32_t>(batch);
  p.n = static_cast<uint32_t>(features);
  grad_gamma = make_array(features);
  grad_beta = make_array(features);
  const uint32_t param_groups = static_cast<uint32_t>((features + 63) / 64);
  if (!launch("layer_norm_backward_params", kLayerNormBackwardParams, p,
              {&grad_output, &normalized, &grad_gamma, &grad_beta}, param_groups, 1))
    return false;
  if (grad_input) {
    *grad_input = make_array(batch * features);
    if (!launch("layer_norm_backward_input", kLayerNormBackwardInput, p,
                {&grad_output, &normalized, &gamma, &inv_std, grad_input},
                static_cast<uint32_t>(batch), 1))
      return false;
  }
  return true;
}

bool sgd_step(std::vector<TrainedArray> &parameters, float learning_rate) {
  if (!usable()) return false;
  for (TrainedArray &parameter : parameters) {
    const size_t count = parameter.value.size();
    const Grid grid = grid_for((count + 63) / 64, 64);
    KernelParams p;
    p.n = static_cast<uint32_t>(count);
    p.row_stride = grid.row_width;
    p.learning_rate = learning_rate;
    DeviceArray value = make_array(count);
    if (!launch("sgd", kSgd, p, {&parameter.value, &parameter.gradient, &value}, grid.x, grid.y))
      return false;
    parameter.value = value;
  }
  return true;
}

bool adamw_step(std::vector<TrainedArray> &parameters, const AdamWSettings &settings) {
  if (!usable()) return false;
  for (TrainedArray &parameter : parameters) {
    const size_t count = parameter.value.size();
    const Grid grid = grid_for((count + 63) / 64, 64);
    KernelParams p;
    p.n = static_cast<uint32_t>(count);
    p.row_stride = grid.row_width;
    p.learning_rate = settings.learning_rate;
    p.beta1 = settings.beta1;
    p.beta2 = settings.beta2;
    p.epsilon = settings.epsilon;
    p.weight_decay = settings.weight_decay;
    p.inverse_bias1 = 1.0f / settings.bias_correction1;
    p.inverse_bias2 = 1.0f / settings.bias_correction2;
    DeviceArray value = make_array(count);
    DeviceArray first = make_array(count);
    DeviceArray second = make_array(count);
    if (!launch("adamw", kAdamW, p,
                {&parameter.value, &parameter.gradient, &parameter.first_moment,
                 &parameter.second_moment, &value, &first, &second},
                grid.x, grid.y))
      return false;
    parameter.value = value;
    parameter.first_moment = first;
    parameter.second_moment = second;
  }
  return true;
}

// ---- Single operations on host memory
// ---------------------------------------------------------------

bool matmul(const float *a, const float *b, float *out, std::size_t m, std::size_t k,
            std::size_t n) {
  if (!usable(double(m) * k * n, kMinMacsMatmul)) return false;
  const DeviceArray device_a = upload(a, m * k);
  const DeviceArray device_b = upload(b, k * n);
  // Both matrices are row-major: a is m x k, b is k x n.
  const DeviceArray product = gemm(device_a, device_b, nullptr, m, n, k, k, 1, n, 1, Act::Linear);
  return download(product, out, m * n);
}

bool conv2d_forward(const float *input, const float *weights, const float *bias, float *output,
                    const Conv2DShape &shape) {
  const size_t outputs = shape.batch * shape.filters * shape.output_height * shape.output_width;
  const size_t filter_size = shape.channels * shape.kernel_height * shape.kernel_width;
  if (!usable(double(outputs) * filter_size, kMinMacsConv)) return false;

  const size_t input_count = shape.batch * shape.channels * shape.height * shape.width;
  const DeviceArray device_output =
      conv2d_forward(upload(input, input_count), upload(weights, shape.filters * filter_size),
                     upload(bias, shape.filters), shape, Act::Linear);
  return download(device_output, output, outputs);
}

bool conv2d_backward(const float *input, const float *weights, const float *grad_output,
                     float *grad_input, float *grad_weights, float *grad_bias,
                     const Conv2DShape &shape) {
  const size_t outputs = shape.batch * shape.filters * shape.output_height * shape.output_width;
  const size_t filter_size = shape.channels * shape.kernel_height * shape.kernel_width;
  if (!usable(double(outputs) * filter_size, kMinMacsConv)) return false;

  const size_t input_count = shape.batch * shape.channels * shape.height * shape.width;
  DeviceArray device_grad_input, device_grad_weights, device_grad_bias;
  const bool computed = conv2d_backward(
      upload(input, input_count), upload(weights, shape.filters * filter_size),
      upload(grad_output, outputs), shape, grad_input ? &device_grad_input : nullptr,
      device_grad_weights, device_grad_bias);
  if (!computed) return false;

  if (grad_input) schedule_download(device_grad_input, grad_input, input_count);
  schedule_download(device_grad_weights, grad_weights, shape.filters * filter_size);
  schedule_download(device_grad_bias, grad_bias, shape.filters);
  return flush_downloads();
}

} // namespace nnw::backend::gpu
#endif // NNW_ENABLE_WEBGPU
