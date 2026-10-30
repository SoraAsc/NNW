#include "nn/backend/gpu_backend.h"

#ifndef NNW_ENABLE_WEBGPU

namespace nnw::backend::gpu {
bool available() { return false; }
bool enabled() { return false; }
void set_enabled(bool) {}
std::string device_name() { return {}; }
std::size_t DeviceArray::size() const { return 0; }
bool worth_it(double) { return false; }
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

#else

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

namespace nnw::backend::gpu {
namespace {

// ---- WGSL kernels ----------------------------------------------------------------------

const char *kCommon = R"(
struct P {
  b: u32, c: u32, h: u32, w: u32,
  f: u32, kh: u32, kw: u32, oh: u32,
  ow: u32, sh: u32, sw: u32, ph: u32,
  pw: u32, row_stride: u32, m: u32, k: u32,
  n: u32, pad0: u32, pad1: u32, pad2: u32,
  sam: u32, sak: u32, sbk: u32, sbn: u32,
  act: u32, has_bias: u32, e0: u32, e1: u32,
};
@group(0) @binding(0) var<uniform> p: P;
fn activate(x: f32, act: u32) -> f32 {
  if (act == 1u) { return max(x, 0.0); }
  if (act == 2u) { return 1.0 / (1.0 + exp(-x)); }
  if (act == 3u) { return tanh(x); }
  return x;
}
)";

// Generic strided GEMM with a fused bias + activation epilogue (see gpu_backend.h).
const char *kGemm = R"(
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> bm: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;
const T: u32 = 16u;
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let row = g.y; let col = g.x;
  var acc = 0.0;
  let tiles = (p.k + T - 1u) / T;
  for (var t = 0u; t < tiles; t++) {
    let ak = t * T + l.x; let bk = t * T + l.y;
    ta[l.y * T + l.x] = select(0.0, a[row * p.sam + ak * p.sak], row < p.m && ak < p.k);
    tb[l.y * T + l.x] = select(0.0, bm[bk * p.sbk + col * p.sbn], bk < p.k && col < p.n);
    workgroupBarrier();
    for (var i = 0u; i < T; i++) { acc += ta[l.y * T + i] * tb[i * T + l.x]; }
    workgroupBarrier();
  }
  if (row < p.m && col < p.n) {
    var v = acc;
    if (p.has_bias != 0u) { v += bias[col]; }
    c[row * p.n + col] = activate(v, p.act);
  }
}
)";

// grad * f'(output) for the elementwise activations (output is the post-activation value).
const char *kActBackward = R"(
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read> outv: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let idx = g.y * p.row_stride + g.x;
  if (idx >= p.m) { return; }
  let y = outv[idx];
  var d = 1.0;
  if (p.act == 1u) { d = select(0.0, 1.0, y > 0.0); }
  if (p.act == 2u) { d = y * (1.0 - y); }
  if (p.act == 3u) { d = 1.0 - y * y; }
  result[idx] = grad[idx] * d;
}
)";

// Sum of each column of a [rows, cols] matrix (bias gradients).
const char *kColSum = R"(
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read_write> sums: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let col = g.x;
  if (col >= p.n) { return; }
  var acc = 0.0;
  for (var r = 0u; r < p.m; r++) { acc += values[r * p.n + col]; }
  sums[col] = acc;
}
)";

// Implicit GEMM: rows = (batch, output position), cols = filters, k = (channel, ky, kx).
// 16x16 tiles of both operands are staged in workgroup memory, so every loaded value is reused
// 16 times instead of being re-read from global memory for each multiply.
const char *kConvForward = R"(
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
const T: u32 = 16u;
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let n = g.x; let m = g.y;
  let positions = p.oh * p.ow;
  let rows = p.b * positions;
  let kk = p.c * p.kh * p.kw;
  let ox = m % p.ow; let tt = m / p.ow;
  let oy = tt % p.oh; let b = tt / p.oh;
  var acc = 0.0;
  let tiles = (kk + T - 1u) / T;
  for (var t = 0u; t < tiles; t++) {
    let ka = t * T + l.x;
    var a = 0.0;
    if (m < rows && ka < kk) {
      let kx = ka % p.kw; let r = ka / p.kw;
      let ky = r % p.kh; let c = r / p.kh;
      let iy = i32(oy * p.sh + ky) - i32(p.ph);
      let ix = i32(ox * p.sw + kx) - i32(p.pw);
      if (iy >= 0 && iy < i32(p.h) && ix >= 0 && ix < i32(p.w)) {
        a = input[((b * p.c + c) * p.h + u32(iy)) * p.w + u32(ix)];
      }
    }
    ta[l.y * T + l.x] = a;
    let kb = t * T + l.y;
    tb[l.y * T + l.x] = select(0.0, weights[n * kk + kb], kb < kk && n < p.f);
    workgroupBarrier();
    for (var i = 0u; i < T; i++) { acc += ta[l.y * T + i] * tb[i * T + l.x]; }
    workgroupBarrier();
  }
  if (m < rows && n < p.f) {
    output[(b * p.f + n) * positions + oy * p.ow + ox] = activate(acc + bias[n], p.act);
  }
}
)";

// Transposed convolution as an implicit GEMM, split by the parity class (cy, cx) of the input
// pixel: with stride s only taps ky = ky0 + s*j (ky0 = (cy + pad) % s) can reach such a pixel,
// so each class runs a dense GEMM with no skipped taps. rows = (batch, pixel of the class),
// cols = input channels, k = (filter, j_y, j_x).
const char *kConvBackInput = R"(
@group(0) @binding(1) var<storage, read> gout: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> gin: array<f32>;
const T: u32 = 16u;
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
fn count(extent: u32, start: u32, step: u32) -> u32 {
  return select(0u, (extent - start + step - 1u) / step, start < extent);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let cy = p.pad0; let cx = p.pad1;
  let ny = count(p.h, cy, p.sh); let nx = count(p.w, cx, p.sw);
  let ky0 = (cy + p.ph) % p.sh; let kx0 = (cx + p.pw) % p.sw;
  let nky = count(p.kh, ky0, p.sh); let nkx = count(p.kw, kx0, p.sw);
  let n = g.x; let m = g.y;
  let rows = p.b * ny * nx;
  let kk = p.f * nky * nkx;
  var ixp = 0u; var iyp = 0u; var b = 0u;
  if (nx > 0u && ny > 0u) {
    ixp = m % nx; let tt = m / nx; iyp = tt % ny; b = tt / ny;
  }
  let iy = iyp * p.sh + cy; let ix = ixp * p.sw + cx;
  var acc = 0.0;
  let tiles = (kk + T - 1u) / T;
  for (var t = 0u; t < tiles; t++) {
    let ka = t * T + l.x;
    var a = 0.0;
    if (m < rows && ka < kk) {
      let jx = ka % nkx; let r = ka / nkx;
      let jy = r % nky; let f = r / nky;
      let py = i32(iy + p.ph) - i32(ky0 + jy * p.sh);
      let px = i32(ix + p.pw) - i32(kx0 + jx * p.sw);
      if (py >= 0 && px >= 0) {
        let oy = u32(py) / p.sh; let ox = u32(px) / p.sw;
        if (oy < p.oh && ox < p.ow) {
          a = gout[((b * p.f + f) * p.oh + oy) * p.ow + ox];
        }
      }
    }
    ta[l.y * T + l.x] = a;
    let kb = t * T + l.y;
    var w = 0.0;
    if (kb < kk && n < p.c) {
      let jx = kb % nkx; let r = kb / nkx;
      let jy = r % nky; let f = r / nky;
      w = weights[((f * p.c + n) * p.kh + ky0 + jy * p.sh) * p.kw + kx0 + jx * p.sw];
    }
    tb[l.y * T + l.x] = w;
    workgroupBarrier();
    for (var i = 0u; i < T; i++) { acc += ta[l.y * T + i] * tb[i * T + l.x]; }
    workgroupBarrier();
  }
  if (m < rows && n < p.c) {
    gin[((b * p.c + n) * p.h + iy) * p.w + ix] = acc;
  }
}
)";

// One workgroup per weight: its 128 threads split the batch x positions sum, then reduce.
// The workgroups of weight (c=0, ky=0, kx=0) also reduce the bias gradient of their filter.
const char *kConvBackWeights = R"(
@group(0) @binding(1) var<storage, read> gout: array<f32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> gw: array<f32>;
@group(0) @binding(4) var<storage, read_write> gb: array<f32>;
var<workgroup> partial: array<f32, 128>;
fn reduce(l: u32) {
  workgroupBarrier();
  for (var s = 64u; s > 0u; s = s >> 1u) {
    if (l < s) { partial[l] += partial[l + s]; }
    workgroupBarrier();
  }
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = wg.y * nwg.x + wg.x;
  let total = p.f * p.c * p.kh * p.kw;
  let kx = idx % p.kw; var t = idx / p.kw;
  let ky = t % p.kh; t = t / p.kh;
  let c = t % p.c; let f = t / p.c;
  let n = p.b * p.oh * p.ow;
  var acc = 0.0;
  if (idx < total) {
    for (var i = l.x; i < n; i += 128u) {
      let ox = i % p.ow; var u = i / p.ow;
      let oy = u % p.oh; let b = u / p.oh;
      let iy = i32(oy * p.sh + ky) - i32(p.ph);
      let ix = i32(ox * p.sw + kx) - i32(p.pw);
      if (iy < 0 || iy >= i32(p.h) || ix < 0 || ix >= i32(p.w)) { continue; }
      acc += gout[((b * p.f + f) * p.oh + oy) * p.ow + ox]
           * input[((b * p.c + c) * p.h + u32(iy)) * p.w + u32(ix)];
    }
  }
  partial[l.x] = acc;
  reduce(l.x);
  if (l.x == 0u && idx < total) { gw[idx] = partial[0]; }
  if (idx < total && c == 0u && ky == 0u && kx == 0u) {
    let hw = p.oh * p.ow;
    var bias_acc = 0.0;
    for (var i = l.x; i < p.b * hw; i += 128u) {
      bias_acc += gout[((i / hw) * p.f + f) * hw + (i % hw)];
    }
    workgroupBarrier();
    partial[l.x] = bias_acc;
    reduce(l.x);
    if (l.x == 0u) { gb[f] = partial[0]; }
  }
}
)";

struct Params {
  uint32_t v[28] = {};
};

// ---- Device ----------------------------------------------------------------------------

template <class T> struct Slot {
  T value{};
  bool done = false;
};

class Device {
public:
  static Device &get() {
    // Never destroyed: arrays held by layers may outlive static destruction.
    static Device *device = new Device;
    return *device;
  }

  bool ok() const { return device_ != nullptr; }
  const std::string &name() const { return name_; }
  bool enabled = true;
  bool profiling() const { return profile_; }

  struct Binding {
    const void *data;    // uploaded before the dispatch (null for outputs)
    size_t bytes;
    bool output;         // read back after the dispatch
    void *destination;   // where outputs are copied
  };

  // One kernel launch over a subset of the shared buffers (binding 0 is its uniform block).
  struct Step {
    const char *key;
    const char *body;
    Params params;
    std::vector<int> buffers;
    uint32_t groups_x, groups_y;
  };

  // Uploads every binding once, runs all steps in a single submission and blocks until the
  // outputs are back on the host. Fusing steps avoids re-sending shared tensors.
  bool run(const std::vector<Step> &steps, const std::vector<Binding> &bindings) {
    std::lock_guard<std::mutex> lock(mutex_);
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    std::vector<WGPUBuffer> owned;
    std::vector<WGPUBuffer> storage;
    for (const Binding &b : bindings) {
      WGPUBuffer buffer = acquire(round_up(b.bytes), WGPUBufferUsage_Storage |
                                                         WGPUBufferUsage_CopyDst |
                                                         WGPUBufferUsage_CopySrc);
      owned.push_back(buffer);
      storage.push_back(buffer);
      if (b.data) wgpuQueueWriteBuffer(queue_, buffer, 0, b.data, round_up_data(b.bytes));
    }

    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device_, nullptr);
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
    std::vector<WGPUBindGroup> groups;
    std::vector<WGPUBindGroupLayout> layouts;
    for (const Step &step : steps) {
      WGPUComputePipeline pipeline = pipeline_for(step.key, step.body);
      if (!pipeline) return false;
      WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
      layouts.push_back(layout);

      WGPUBuffer uniform =
          acquire(sizeof(Params), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
      owned.push_back(uniform);
      wgpuQueueWriteBuffer(queue_, uniform, 0, &step.params, sizeof(Params));

      std::vector<WGPUBindGroupEntry> entries;
      WGPUBindGroupEntry ue = WGPU_BIND_GROUP_ENTRY_INIT;
      ue.binding = 0;
      ue.buffer = uniform;
      ue.size = sizeof(Params);
      entries.push_back(ue);
      uint32_t slot = 1;
      for (int index : step.buffers) {
        WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
        e.binding = slot++;
        e.buffer = storage[index];
        e.size = round_up(bindings[index].bytes);
        entries.push_back(e);
      }
      WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
      bgd.layout = layout;
      bgd.entryCount = entries.size();
      bgd.entries = entries.data();
      WGPUBindGroup group = wgpuDeviceCreateBindGroup(device_, &bgd);
      groups.push_back(group);

      wgpuComputePassEncoderSetPipeline(pass, pipeline);
      wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
      wgpuComputePassEncoderDispatchWorkgroups(pass, step.groups_x, step.groups_y, 1);
    }
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);

    std::vector<std::pair<WGPUBuffer, const Binding *>> readbacks;
    for (size_t i = 0; i < bindings.size(); ++i) {
      if (!bindings[i].output) continue;
      WGPUBuffer rb = acquire(round_up(bindings[i].bytes),
                              WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
      readbacks.emplace_back(rb, &bindings[i]);
      wgpuCommandEncoderCopyBufferToBuffer(encoder, storage[i], 0, rb, 0,
                                           round_up(bindings[i].bytes));
    }
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(queue_, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);
    const auto t_submitted = Clock::now();

    wgpuDevicePoll(device_, true, nullptr);  // wait for the kernels
    const auto t_computed = Clock::now();

    bool success = true;
    for (auto &[rb, binding] : readbacks) {
      Slot<WGPUMapAsyncStatus> done;
      WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
      info.mode = WGPUCallbackMode_AllowSpontaneous;
      info.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *u1, void *) {
        auto *slot = static_cast<Slot<WGPUMapAsyncStatus> *>(u1);
        slot->value = status;
        slot->done = true;
      };
      info.userdata1 = &done;
      const size_t bytes = round_up(binding->bytes);
      wgpuBufferMapAsync(rb, WGPUMapMode_Read, 0, bytes, info);
      wgpuDevicePoll(device_, true, nullptr);
      if (!done.done || done.value != WGPUMapAsyncStatus_Success) {
        success = false;
        continue;
      }
      std::memcpy(binding->destination, wgpuBufferGetConstMappedRange(rb, 0, bytes),
                  binding->bytes);
      wgpuBufferUnmap(rb);
    }
    const auto t_end = Clock::now();

    for (WGPUBindGroup g : groups) wgpuBindGroupRelease(g);
    for (WGPUBindGroupLayout l : layouts) wgpuBindGroupLayoutRelease(l);
    for (WGPUBuffer b : owned) release(b);
    for (auto &entry : readbacks) release(entry.first);

    if (profile_) {
      auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count() * 1e3;
      };
      Timing &t = timings_[steps[0].key];
      t.calls += 1;
      t.upload += ms(t_start, t_submitted);
      t.compute += ms(t_submitted, t_computed);
      t.readback += ms(t_computed, t_end);
    }
    return success;
  }

  // Buffers are pooled by (size, usage): training reuses the same shapes every step.
  WGPUBuffer acquire(size_t bytes, WGPUBufferUsage usage) {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    auto &pool = pool_[{bytes, static_cast<uint64_t>(usage)}];
    if (!pool.empty()) {
      WGPUBuffer buffer = pool.back();
      pool.pop_back();
      return buffer;
    }
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.size = bytes;
    bd.usage = usage;
    return wgpuDeviceCreateBuffer(device_, &bd);
  }

  void release(WGPUBuffer buffer) {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    pool_[{wgpuBufferGetSize(buffer), static_cast<uint64_t>(wgpuBufferGetUsage(buffer))}]
        .push_back(buffer);
  }

  static constexpr WGPUBufferUsage kStorage =
      WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
  static size_t padded(size_t bytes) { return round_up(bytes); }

  // Encodes `steps` over already-resident buffers and submits without waiting: queue order
  // guarantees later operations see the results. Uniforms and bind groups can be released
  // right away because the command buffer keeps them alive.
  bool dispatch(const std::vector<Step> &steps, const std::vector<WGPUBuffer> &buffers,
                const std::vector<size_t> &byte_sizes) {
    std::lock_guard<std::mutex> lock(mutex_);
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device_, nullptr);
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
    std::vector<WGPUBuffer> uniforms;
    std::vector<WGPUBindGroup> groups;
    std::vector<WGPUBindGroupLayout> layouts;
    bool ok = true;
    for (const Step &step : steps) {
      WGPUComputePipeline pipeline = pipeline_for(step.key, step.body);
      if (!pipeline) { ok = false; break; }
      WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
      layouts.push_back(layout);
      WGPUBuffer uniform =
          acquire(sizeof(Params), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
      uniforms.push_back(uniform);
      wgpuQueueWriteBuffer(queue_, uniform, 0, &step.params, sizeof(Params));

      std::vector<WGPUBindGroupEntry> entries;
      WGPUBindGroupEntry ue = WGPU_BIND_GROUP_ENTRY_INIT;
      ue.binding = 0;
      ue.buffer = uniform;
      ue.size = sizeof(Params);
      entries.push_back(ue);
      uint32_t slot = 1;
      for (int index : step.buffers) {
        WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
        e.binding = slot++;
        e.buffer = buffers[index];
        e.size = round_up(byte_sizes[index]);
        entries.push_back(e);
      }
      WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
      bgd.layout = layout;
      bgd.entryCount = entries.size();
      bgd.entries = entries.data();
      WGPUBindGroup group = wgpuDeviceCreateBindGroup(device_, &bgd);
      groups.push_back(group);
      wgpuComputePassEncoderSetPipeline(pass, pipeline);
      wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
      wgpuComputePassEncoderDispatchWorkgroups(pass, step.groups_x, step.groups_y, 1);
    }
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    if (ok) wgpuQueueSubmit(queue_, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);
    for (WGPUBindGroup g : groups) wgpuBindGroupRelease(g);
    for (WGPUBindGroupLayout l : layouts) wgpuBindGroupLayoutRelease(l);
    for (WGPUBuffer u : uniforms) release(u);
    return ok;
  }

  void write(WGPUBuffer buffer, const void *data, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    wgpuQueueWriteBuffer(queue_, buffer, 0, data, (bytes + 3) / 4 * 4);
  }

  struct PendingDownload {
    std::shared_ptr<DeviceArray::Impl> keep_alive;
    WGPUBuffer buffer;
    float *destination;
    size_t bytes;
  };
  std::vector<PendingDownload> pending_;

  bool flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_.empty()) return true;
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(device_, nullptr);
    std::vector<WGPUBuffer> readbacks;
    for (auto &d : pending_) {
      WGPUBuffer rb = acquire(round_up(d.bytes), WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
      readbacks.push_back(rb);
      wgpuCommandEncoderCopyBufferToBuffer(encoder, d.buffer, 0, rb, 0, round_up(d.bytes));
    }
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(queue_, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);

    bool success = true;
    std::vector<Slot<WGPUMapAsyncStatus>> done(pending_.size());
    for (size_t i = 0; i < pending_.size(); ++i) {
      WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
      info.mode = WGPUCallbackMode_AllowSpontaneous;
      info.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *u1, void *) {
        auto *slot = static_cast<Slot<WGPUMapAsyncStatus> *>(u1);
        slot->value = status;
        slot->done = true;
      };
      info.userdata1 = &done[i];
      wgpuBufferMapAsync(readbacks[i], WGPUMapMode_Read, 0, round_up(pending_[i].bytes), info);
    }
    wgpuDevicePoll(device_, true, nullptr);
    for (size_t i = 0; i < pending_.size(); ++i) {
      if (!done[i].done || done[i].value != WGPUMapAsyncStatus_Success) {
        success = false;
        continue;
      }
      std::memcpy(pending_[i].destination,
                  wgpuBufferGetConstMappedRange(readbacks[i], 0, round_up(pending_[i].bytes)),
                  pending_[i].bytes);
      wgpuBufferUnmap(readbacks[i]);
    }
    for (WGPUBuffer rb : readbacks) release(rb);
    pending_.clear();
    return success;
  }

  void print_timings() { print_timings_impl(); }

private:
  void print_timings_impl() {
    for (auto &[key, t] : timings_)
      std::fprintf(stderr,
                   "[nnw-gpu] %-18s %5d calls | per call: upload %6.2f ms, compute %6.2f ms, "
                   "readback %6.2f ms\n",
                   key.c_str(), t.calls, t.upload / t.calls, t.compute / t.calls,
                   t.readback / t.calls);
  }

  Device() {
    profile_ = std::getenv("NNW_GPU_PROFILE") != nullptr;
    if (profile_) std::atexit([] { Device::get().print_timings(); });
    const char *env = std::getenv("NNW_GPU");
    // NNW_GPU=0 only sets the default; set_enabled(true) can still turn the GPU on later.
    if (env && std::string(env) == "0") enabled = false;
    instance_ = wgpuCreateInstance(nullptr);
    if (!instance_) return;
    Slot<WGPUAdapter> adapter;
    WGPURequestAdapterCallbackInfo ai = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    ai.mode = WGPUCallbackMode_AllowSpontaneous;
    ai.callback = [](WGPURequestAdapterStatus status, WGPUAdapter a, WGPUStringView, void *u1,
                     void *) {
      auto *slot = static_cast<Slot<WGPUAdapter> *>(u1);
      slot->value = status == WGPURequestAdapterStatus_Success ? a : nullptr;
      slot->done = true;
    };
    ai.userdata1 = &adapter;
    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.powerPreference = WGPUPowerPreference_HighPerformance;
    wgpuInstanceRequestAdapter(instance_, &options, ai);
    if (!adapter.done || !adapter.value) return;

    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    wgpuAdapterGetInfo(adapter.value, &info);
    name_.assign(info.device.data ? info.device.data : "", info.device.length);
    // Software adapters (llvmpipe, etc.) are slower than the CPU kernels: skip them.
    const bool software = info.adapterType == WGPUAdapterType_CPU;
    wgpuAdapterInfoFreeMembers(info);
    if (software) {
      name_.clear();
      return;
    }

    Slot<WGPUDevice> device;
    WGPURequestDeviceCallbackInfo di = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    di.mode = WGPUCallbackMode_AllowSpontaneous;
    di.callback = [](WGPURequestDeviceStatus status, WGPUDevice d, WGPUStringView, void *u1,
                     void *) {
      auto *slot = static_cast<Slot<WGPUDevice> *>(u1);
      slot->value = status == WGPURequestDeviceStatus_Success ? d : nullptr;
      slot->done = true;
    };
    di.userdata1 = &device;
    WGPULimits limits = WGPU_LIMITS_INIT;
    wgpuAdapterGetLimits(adapter.value, &limits);
    WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
    dd.requiredLimits = &limits;
    wgpuAdapterRequestDevice(adapter.value, &dd, di);
    if (!device.done || !device.value) return;
    device_ = device.value;
    queue_ = wgpuDeviceGetQueue(device_);
  }

  static size_t round_up(size_t bytes) { return std::max<size_t>(16, (bytes + 15) / 16 * 16); }
  static size_t round_up_data(size_t bytes) { return (bytes + 3) / 4 * 4; }

  WGPUComputePipeline pipeline_for(const char *key, const char *body) {
    auto found = pipelines_.find(key);
    if (found != pipelines_.end()) return found->second;
    std::string source = std::string(kCommon) + body;
    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = {source.data(), source.size()};
    WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    md.nextInChain = &wgsl.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(device_, &md);
    WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pd.compute.module = module;
    pd.compute.entryPoint = {"main", 4};
    WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(device_, &pd);
    wgpuShaderModuleRelease(module);
    pipelines_[key] = pipeline;
    return pipeline;
  }

  bool profile_ = false;
  struct Timing {
    int calls = 0;
    double upload = 0, compute = 0, readback = 0;
  };
  std::map<std::string, Timing> timings_;
  WGPUInstance instance_ = nullptr;
  WGPUDevice device_ = nullptr;
  WGPUQueue queue_ = nullptr;
  std::string name_;
  std::mutex mutex_;
  std::mutex pool_mutex_;
  std::map<std::string, WGPUComputePipeline> pipelines_;
  std::map<std::pair<size_t, uint64_t>, std::vector<WGPUBuffer>> pool_;
};

// Work below these sizes is faster on the CPU than the round trip to the device.
// NNW_GPU=force removes the limits (used by the tests).
bool big_enough(double macs, double threshold) {
  static const bool force = [] {
    const char *env = std::getenv("NNW_GPU");
    return env && std::string(env) == "force";
  }();
  return force || macs >= threshold;
}

void split_groups(size_t items, size_t per_group, uint32_t &gx, uint32_t &gy, uint32_t &stride) {
  const size_t groups = std::max<size_t>(1, (items + per_group - 1) / per_group);
  gx = static_cast<uint32_t>(std::min<size_t>(groups, 65535));
  gy = static_cast<uint32_t>((groups + gx - 1) / gx);
  stride = static_cast<uint32_t>(gx * per_group);
}

Params conv_params(const Conv2DShape &s) {
  Params p;
  const uint32_t v[] = {
      (uint32_t)s.batch,         (uint32_t)s.channels,       (uint32_t)s.height,
      (uint32_t)s.width,         (uint32_t)s.filters,        (uint32_t)s.kernel_height,
      (uint32_t)s.kernel_width,  (uint32_t)s.output_height,  (uint32_t)s.output_width,
      (uint32_t)s.stride_height, (uint32_t)s.stride_width,   (uint32_t)s.padding_height,
      (uint32_t)s.padding_width};
  std::copy(std::begin(v), std::end(v), p.v);
  return p;
}

bool usable(double macs, double threshold) {
  Device &d = Device::get();
  return d.ok() && d.enabled && big_enough(macs, threshold);
}

} // namespace

bool available() { return Device::get().ok(); }
bool enabled() { return Device::get().ok() && Device::get().enabled; }
void set_enabled(bool on) { Device::get().enabled = on; }
std::string device_name() { return Device::get().ok() ? Device::get().name() : std::string(); }

bool matmul(const float *a, const float *b, float *out, std::size_t m, std::size_t k,
            std::size_t n) {
  if (!usable(double(m) * k * n, 16e6)) return false;
  Params p;
  p.v[14] = (uint32_t)m;
  p.v[15] = (uint32_t)k;
  p.v[16] = (uint32_t)n;
  p.v[20] = (uint32_t)k;  // a is [m, k] row-major
  p.v[21] = 1;
  p.v[22] = (uint32_t)n;  // b is [k, n] row-major
  p.v[23] = 1;
  return Device::get().run(
      {{"gemm", kGemm, p, {0, 1, 2, 3}, (uint32_t)((n + 15) / 16), (uint32_t)((m + 15) / 16)}},
      {{a, m * k * 4, false, nullptr},
       {b, k * n * 4, false, nullptr},
       {nullptr, 4, false, nullptr},
       {nullptr, m * n * 4, true, out}});
}

bool conv2d_forward(const float *input, const float *weights, const float *bias, float *output,
                    const Conv2DShape &s) {
  const size_t outputs = s.batch * s.filters * s.output_height * s.output_width;
  const size_t filter_size = s.channels * s.kernel_height * s.kernel_width;
  if (!usable(double(outputs) * filter_size, 8e6)) return false;
  const size_t rows = s.batch * s.output_height * s.output_width;
  if ((rows + 15) / 16 > 65535) return false;  // beyond one dispatch dimension: use the CPU
  Params p = conv_params(s);
  return Device::get().run(
      {{"conv_fwd", kConvForward, p, {0, 1, 2, 3}, (uint32_t)((s.filters + 15) / 16),
        (uint32_t)((rows + 15) / 16)}},
      {{input, s.batch * s.channels * s.height * s.width * 4, false, nullptr},
       {weights, s.filters * filter_size * 4, false, nullptr},
       {bias, s.filters * 4, false, nullptr},
       {nullptr, outputs * 4, true, output}});
}

bool conv2d_backward(const float *input, const float *weights, const float *grad_output,
                     float *grad_input, float *grad_weights, float *grad_bias,
                     const Conv2DShape &s) {
  const size_t outputs = s.batch * s.filters * s.output_height * s.output_width;
  const size_t inputs = s.batch * s.channels * s.height * s.width;
  const size_t filter_size = s.channels * s.kernel_height * s.kernel_width;
  if (!usable(double(outputs) * filter_size, 8e6)) return false;

  // Shared buffers: 0 grad_output, 1 weights, 2 input, 3 grad_input, 4 grad_weights, 5 grad_bias.
  Params p = conv_params(s);
  uint32_t gx, gy, stride;
  std::vector<Device::Step> steps;

  if (grad_input) {
    // One dense GEMM per parity class of the input pixel (see kConvBackInput).
    for (size_t cy = 0; cy < s.stride_height; ++cy) {
      for (size_t cx = 0; cx < s.stride_width; ++cx) {
        const size_t ny =
            cy < s.height ? (s.height - cy + s.stride_height - 1) / s.stride_height : 0;
        const size_t nx = cx < s.width ? (s.width - cx + s.stride_width - 1) / s.stride_width : 0;
        const size_t rows = s.batch * ny * nx;
        if ((rows + 15) / 16 > 65535) return false;
        Params cp = p;
        cp.v[17] = (uint32_t)cy;
        cp.v[18] = (uint32_t)cx;
        steps.push_back({"conv_bwd_input", kConvBackInput, cp, {0, 1, 3},
                         (uint32_t)((s.channels + 15) / 16),
                         (uint32_t)std::max<size_t>(1, (rows + 15) / 16)});
      }
    }
  }
  split_groups(s.filters * filter_size, 1, gx, gy, stride);
  steps.push_back({"conv_bwd_weights", kConvBackWeights, p, {0, 2, 4, 5}, gx, gy});

  // Without a grad_input step the buffer stays unused; keep it minimal.
  const std::vector<Device::Binding> bindings = {{grad_output, outputs * 4, false, nullptr},
              {weights, s.filters * filter_size * 4, false, nullptr},
              {input, inputs * 4, false, nullptr},
              {nullptr, grad_input ? inputs * 4 : 16, grad_input != nullptr, grad_input},
              {nullptr, s.filters * filter_size * 4, true, grad_weights},
              {nullptr, s.filters * 4, true, grad_bias}};
  if (Device::get().profiling()) {
    // Diagnostic mode: one submission per kernel so each gets its own timing line.
    for (const auto &step : steps)
      if (!Device::get().run({step}, bindings)) return false;
    return true;
  }
  return Device::get().run(steps, bindings);
}


// ---- Resident arrays and whole-network operations ---------------------------------------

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
  Device &d = Device::get();
  auto impl = std::make_shared<DeviceArray::Impl>();
  impl->buffer = d.acquire(Device::padded(count * 4), Device::kStorage);
  impl->count = count;
  DeviceArray array;
  array.impl_ = std::move(impl);
  return array;
}

bool gpu_ok() {
  Device &d = Device::get();
  return d.ok() && d.enabled;
}

// Runs one kernel over resident arrays; `arrays` are bound in order after the uniform block.
bool launch(const char *key, const char *body, const Params &params,
            const std::vector<const DeviceArray *> &arrays, uint32_t gx, uint32_t gy) {
  std::vector<WGPUBuffer> buffers;
  std::vector<size_t> sizes;
  std::vector<int> indices;
  for (const DeviceArray *a : arrays) {
    if (!a || !a->valid()) return false;
    indices.push_back((int)buffers.size());
    buffers.push_back(a->impl_->buffer);
    sizes.push_back(a->impl_->count * 4);
  }
  return Device::get().dispatch({{key, body, params, indices, gx, gy}}, buffers, sizes);
}

DeviceArray empty_bias() {
  static thread_local DeviceArray none;
  if (!none.valid()) none = make_array(4);
  return none;
}

} // namespace

bool worth_it(double macs) { return usable(macs, 4e6); }

DeviceArray upload(const float *data, std::size_t count) {
  if (!gpu_ok() || count == 0) return {};
  DeviceArray array = make_array(count);
  Device::get().write(array.impl_->buffer, data, count * 4);
  return array;
}

void schedule_download(const DeviceArray &array, float *destination, std::size_t count) {
  if (!array.valid()) return;
  Device::get().pending_.push_back({array.impl_, array.impl_->buffer, destination, count * 4});
}

bool flush_downloads() { return Device::get().flush(); }

bool download(const DeviceArray &array, float *destination, std::size_t count) {
  if (!array.valid()) return false;
  schedule_download(array, destination, count);
  return flush_downloads();
}

DeviceArray gemm(const DeviceArray &a, const DeviceArray &b, const DeviceArray *bias,
                 std::size_t m, std::size_t n, std::size_t k, std::size_t sam, std::size_t sak,
                 std::size_t sbk, std::size_t sbn, Act act) {
  if (!gpu_ok() || (m + 15) / 16 > 65535) return {};
  Params p;
  p.v[14] = (uint32_t)m;
  p.v[15] = (uint32_t)k;
  p.v[16] = (uint32_t)n;
  p.v[20] = (uint32_t)sam;
  p.v[21] = (uint32_t)sak;
  p.v[22] = (uint32_t)sbk;
  p.v[23] = (uint32_t)sbn;
  p.v[24] = (uint32_t)act;
  p.v[25] = bias ? 1 : 0;
  DeviceArray out = make_array(m * n);
  DeviceArray none;
  if (!bias) none = empty_bias();
  if (!launch("gemm", kGemm, p, {&a, &b, bias ? bias : &none, &out}, (uint32_t)((n + 15) / 16),
              (uint32_t)((m + 15) / 16)))
    return {};
  return out;
}

DeviceArray column_sums(const DeviceArray &values, std::size_t rows, std::size_t cols) {
  if (!gpu_ok()) return {};
  Params p;
  p.v[14] = (uint32_t)rows;
  p.v[16] = (uint32_t)cols;
  DeviceArray out = make_array(cols);
  if (!launch("colsum", kColSum, p, {&values, &out}, (uint32_t)((cols + 63) / 64), 1)) return {};
  return out;
}

DeviceArray activation_backward(const DeviceArray &grad, const DeviceArray &output,
                                std::size_t count, Act act) {
  if (!gpu_ok()) return {};
  Params p;
  uint32_t gx, gy, stride;
  split_groups(count, 64, gx, gy, stride);
  p.v[13] = stride;
  p.v[14] = (uint32_t)count;
  p.v[24] = (uint32_t)act;
  DeviceArray out = make_array(count);
  if (!launch("act_bwd", kActBackward, p, {&grad, &output, &out}, gx, gy)) return {};
  return out;
}

DeviceArray conv2d_forward(const DeviceArray &input, const DeviceArray &weights,
                           const DeviceArray &bias, const Conv2DShape &s, Act act) {
  if (!gpu_ok()) return {};
  const size_t rows = s.batch * s.output_height * s.output_width;
  if ((rows + 15) / 16 > 65535) return {};
  Params p = conv_params(s);
  p.v[24] = (uint32_t)act;
  DeviceArray out = make_array(rows * s.filters);
  if (!launch("conv_fwd", kConvForward, p, {&input, &weights, &bias, &out},
              (uint32_t)((s.filters + 15) / 16), (uint32_t)((rows + 15) / 16)))
    return {};
  return out;
}

bool conv2d_backward(const DeviceArray &input, const DeviceArray &weights,
                     const DeviceArray &grad_output, const Conv2DShape &s, DeviceArray *grad_input,
                     DeviceArray &grad_weights, DeviceArray &grad_bias) {
  if (!gpu_ok()) return false;
  const size_t filter_size = s.channels * s.kernel_height * s.kernel_width;
  Params p = conv_params(s);

  if (grad_input) {
    *grad_input = make_array(s.batch * s.channels * s.height * s.width);
    for (size_t cy = 0; cy < s.stride_height; ++cy) {
      for (size_t cx = 0; cx < s.stride_width; ++cx) {
        const size_t ny =
            cy < s.height ? (s.height - cy + s.stride_height - 1) / s.stride_height : 0;
        const size_t nx = cx < s.width ? (s.width - cx + s.stride_width - 1) / s.stride_width : 0;
        const size_t rows = s.batch * ny * nx;
        if ((rows + 15) / 16 > 65535) return false;
        Params cp = p;
        cp.v[17] = (uint32_t)cy;
        cp.v[18] = (uint32_t)cx;
        if (!launch("conv_bwd_input", kConvBackInput, cp, {&grad_output, &weights, grad_input},
                    (uint32_t)((s.channels + 15) / 16),
                    (uint32_t)std::max<size_t>(1, (rows + 15) / 16)))
          return false;
      }
    }
  }

  grad_weights = make_array(s.filters * filter_size);
  grad_bias = make_array(s.filters);
  uint32_t gx, gy, stride;
  split_groups(s.filters * filter_size, 1, gx, gy, stride);
  return launch("conv_bwd_weights", kConvBackWeights, p,
                {&grad_output, &input, &grad_weights, &grad_bias}, gx, gy);
}

} // namespace nnw::backend::gpu

#endif
