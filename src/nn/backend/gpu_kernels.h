#pragma once

// WGSL compute kernels used by the GPU backend (gpu_backend.cpp).
//
// Every kernel is compiled together with kCommon, which declares the uniform block `p` that
// mirrors KernelParams in gpu_backend.cpp. Buffers are bound from @binding(1) upwards in the
// order the kernel declares them; binding 0 is always the uniform block.
//
// Tensors use the same row-major layouts as the CPU code:
//   activations  [batch, channels, height, width]  (dense layers: [batch, features])
//   conv weights [filters, channels, kernel_h, kernel_w]
//   dense weights [out_features, in_features]

namespace nnw::backend::gpu {

// Shared by every kernel: the parameter block, the activation functions and the tile helpers.
inline constexpr const char *kCommon = R"(
struct Params {
  // Convolution geometry: batch, input channels/height/width, filters, kernel, output size,
  // stride and padding.
  b: u32, c: u32, h: u32, w: u32,
  f: u32, kh: u32, kw: u32, oh: u32,
  ow: u32, sh: u32, sw: u32, ph: u32,
  pw: u32,
  // Elementwise kernels: the dispatch is 2-D, row_stride is the width of one row of threads.
  row_stride: u32,
  // Matrix shape: C[m, n] = A[m, k] * B[k, n].
  m: u32, k: u32, n: u32,
  // Parity class of the input pixels handled by one conv_backward_input dispatch.
  cy: u32, cx: u32,
  padding: u32,
  // GEMM strides: A[i, j] = a[i * sam + j * sak], B[i, j] = b[i * sbk + j * sbn].
  sam: u32, sak: u32, sbk: u32, sbn: u32,
  // Activation code (see activate) and whether the GEMM adds a bias.
  act: u32, has_bias: u32,
  spare0: u32, spare1: u32,
}
@group(0) @binding(0) var<uniform> p: Params;

// 0 = linear, 1 = ReLU, 2 = sigmoid, 3 = tanh
fn activate(x: f32, act: u32) -> f32 {
  if (act == 1u) {
    return max(x, 0.0);
  }
  if (act == 2u) {
    return 1.0 / (1.0 + exp(-x));
  }
  if (act == 3u) {
    return tanh(x);
  }
  return x;
}

// ---- 16x16 tiles in workgroup memory ----
// Kernels that multiply matrices stage a tile of each operand in workgroup memory, so every
// loaded value is reused 16 times instead of being read again from global memory.

const TILE: u32 = 16u;
var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

fn tile_count(depth: u32) -> u32 {
  return (depth + TILE - 1u) / TILE;
}

// acc + dot(row `ly` of tile_a, column `lx` of tile_b)
fn tile_dot(acc: f32, ly: u32, lx: u32) -> f32 {
  var sum = acc;
  for (var i = 0u; i < TILE; i++) {
    sum += tile_a[ly * TILE + i] * tile_b[i * TILE + lx];
  }
  return sum;
}
)";

// C[m, n] = activation(A * B + bias), with arbitrary strides for A and B.
inline constexpr const char *kGemm = R"(
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  var acc = 0.0;
  for (var tile = 0u; tile < tile_count(p.k); tile++) {
    let a_k = tile * TILE + lid.x;
    let b_k = tile * TILE + lid.y;
    let a_valid = row < p.m && a_k < p.k;
    let b_valid = b_k < p.k && col < p.n;
    tile_a[lid.y * TILE + lid.x] = select(0.0, a[row * p.sam + a_k * p.sak], a_valid);
    tile_b[lid.y * TILE + lid.x] = select(0.0, b[b_k * p.sbk + col * p.sbn], b_valid);
    workgroupBarrier();
    acc = tile_dot(acc, lid.y, lid.x);
    workgroupBarrier();
  }
  if (row < p.m && col < p.n) {
    var value = acc;
    if (p.has_bias != 0u) {
      value += bias[col];
    }
    c[row * p.n + col] = activate(value, p.act);
  }
}
)";

// result = grad * f'(output) for the elementwise activations. `output` holds the
// post-activation values, so the derivatives are expressed in terms of it.
inline constexpr const char *kActivationBackward = R"(
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.y * p.row_stride + gid.x;
  if (index >= p.m) {
    return;
  }
  let y = output[index];
  var derivative = 1.0;
  if (p.act == 1u) {
    derivative = select(0.0, 1.0, y > 0.0);
  }
  if (p.act == 2u) {
    derivative = y * (1.0 - y);
  }
  if (p.act == 3u) {
    derivative = 1.0 - y * y;
  }
  result[index] = grad[index] * derivative;
}
)";

// sums[j] = sum over the rows of values[:, j]  (bias gradients of dense layers).
inline constexpr const char *kColumnSums = R"(
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read_write> sums: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col = gid.x;
  if (col >= p.n) {
    return;
  }
  var acc = 0.0;
  for (var row = 0u; row < p.m; row++) {
    acc += values[row * p.n + col];
  }
  sums[col] = acc;
}
)";

// Convolution forward as an implicit GEMM: rows are (sample, output position), columns are
// filters and the reduction runs over (channel, ky, kx). Patches are gathered on the fly.
inline constexpr const char *kConvForward = R"(
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let filter_index = gid.x;
  let row = gid.y;
  let positions = p.oh * p.ow;
  let rows = p.b * positions;
  let depth = p.c * p.kh * p.kw;

  // Which sample_index and output pixel this row stands for.
  let ox = row % p.ow;
  let oy = (row / p.ow) % p.oh;
  let sample_index = (row / p.ow) / p.oh;

  var acc = 0.0;
  for (var tile = 0u; tile < tile_count(depth); tile++) {
    // Left operand: the input patch element for this row and reduction index.
    let a_k = tile * TILE + lid.x;
    var patch_value = 0.0;
    if (row < rows && a_k < depth) {
      let kx = a_k % p.kw;
      let ky = (a_k / p.kw) % p.kh;
      let channel = (a_k / p.kw) / p.kh;
      let iy = i32(oy * p.sh + ky) - i32(p.ph);
      let ix = i32(ox * p.sw + kx) - i32(p.pw);
      if (iy >= 0 && iy < i32(p.h) && ix >= 0 && ix < i32(p.w)) {
        let input_index = ((sample_index * p.c + channel) * p.h + u32(iy)) * p.w + u32(ix);
        patch_value = input[input_index];
      }
    }
    tile_a[lid.y * TILE + lid.x] = patch_value;

    // Right operand: the filter weight for this reduction index and column.
    let b_k = tile * TILE + lid.y;
    let weight_valid = b_k < depth && filter_index < p.f;
    let weight = weights[filter_index * depth + b_k];
    tile_b[lid.y * TILE + lid.x] = select(0.0, weight, weight_valid);

    workgroupBarrier();
    acc = tile_dot(acc, lid.y, lid.x);
    workgroupBarrier();
  }
  if (row < rows && filter_index < p.f) {
    let index = (sample_index * p.f + filter_index) * positions + oy * p.ow + ox;
    output[index] = activate(acc + bias[filter_index], p.act);
  }
}
)";

// Gradient of the convolution input (a transposed convolution), as an implicit GEMM.
//
// With stride s, an input pixel (iy, ix) is only reached by the kernel taps with
// (iy + pad - ky) divisible by s. Pixels are therefore processed per parity class (cy, cx), one
// dispatch each: inside a class the usable taps are ky = ky0 + s * j with the same ky0 for every
// pixel, so the GEMM has no skipped taps. Rows are (sample_index, pixel of the class), columns are
// input channels and the reduction runs over (filter, j_y, j_x).
inline constexpr const char *kConvBackwardInput = R"(
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_input: array<f32>;

// Number of values start, start + step, ... that are below `extent`.
fn count(extent: u32, start: u32, step: u32) -> u32 {
  return select(0u, (extent - start + step - 1u) / step, start < extent);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let channel = gid.x;
  let row = gid.y;

  // Pixels of this parity class, and the kernel taps that can reach them.
  let rows_y = count(p.h, p.cy, p.sh);
  let rows_x = count(p.w, p.cx, p.sw);
  let first_ky = (p.cy + p.ph) % p.sh;
  let first_kx = (p.cx + p.pw) % p.sw;
  let taps_y = count(p.kh, first_ky, p.sh);
  let taps_x = count(p.kw, first_kx, p.sw);
  let rows = p.b * rows_y * rows_x;
  let depth = p.f * taps_y * taps_x;

  // Which sample_index and input pixel this row stands for.
  var sample_index = 0u;
  var pixel_y = 0u;
  var pixel_x = 0u;
  if (rows_x > 0u && rows_y > 0u) {
    pixel_x = row % rows_x;
    pixel_y = (row / rows_x) % rows_y;
    sample_index = (row / rows_x) / rows_y;
  }
  let iy = pixel_y * p.sh + p.cy;
  let ix = pixel_x * p.sw + p.cx;

  var acc = 0.0;
  for (var tile = 0u; tile < tile_count(depth); tile++) {
    // Left operand: the output gradient that this (filter, tap) sends to the pixel.
    let a_k = tile * TILE + lid.x;
    var gradient = 0.0;
    if (row < rows && a_k < depth) {
      let tap_x = a_k % taps_x;
      let tap_y = (a_k / taps_x) % taps_y;
      let filter_index = (a_k / taps_x) / taps_y;
      let oy_numerator = i32(iy + p.ph) - i32(first_ky + tap_y * p.sh);
      let ox_numerator = i32(ix + p.pw) - i32(first_kx + tap_x * p.sw);
      if (oy_numerator >= 0 && ox_numerator >= 0) {
        let oy = u32(oy_numerator) / p.sh;
        let ox = u32(ox_numerator) / p.sw;
        if (oy < p.oh && ox < p.ow) {
          let output_index = ((sample_index * p.f + filter_index) * p.oh + oy) * p.ow + ox;
          gradient = grad_output[output_index];
        }
      }
    }
    tile_a[lid.y * TILE + lid.x] = gradient;

    // Right operand: the matching filter weight.
    let b_k = tile * TILE + lid.y;
    var weight = 0.0;
    if (b_k < depth && channel < p.c) {
      let tap_x = b_k % taps_x;
      let tap_y = (b_k / taps_x) % taps_y;
      let filter_index = (b_k / taps_x) / taps_y;
      let ky = first_ky + tap_y * p.sh;
      let kx = first_kx + tap_x * p.sw;
      weight = weights[((filter_index * p.c + channel) * p.kh + ky) * p.kw + kx];
    }
    tile_b[lid.y * TILE + lid.x] = weight;

    workgroupBarrier();
    acc = tile_dot(acc, lid.y, lid.x);
    workgroupBarrier();
  }
  if (row < rows && channel < p.c) {
    grad_input[((sample_index * p.c + channel) * p.h + iy) * p.w + ix] = acc;
  }
}
)";

// Gradient of the convolution weights as an implicit GEMM: rows are filters, columns are
// (channel, ky, kx) and the reduction runs over (sample, output position).
//
// The result is small but the reduction is long, so it is split into `m` slices of `k` tiles.
// Each slice is one layer of workgroups and writes its own partial sums; kSumSlices adds them.
inline constexpr const char *kConvBackwardWeights = R"(
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> slice_sums: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let depth = p.c * p.kh * p.kw;
  let positions = p.oh * p.ow;
  let terms = p.b * positions;
  let filter_index = gid.y;
  let tap = gid.x;
  let slice = gid.z;

  let kx = tap % p.kw;
  let ky = (tap / p.kw) % p.kh;
  let channel = (tap / p.kw) / p.kh;

  var acc = 0.0;
  for (var tile = 0u; tile < p.k; tile++) {
    let first = (slice * p.k + tile) * TILE;

    // Left operand: the output gradient of this filter at reduction index a_k.
    let a_k = first + lid.x;
    var gradient = 0.0;
    if (filter_index < p.f && a_k < terms) {
      gradient = grad_output[((a_k / positions) * p.f + filter_index) * positions + a_k % positions];
    }
    tile_a[lid.y * TILE + lid.x] = gradient;

    // Right operand: the input value under this kernel tap at reduction index b_k.
    let b_k = first + lid.y;
    var patch_value = 0.0;
    if (tap < depth && b_k < terms) {
      let ox = b_k % p.ow;
      let oy = (b_k / p.ow) % p.oh;
      let sample_index = b_k / positions;
      let iy = i32(oy * p.sh + ky) - i32(p.ph);
      let ix = i32(ox * p.sw + kx) - i32(p.pw);
      if (iy >= 0 && iy < i32(p.h) && ix >= 0 && ix < i32(p.w)) {
        patch_value = input[((sample_index * p.c + channel) * p.h + u32(iy)) * p.w + u32(ix)];
      }
    }
    tile_b[lid.y * TILE + lid.x] = patch_value;

    workgroupBarrier();
    acc = tile_dot(acc, lid.y, lid.x);
    workgroupBarrier();
  }
  if (filter_index < p.f && tap < depth) {
    slice_sums[(slice * p.f + filter_index) * depth + tap] = acc;
  }
}
)";

// result[i] = sum over the m slices of slice_sums[slice * n + i].
inline constexpr const char *kSumSlices = R"(
@group(0) @binding(1) var<storage, read> slice_sums: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.y * p.row_stride + gid.x;
  if (index >= p.n) {
    return;
  }
  var acc = 0.0;
  for (var slice = 0u; slice < p.m; slice++) {
    acc += slice_sums[slice * p.n + index];
  }
  result[index] = acc;
}
)";

// Gradient of the convolution biases: one workgroup per filter, whose 128 threads split the sum
// of grad_output over (sample, output position) and reduce it in workgroup memory.
inline constexpr const char *kConvBackwardBias = R"(
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_bias: array<f32>;

const THREADS: u32 = 128u;
var<workgroup> thread_sums: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let thread = lid.x;
  let filter_index = wg.x;
  let positions = p.oh * p.ow;
  var acc = 0.0;
  for (var i = thread; i < p.b * positions; i += THREADS) {
    acc += grad_output[((i / positions) * p.f + filter_index) * positions + i % positions];
  }
  thread_sums[thread] = acc;
  workgroupBarrier();
  for (var offset = THREADS / 2u; offset > 0u; offset = offset >> 1u) {
    if (thread < offset) {
      thread_sums[thread] += thread_sums[thread + offset];
    }
    workgroupBarrier();
  }
  if (thread == 0u) {
    grad_bias[filter_index] = thread_sums[0];
  }
}
)";

} // namespace nnw::backend::gpu
