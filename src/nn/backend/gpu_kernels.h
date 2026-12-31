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
  // Training kernels.
  learning_rate: f32, beta1: f32, beta2: f32, epsilon: f32,
  weight_decay: f32, inverse_bias1: f32, inverse_bias2: f32, spare2: f32,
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

// ---- 32x32 blocks for GEMM and convolutions ----
// Reading workgroup memory, not arithmetic, limits the 16x16 tiles: each multiply-add needs two
// loads. Here a workgroup of 8x8 threads computes 32x32 results and every thread owns a 4x4 piece
// of them, so the two vec4 it loads per reduction step feed 16 multiply-adds.
//
// block_a[k * 8 + i] holds rows 4i..4i+3 of the left operand at reduction index k, and
// block_b[k * 8 + j] holds columns 4j..4j+3 of the right operand.

const BLOCK_DEPTH: u32 = 32u;
var<workgroup> block_a: array<vec4<f32>, 256>;
var<workgroup> block_b: array<vec4<f32>, 256>;

// The four rows of the 4x4 piece owned by this thread.
var<private> acc0: vec4<f32>;
var<private> acc1: vec4<f32>;
var<private> acc2: vec4<f32>;
var<private> acc3: vec4<f32>;

// Row and column offsets of a 4x4 piece.
const LANES = vec4<u32>(0u, 1u, 2u, 3u);

// Coordinate given to rows and columns past the end, so every bounds check reads them as zero.
const OUTSIDE = vec4<i32>(-1000000);

// Adds the staged block to the piece of this thread: acc += rows of A * columns of B.
fn accumulate_block(lid: vec3<u32>) {
  var row0 = acc0;
  var row1 = acc1;
  var row2 = acc2;
  var row3 = acc3;
  for (var k = 0u; k < BLOCK_DEPTH; k++) {
    let a = block_a[k * 8u + lid.y];
    let b = block_b[k * 8u + lid.x];
    row0 = fma(vec4<f32>(a.x), b, row0);
    row1 = fma(vec4<f32>(a.y), b, row1);
    row2 = fma(vec4<f32>(a.z), b, row2);
    row3 = fma(vec4<f32>(a.w), b, row3);
  }
  acc0 = row0;
  acc1 = row1;
  acc2 = row2;
  acc3 = row3;
}
)";

// C[m, n] = activation(A * B + bias), with arbitrary strides for A and B.
// Uses the same 32x32 vec4 register-blocked accumulation as the convolutions (8x8 threads,
// each owning a 4x4 output tile).
inline constexpr const char *kGemm = R"(
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

fn a_at(row: u32, col: u32) -> f32 {
  if (row < p.m && col < p.k) { return a[row * p.sam + col * p.sak]; }
  return 0.0;
}

fn b_at(row: u32, col: u32) -> f32 {
  if (row < p.k && col < p.n) { return b[row * p.sbk + col * p.sbn]; }
  return 0.0;
}

fn store_row(row: u32, col_base: u32, values: vec4<f32>) {
  if (row >= p.m) { return; }
  for (var i = 0u; i < 4u; i++) {
    let col = col_base + i;
    if (col < p.n) {
      var v = values[i];
      if (p.has_bias != 0u) { v += bias[col]; }
      c[row * p.n + col] = activate(v, p.act);
    }
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let row_base = wg.y * 32u + lid.y * 4u;
  let col_base = wg.x * 32u + lid.x * 4u;
  acc0 = vec4<f32>(0.0);
  acc1 = vec4<f32>(0.0);
  acc2 = vec4<f32>(0.0);
  acc3 = vec4<f32>(0.0);

  let blocks = (p.k + BLOCK_DEPTH - 1u) / BLOCK_DEPTH;
  for (var blk = 0u; blk < blocks; blk++) {
    let k_base = blk * BLOCK_DEPTH;
    for (var s = 0u; s < 4u; s++) {
      let ak = lid.x * 4u + s;
      let ka = k_base + ak;
      block_a[ak * 8u + lid.y] = vec4<f32>(
          a_at(row_base + 0u, ka), a_at(row_base + 1u, ka),
          a_at(row_base + 2u, ka), a_at(row_base + 3u, ka));

      let bk = lid.y * 4u + s;
      let kb = k_base + bk;
      block_b[bk * 8u + lid.x] = vec4<f32>(
          b_at(kb, col_base + 0u), b_at(kb, col_base + 1u),
          b_at(kb, col_base + 2u), b_at(kb, col_base + 3u));
    }
    workgroupBarrier();
    accumulate_block(lid);
    workgroupBarrier();
  }

  store_row(row_base + 0u, col_base, acc0);
  store_row(row_base + 1u, col_base, acc1);
  store_row(row_base + 2u, col_base, acc2);
  store_row(row_base + 3u, col_base, acc3);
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
// filters and the reduction runs over (kernel tap, channel). Patches are gathered on the fly.
inline constexpr const char *kConvForward = R"(
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

// Where the patches of this thread's four rows start: sample offset, top and left pixel.
var<private> sample_start: vec4<u32>;
var<private> top: vec4<i32>;
var<private> left_edge: vec4<i32>;
var<private> first_filter: u32;

fn input_at(start: u32, channel: u32, iy: i32, ix: i32) -> f32 {
  if (iy < 0 || ix < 0 || iy >= i32(p.h) || ix >= i32(p.w)) {
    return 0.0;
  }
  return input[start + (channel * p.h + u32(iy)) * p.w + u32(ix)];
}

// Patch elements of the four rows at reduction index k.
fn left(k: u32) -> vec4<f32> {
  if (k >= p.c * p.kh * p.kw) {
    return vec4<f32>(0.0);
  }
  let channel = k % p.c;
  let tap = k / p.c;
  let iy = top + i32(tap / p.kw);
  let ix = left_edge + i32(tap % p.kw);
  return vec4<f32>(input_at(sample_start.x, channel, iy.x, ix.x),
                   input_at(sample_start.y, channel, iy.y, ix.y),
                   input_at(sample_start.z, channel, iy.z, ix.z),
                   input_at(sample_start.w, channel, iy.w, ix.w));
}

fn weight_at(filter_index: u32, offset: u32) -> f32 {
  if (filter_index >= p.f) {
    return 0.0;
  }
  return weights[filter_index * p.c * p.kh * p.kw + offset];
}

// Weights of the four filters at reduction index k.
fn right(k: u32) -> vec4<f32> {
  if (k >= p.c * p.kh * p.kw) {
    return vec4<f32>(0.0);
  }
  let offset = (k % p.c) * p.kh * p.kw + k / p.c;
  return vec4<f32>(weight_at(first_filter, offset), weight_at(first_filter + 1u, offset),
                   weight_at(first_filter + 2u, offset), weight_at(first_filter + 3u, offset));
}

fn store(row: u32, values: vec4<f32>) {
  let positions = p.oh * p.ow;
  if (row >= p.b * positions) {
    return;
  }
  for (var i = 0u; i < 4u; i++) {
    let filter_index = first_filter + i;
    if (filter_index < p.f) {
      let index = ((row / positions) * p.f + filter_index) * positions + row % positions;
      output[index] = activate(values[i] + bias[filter_index], p.act);
    }
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let depth = p.c * p.kh * p.kw;
  let positions = p.oh * p.ow;
  let rows = gid.y * 4u + LANES;
  let position = rows % positions;
  first_filter = gid.x * 4u;
  sample_start = (rows / positions) * (p.c * p.h * p.w);
  top = select(OUTSIDE, vec4<i32>((position / p.ow) * p.sh) - i32(p.ph),
               rows < vec4<u32>(p.b * positions));
  left_edge = vec4<i32>((position % p.ow) * p.sw) - i32(p.pw);

  // Loop bounds must come from uniforms: browsers reject barriers under any other control flow.
  for (var block = 0u; block < (depth + BLOCK_DEPTH - 1u) / BLOCK_DEPTH; block++) {
    let first = block * BLOCK_DEPTH;
    for (var i = 0u; i < 4u; i++) {
      let a_k = lid.x * 4u + i;
      let b_k = lid.y * 4u + i;
      block_a[a_k * 8u + lid.y] = left(first + a_k);
      block_b[b_k * 8u + lid.x] = right(first + b_k);
    }
    workgroupBarrier();
    accumulate_block(lid);
    workgroupBarrier();
  }

  store(rows.x, acc0);
  store(rows.y, acc1);
  store(rows.z, acc2);
  store(rows.w, acc3);
}
)";

// Gradient of the convolution input (a transposed convolution), as an implicit GEMM.
//
// With stride s, an input pixel (iy, ix) is only reached by the kernel taps with
// (iy + pad - ky) divisible by s. Pixels are therefore processed per parity class (cy, cx), one
// dispatch each: inside a class the usable taps are ky = ky0 + s * j with the same ky0 for every
// pixel, so the GEMM has no skipped taps. Rows are (sample_index, pixel of the class), columns are
// input channels and the reduction runs over (j_y, j_x, filter).
inline constexpr const char *kConvBackwardInput = R"(
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_input: array<f32>;

// Of this thread's four rows: sample offset, and the output pixel times the stride reached by
// the first tap (it moves back one stride per tap).
var<private> sample_start: vec4<u32>;
var<private> reach_y: vec4<i32>;
var<private> reach_x: vec4<i32>;
var<private> first_channel: u32;

// Number of values start, start + step, ... that are below `extent`.
fn count(extent: u32, start: u32, step: u32) -> u32 {
  return select(0u, (extent - start + step - 1u) / step, start < extent);
}

// The kernel taps that can reach this parity class: how many, and the first one.
fn taps() -> vec2<u32> {
  let first = first_tap();
  return vec2<u32>(count(p.kh, first.x, p.sh), count(p.kw, first.y, p.sw));
}

fn first_tap() -> vec2<u32> {
  return vec2<u32>((p.cy + p.ph) % p.sh, (p.cx + p.pw) % p.sw);
}

fn gradient_at(start: u32, filter_index: u32, y: i32, x: i32) -> f32 {
  if (y < 0 || x < 0) {
    return 0.0;
  }
  let oy = u32(y) / p.sh;
  let ox = u32(x) / p.sw;
  if (oy >= p.oh || ox >= p.ow) {
    return 0.0;
  }
  return grad_output[start + (filter_index * p.oh + oy) * p.ow + ox];
}

// Output gradients that the (tap, filter) of reduction index k sends to the four pixels.
fn left(k: u32) -> vec4<f32> {
  let usable = taps();
  if (k >= p.f * usable.x * usable.y) {
    return vec4<f32>(0.0);
  }
  let filter_index = k % p.f;
  let tap = k / p.f;
  let y = reach_y - i32((tap / usable.y) * p.sh);
  let x = reach_x - i32((tap % usable.y) * p.sw);
  return vec4<f32>(gradient_at(sample_start.x, filter_index, y.x, x.x),
                   gradient_at(sample_start.y, filter_index, y.y, x.y),
                   gradient_at(sample_start.z, filter_index, y.z, x.z),
                   gradient_at(sample_start.w, filter_index, y.w, x.w));
}

fn weight_at(channel: u32, filter_index: u32, offset: u32) -> f32 {
  if (channel >= p.c) {
    return 0.0;
  }
  return weights[(filter_index * p.c + channel) * p.kh * p.kw + offset];
}

// The matching weights of the four channels.
fn right(k: u32) -> vec4<f32> {
  let usable = taps();
  if (k >= p.f * usable.x * usable.y) {
    return vec4<f32>(0.0);
  }
  let filter_index = k % p.f;
  let tap = k / p.f;
  let first = first_tap();
  let offset = (first.x + (tap / usable.y) * p.sh) * p.kw + first.y + (tap % usable.y) * p.sw;
  return vec4<f32>(weight_at(first_channel, filter_index, offset),
                   weight_at(first_channel + 1u, filter_index, offset),
                   weight_at(first_channel + 2u, filter_index, offset),
                   weight_at(first_channel + 3u, filter_index, offset));
}

fn store(valid: bool, sample_index: u32, iy: u32, ix: u32, values: vec4<f32>) {
  if (!valid) {
    return;
  }
  for (var i = 0u; i < 4u; i++) {
    let channel = first_channel + i;
    if (channel < p.c) {
      grad_input[((sample_index * p.c + channel) * p.h + iy) * p.w + ix] = values[i];
    }
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  // Pixels of this parity class, and the kernel taps that can reach them.
  let rows_y = count(p.h, p.cy, p.sh);
  let rows_x = count(p.w, p.cx, p.sw);
  if (rows_y == 0u || rows_x == 0u) {
    return;
  }
  let usable = taps();
  let depth = p.f * usable.x * usable.y;
  let first = first_tap();

  let rows = gid.y * 4u + LANES;
  let valid = rows < vec4<u32>(p.b * rows_y * rows_x);
  let sample_index = rows / (rows_x * rows_y);
  let iy = ((rows / rows_x) % rows_y) * p.sh + p.cy;
  let ix = (rows % rows_x) * p.sw + p.cx;
  first_channel = gid.x * 4u;
  sample_start = sample_index * (p.f * p.oh * p.ow);
  reach_y = select(OUTSIDE, vec4<i32>(iy + p.ph) - i32(first.x), valid);
  reach_x = vec4<i32>(ix + p.pw) - i32(first.y);

  // Loop bounds must come from uniforms: browsers reject barriers under any other control flow.
  for (var block = 0u; block < (depth + BLOCK_DEPTH - 1u) / BLOCK_DEPTH; block++) {
    let first = block * BLOCK_DEPTH;
    for (var i = 0u; i < 4u; i++) {
      let a_k = lid.x * 4u + i;
      let b_k = lid.y * 4u + i;
      block_a[a_k * 8u + lid.y] = left(first + a_k);
      block_b[b_k * 8u + lid.x] = right(first + b_k);
    }
    workgroupBarrier();
    accumulate_block(lid);
    workgroupBarrier();
  }

  store(valid.x, sample_index.x, iy.x, ix.x, acc0);
  store(valid.y, sample_index.y, iy.y, ix.y, acc1);
  store(valid.z, sample_index.z, iy.z, ix.z, acc2);
  store(valid.w, sample_index.w, iy.w, ix.w, acc3);
}
)";

// Gradient of the convolution weights as an implicit GEMM: rows are filters, columns are
// (channel, ky, kx) and the reduction runs over (sample, output position).
//
// The result is small but the reduction is long, so it is split into `m` slices of `k` blocks.
// Each slice is one layer of workgroups and writes its own partial sums; kSumSlices adds them.
inline constexpr const char *kConvBackwardWeights = R"(
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> slice_sums: array<f32>;

var<private> first_filter: u32;
// Channel and kernel tap (minus the padding) of this thread's four columns.
var<private> channels: vec4<u32>;
var<private> tap_y: vec4<i32>;
var<private> tap_x: vec4<i32>;

fn gradient_at(filter_index: u32, sample_index: u32, position: u32) -> f32 {
  if (filter_index >= p.f) {
    return 0.0;
  }
  return grad_output[(sample_index * p.f + filter_index) * p.oh * p.ow + position];
}

// Output gradients of the four filters at reduction index k.
fn left(k: u32) -> vec4<f32> {
  let positions = p.oh * p.ow;
  if (k >= p.b * positions) {
    return vec4<f32>(0.0);
  }
  let sample_index = k / positions;
  let position = k % positions;
  return vec4<f32>(gradient_at(first_filter, sample_index, position),
                   gradient_at(first_filter + 1u, sample_index, position),
                   gradient_at(first_filter + 2u, sample_index, position),
                   gradient_at(first_filter + 3u, sample_index, position));
}

fn input_at(sample_index: u32, channel: u32, iy: i32, ix: i32) -> f32 {
  if (iy < 0 || ix < 0 || iy >= i32(p.h) || ix >= i32(p.w)) {
    return 0.0;
  }
  return input[((sample_index * p.c + channel) * p.h + u32(iy)) * p.w + u32(ix)];
}

// Input values under the four kernel taps at reduction index k.
fn right(k: u32) -> vec4<f32> {
  let positions = p.oh * p.ow;
  if (k >= p.b * positions) {
    return vec4<f32>(0.0);
  }
  let sample_index = k / positions;
  let position = k % positions;
  let iy = tap_y + i32((position / p.ow) * p.sh);
  let ix = tap_x + i32((position % p.ow) * p.sw);
  return vec4<f32>(input_at(sample_index, channels.x, iy.x, ix.x),
                   input_at(sample_index, channels.y, iy.y, ix.y),
                   input_at(sample_index, channels.z, iy.z, ix.z),
                   input_at(sample_index, channels.w, iy.w, ix.w));
}

fn store(slice: u32, filter_index: u32, values: vec4<f32>, columns: vec4<u32>) {
  let depth = p.c * p.kh * p.kw;
  if (filter_index >= p.f) {
    return;
  }
  for (var i = 0u; i < 4u; i++) {
    if (columns[i] < depth) {
      slice_sums[(slice * p.f + filter_index) * depth + columns[i]] = values[i];
    }
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let columns = gid.x * 4u + LANES;
  first_filter = gid.y * 4u;
  channels = columns / (p.kh * p.kw);
  tap_y = select(OUTSIDE, vec4<i32>((columns / p.kw) % p.kh) - i32(p.ph),
                 columns < vec4<u32>(p.c * p.kh * p.kw));
  tap_x = vec4<i32>(columns % p.kw) - i32(p.pw);

  // Loop bounds must come from uniforms: browsers reject barriers under any other control flow.
  for (var block = 0u; block < p.k; block++) {
    let first = (gid.z * p.k + block) * BLOCK_DEPTH;
    for (var i = 0u; i < 4u; i++) {
      let a_k = lid.x * 4u + i;
      let b_k = lid.y * 4u + i;
      block_a[a_k * 8u + lid.y] = left(first + a_k);
      block_b[b_k * 8u + lid.x] = right(first + b_k);
    }
    workgroupBarrier();
    accumulate_block(lid);
    workgroupBarrier();
  }

  store(gid.z, first_filter, acc0, columns);
  store(gid.z, first_filter + 1u, acc1, columns);
  store(gid.z, first_filter + 2u, acc2, columns);
  store(gid.z, first_filter + 3u, acc3, columns);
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

// Gradient of a mean loss with respect to the predictions, and the loss itself as one partial sum
// per workgroup (of up to 4096 values), which the CPU adds up. p.act selects the loss:
// 0 = mean squared error, 1 = binary cross-entropy.
inline constexpr const char *kLoss = R"(
@group(0) @binding(1) var<storage, read> predicted: array<f32>;
@group(0) @binding(2) var<storage, read> expected: array<f32>;
@group(0) @binding(3) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(4) var<storage, read_write> partial_sums: array<f32>;

const THREADS: u32 = 64u;
const VALUES_PER_THREAD: u32 = 64u;
var<workgroup> thread_sums: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let thread = lid.x;
  let first = (wg.x * THREADS + thread) * VALUES_PER_THREAD;
  let scale = 1.0 / f32(p.n);
  var acc = 0.0;
  for (var i = first; i < min(first + VALUES_PER_THREAD, p.n); i++) {
    let y = expected[i];
    if (p.act == 0u) {
      let difference = predicted[i] - y;
      acc += difference * difference;
      gradient[i] = 2.0 * difference * scale;
    } else {
      let x = clamp(predicted[i], p.epsilon, 1.0 - p.epsilon);
      acc += -y * log(x) - (1.0 - y) * log(1.0 - x);
      gradient[i] = (x - y) / (x * (1.0 - x)) * scale;
    }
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
    partial_sums[wg.x] = thread_sums[0];
  }
}
)";

// new_value = value - learning_rate * gradient
inline constexpr const char *kSgd = R"(
@group(0) @binding(1) var<storage, read> value: array<f32>;
@group(0) @binding(2) var<storage, read> gradient: array<f32>;
@group(0) @binding(3) var<storage, read_write> new_value: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * p.row_stride + gid.x;
  if (i < p.n) {
    new_value[i] = value[i] - p.learning_rate * gradient[i];
  }
}
)";

// One AdamW step; the same arithmetic as adamw_update in optimizer_backend.cpp.
inline constexpr const char *kAdamW = R"(
@group(0) @binding(1) var<storage, read> value: array<f32>;
@group(0) @binding(2) var<storage, read> gradient: array<f32>;
@group(0) @binding(3) var<storage, read> first_moment: array<f32>;
@group(0) @binding(4) var<storage, read> second_moment: array<f32>;
@group(0) @binding(5) var<storage, read_write> new_value: array<f32>;
@group(0) @binding(6) var<storage, read_write> new_first_moment: array<f32>;
@group(0) @binding(7) var<storage, read_write> new_second_moment: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * p.row_stride + gid.x;
  if (i >= p.n) {
    return;
  }
  let g = gradient[i];
  let m = p.beta1 * first_moment[i] + (1.0 - p.beta1) * g;
  let v = p.beta2 * second_moment[i] + (1.0 - p.beta2) * g * g;
  let step = m * p.inverse_bias1 / (sqrt(v * p.inverse_bias2) + p.epsilon);
  new_first_moment[i] = m;
  new_second_moment[i] = v;
  new_value[i] = value[i] - p.learning_rate * (step + p.weight_decay * value[i]);
}
)";

// MaxPool2D forward: stores winning input indices as bitcast<f32>(u32) so DeviceArray works as-is.
inline constexpr const char *kMaxPool2DForward = R"(
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> winners: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.y * p.row_stride + gid.x;
  let total = p.b * p.c * p.oh * p.ow;
  if (idx >= total) { return; }

  let ox = idx % p.ow;
  let tmp = idx / p.ow;
  let oy = tmp % p.oh;
  let plane = tmp / p.oh;
  let plane_base = plane * p.h * p.w;

  let base_y = oy * p.sh;
  let base_x = ox * p.sw;
  var best_idx = plane_base + base_y * p.w + base_x;
  var best_val = input[best_idx];

  for (var ky = 0u; ky < p.kh; ky++) {
    for (var kx = 0u; kx < p.kw; kx++) {
      let cur_idx = plane_base + (base_y + ky) * p.w + (base_x + kx);
      let v = input[cur_idx];
      if (v > best_val) {
        best_val = v;
        best_idx = cur_idx;
      }
    }
  }
  output[idx] = best_val;
  winners[idx] = bitcast<f32>(best_idx);
}
)";

// MaxPool2D backward: gather gradients per input position (atomic-free, handles overlapping
// windows).
inline constexpr const char *kMaxPool2DBackward = R"(
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read> winners: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_input: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let in_idx = gid.y * p.row_stride + gid.x;
  let total = p.b * p.c * p.h * p.w;
  if (in_idx >= total) { return; }

  let ix = in_idx % p.w;
  let tmp = in_idx / p.w;
  let iy = tmp % p.h;
  let plane = tmp / p.h;
  let out_base = plane * p.oh * p.ow;

  let oy_start = select(0u, (iy - p.kh) / p.sh + 1u, iy >= p.kh);
  let oy_end = min(iy / p.sh + 1u, p.oh);
  let ox_start = select(0u, (ix - p.kw) / p.sw + 1u, ix >= p.kw);
  let ox_end = min(ix / p.sw + 1u, p.ow);

  var sum = 0.0;
  for (var oy = oy_start; oy < oy_end; oy++) {
    for (var ox = ox_start; ox < ox_end; ox++) {
      let out_idx = out_base + oy * p.ow + ox;
      if (bitcast<u32>(winners[out_idx]) == in_idx) {
        sum += grad_output[out_idx];
      }
    }
  }
  grad_input[in_idx] = sum;
}
)";

// LayerNorm forward: one workgroup of 64 threads per sample row.
inline constexpr const char *kLayerNormForward = R"(
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<storage, read_write> normalized: array<f32>;
@group(0) @binding(6) var<storage, read_write> inv_std_out: array<f32>;

var<workgroup> ln_scratch: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wg.x;
  if (row >= p.m) { return; }
  let base = row * p.n;
  let tid = lid.x;

  var local_sum = 0.0;
  for (var i = tid; i < p.n; i += 64u) { local_sum += input[base + i]; }
  ln_scratch[tid] = local_sum;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) { ln_scratch[tid] += ln_scratch[tid + s]; }
    workgroupBarrier();
  }
  let mean = ln_scratch[0] / f32(p.n);

  var local_var = 0.0;
  for (var i = tid; i < p.n; i += 64u) {
    let d = input[base + i] - mean;
    local_var += d * d;
  }
  ln_scratch[tid] = local_var;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) { ln_scratch[tid] += ln_scratch[tid + s]; }
    workgroupBarrier();
  }
  let inv_std = inverseSqrt(ln_scratch[0] / f32(p.n) + p.epsilon);
  if (tid == 0u) { inv_std_out[row] = inv_std; }

  for (var i = tid; i < p.n; i += 64u) {
    let xh = (input[base + i] - mean) * inv_std;
    normalized[base + i] = xh;
    output[base + i] = xh * gamma[i] + beta[i];
  }
}
)";

// LayerNorm backward input gradient: one workgroup of 64 threads per sample row.
inline constexpr const char *kLayerNormBackwardInput = R"(
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read> normalized: array<f32>;
@group(0) @binding(3) var<storage, read> gamma: array<f32>;
@group(0) @binding(4) var<storage, read> inv_std_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_input: array<f32>;

var<workgroup> ln_s1: array<f32, 64>;
var<workgroup> ln_s2: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wg.x;
  if (row >= p.m) { return; }
  let base = row * p.n;
  let tid = lid.x;

  var s1 = 0.0;
  var s2 = 0.0;
  for (var i = tid; i < p.n; i += 64u) {
    let dxhat = grad_output[base + i] * gamma[i];
    s1 += dxhat;
    s2 += dxhat * normalized[base + i];
  }
  ln_s1[tid] = s1;
  ln_s2[tid] = s2;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) {
      ln_s1[tid] += ln_s1[tid + s];
      ln_s2[tid] += ln_s2[tid + s];
    }
    workgroupBarrier();
  }
  let mean1 = ln_s1[0] / f32(p.n);
  let mean2 = ln_s2[0] / f32(p.n);
  let scale = inv_std_in[row];

  for (var i = tid; i < p.n; i += 64u) {
    let dxhat = grad_output[base + i] * gamma[i];
    grad_input[base + i] = scale * (dxhat - mean1 - normalized[base + i] * mean2);
  }
}
)";

// LayerNorm backward parameter gradients (dgamma, dbeta): one thread per feature.
inline constexpr const char *kLayerNormBackwardParams = R"(
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read> normalized: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_gamma: array<f32>;
@group(0) @binding(4) var<storage, read_write> grad_beta: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col = gid.x;
  if (col >= p.n) { return; }
  var dg = 0.0;
  var db = 0.0;
  for (var row = 0u; row < p.m; row++) {
    let idx = row * p.n + col;
    let dy = grad_output[idx];
    dg += dy * normalized[idx];
    db += dy;
  }
  grad_gamma[col] = dg;
  grad_beta[col] = db;
}
)";

} // namespace nnw::backend::gpu
