// Fused sparse CSR residual accumulation kernel for Metal (Zen 7 low-bit residual linear):
//   Y[m, n] += gain * sum_{p = row_ptr[n] .. row_ptr[n+1]} X[m, col_idx[p]] * values[p]
//
// Accumulates in FP32 without materializing the dense [N, K] residual matrix S.

#include "bf16.metal"
#include "utils.metal"
#include <metal_stdlib>
using namespace metal;

[[kernel]] void csr_residual_add_f32(
    const device float *x [[buffer(0)]],
    const device uint *row_ptr [[buffer(1)]],
    const device uint *col_idx [[buffer(2)]],
    const device float *values [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant uint &m_rows [[buffer(5)]],
    constant uint &n_out [[buffer(6)]],
    constant uint &k_in [[buffer(7)]],
    constant float &gain [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint n = gid.x;
  uint m = gid.y;
  if (n >= n_out || m >= m_rows) {
    return;
  }
  uint start = row_ptr[n];
  uint end = row_ptr[n + 1];
  if (start >= end) {
    return;
  }
  uint x_base = m * k_in;
  float acc = 0.0f;
  for (uint idx = start; idx < end; ++idx) {
    acc += x[x_base + col_idx[idx]] * values[idx];
  }
  y[m * n_out + n] += gain * acc;
}

[[kernel]] void csr_residual_add_f16(
    const device half *x [[buffer(0)]],
    const device uint *row_ptr [[buffer(1)]],
    const device uint *col_idx [[buffer(2)]],
    const device float *values [[buffer(3)]],
    device half *y [[buffer(4)]],
    constant uint &m_rows [[buffer(5)]],
    constant uint &n_out [[buffer(6)]],
    constant uint &k_in [[buffer(7)]],
    constant float &gain [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint n = gid.x;
  uint m = gid.y;
  if (n >= n_out || m >= m_rows) {
    return;
  }
  uint start = row_ptr[n];
  uint end = row_ptr[n + 1];
  if (start >= end) {
    return;
  }
  uint x_base = m * k_in;
  float acc = 0.0f;
  for (uint idx = start; idx < end; ++idx) {
    acc += float(x[x_base + col_idx[idx]]) * values[idx];
  }
  uint y_idx = m * n_out + n;
  y[y_idx] = half(float(y[y_idx]) + gain * acc);
}

[[kernel]] void csr_residual_add_bf16(
    const device bfloat16_t *x [[buffer(0)]],
    const device uint *row_ptr [[buffer(1)]],
    const device uint *col_idx [[buffer(2)]],
    const device float *values [[buffer(3)]],
    device bfloat16_t *y [[buffer(4)]],
    constant uint &m_rows [[buffer(5)]],
    constant uint &n_out [[buffer(6)]],
    constant uint &k_in [[buffer(7)]],
    constant float &gain [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint n = gid.x;
  uint m = gid.y;
  if (n >= n_out || m >= m_rows) {
    return;
  }
  uint start = row_ptr[n];
  uint end = row_ptr[n + 1];
  if (start >= end) {
    return;
  }
  uint x_base = m * k_in;
  float acc = 0.0f;
  for (uint idx = start; idx < end; ++idx) {
    acc += float(x[x_base + col_idx[idx]]) * values[idx];
  }
  uint y_idx = m * n_out + n;
  y[y_idx] = bfloat16_t(float(y[y_idx]) + gain * acc);
}
