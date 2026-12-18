/*
 * Custom GEMV/GEMM CUDA Kernel for small batch sizes
 *
 * Optimized for LLM decode-phase inference (batch_size=1-8).
 * Computes: Y = X @ A^T + bias where:
 *   - A: [M, K] weight matrix (row-major)
 *   - X: [B, K] input matrix (B = batch size, 1-8)
 *   - bias: [M] optional bias vector
 *   - Y: [B, M] output matrix
 *
 * Design:
 *   - Simple loop without heavy unrolling
 *   - Vectorized loads (float2, half2, nv_bfloat162)
 *   - __ldg() for read-only cache path
 *   - Warp-level reduction using XOR shuffle
 *   - Supports batch sizes 1-8 efficiently
 */

#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32
#define MAX_BATCH_SIZE 8

// Warp-level reduction sum using XOR shuffle (butterfly pattern)
__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
    val += __shfl_xor_sync(0xffffffff, val, offset);
  }
  return val;
}

// Type conversion helpers
__device__ __forceinline__ float to_float(float x) { return x; }
__device__ __forceinline__ float to_float(__half x) { return __half2float(x); }
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ float to_float(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
#endif

// ============================================================================
// Batched GEMV Kernel - supports batch sizes 1-8
// ============================================================================

template <typename T, typename Vec2, int BLOCK_SIZE, int BATCH_SIZE>
__global__ void
gemv_kernel_batched(const T *__restrict__ A,    // [M, K] weights (row-major)
                    const T *__restrict__ X,    // [B, K] input matrix
                    const T *__restrict__ bias, // [M] optional bias
                    T *__restrict__ Y,          // [B, M] output matrix
                    int M, int K, bool has_bias) {
  const int row = blockIdx.x;
  if (row >= M)
    return;

  const int tid = threadIdx.x;
  const int K2 = K / 2;

  // Static shared memory for block-level reduction
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
  __shared__ float warp_sums[NUM_WARPS][BATCH_SIZE];

  // Direct pointer to weight row (size_t prevents 32-bit overflow on large vocab matrices)
  const Vec2 *A_vec = reinterpret_cast<const Vec2 *>(A + (size_t)row * (size_t)K);

  // Accumulators for each batch element
  float acc[BATCH_SIZE];
#pragma unroll
  for (int b = 0; b < BATCH_SIZE; b++) {
    acc[b] = 0.0f;
  }

  // Main loop over K dimension
  for (int col2 = tid; col2 < K2; col2 += BLOCK_SIZE) {
    Vec2 a_val = __ldg(A_vec + col2);

// Process each batch element
#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      const Vec2 *x_vec = reinterpret_cast<const Vec2 *>(X + (size_t)b * (size_t)K);
      Vec2 x_val = __ldg(x_vec + col2);

      if constexpr (std::is_same_v<T, float>) {
        acc[b] = fmaf(a_val.x, x_val.x, acc[b]);
        acc[b] = fmaf(a_val.y, x_val.y, acc[b]);
      } else if constexpr (std::is_same_v<T, __half>) {
        float2 a_f = __half22float2(a_val);
        float2 x_f = __half22float2(x_val);
        acc[b] = fmaf(a_f.x, x_f.x, acc[b]);
        acc[b] = fmaf(a_f.y, x_f.y, acc[b]);
      }
#if __CUDA_ARCH__ >= 800
      else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        float2 a_f = __bfloat1622float2(a_val);
        float2 x_f = __bfloat1622float2(x_val);
        acc[b] = fmaf(a_f.x, x_f.x, acc[b]);
        acc[b] = fmaf(a_f.y, x_f.y, acc[b]);
      }
#endif
    }
  }

  // Handle remainder if K is odd
  if (K % 2 != 0 && tid == 0) {
    int last_idx = K - 1;
    float a_last = to_float(__ldg(A + (size_t)row * (size_t)K + last_idx));
#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      float x_last = to_float(__ldg(X + (size_t)b * (size_t)K + last_idx));
      acc[b] = fmaf(a_last, x_last, acc[b]);
    }
  }

// Warp-level reduction for each batch element
#pragma unroll
  for (int b = 0; b < BATCH_SIZE; b++) {
    acc[b] = warp_reduce_sum(acc[b]);
  }

  // Block-level reduction via shared memory
  if constexpr (BLOCK_SIZE > WARP_SIZE) {
    int warp_id = tid / WARP_SIZE;
    int lane_id = tid % WARP_SIZE;

    if (lane_id == 0) {
#pragma unroll
      for (int b = 0; b < BATCH_SIZE; b++) {
        warp_sums[warp_id][b] = acc[b];
      }
    }
    __syncthreads();

    if (warp_id == 0) {
#pragma unroll
      for (int b = 0; b < BATCH_SIZE; b++) {
        acc[b] = (lane_id < NUM_WARPS) ? warp_sums[lane_id][b] : 0.0f;
        acc[b] = warp_reduce_sum(acc[b]);
      }
    }
  }

  // Thread 0 writes the final results
  if (tid == 0) {
    float bias_val = has_bias ? to_float(__ldg(bias + row)) : 0.0f;

#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      float result = acc[b] + bias_val;

      if constexpr (std::is_same_v<T, float>) {
        Y[(size_t)b * (size_t)M + (size_t)row] = result;
      } else if constexpr (std::is_same_v<T, __half>) {
        Y[(size_t)b * (size_t)M + (size_t)row] = __float2half(result);
      }
#if __CUDA_ARCH__ >= 800
      else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        Y[(size_t)b * (size_t)M + (size_t)row] = __float2bfloat16(result);
      }
#endif
    }
  }
}

// ============================================================================
// High-Bandwidth 16-Byte Vectorized (uint4 = 8x BF16/F16) GEMV Kernels
// ============================================================================

template <typename T>
__device__ __forceinline__ void unpack_u4_f2(const uint4 &v, float2 &p0,
                                             float2 &p1, float2 &p2,
                                             float2 &p3) {
  if constexpr (std::is_same_v<T, __half>) {
    const __half2 *h = reinterpret_cast<const __half2 *>(&v);
    p0 = __half22float2(h[0]);
    p1 = __half22float2(h[1]);
    p2 = __half22float2(h[2]);
    p3 = __half22float2(h[3]);
  }
#if __CUDA_ARCH__ >= 800
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const __nv_bfloat162 *bf = reinterpret_cast<const __nv_bfloat162 *>(&v);
    p0 = __bfloat1622float2(bf[0]);
    p1 = __bfloat1622float2(bf[1]);
    p2 = __bfloat1622float2(bf[2]);
    p3 = __bfloat1622float2(bf[3]);
  }
#endif
}

// Warp-per-row 16-byte vectorized GEMV: 4 warps/block (4 rows/block),
// zero shared memory, zero __syncthreads(), 512B coalesced warp loads.
template <typename T, int ROWS_PER_BLOCK, int BATCH_SIZE>
__global__ void
gemv_kernel_u4_warp(const T *__restrict__ A, const T *__restrict__ X,
                    const T *__restrict__ bias, T *__restrict__ Y, int M,
                    int K, bool has_bias) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * ROWS_PER_BLOCK + warp_in_block;
  if (row >= M)
    return;

  const int K8 = K >> 3;
  const uint4 *A_u4 =
      reinterpret_cast<const uint4 *>(A + (size_t)row * (size_t)K);

  float acc[BATCH_SIZE];
#pragma unroll
  for (int b = 0; b < BATCH_SIZE; b++) {
    acc[b] = 0.0f;
  }

  for (int col = lane; col < K8; col += WARP_SIZE) {
    uint4 a_raw = __ldg(A_u4 + col);
    float2 a0, a1, a2, a3;
    unpack_u4_f2<T>(a_raw, a0, a1, a2, a3);

#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      const uint4 *X_u4 =
          reinterpret_cast<const uint4 *>(X + (size_t)b * (size_t)K);
      uint4 x_raw = __ldg(X_u4 + col);
      float2 x0, x1, x2, x3;
      unpack_u4_f2<T>(x_raw, x0, x1, x2, x3);

      float s = acc[b];
      s = fmaf(a0.x, x0.x, s);
      s = fmaf(a0.y, x0.y, s);
      s = fmaf(a1.x, x1.x, s);
      s = fmaf(a1.y, x1.y, s);
      s = fmaf(a2.x, x2.x, s);
      s = fmaf(a2.y, x2.y, s);
      s = fmaf(a3.x, x3.x, s);
      s = fmaf(a3.y, x3.y, s);
      acc[b] = s;
    }
  }

#pragma unroll
  for (int b = 0; b < BATCH_SIZE; b++) {
    acc[b] = warp_reduce_sum(acc[b]);
  }

  if (lane == 0) {
    float bias_val = has_bias ? to_float(__ldg(bias + row)) : 0.0f;
#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      float result = acc[b] + bias_val;
      if constexpr (std::is_same_v<T, __half>) {
        Y[(size_t)b * (size_t)M + (size_t)row] = __float2half(result);
      }
#if __CUDA_ARCH__ >= 800
      else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        Y[(size_t)b * (size_t)M + (size_t)row] = __float2bfloat16(result);
      }
#endif
    }
  }
}

// Block-per-row 16-byte vectorized GEMV for small M (< 128) where 1 warp/row
// would under-occupy SMs.
template <typename T, int BLOCK_SIZE, int BATCH_SIZE>
__global__ void
gemv_kernel_u4_block(const T *__restrict__ A, const T *__restrict__ X,
                     const T *__restrict__ bias, T *__restrict__ Y, int M,
                     int K, bool has_bias) {
  const int row = blockIdx.x;
  if (row >= M)
    return;

  const int tid = threadIdx.x;
  const int K8 = K >> 3;
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
  __shared__ float warp_sums[NUM_WARPS][BATCH_SIZE];

  const uint4 *A_u4 =
      reinterpret_cast<const uint4 *>(A + (size_t)row * (size_t)K);

  float acc[BATCH_SIZE];
#pragma unroll
  for (int b = 0; b < BATCH_SIZE; b++) {
    acc[b] = 0.0f;
  }

  for (int col = tid; col < K8; col += BLOCK_SIZE) {
    uint4 a_raw = __ldg(A_u4 + col);
    float2 a0, a1, a2, a3;
    unpack_u4_f2<T>(a_raw, a0, a1, a2, a3);

#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      const uint4 *X_u4 =
          reinterpret_cast<const uint4 *>(X + (size_t)b * (size_t)K);
      uint4 x_raw = __ldg(X_u4 + col);
      float2 x0, x1, x2, x3;
      unpack_u4_f2<T>(x_raw, x0, x1, x2, x3);

      float s = acc[b];
      s = fmaf(a0.x, x0.x, s);
      s = fmaf(a0.y, x0.y, s);
      s = fmaf(a1.x, x1.x, s);
      s = fmaf(a1.y, x1.y, s);
      s = fmaf(a2.x, x2.x, s);
      s = fmaf(a2.y, x2.y, s);
      s = fmaf(a3.x, x3.x, s);
      s = fmaf(a3.y, x3.y, s);
      acc[b] = s;
    }
  }

#pragma unroll
  for (int b = 0; b < BATCH_SIZE; b++) {
    acc[b] = warp_reduce_sum(acc[b]);
  }

  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  if (lane_id == 0) {
#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      warp_sums[warp_id][b] = acc[b];
    }
  }
  __syncthreads();

  if (warp_id == 0) {
#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      acc[b] = (lane_id < NUM_WARPS) ? warp_sums[lane_id][b] : 0.0f;
      acc[b] = warp_reduce_sum(acc[b]);
    }
    if (lane_id == 0) {
      float bias_val = has_bias ? to_float(__ldg(bias + row)) : 0.0f;
#pragma unroll
      for (int b = 0; b < BATCH_SIZE; b++) {
        float result = acc[b] + bias_val;
        if constexpr (std::is_same_v<T, __half>) {
          Y[(size_t)b * (size_t)M + (size_t)row] = __float2half(result);
        }
#if __CUDA_ARCH__ >= 800
        else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          Y[(size_t)b * (size_t)M + (size_t)row] = __float2bfloat16(result);
        }
#endif
      }
    }
  }
}

// Warp-per-row 16-byte vectorized F32 GEMV (float4 = 4x f32)
template <int ROWS_PER_BLOCK, int BATCH_SIZE>
__global__ void
gemv_kernel_f4_warp(const float *__restrict__ A, const float *__restrict__ X,
                    const float *__restrict__ bias, float *__restrict__ Y,
                    int M, int K, bool has_bias) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * ROWS_PER_BLOCK + warp_in_block;
  if (row >= M)
    return;

  const int K4 = K >> 2;
  const float4 *A_f4 =
      reinterpret_cast<const float4 *>(A + (size_t)row * (size_t)K);

  float acc[BATCH_SIZE];
#pragma unroll
  for (int b = 0; b < BATCH_SIZE; b++) {
    acc[b] = 0.0f;
  }

  for (int col = lane; col < K4; col += WARP_SIZE) {
    float4 a = __ldg(A_f4 + col);
#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      const float4 *X_f4 =
          reinterpret_cast<const float4 *>(X + (size_t)b * (size_t)K);
      float4 x = __ldg(X_f4 + col);
      float s = acc[b];
      s = fmaf(a.x, x.x, s);
      s = fmaf(a.y, x.y, s);
      s = fmaf(a.z, x.z, s);
      s = fmaf(a.w, x.w, s);
      acc[b] = s;
    }
  }

#pragma unroll
  for (int b = 0; b < BATCH_SIZE; b++) {
    acc[b] = warp_reduce_sum(acc[b]);
  }

  if (lane == 0) {
    float bias_val = has_bias ? __ldg(bias + row) : 0.0f;
#pragma unroll
    for (int b = 0; b < BATCH_SIZE; b++) {
      Y[(size_t)b * (size_t)M + (size_t)row] = acc[b] + bias_val;
    }
  }
}

// ============================================================================
// Block Size Selection
// ============================================================================

__host__ int get_optimal_block_size(int K) {
  const int K2 = K / 2;
  if (K2 <= 32)
    return 32;
  if (K2 <= 64)
    return 64;
  if (K2 <= 128)
    return 128;
  return 256;
}

// ============================================================================
// Launch macros
// ============================================================================

#define LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, BATCH_SIZE)                   \
  gemv_kernel_batched<T, Vec2, BLOCK_SIZE, BATCH_SIZE>                         \
      <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(A, X, bias, Y, M, K, has_bias)

#define DISPATCH_BATCH_SIZE(T, Vec2, BLOCK_SIZE)                               \
  switch (batch_size) {                                                        \
  case 1:                                                                      \
    LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, 1);                               \
    break;                                                                     \
  case 2:                                                                      \
    LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, 2);                               \
    break;                                                                     \
  case 3:                                                                      \
    LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, 3);                               \
    break;                                                                     \
  case 4:                                                                      \
    LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, 4);                               \
    break;                                                                     \
  case 5:                                                                      \
    LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, 5);                               \
    break;                                                                     \
  case 6:                                                                      \
    LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, 6);                               \
    break;                                                                     \
  case 7:                                                                      \
    LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, 7);                               \
    break;                                                                     \
  case 8:                                                                      \
    LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, 8);                               \
    break;                                                                     \
  default:                                                                     \
    LAUNCH_GEMV_BATCHED(T, Vec2, BLOCK_SIZE, 1);                               \
    break;                                                                     \
  }

#define DISPATCH_BLOCK_SIZE(T, Vec2)                                           \
  switch (block_size) {                                                        \
  case 32:                                                                     \
    DISPATCH_BATCH_SIZE(T, Vec2, 32);                                          \
    break;                                                                     \
  case 64:                                                                     \
    DISPATCH_BATCH_SIZE(T, Vec2, 64);                                          \
    break;                                                                     \
  case 128:                                                                    \
    DISPATCH_BATCH_SIZE(T, Vec2, 128);                                         \
    break;                                                                     \
  case 256:                                                                    \
    DISPATCH_BATCH_SIZE(T, Vec2, 256);                                         \
    break;                                                                     \
  default:                                                                     \
    DISPATCH_BATCH_SIZE(T, Vec2, 256);                                         \
    break;                                                                     \
  }

#define DISPATCH_U4_WARP(T, ROWS_PER_BLOCK)                                    \
  do {                                                                         \
    dim3 grid_u4((M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);                   \
    dim3 block_u4(ROWS_PER_BLOCK * WARP_SIZE);                                 \
    switch (batch_size) {                                                      \
    case 1:                                                                    \
      gemv_kernel_u4_warp<T, ROWS_PER_BLOCK, 1>                                \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 2:                                                                    \
      gemv_kernel_u4_warp<T, ROWS_PER_BLOCK, 2>                                \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 3:                                                                    \
      gemv_kernel_u4_warp<T, ROWS_PER_BLOCK, 3>                                \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 4:                                                                    \
      gemv_kernel_u4_warp<T, ROWS_PER_BLOCK, 4>                                \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 5:                                                                    \
      gemv_kernel_u4_warp<T, ROWS_PER_BLOCK, 5>                                \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 6:                                                                    \
      gemv_kernel_u4_warp<T, ROWS_PER_BLOCK, 6>                                \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 7:                                                                    \
      gemv_kernel_u4_warp<T, ROWS_PER_BLOCK, 7>                                \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 8:                                                                    \
      gemv_kernel_u4_warp<T, ROWS_PER_BLOCK, 8>                                \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    default:                                                                   \
      break;                                                                   \
    }                                                                          \
  } while (0)

#define DISPATCH_U4_BLOCK(T, BLOCK_SIZE)                                       \
  do {                                                                         \
    dim3 grid_u4(M);                                                           \
    dim3 block_u4(BLOCK_SIZE);                                                 \
    switch (batch_size) {                                                      \
    case 1:                                                                    \
      gemv_kernel_u4_block<T, BLOCK_SIZE, 1>                                   \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 2:                                                                    \
      gemv_kernel_u4_block<T, BLOCK_SIZE, 2>                                   \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 3:                                                                    \
      gemv_kernel_u4_block<T, BLOCK_SIZE, 3>                                   \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 4:                                                                    \
      gemv_kernel_u4_block<T, BLOCK_SIZE, 4>                                   \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 5:                                                                    \
      gemv_kernel_u4_block<T, BLOCK_SIZE, 5>                                   \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 6:                                                                    \
      gemv_kernel_u4_block<T, BLOCK_SIZE, 6>                                   \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 7:                                                                    \
      gemv_kernel_u4_block<T, BLOCK_SIZE, 7>                                   \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 8:                                                                    \
      gemv_kernel_u4_block<T, BLOCK_SIZE, 8>                                   \
          <<<grid_u4, block_u4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    default:                                                                   \
      break;                                                                   \
    }                                                                          \
  } while (0)

#define DISPATCH_F4_WARP(ROWS_PER_BLOCK)                                       \
  do {                                                                         \
    dim3 grid_f4((M + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);                   \
    dim3 block_f4(ROWS_PER_BLOCK * WARP_SIZE);                                 \
    switch (batch_size) {                                                      \
    case 1:                                                                    \
      gemv_kernel_f4_warp<ROWS_PER_BLOCK, 1>                                   \
          <<<grid_f4, block_f4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 2:                                                                    \
      gemv_kernel_f4_warp<ROWS_PER_BLOCK, 2>                                   \
          <<<grid_f4, block_f4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 3:                                                                    \
      gemv_kernel_f4_warp<ROWS_PER_BLOCK, 3>                                   \
          <<<grid_f4, block_f4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 4:                                                                    \
      gemv_kernel_f4_warp<ROWS_PER_BLOCK, 4>                                   \
          <<<grid_f4, block_f4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 5:                                                                    \
      gemv_kernel_f4_warp<ROWS_PER_BLOCK, 5>                                   \
          <<<grid_f4, block_f4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 6:                                                                    \
      gemv_kernel_f4_warp<ROWS_PER_BLOCK, 6>                                   \
          <<<grid_f4, block_f4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 7:                                                                    \
      gemv_kernel_f4_warp<ROWS_PER_BLOCK, 7>                                   \
          <<<grid_f4, block_f4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    case 8:                                                                    \
      gemv_kernel_f4_warp<ROWS_PER_BLOCK, 8>                                   \
          <<<grid_f4, block_f4, 0, stream>>>(A, X, bias, Y, M, K, has_bias);   \
      return;                                                                  \
    default:                                                                   \
      break;                                                                   \
    }                                                                          \
  } while (0)

// ============================================================================
// Launch Functions - BF16
// ============================================================================

extern "C" void launch_gemv_bf16(const __nv_bfloat16 *A, const __nv_bfloat16 *X,
                                 const __nv_bfloat16 *bias, __nv_bfloat16 *Y,
                                 int M, int K, int batch_size, bool has_bias,
                                 cudaStream_t stream) {
  if ((K & 7) == 0 &&
      ((((uintptr_t)A | (uintptr_t)X) & 15) == 0)) {
    if (M >= 128) {
      DISPATCH_U4_WARP(__nv_bfloat16, 4);
    } else if (K >= 256) {
      DISPATCH_U4_BLOCK(__nv_bfloat16, 256);
    }
  }
  int block_size = get_optimal_block_size(K);
  dim3 grid(M);

  DISPATCH_BLOCK_SIZE(__nv_bfloat16, __nv_bfloat162);
}

// ============================================================================
// Launch Functions - F16
// ============================================================================

extern "C" void launch_gemv_f16(const __half *A, const __half *X,
                                const __half *bias, __half *Y, int M, int K,
                                int batch_size, bool has_bias,
                                cudaStream_t stream) {
  if ((K & 7) == 0 &&
      ((((uintptr_t)A | (uintptr_t)X) & 15) == 0)) {
    if (M >= 128) {
      DISPATCH_U4_WARP(__half, 4);
    } else if (K >= 256) {
      DISPATCH_U4_BLOCK(__half, 256);
    }
  }
  int block_size = get_optimal_block_size(K);
  dim3 grid(M);

  DISPATCH_BLOCK_SIZE(__half, half2);
}

// ============================================================================
// Launch Functions - F32
// ============================================================================

extern "C" void launch_gemv_f32(const float *A, const float *X,
                                const float *bias, float *Y, int M, int K,
                                int batch_size, bool has_bias,
                                cudaStream_t stream) {
  if ((K & 3) == 0 && M >= 128 &&
      ((((uintptr_t)A | (uintptr_t)X) & 15) == 0)) {
    DISPATCH_F4_WARP(4);
  }
  int block_size = get_optimal_block_size(K);
  dim3 grid(M);

  DISPATCH_BLOCK_SIZE(float, float2);
}
