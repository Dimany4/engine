#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include <algorithm>
#include <limits>
#include <stdint.h>
#include <type_traits>

__global__ void copy_f32_kernel(const float *__restrict__ x,
                                float *__restrict__ dst, const int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  dst[idx] = x[idx];
}

__global__ void apply_sparse_penalties_f32_kernel(
    float *__restrict__ logits, const uint32_t *__restrict__ token_ids,
    const float *__restrict__ counts, const int n, const int n_tokens,
    const float frequency_penalty, const float presence_penalty,
    const float repetition_penalty) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_tokens) {
    return;
  }

  const uint32_t token_id = token_ids[idx];
  if (token_id >= static_cast<uint32_t>(n)) {
    return;
  }

  const float count = counts[idx];
  if (count <= 0.0f) {
    return;
  }

  float value = logits[token_id];
  value -= count * frequency_penalty + presence_penalty;

  if (repetition_penalty != 1.0f) {
    value =
        value > 0.0f ? value / repetition_penalty : value * repetition_penalty;
  }

  logits[token_id] = value;
}

extern "C" void
apply_sparse_penalties_f32(const void *x, void *dst, const uint32_t *token_ids,
                           const float *counts, const int n, const int n_tokens,
                           const float frequency_penalty,
                           const float presence_penalty,
                           const float repetition_penalty, int64_t stream) {
  if (n <= 0) {
    return;
  }

  const cudaStream_t custream = (cudaStream_t)stream;
  const int block = 256;
  const int copy_grid = (n + block - 1) / block;
  copy_f32_kernel<<<copy_grid, block, 0, custream>>>(
      reinterpret_cast<const float *>(x), reinterpret_cast<float *>(dst), n);

  if (n_tokens <= 0) {
    return;
  }

  const int penalty_grid = (n_tokens + block - 1) / block;
  apply_sparse_penalties_f32_kernel<<<penalty_grid, block, 0, custream>>>(
      reinterpret_cast<float *>(dst), token_ids, counts, n, n_tokens,
      frequency_penalty, presence_penalty, repetition_penalty);
}

template <typename T>
__device__ __forceinline__ float rms_residual_to_float(T value) {
  return static_cast<float>(value);
}

template <>
__device__ __forceinline__ float rms_residual_to_float<__half>(__half value) {
  return __half2float(value);
}

template <>
__device__ __forceinline__ float
rms_residual_to_float<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T rms_residual_from_float(float value) {
  return static_cast<T>(value);
}

template <>
__device__ __forceinline__ __half rms_residual_from_float<__half>(float value) {
  return __float2half(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16
rms_residual_from_float<__nv_bfloat16>(float value) {
  return __float2bfloat16(value);
}

template <typename T> struct alignas(16) rms_vec8 {
  T data[8];
};

template <typename T>
__device__ __forceinline__ float rms_vec8_sum_squares(const rms_vec8<T> &vec) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float value = rms_residual_to_float(vec.data[i]);
    sum += value * value;
  }
  return sum;
}

template <typename T>
__host__ __forceinline__ bool rms_vec8_aligned(const void *ptr) {
  return reinterpret_cast<uintptr_t>(ptr) % alignof(rms_vec8<T>) == 0;
}

template <typename T>
__host__ __forceinline__ bool rms_vec8_supported(const void *a, const void *b,
                                                 const void *c, const void *d,
                                                 const int ncols) {
  return ncols % 8 == 0 && rms_vec8_aligned<T>(a) && rms_vec8_aligned<T>(b) &&
         rms_vec8_aligned<T>(c) && rms_vec8_aligned<T>(d);
}

__host__ __forceinline__ int rms_vec8_block_size(const int vec_cols) {
  const int rounded = ((vec_cols + 31) / 32) * 32;
  return std::min(std::max(rounded, 32), 1024);
}

__device__ __forceinline__ float rms_block_sum(float value,
                                               float *warp_sums) {
  const unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(mask, value, offset);
  }

  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads();

  const int num_warps = (blockDim.x + 31) >> 5;
  value = threadIdx.x < num_warps ? warp_sums[lane] : 0.0f;

  if (warp == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(mask, value, offset);
    }
  }

  if (threadIdx.x == 0) {
    warp_sums[0] = value;
  }
  __syncthreads();
  return warp_sums[0];
}

template <typename T>
__global__ void rms_norm_residual_vec8_kernel(
    const T *__restrict__ x, const T *__restrict__ residual,
    const T *__restrict__ weight, const T *__restrict__ scale,
    T *__restrict__ dst, const int ncols, const float eps) {
  using Vec = rms_vec8<T>;
  __shared__ float reduce[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int vec_cols = ncols / 8;
  const int row_offset = row * vec_cols;
  const float scale_value =
      scale == nullptr ? 1.0f : rms_residual_to_float(scale[0]);

  const Vec *__restrict__ x_vec = reinterpret_cast<const Vec *>(x);
  const Vec *__restrict__ residual_vec = reinterpret_cast<const Vec *>(residual);
  const Vec *__restrict__ weight_vec = reinterpret_cast<const Vec *>(weight);
  Vec *__restrict__ dst_vec = reinterpret_cast<Vec *>(dst);

  float sum = 0.0f;
  for (int col = tid; col < vec_cols; col += blockDim.x) {
    sum += rms_vec8_sum_squares(x_vec[row_offset + col]);
  }
  const float inv_rms =
      rsqrtf(rms_block_sum(sum, reduce) / static_cast<float>(ncols) + eps);

  for (int col = tid; col < vec_cols; col += blockDim.x) {
    const int idx = row_offset + col;
    const Vec x_value = x_vec[idx];
    const Vec residual_value = residual_vec[idx];
    const Vec weight_value = weight_vec[col];
    Vec out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float normed = rms_residual_to_float(x_value.data[i]) * inv_rms *
                           rms_residual_to_float(weight_value.data[i]);
      const float value =
          (rms_residual_to_float(residual_value.data[i]) + normed) *
          scale_value;
      out.data[i] = rms_residual_from_float<T>(value);
    }
    dst_vec[idx] = out;
  }
}

template <typename T>
__global__ void rms_norm_residual_kernel(const T *__restrict__ x,
                                         const T *__restrict__ residual,
                                         const T *__restrict__ weight,
                                         const T *__restrict__ scale,
                                         T *__restrict__ dst, const int ncols,
                                         const float eps) {
  __shared__ float reduce[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int row_offset = row * ncols;
  const float scale_value =
      scale == nullptr ? 1.0f : rms_residual_to_float(scale[0]);

  float sum = 0.0f;
  for (int col = tid; col < ncols; col += blockDim.x) {
    const float value = rms_residual_to_float(x[row_offset + col]);
    sum += value * value;
  }
  const float inv_rms =
      rsqrtf(rms_block_sum(sum, reduce) / static_cast<float>(ncols) + eps);
  for (int col = tid; col < ncols; col += blockDim.x) {
    const float normed = rms_residual_to_float(x[row_offset + col]) * inv_rms *
                         rms_residual_to_float(weight[col]);
    const float value =
        (rms_residual_to_float(residual[row_offset + col]) + normed) *
        scale_value;
    dst[row_offset + col] = rms_residual_from_float<T>(value);
  }
}

template <typename T>
void launch_rms_norm_residual(const void *x, const void *residual,
                              const void *weight, const void *scale, void *dst,
                              const int nrows, const int ncols, const float eps,
                              int64_t stream) {
  if (nrows <= 0 || ncols <= 0) {
    return;
  }

  const cudaStream_t custream = (cudaStream_t)stream;
  if constexpr (std::is_same<T, __half>::value ||
                std::is_same<T, __nv_bfloat16>::value) {
    if (rms_vec8_supported<T>(x, residual, weight, dst, ncols)) {
      const int block = rms_vec8_block_size(ncols / 8);
      rms_norm_residual_vec8_kernel<T><<<nrows, block, 0, custream>>>(
          reinterpret_cast<const T *>(x),
          reinterpret_cast<const T *>(residual),
          reinterpret_cast<const T *>(weight),
          reinterpret_cast<const T *>(scale), reinterpret_cast<T *>(dst),
          ncols, eps);
      return;
    }
  }

  const int block = ncols < 1024 ? 32 : 1024;
  rms_norm_residual_kernel<T><<<nrows, block, 0, custream>>>(
      reinterpret_cast<const T *>(x), reinterpret_cast<const T *>(residual),
      reinterpret_cast<const T *>(weight), reinterpret_cast<const T *>(scale),
      reinterpret_cast<T *>(dst), ncols, eps);
}

template <typename T>
__global__ void rms_norm_residual_then_rms_norm_vec8_kernel(
    const T *__restrict__ x, const T *__restrict__ residual,
    const T *__restrict__ residual_weight, const T *__restrict__ scale,
    const T *__restrict__ norm_weight, T *__restrict__ residual_dst,
    T *__restrict__ norm_dst, const int ncols, const float residual_eps,
    const float norm_eps) {
  using Vec = rms_vec8<T>;
  __shared__ float reduce[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int vec_cols = ncols / 8;
  const int row_offset = row * vec_cols;
  const float scale_value =
      scale == nullptr ? 1.0f : rms_residual_to_float(scale[0]);

  const Vec *__restrict__ x_vec = reinterpret_cast<const Vec *>(x);
  const Vec *__restrict__ residual_vec = reinterpret_cast<const Vec *>(residual);
  const Vec *__restrict__ residual_weight_vec =
      reinterpret_cast<const Vec *>(residual_weight);
  const Vec *__restrict__ norm_weight_vec =
      reinterpret_cast<const Vec *>(norm_weight);
  Vec *__restrict__ residual_dst_vec = reinterpret_cast<Vec *>(residual_dst);
  Vec *__restrict__ norm_dst_vec = reinterpret_cast<Vec *>(norm_dst);

  float sum = 0.0f;
  for (int col = tid; col < vec_cols; col += blockDim.x) {
    sum += rms_vec8_sum_squares(x_vec[row_offset + col]);
  }
  const float inv_rms =
      rsqrtf(rms_block_sum(sum, reduce) / static_cast<float>(ncols) +
             residual_eps);

  float residual_sum = 0.0f;
  for (int col = tid; col < vec_cols; col += blockDim.x) {
    const int idx = row_offset + col;
    const Vec x_value = x_vec[idx];
    const Vec residual_value = residual_vec[idx];
    const Vec residual_weight_value = residual_weight_vec[col];
    Vec out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float normed =
          rms_residual_to_float(x_value.data[i]) * inv_rms *
          rms_residual_to_float(residual_weight_value.data[i]);
      const float value =
          (rms_residual_to_float(residual_value.data[i]) + normed) *
          scale_value;
      out.data[i] = rms_residual_from_float<T>(value);
      residual_sum += value * value;
    }
    residual_dst_vec[idx] = out;
  }
  const float norm_inv_rms =
      rsqrtf(rms_block_sum(residual_sum, reduce) / static_cast<float>(ncols) +
             norm_eps);

  for (int col = tid; col < vec_cols; col += blockDim.x) {
    const int idx = row_offset + col;
    const Vec residual_value = residual_dst_vec[idx];
    const Vec norm_weight_value = norm_weight_vec[col];
    Vec out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = rms_residual_to_float(residual_value.data[i]) *
                          norm_inv_rms *
                          rms_residual_to_float(norm_weight_value.data[i]);
      out.data[i] = rms_residual_from_float<T>(value);
    }
    norm_dst_vec[idx] = out;
  }
}

template <typename T>
__global__ void rms_norm_residual_then_rms_norm_kernel(
    const T *__restrict__ x, const T *__restrict__ residual,
    const T *__restrict__ residual_weight, const T *__restrict__ scale,
    const T *__restrict__ norm_weight, T *__restrict__ residual_dst,
    T *__restrict__ norm_dst, const int ncols, const float residual_eps,
    const float norm_eps) {
  __shared__ float reduce[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int row_offset = row * ncols;
  const float scale_value =
      scale == nullptr ? 1.0f : rms_residual_to_float(scale[0]);

  float sum = 0.0f;
  for (int col = tid; col < ncols; col += blockDim.x) {
    const float value = rms_residual_to_float(x[row_offset + col]);
    sum += value * value;
  }
  const float inv_rms =
      rsqrtf(rms_block_sum(sum, reduce) / static_cast<float>(ncols) +
             residual_eps);
  float residual_sum = 0.0f;
  for (int col = tid; col < ncols; col += blockDim.x) {
    const int idx = row_offset + col;
    const float normed = rms_residual_to_float(x[idx]) * inv_rms *
                         rms_residual_to_float(residual_weight[col]);
    const float value =
        (rms_residual_to_float(residual[idx]) + normed) * scale_value;
    residual_dst[idx] = rms_residual_from_float<T>(value);
    residual_sum += value * value;
  }
  const float norm_inv_rms =
      rsqrtf(rms_block_sum(residual_sum, reduce) / static_cast<float>(ncols) +
             norm_eps);
  for (int col = tid; col < ncols; col += blockDim.x) {
    const int idx = row_offset + col;
    const float value = rms_residual_to_float(residual_dst[idx]) *
                        norm_inv_rms * rms_residual_to_float(norm_weight[col]);
    norm_dst[idx] = rms_residual_from_float<T>(value);
  }
}

template <typename T>
void launch_rms_norm_residual_then_rms_norm(
    const void *x, const void *residual, const void *residual_weight,
    const void *scale, const void *norm_weight, void *residual_dst,
    void *norm_dst, const int nrows, const int ncols,
    const float residual_eps, const float norm_eps, int64_t stream) {
  if (nrows <= 0 || ncols <= 0) {
    return;
  }

  const cudaStream_t custream = (cudaStream_t)stream;
  if constexpr (std::is_same<T, __half>::value ||
                std::is_same<T, __nv_bfloat16>::value) {
    if (rms_vec8_supported<T>(x, residual, residual_weight, residual_dst,
                              ncols) &&
        rms_vec8_aligned<T>(norm_weight) &&
        rms_vec8_aligned<T>(norm_dst)) {
      const int block = rms_vec8_block_size(ncols / 8);
      rms_norm_residual_then_rms_norm_vec8_kernel<T>
          <<<nrows, block, 0, custream>>>(
              reinterpret_cast<const T *>(x),
              reinterpret_cast<const T *>(residual),
              reinterpret_cast<const T *>(residual_weight),
              reinterpret_cast<const T *>(scale),
              reinterpret_cast<const T *>(norm_weight),
              reinterpret_cast<T *>(residual_dst),
              reinterpret_cast<T *>(norm_dst), ncols, residual_eps, norm_eps);
      return;
    }
  }

  const int block = ncols < 1024 ? 32 : 1024;
  rms_norm_residual_then_rms_norm_kernel<T><<<nrows, block, 0, custream>>>(
      reinterpret_cast<const T *>(x), reinterpret_cast<const T *>(residual),
      reinterpret_cast<const T *>(residual_weight),
      reinterpret_cast<const T *>(scale),
      reinterpret_cast<const T *>(norm_weight), reinterpret_cast<T *>(residual_dst),
      reinterpret_cast<T *>(norm_dst), ncols, residual_eps, norm_eps);
}

// Pre-norm transformer fusion: sum = x + residual (the new residual-stream value), and
// normed = rmsnorm(sum) * weight. Writes both. Mirrors ROCm add_rms_norm. The mean is taken over the
// stored (dtype-rounded) sum so the result is bit-identical to a separate `add` + `rms_norm`.
template <typename T>
__global__ void rms_norm_of_sum_kernel(const T *__restrict__ x,
                                       const T *__restrict__ residual,
                                       const T *__restrict__ weight,
                                       T *__restrict__ sum_dst,
                                       T *__restrict__ norm_dst, const int ncols,
                                       const float eps) {
  __shared__ float reduce[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int row_offset = row * ncols;

  float sq = 0.0f;
  for (int col = tid; col < ncols; col += blockDim.x) {
    const int idx = row_offset + col;
    const float value = rms_residual_to_float(x[idx]) +
                        rms_residual_to_float(residual[idx]);
    sum_dst[idx] = rms_residual_from_float<T>(value);
    const float stored = rms_residual_to_float(sum_dst[idx]);
    sq += stored * stored;
  }
  const float inv_rms =
      rsqrtf(rms_block_sum(sq, reduce) / static_cast<float>(ncols) + eps);
  for (int col = tid; col < ncols; col += blockDim.x) {
    const int idx = row_offset + col;
    const float normed = rms_residual_to_float(sum_dst[idx]) * inv_rms *
                         rms_residual_to_float(weight[col]);
    norm_dst[idx] = rms_residual_from_float<T>(normed);
  }
}

template <typename T>
void launch_rms_norm_of_sum(const void *x, const void *residual,
                            const void *weight, void *sum_dst, void *norm_dst,
                            const int nrows, const int ncols, const float eps,
                            int64_t stream) {
  if (nrows <= 0 || ncols <= 0) {
    return;
  }
  const cudaStream_t custream = (cudaStream_t)stream;
  const int block = ncols < 1024 ? 32 : 1024;
  rms_norm_of_sum_kernel<T><<<nrows, block, 0, custream>>>(
      reinterpret_cast<const T *>(x), reinterpret_cast<const T *>(residual),
      reinterpret_cast<const T *>(weight), reinterpret_cast<T *>(sum_dst),
      reinterpret_cast<T *>(norm_dst), ncols, eps);
}

template <typename T>
__global__ void rms_norm_strided_4d_kernel(
    const T *__restrict__ x, const T *__restrict__ weight, T *__restrict__ dst,
    const int64_t stride_b, const int64_t stride_h, const int64_t stride_s,
    const int64_t stride_d, const int batch, const int heads,
    const int seq_len, const int head_dim, const float eps) {
  __shared__ float reduce[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int seq = row % seq_len;
  const int tmp = row / seq_len;
  const int head = tmp % heads;
  const int batch_idx = tmp / heads;
  const int64_t src_base = static_cast<int64_t>(batch_idx) * stride_b +
                           static_cast<int64_t>(head) * stride_h +
                           static_cast<int64_t>(seq) * stride_s;
  const int64_t dst_base = static_cast<int64_t>(row) * head_dim;

  float sum = 0.0f;
  for (int col = tid; col < head_dim; col += blockDim.x) {
    const float value = rms_residual_to_float(x[src_base + col * stride_d]);
    sum += value * value;
  }
  const float inv_rms =
      rsqrtf(rms_block_sum(sum, reduce) / static_cast<float>(head_dim) + eps);
  for (int col = tid; col < head_dim; col += blockDim.x) {
    const float value = rms_residual_to_float(x[src_base + col * stride_d]) *
                        inv_rms * rms_residual_to_float(weight[col]);
    dst[dst_base + col] = rms_residual_from_float<T>(value);
  }
}

template <typename T>
void launch_rms_norm_strided_4d(
    const void *x, const void *weight, void *dst, const int64_t stride_b,
    const int64_t stride_h, const int64_t stride_s, const int64_t stride_d,
    const int batch, const int heads, const int seq_len, const int head_dim,
    const float eps, int64_t stream) {
  if (batch <= 0 || heads <= 0 || seq_len <= 0 || head_dim <= 0) {
    return;
  }

  const int total_rows = batch * heads * seq_len;
  int block = 32;
  while (block < head_dim && block < 1024) {
    block <<= 1;
  }

  const cudaStream_t custream = (cudaStream_t)stream;
  rms_norm_strided_4d_kernel<T><<<total_rows, block, 0, custream>>>(
      reinterpret_cast<const T *>(x), reinterpret_cast<const T *>(weight),
      reinterpret_cast<T *>(dst), stride_b, stride_h, stride_s, stride_d, batch,
      heads, seq_len, head_dim, eps);
}

extern "C" void rms_norm_residual_f32(const void *x, const void *residual,
                                      const void *weight, const void *scale,
                                      void *dst, const int nrows,
                                      const int ncols, const float eps,
                                      int64_t stream) {
  launch_rms_norm_residual<float>(x, residual, weight, scale, dst, nrows, ncols,
                                  eps, stream);
}

extern "C" void rms_norm_residual_f16(const void *x, const void *residual,
                                      const void *weight, const void *scale,
                                      void *dst, const int nrows,
                                      const int ncols, const float eps,
                                      int64_t stream) {
  launch_rms_norm_residual<__half>(x, residual, weight, scale, dst, nrows,
                                   ncols, eps, stream);
}

extern "C" void rms_norm_residual_bf16(const void *x, const void *residual,
                                       const void *weight, const void *scale,
                                       void *dst, const int nrows,
                                       const int ncols, const float eps,
                                       int64_t stream) {
  launch_rms_norm_residual<__nv_bfloat16>(x, residual, weight, scale, dst,
                                          nrows, ncols, eps, stream);
}

extern "C" void rms_norm_residual_then_rms_norm_f32(
    const void *x, const void *residual, const void *residual_weight,
    const void *scale, const void *norm_weight, void *residual_dst,
    void *norm_dst, const int nrows, const int ncols,
    const float residual_eps, const float norm_eps, int64_t stream) {
  launch_rms_norm_residual_then_rms_norm<float>(
      x, residual, residual_weight, scale, norm_weight, residual_dst, norm_dst,
      nrows, ncols, residual_eps, norm_eps, stream);
}

extern "C" void rms_norm_residual_then_rms_norm_f16(
    const void *x, const void *residual, const void *residual_weight,
    const void *scale, const void *norm_weight, void *residual_dst,
    void *norm_dst, const int nrows, const int ncols,
    const float residual_eps, const float norm_eps, int64_t stream) {
  launch_rms_norm_residual_then_rms_norm<__half>(
      x, residual, residual_weight, scale, norm_weight, residual_dst, norm_dst,
      nrows, ncols, residual_eps, norm_eps, stream);
}

extern "C" void rms_norm_residual_then_rms_norm_bf16(
    const void *x, const void *residual, const void *residual_weight,
    const void *scale, const void *norm_weight, void *residual_dst,
    void *norm_dst, const int nrows, const int ncols,
    const float residual_eps, const float norm_eps, int64_t stream) {
  launch_rms_norm_residual_then_rms_norm<__nv_bfloat16>(
      x, residual, residual_weight, scale, norm_weight, residual_dst, norm_dst,
      nrows, ncols, residual_eps, norm_eps, stream);
}

extern "C" void rms_norm_of_sum_f32(const void *x, const void *residual,
                                    const void *weight, void *sum_dst,
                                    void *norm_dst, const int nrows,
                                    const int ncols, const float eps,
                                    int64_t stream) {
  launch_rms_norm_of_sum<float>(x, residual, weight, sum_dst, norm_dst, nrows,
                                ncols, eps, stream);
}
extern "C" void rms_norm_of_sum_f16(const void *x, const void *residual,
                                    const void *weight, void *sum_dst,
                                    void *norm_dst, const int nrows,
                                    const int ncols, const float eps,
                                    int64_t stream) {
  launch_rms_norm_of_sum<__half>(x, residual, weight, sum_dst, norm_dst, nrows,
                                 ncols, eps, stream);
}
extern "C" void rms_norm_of_sum_bf16(const void *x, const void *residual,
                                     const void *weight, void *sum_dst,
                                     void *norm_dst, const int nrows,
                                     const int ncols, const float eps,
                                     int64_t stream) {
  launch_rms_norm_of_sum<__nv_bfloat16>(x, residual, weight, sum_dst, norm_dst,
                                        nrows, ncols, eps, stream);
}

extern "C" void rms_norm_strided_4d_f32(
    const void *x, const void *weight, void *dst, const int64_t stride_b,
    const int64_t stride_h, const int64_t stride_s, const int64_t stride_d,
    const int batch, const int heads, const int seq_len, const int head_dim,
    const float eps, int64_t stream) {
  launch_rms_norm_strided_4d<float>(x, weight, dst, stride_b, stride_h,
                                    stride_s, stride_d, batch, heads, seq_len,
                                    head_dim, eps, stream);
}

extern "C" void rms_norm_strided_4d_f16(
    const void *x, const void *weight, void *dst, const int64_t stride_b,
    const int64_t stride_h, const int64_t stride_s, const int64_t stride_d,
    const int batch, const int heads, const int seq_len, const int head_dim,
    const float eps, int64_t stream) {
  launch_rms_norm_strided_4d<__half>(x, weight, dst, stride_b, stride_h,
                                     stride_s, stride_d, batch, heads, seq_len,
                                     head_dim, eps, stream);
}

extern "C" void rms_norm_strided_4d_bf16(
    const void *x, const void *weight, void *dst, const int64_t stride_b,
    const int64_t stride_h, const int64_t stride_s, const int64_t stride_d,
    const int batch, const int heads, const int seq_len, const int head_dim,
    const float eps, int64_t stream) {
  launch_rms_norm_strided_4d<__nv_bfloat16>(x, weight, dst, stride_b, stride_h,
                                            stride_s, stride_d, batch, heads,
                                            seq_len, head_dim, eps, stream);
}

template <typename T> inline __device__ void swap(T &a, T &b) {
  T tmp = a;
  a = b;
  b = tmp;
}

template <typename T, bool ascending>
__global__ void bitonic_sort_kernel(T *arr, uint32_t *dst, int j, int k) {
  unsigned int i, ij;
  i = threadIdx.x + blockDim.x * blockIdx.x;
  ij = i ^ j;

  if (ij > i) {
    if constexpr (ascending) {
      if ((i & k) == 0) {
        if (arr[i] > arr[ij]) {
          swap(arr[i], arr[ij]);
          swap(dst[i], dst[ij]);
        }
      } else {
        if (arr[i] < arr[ij]) {
          swap(arr[i], arr[ij]);
          swap(dst[i], dst[ij]);
        }
      }
    }

    if constexpr (!ascending) {
      if ((i & k) != 0) {
        if (arr[i] > arr[ij]) {
          swap(arr[i], arr[ij]);
          swap(dst[i], dst[ij]);
        }
      } else {
        if (arr[i] < arr[ij]) {
          swap(arr[i], arr[ij]);
          swap(dst[i], dst[ij]);
        }
      }
    }
  }
  __syncthreads();
}

int next_power_of_2(int x) {
  int n = 1;
  while (n < x) {
    n *= 2;
  }
  return n;
}

#define ASORT_OP(T, RUST_NAME, ASC)                                            \
  extern "C" void RUST_NAME(void *x1, void *dst1, const int nrows,             \
                            const int ncols, bool inplace, int64_t stream) {   \
    T *x = reinterpret_cast<T *>(x1);                                          \
    uint32_t *dst = reinterpret_cast<uint32_t *>(dst1);                        \
    const cudaStream_t custream = (cudaStream_t)stream;                        \
    int ncols_pad = next_power_of_2(ncols);                                    \
    T *x_row_padded;                                                           \
    uint32_t *dst_row_padded;                                                  \
    cudaMallocAsync((void **)&x_row_padded, ncols_pad * sizeof(T), custream);  \
    cudaMallocAsync((void **)&dst_row_padded, ncols_pad * sizeof(uint32_t),    \
                    custream);                                                 \
    uint32_t *indices_padded =                                                 \
        (uint32_t *)malloc(ncols_pad * sizeof(uint32_t));                      \
    for (int i = 0; i < ncols_pad; i++) {                                      \
      indices_padded[i] = i;                                                   \
    }                                                                          \
    T *values_padded = (T *)malloc((ncols_pad - ncols) * sizeof(T));           \
    for (int i = 0; i < ncols_pad - ncols; i++) {                              \
      values_padded[i] =                                                       \
          ASC ? std::numeric_limits<T>::max() : std::numeric_limits<T>::min(); \
    }                                                                          \
    int max_threads_per_block = 1024;                                          \
    int threads_per_block =                                                    \
        max_threads_per_block > ncols_pad ? ncols_pad : max_threads_per_block; \
    int blocks_per_row =                                                       \
        (ncols_pad + threads_per_block - 1) / threads_per_block;               \
    for (int row = 0; row < nrows; row++) {                                    \
      T *x_row = x + row * ncols;                                              \
      uint32_t *dst_row = dst + row * ncols;                                   \
      cudaMemcpyAsync(x_row_padded, x_row, ncols * sizeof(T),                  \
                      cudaMemcpyDeviceToDevice, custream);                     \
      if (ncols_pad - ncols > 0)                                               \
        cudaMemcpyAsync(x_row_padded + ncols, values_padded,                   \
                        (ncols_pad - ncols) * sizeof(T),                       \
                        cudaMemcpyHostToDevice, custream);                     \
      cudaMemcpyAsync(dst_row_padded, indices_padded,                          \
                      ncols_pad * sizeof(uint32_t), cudaMemcpyHostToDevice,    \
                      custream);                                               \
      for (int k = 2; k <= ncols_pad; k <<= 1) {                               \
        for (int j = k >> 1; j > 0; j = j >> 1) {                              \
          bitonic_sort_kernel<T, ASC>                                          \
              <<<blocks_per_row, threads_per_block, 0, custream>>>(            \
                  x_row_padded, dst_row_padded, j, k);                         \
        }                                                                      \
      }                                                                        \
      if (inplace)                                                             \
        cudaMemcpyAsync(x_row, x_row_padded, ncols * sizeof(T),                \
                        cudaMemcpyDeviceToDevice, custream);                   \
      cudaMemcpyAsync(dst_row, dst_row_padded, ncols * sizeof(uint32_t),       \
                      cudaMemcpyDeviceToDevice, custream);                     \
    }                                                                          \
    cudaFreeAsync(x_row_padded, custream);                                     \
    cudaFreeAsync(dst_row_padded, custream);                                   \
    free(indices_padded);                                                      \
    free(values_padded);                                                       \
  }

ASORT_OP(__nv_bfloat16, asort_asc_bf16, true)
ASORT_OP(__nv_bfloat16, asort_desc_bf16, false)

ASORT_OP(__half, asort_asc_f16, true)
ASORT_OP(__half, asort_desc_f16, false)

ASORT_OP(float, asort_asc_f32, true)
ASORT_OP(double, asort_asc_f64, true)
ASORT_OP(uint8_t, asort_asc_u8, true)
ASORT_OP(uint32_t, asort_asc_u32, true)
ASORT_OP(int64_t, asort_asc_i64, true)

ASORT_OP(float, asort_desc_f32, false)
ASORT_OP(double, asort_desc_f64, false)
ASORT_OP(uint8_t, asort_desc_u8, false)
ASORT_OP(uint32_t, asort_desc_u32, false)
ASORT_OP(int64_t, asort_desc_i64, false)

// ============================================================================
// Top-k of every row, one block per row: k rounds of "largest not yet taken",
// read straight from the row. The taken set is the k chosen indices in shared
// memory, so a row of any width costs no shared memory beyond k ints: a MoE
// router's 128 experts and a draft selector's 248K-token vocabulary run the
// same code. NaN is never chosen; ties go to the lower index.
// ============================================================================

// Warp max with the winning lane's index, as the MoE router kernels below read it.
template <typename T>
__device__ __forceinline__ T warp_reduce_max_with_idx(T val, int idx,
                                                      int &max_idx) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    T other_val = __shfl_down_sync(0xffffffff, val, offset);
    int other_idx = __shfl_down_sync(0xffffffff, idx, offset);
    if (other_val > val) {
      val = other_val;
      idx = other_idx;
    }
  }
  max_idx = idx;
  return val;
}

__device__ __forceinline__ void warp_max_with_idx(float &val, int &idx) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    const float other_val = __shfl_down_sync(0xffffffff, val, offset);
    const int other_idx = __shfl_down_sync(0xffffffff, idx, offset);
    if (other_idx >= 0 &&
        (idx < 0 || other_val > val ||
         (other_val == val && other_idx < idx))) {
      val = other_val;
      idx = other_idx;
    }
  }
}

template <typename T>
__global__ void topk_kernel(const T *__restrict__ input, // [nrows, ncols]
                            T *__restrict__ values_out,  // [nrows, k]
                            uint32_t *__restrict__ indices_out, // [nrows, k]
                            const int nrows, const int ncols, const int k) {
  const int row = blockIdx.x;
  if (row >= nrows)
    return;

  const T *row_in = input + (size_t)row * ncols;
  T *row_values = values_out + (size_t)row * k;
  uint32_t *row_indices = indices_out + (size_t)row * k;

  extern __shared__ int s_taken[]; // [k]
  __shared__ float warp_vals[32];
  __shared__ int warp_idxs[32];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int num_warps = (blockDim.x + 31) >> 5;

  for (int ki = 0; ki < k; ki++) {
    float best = -INFINITY;
    int best_idx = -1;
    for (int i = tid; i < ncols; i += blockDim.x) {
      bool taken = false;
      for (int j = 0; j < ki; j++)
        taken |= (s_taken[j] == i);
      if (taken)
        continue;
      const float c = (float)row_in[i];
      if (c != c)
        continue;
      if (best_idx < 0 || c > best) {
        best = c;
        best_idx = i;
      }
    }
    warp_max_with_idx(best, best_idx);
    if (lane_id == 0) {
      warp_vals[warp_id] = best;
      warp_idxs[warp_id] = best_idx;
    }
    __syncthreads();
    if (tid < 32) {
      float v = (tid < num_warps) ? warp_vals[tid] : -INFINITY;
      int idx = (tid < num_warps) ? warp_idxs[tid] : -1;
      warp_max_with_idx(v, idx);
      if (tid == 0) {
        if (idx < 0) { // the row has no untaken number left
          idx = 0;
          v = 0.0f;
        }
        row_values[ki] = (T)v;
        row_indices[ki] = (uint32_t)idx;
        s_taken[ki] = idx;
      }
    }
    __syncthreads();
  }
}

// Returns the launch's cudaError_t as an int; 0 is success.
template <typename T>
static int launch_topk(const T *input, T *values_out, uint32_t *indices_out,
                       int nrows, int ncols, int k, cudaStream_t stream) {
  if (nrows <= 0 || k <= 0)
    return 0;
  if (ncols <= 0 || k > ncols)
    return (int)cudaErrorInvalidValue;
  const int block_size = ncols <= 64     ? 64
                         : ncols <= 128  ? 128
                         : ncols <= 256  ? 256
                         : ncols <= 4096 ? 512
                                         : 1024;
  topk_kernel<T><<<nrows, block_size, (size_t)k * sizeof(int), stream>>>(
      input, values_out, indices_out, nrows, ncols, k);
  return (int)cudaGetLastError();
}

extern "C" int topk_f32(const float *input, float *values_out,
                        uint32_t *indices_out, int nrows, int ncols, int k,
                        int64_t stream) {
  return launch_topk<float>(input, values_out, indices_out, nrows, ncols, k,
                            (cudaStream_t)stream);
}

extern "C" int topk_bf16(const __nv_bfloat16 *input, __nv_bfloat16 *values_out,
                         uint32_t *indices_out, int nrows, int ncols, int k,
                         int64_t stream) {
  return launch_topk<__nv_bfloat16>(input, values_out, indices_out, nrows,
                                    ncols, k, (cudaStream_t)stream);
}

extern "C" int topk_f16(const __half *input, __half *values_out,
                        uint32_t *indices_out, int nrows, int ncols, int k,
                        int64_t stream) {
  return launch_topk<__half>(input, values_out, indices_out, nrows, ncols, k,
                             (cudaStream_t)stream);
}

// Two-stage multi-block top-k for wide rows (4096 <= ncols <= 262144, k <= 128).
// Stage 1 splits each row across chunks of 4096 columns (256 threads/block = up to
// 16 elements held in registers per thread, zero global re-reads). Stage 2 merges
// the num_chunks * k candidates in a single 512-thread block per row with up to 16
// candidates held in registers per thread. Ties break identically to `topk_kernel`
// (smaller column index wins).
constexpr int TOPK_MB_CHUNK = 4096;
constexpr int TOPK_MB_S1_THREADS = 256;
constexpr int TOPK_MB_S2_THREADS = 512;

template <typename T>
__global__ void topk_multiblock_stage1(const T *__restrict__ input,
                                       float *__restrict__ stage1_vals,
                                       uint32_t *__restrict__ stage1_idxs,
                                       const int nrows, const int ncols,
                                       const int k, const int num_chunks) {
  const int chunk = blockIdx.x;
  const int row = blockIdx.y;
  if (chunk >= num_chunks || row >= nrows)
    return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int start = chunk * TOPK_MB_CHUNK;
  const int end = min(start + TOPK_MB_CHUNK, ncols);
  const T *row_in = input + (size_t)row * ncols;

  float vals[16];
  uint16_t valid_mask = 0;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int col = start + tid + r * TOPK_MB_S1_THREADS;
    if (col < end) {
      const float c = (float)row_in[col];
      if (c == c) {
        vals[r] = c;
        valid_mask |= (uint16_t)(1u << r);
      } else {
        vals[r] = -INFINITY;
      }
    } else {
      vals[r] = -INFINITY;
    }
  }

  __shared__ float warp_vals[8];
  __shared__ int warp_idxs[8];
  __shared__ int s_win;

  const size_t out_base = ((size_t)row * num_chunks + chunk) * k;

  for (int ki = 0; ki < k; ++ki) {
    float best = -INFINITY;
    int best_idx = -1;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if ((valid_mask >> r) & 1u) {
        const float c = vals[r];
        const int col = start + tid + r * TOPK_MB_S1_THREADS;
        if (best_idx < 0 || c > best || (c == best && col < best_idx)) {
          best = c;
          best_idx = col;
        }
      }
    }
    warp_max_with_idx(best, best_idx);
    if (lane_id == 0) {
      warp_vals[warp_id] = best;
      warp_idxs[warp_id] = best_idx;
    }
    __syncthreads();
    if (warp_id == 0) {
      float v = (lane_id < 8) ? warp_vals[lane_id] : -INFINITY;
      int idx = (lane_id < 8) ? warp_idxs[lane_id] : -1;
      warp_max_with_idx(v, idx);
      if (lane_id == 0) {
        stage1_vals[out_base + ki] = v;
        stage1_idxs[out_base + ki] =
            (idx >= 0) ? (uint32_t)idx : 0xFFFFFFFFu;
        s_win = idx;
      }
    }
    __syncthreads();
    if (s_win >= 0) {
      const int lp = s_win - start;
      if ((lp & 255) == tid) {
        valid_mask &= ~(uint16_t)(1u << (lp >> 8));
      }
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void topk_multiblock_stage2(const float *__restrict__ stage1_vals,
                                       const uint32_t *__restrict__ stage1_idxs,
                                       T *__restrict__ values_out,
                                       uint32_t *__restrict__ indices_out,
                                       const int nrows, const int num_chunks,
                                       const int k) {
  const int row = blockIdx.x;
  if (row >= nrows)
    return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  constexpr int NUM_WARPS = TOPK_MB_S2_THREADS >> 5; // 16
  const int total_cands = num_chunks * k;
  const size_t base = (size_t)row * total_cands;

  float c_vals[16];
  int c_idxs[16];
  uint16_t valid_mask = 0;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int pos = tid + r * TOPK_MB_S2_THREADS;
    if (pos < total_cands) {
      const uint32_t idx = stage1_idxs[base + pos];
      if (idx != 0xFFFFFFFFu) {
        c_vals[r] = stage1_vals[base + pos];
        c_idxs[r] = (int)idx;
        valid_mask |= (uint16_t)(1u << r);
      } else {
        c_vals[r] = -INFINITY;
        c_idxs[r] = -1;
      }
    } else {
      c_vals[r] = -INFINITY;
      c_idxs[r] = -1;
    }
  }

  __shared__ float warp_vals[NUM_WARPS];
  __shared__ int warp_idxs[NUM_WARPS];
  __shared__ int s_win;

  T *row_vals = values_out + (size_t)row * k;
  uint32_t *row_idxs = indices_out + (size_t)row * k;

  for (int ki = 0; ki < k; ++ki) {
    float best = -INFINITY;
    int best_idx = -1;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if ((valid_mask >> r) & 1u) {
        const float c = c_vals[r];
        const int col = c_idxs[r];
        if (best_idx < 0 || c > best || (c == best && col < best_idx)) {
          best = c;
          best_idx = col;
        }
      }
    }
    warp_max_with_idx(best, best_idx);
    if (lane_id == 0) {
      warp_vals[warp_id] = best;
      warp_idxs[warp_id] = best_idx;
    }
    __syncthreads();
    if (warp_id == 0) {
      float v = (lane_id < NUM_WARPS) ? warp_vals[lane_id] : -INFINITY;
      int idx = (lane_id < NUM_WARPS) ? warp_idxs[lane_id] : -1;
      warp_max_with_idx(v, idx);
      if (lane_id == 0) {
        if (idx < 0) {
          row_vals[ki] = (T)0.0f;
          row_idxs[ki] = 0u;
        } else {
          row_vals[ki] = (T)v;
          row_idxs[ki] = (uint32_t)idx;
        }
        s_win = idx;
      }
    }
    __syncthreads();
    if (s_win >= 0) {
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        if (((valid_mask >> r) & 1u) && c_idxs[r] == s_win) {
          valid_mask &= ~(uint16_t)(1u << r);
        }
      }
    }
    __syncthreads();
  }
}

template <typename T>
static int launch_topk_multiblock(const T *input, float *stage1_vals,
                                  uint32_t *stage1_idxs, T *values_out,
                                  uint32_t *indices_out, int nrows, int ncols,
                                  int k, cudaStream_t stream) {
  if (nrows <= 0 || k <= 0)
    return 0;
  const int num_chunks = (ncols + TOPK_MB_CHUNK - 1) / TOPK_MB_CHUNK;
  if (ncols <= 0 || k > ncols || k > 128 || num_chunks > 64)
    return (int)cudaErrorInvalidValue;
  const dim3 grid1(num_chunks, nrows, 1);
  topk_multiblock_stage1<T><<<grid1, TOPK_MB_S1_THREADS, 0, stream>>>(
      input, stage1_vals, stage1_idxs, nrows, ncols, k, num_chunks);
  const cudaError_t err1 = cudaGetLastError();
  if (err1 != cudaSuccess)
    return (int)err1;
  topk_multiblock_stage2<T><<<nrows, TOPK_MB_S2_THREADS, 0, stream>>>(
      stage1_vals, stage1_idxs, values_out, indices_out, nrows, num_chunks, k);
  return (int)cudaGetLastError();
}

extern "C" int topk_multiblock_f32(const float *input, float *stage1_vals,
                                   uint32_t *stage1_idxs, float *values_out,
                                   uint32_t *indices_out, int nrows, int ncols,
                                   int k, int64_t stream) {
  return launch_topk_multiblock<float>(input, stage1_vals, stage1_idxs,
                                       values_out, indices_out, nrows, ncols, k,
                                       (cudaStream_t)stream);
}

extern "C" int topk_multiblock_bf16(const __nv_bfloat16 *input,
                                    float *stage1_vals, uint32_t *stage1_idxs,
                                    __nv_bfloat16 *values_out,
                                    uint32_t *indices_out, int nrows, int ncols,
                                    int k, int64_t stream) {
  return launch_topk_multiblock<__nv_bfloat16>(
      input, stage1_vals, stage1_idxs, values_out, indices_out, nrows, ncols, k,
      (cudaStream_t)stream);
}

extern "C" int topk_multiblock_f16(const __half *input, float *stage1_vals,
                                   uint32_t *stage1_idxs, __half *values_out,
                                   uint32_t *indices_out, int nrows, int ncols,
                                   int k, int64_t stream) {
  return launch_topk_multiblock<__half>(input, stage1_vals, stage1_idxs,
                                        values_out, indices_out, nrows, ncols,
                                        k, (cudaStream_t)stream);
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum_f32(float val) {
  __shared__ float warp_sums[32];
  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  const int num_warps = (blockDim.x + 31) / 32;

  val = warp_reduce_sum_f32(val);
  if (lane_id == 0) {
    warp_sums[warp_id] = val;
  }
  __syncthreads();

  val = (tid < num_warps) ? warp_sums[tid] : 0.0f;
  if (warp_id == 0) {
    val = warp_reduce_sum_f32(val);
  }
  return val;
}

// Large-vocabulary top-k for token sampling. The MoE top-k kernel above stages
// a full row in shared memory, which is not viable for 100k+ vocabularies. This
// kernel scans fixed-size chunks, emits per-chunk top-k candidates, and
// computes each chunk's contribution to the full softmax denominator.
__global__ void topk_large_stage1_f32(
    const float *__restrict__ input, float *__restrict__ block_values,
    uint32_t *__restrict__ block_indices, float *__restrict__ block_maxes,
    float *__restrict__ block_sums, const int ncols, const int k,
    const int chunk_size, const float inv_temperature) {
  const int chunk = blockIdx.x;
  const int start = chunk * chunk_size;
  const int end = min(start + chunk_size, ncols);
  const int width = max(0, end - start);
  const int tid = threadIdx.x;
  const int block_size = blockDim.x;

  extern __shared__ char smem[];
  bool *s_used = reinterpret_cast<bool *>(smem);

  for (int i = tid; i < chunk_size; i += block_size) {
    s_used[i] = false;
  }
  __syncthreads();

  for (int ki = 0; ki < k; ++ki) {
    float local_max = -INFINITY;
    int local_idx = -1;

    for (int local = tid; local < width; local += block_size) {
      const float candidate = input[start + local];
      if (!s_used[local] && candidate == candidate && candidate > local_max) {
        local_max = candidate;
        local_idx = start + local;
      }
    }

    int warp_max_idx;
    float warp_max =
        warp_reduce_max_with_idx<float>(local_max, local_idx, warp_max_idx);

    __shared__ float warp_maxes[32];
    __shared__ int warp_indices[32];

    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = (block_size + 31) / 32;

    if (lane_id == 0) {
      warp_maxes[warp_id] = warp_max;
      warp_indices[warp_id] = warp_max_idx;
    }
    __syncthreads();

    if (tid < 32) {
      float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
      int idx = (tid < num_warps) ? warp_indices[tid] : -1;
      int final_idx;
      float final_max = warp_reduce_max_with_idx<float>(val, idx, final_idx);

      if (tid == 0) {
        block_values[chunk * k + ki] = final_max;
        block_indices[chunk * k + ki] =
            final_idx >= 0 ? static_cast<uint32_t>(final_idx) : 0;
        if (final_idx >= start && final_idx < end) {
          s_used[final_idx - start] = true;
        }
      }
    }
    __syncthreads();
  }

  const float block_max =
      width > 0 ? block_values[chunk * k] * inv_temperature : -INFINITY;
  float local_sum = 0.0f;
  if (block_max != -INFINITY) {
    for (int local = tid; local < width; local += block_size) {
      const float candidate = input[start + local];
      if (candidate == candidate) {
        local_sum += expf(candidate * inv_temperature - block_max);
      }
    }
  }

  const float block_sum = block_reduce_sum_f32(local_sum);
  if (tid == 0) {
    block_maxes[chunk] = block_max;
    block_sums[chunk] = block_sum;
  }
}

__global__ void topk_large_stage2_f32(
    const float *__restrict__ block_values,
    const uint32_t *__restrict__ block_indices,
    const float *__restrict__ block_maxes, const float *__restrict__ block_sums,
    float *__restrict__ values_out, uint32_t *__restrict__ indices_out,
    float *__restrict__ softmax_info_out, const int nblocks, const int k) {
  const int tid = threadIdx.x;
  const int block_size = blockDim.x;
  const int n_candidates = nblocks * k;

  extern __shared__ char smem[];
  bool *s_used = reinterpret_cast<bool *>(smem);

  for (int i = tid; i < n_candidates; i += block_size) {
    s_used[i] = false;
  }
  __syncthreads();

  float local_global_max = -INFINITY;
  for (int block = tid; block < nblocks; block += block_size) {
    local_global_max = fmaxf(local_global_max, block_maxes[block]);
  }

  int unused_idx;
  float warp_global_max =
      warp_reduce_max_with_idx<float>(local_global_max, tid, unused_idx);

  __shared__ float warp_maxes[32];
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  const int num_warps = (block_size + 31) / 32;

  if (lane_id == 0) {
    warp_maxes[warp_id] = warp_global_max;
  }
  __syncthreads();

  __shared__ float s_global_max;
  if (tid < 32) {
    float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
    int final_idx;
    float final_max = warp_reduce_max_with_idx<float>(val, tid, final_idx);
    if (tid == 0) {
      s_global_max = final_max;
    }
  }
  __syncthreads();

  float local_denom = 0.0f;
  if (s_global_max != -INFINITY) {
    for (int block = tid; block < nblocks; block += block_size) {
      local_denom +=
          block_sums[block] * expf(block_maxes[block] - s_global_max);
    }
  }
  const float denom = block_reduce_sum_f32(local_denom);
  if (tid == 0) {
    softmax_info_out[0] = denom;
    softmax_info_out[1] = s_global_max;
  }
  __syncthreads();

  for (int ki = 0; ki < k; ++ki) {
    float local_max = -INFINITY;
    int local_pos = -1;

    for (int pos = tid; pos < n_candidates; pos += block_size) {
      const float candidate = block_values[pos];
      if (!s_used[pos] && candidate == candidate && candidate > local_max) {
        local_max = candidate;
        local_pos = pos;
      }
    }

    int warp_max_pos;
    float warp_max =
        warp_reduce_max_with_idx<float>(local_max, local_pos, warp_max_pos);

    __shared__ float merge_warp_maxes[32];
    __shared__ int merge_warp_indices[32];

    if (lane_id == 0) {
      merge_warp_maxes[warp_id] = warp_max;
      merge_warp_indices[warp_id] = warp_max_pos;
    }
    __syncthreads();

    if (tid < 32) {
      float val = (tid < num_warps) ? merge_warp_maxes[tid] : -INFINITY;
      int idx = (tid < num_warps) ? merge_warp_indices[tid] : -1;
      int final_pos;
      float final_max = warp_reduce_max_with_idx<float>(val, idx, final_pos);

      if (tid == 0) {
        values_out[ki] = final_max;
        indices_out[ki] = final_pos >= 0 ? block_indices[final_pos]
                                         : static_cast<uint32_t>(0);
        if (final_pos >= 0) {
          s_used[final_pos] = true;
        }
      }
    }
    __syncthreads();
  }
}

__global__ void topk_large_stage2_f32_packed(
    const float *__restrict__ block_values,
    const uint32_t *__restrict__ block_indices,
    const float *__restrict__ block_maxes, const float *__restrict__ block_sums,
    float *__restrict__ packed_out, const int nblocks, const int k) {
  const int tid = threadIdx.x;
  const int block_size = blockDim.x;
  const int n_candidates = nblocks * k;

  extern __shared__ char smem[];
  bool *s_used = reinterpret_cast<bool *>(smem);

  for (int i = tid; i < n_candidates; i += block_size) {
    s_used[i] = false;
  }
  __syncthreads();

  float local_global_max = -INFINITY;
  for (int block = tid; block < nblocks; block += block_size) {
    local_global_max = fmaxf(local_global_max, block_maxes[block]);
  }

  int unused_idx;
  float warp_global_max =
      warp_reduce_max_with_idx<float>(local_global_max, tid, unused_idx);

  __shared__ float warp_maxes[32];
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  const int num_warps = (block_size + 31) / 32;

  if (lane_id == 0) {
    warp_maxes[warp_id] = warp_global_max;
  }
  __syncthreads();

  __shared__ float s_global_max;
  if (tid < 32) {
    float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
    int final_idx;
    float final_max = warp_reduce_max_with_idx<float>(val, tid, final_idx);
    if (tid == 0) {
      s_global_max = final_max;
    }
  }
  __syncthreads();

  float local_denom = 0.0f;
  if (s_global_max != -INFINITY) {
    for (int block = tid; block < nblocks; block += block_size) {
      local_denom +=
          block_sums[block] * expf(block_maxes[block] - s_global_max);
    }
  }
  const float denom = block_reduce_sum_f32(local_denom);
  if (tid == 0) {
    packed_out[2 * k] = denom;
    packed_out[2 * k + 1] = s_global_max;
  }
  __syncthreads();

  for (int ki = 0; ki < k; ++ki) {
    float local_max = -INFINITY;
    int local_pos = -1;

    for (int pos = tid; pos < n_candidates; pos += block_size) {
      const float candidate = block_values[pos];
      if (!s_used[pos] && candidate == candidate && candidate > local_max) {
        local_max = candidate;
        local_pos = pos;
      }
    }

    int warp_max_pos;
    float warp_max =
        warp_reduce_max_with_idx<float>(local_max, local_pos, warp_max_pos);

    __shared__ float merge_warp_maxes[32];
    __shared__ int merge_warp_indices[32];

    if (lane_id == 0) {
      merge_warp_maxes[warp_id] = warp_max;
      merge_warp_indices[warp_id] = warp_max_pos;
    }
    __syncthreads();

    if (tid < 32) {
      float val = (tid < num_warps) ? merge_warp_maxes[tid] : -INFINITY;
      int idx = (tid < num_warps) ? merge_warp_indices[tid] : -1;
      int final_pos;
      float final_max = warp_reduce_max_with_idx<float>(val, idx, final_pos);

      if (tid == 0) {
        packed_out[ki] = final_max;
        packed_out[k + ki] = final_pos >= 0
                                 ? static_cast<float>(block_indices[final_pos])
                                 : 0.0f;
        if (final_pos >= 0) {
          s_used[final_pos] = true;
        }
      }
    }
    __syncthreads();
  }
}

__global__ void top1_large_stage1_f32(const float *__restrict__ input,
                                      float *__restrict__ block_values,
                                      uint32_t *__restrict__ block_indices,
                                      const int ncols,
                                      const int chunk_size) {
  const int chunk = blockIdx.x;
  const int start = chunk * chunk_size;
  const int end = min(start + chunk_size, ncols);
  const int tid = threadIdx.x;
  const int block_size = blockDim.x;

  float local_max = -INFINITY;
  int local_idx = -1;
  for (int idx = start + tid; idx < end; idx += block_size) {
    const float candidate = input[idx];
    if (candidate == candidate && candidate > local_max) {
      local_max = candidate;
      local_idx = idx;
    }
  }

  int warp_max_idx;
  float warp_max =
      warp_reduce_max_with_idx<float>(local_max, local_idx, warp_max_idx);

  __shared__ float warp_maxes[32];
  __shared__ int warp_indices[32];

  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  const int num_warps = (block_size + 31) / 32;

  if (lane_id == 0) {
    warp_maxes[warp_id] = warp_max;
    warp_indices[warp_id] = warp_max_idx;
  }
  __syncthreads();

  if (tid < 32) {
    float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
    int idx = (tid < num_warps) ? warp_indices[tid] : -1;
    int final_idx;
    float final_max = warp_reduce_max_with_idx<float>(val, idx, final_idx);

    if (tid == 0) {
      block_values[chunk] = final_max;
      block_indices[chunk] =
          final_idx >= 0 ? static_cast<uint32_t>(final_idx) : 0;
    }
  }
}

__global__ void top1_large_stage2_f32_packed(
    const float *__restrict__ block_values,
    const uint32_t *__restrict__ block_indices, float *__restrict__ packed_out,
    const int nblocks) {
  const int tid = threadIdx.x;
  const int block_size = blockDim.x;

  float local_max = -INFINITY;
  int local_pos = -1;
  for (int pos = tid; pos < nblocks; pos += block_size) {
    const float candidate = block_values[pos];
    if (candidate == candidate && candidate > local_max) {
      local_max = candidate;
      local_pos = pos;
    }
  }

  int warp_max_pos;
  float warp_max =
      warp_reduce_max_with_idx<float>(local_max, local_pos, warp_max_pos);

  __shared__ float warp_maxes[32];
  __shared__ int warp_indices[32];

  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  const int num_warps = (block_size + 31) / 32;

  if (lane_id == 0) {
    warp_maxes[warp_id] = warp_max;
    warp_indices[warp_id] = warp_max_pos;
  }
  __syncthreads();

  if (tid < 32) {
    float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
    int pos = (tid < num_warps) ? warp_indices[tid] : -1;
    int final_pos;
    float final_max = warp_reduce_max_with_idx<float>(val, pos, final_pos);

    if (tid == 0) {
      packed_out[0] = final_max;
      packed_out[1] = final_pos >= 0
                          ? static_cast<float>(block_indices[final_pos])
                          : 0.0f;
    }
  }
}

extern "C" void topk_large_f32(const float *input, float *block_values,
                               uint32_t *block_indices, float *block_maxes,
                               float *block_sums, float *values_out,
                               uint32_t *indices_out, float *softmax_info_out,
                               int ncols, int k, int chunk_size, int nblocks,
                               float inv_temperature, int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  constexpr int block_size = 256;
  const size_t stage1_smem = static_cast<size_t>(chunk_size) * sizeof(bool);
  const size_t stage2_smem =
      static_cast<size_t>(nblocks) * static_cast<size_t>(k) * sizeof(bool);

  topk_large_stage1_f32<<<nblocks, block_size, stage1_smem, custream>>>(
      input, block_values, block_indices, block_maxes, block_sums, ncols, k,
      chunk_size, inv_temperature);
  topk_large_stage2_f32<<<1, block_size, stage2_smem, custream>>>(
      block_values, block_indices, block_maxes, block_sums, values_out,
      indices_out, softmax_info_out, nblocks, k);
}

extern "C" void topk_large_f32_packed(const float *input, float *block_values,
                                      uint32_t *block_indices,
                                      float *block_maxes, float *block_sums,
                                      float *packed_out, int ncols, int k,
                                      int chunk_size, int nblocks,
                                      float inv_temperature, int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  constexpr int block_size = 256;
  const size_t stage1_smem = static_cast<size_t>(chunk_size) * sizeof(bool);
  const size_t stage2_smem =
      static_cast<size_t>(nblocks) * static_cast<size_t>(k) * sizeof(bool);

  topk_large_stage1_f32<<<nblocks, block_size, stage1_smem, custream>>>(
      input, block_values, block_indices, block_maxes, block_sums, ncols, k,
      chunk_size, inv_temperature);
  topk_large_stage2_f32_packed<<<1, block_size, stage2_smem, custream>>>(
      block_values, block_indices, block_maxes, block_sums, packed_out, nblocks,
      k);
}

extern "C" void top1_large_f32_packed(const float *input, float *block_values,
                                      uint32_t *block_indices,
                                      float *packed_out, int ncols,
                                      int chunk_size, int nblocks,
                                      int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  constexpr int block_size = 256;

  top1_large_stage1_f32<<<nblocks, block_size, 0, custream>>>(
      input, block_values, block_indices, ncols, chunk_size);
  top1_large_stage2_f32_packed<<<1, block_size, 0, custream>>>(
      block_values, block_indices, packed_out, nblocks);
}

// ============================================================================
// Batched large-vocabulary top-1 and top-k for multi-sequence CUDA decoding.
// Eliminates B x vocab D2H transfers and CPU argmax/sort across B >= 1.
// Ties break strictly to the lowest token index (matching CPU `argmax_f32`
// and `partial_sort_top_k`). NaN entries are skipped.
// ============================================================================

template <typename T>
__global__ void top1_batched_stage1(const T *__restrict__ input,
                                    float *__restrict__ block_values,
                                    uint32_t *__restrict__ block_indices,
                                    const int nrows, const int ncols,
                                    const int chunk_size, const int nblocks) {
  const int chunk = blockIdx.x;
  const int row = blockIdx.y;
  if (chunk >= nblocks || row >= nrows)
    return;

  const int start = chunk * chunk_size;
  const int end = min(start + chunk_size, ncols);
  const int tid = threadIdx.x;
  const int block_size = blockDim.x;
  const T *row_in = input + (size_t)row * ncols;

  float local_max = -INFINITY;
  int local_idx = -1;
  for (int idx = start + tid; idx < end; idx += block_size) {
    const float candidate = (float)row_in[idx];
    if (candidate == candidate && (local_idx < 0 || candidate > local_max)) {
      local_max = candidate;
      local_idx = idx;
    }
  }

  warp_max_with_idx(local_max, local_idx);

  __shared__ float warp_maxes[32];
  __shared__ int warp_indices[32];

  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int num_warps = (block_size + 31) >> 5;

  if (lane_id == 0) {
    warp_maxes[warp_id] = local_max;
    warp_indices[warp_id] = local_idx;
  }
  __syncthreads();

  if (tid < 32) {
    float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
    int idx = (tid < num_warps) ? warp_indices[tid] : -1;
    warp_max_with_idx(val, idx);
    if (tid == 0) {
      const size_t out_pos = (size_t)row * nblocks + chunk;
      block_values[out_pos] = val;
      block_indices[out_pos] =
          idx >= 0 ? static_cast<uint32_t>(idx) : 0xFFFFFFFFu;
    }
  }
}

__global__ void top1_batched_stage2_packed(
    const float *__restrict__ block_values,
    const uint32_t *__restrict__ block_indices,
    uint32_t *__restrict__ packed_out, const int nrows, const int nblocks) {
  const int row = blockIdx.x;
  if (row >= nrows)
    return;

  const int tid = threadIdx.x;
  const int block_size = blockDim.x;
  const size_t base = (size_t)row * nblocks;

  float local_max = -INFINITY;
  int local_idx = -1;
  for (int pos = tid; pos < nblocks; pos += block_size) {
    const uint32_t raw_idx = block_indices[base + pos];
    if (raw_idx == 0xFFFFFFFFu)
      continue;
    const float candidate = block_values[base + pos];
    const int cand_idx = static_cast<int>(raw_idx);
    if (candidate == candidate &&
        (local_idx < 0 || candidate > local_max ||
         (candidate == local_max && cand_idx < local_idx))) {
      local_max = candidate;
      local_idx = cand_idx;
    }
  }

  warp_max_with_idx(local_max, local_idx);

  __shared__ float warp_maxes[32];
  __shared__ int warp_indices[32];

  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int num_warps = (block_size + 31) >> 5;

  if (lane_id == 0) {
    warp_maxes[warp_id] = local_max;
    warp_indices[warp_id] = local_idx;
  }
  __syncthreads();

  if (tid < 32) {
    float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
    int idx = (tid < num_warps) ? warp_indices[tid] : -1;
    warp_max_with_idx(val, idx);
    if (tid == 0) {
      packed_out[row] = idx >= 0 ? static_cast<uint32_t>(idx) : 0u;
      packed_out[nrows + row] =
          idx >= 0 ? __float_as_uint(val) : __float_as_uint(-INFINITY);
    }
  }
}

template <typename T>
static void launch_top1_batched_packed(const T *input, float *block_values,
                                       uint32_t *block_indices,
                                       uint32_t *packed_out, int nrows,
                                       int ncols, int chunk_size, int nblocks,
                                       int64_t stream) {
  if (nrows <= 0 || ncols <= 0 || nblocks <= 0)
    return;
  const cudaStream_t custream = (cudaStream_t)stream;
  constexpr int block_size = 256;
  const dim3 grid1(nblocks, nrows, 1);

  top1_batched_stage1<T><<<grid1, block_size, 0, custream>>>(
      input, block_values, block_indices, nrows, ncols, chunk_size, nblocks);
  top1_batched_stage2_packed<<<nrows, block_size, 0, custream>>>(
      block_values, block_indices, packed_out, nrows, nblocks);
}

extern "C" void top1_batched_f32_packed(const float *input, float *block_values,
                                        uint32_t *block_indices,
                                        uint32_t *packed_out, int nrows,
                                        int ncols, int chunk_size, int nblocks,
                                        int64_t stream) {
  launch_top1_batched_packed<float>(input, block_values, block_indices,
                                    packed_out, nrows, ncols, chunk_size,
                                    nblocks, stream);
}

extern "C" void top1_batched_bf16_packed(const __nv_bfloat16 *input,
                                         float *block_values,
                                         uint32_t *block_indices,
                                         uint32_t *packed_out, int nrows,
                                         int ncols, int chunk_size, int nblocks,
                                         int64_t stream) {
  launch_top1_batched_packed<__nv_bfloat16>(input, block_values, block_indices,
                                            packed_out, nrows, ncols,
                                            chunk_size, nblocks, stream);
}

extern "C" void top1_batched_f16_packed(const __half *input,
                                        float *block_values,
                                        uint32_t *block_indices,
                                        uint32_t *packed_out, int nrows,
                                        int ncols, int chunk_size, int nblocks,
                                        int64_t stream) {
  launch_top1_batched_packed<__half>(input, block_values, block_indices,
                                     packed_out, nrows, ncols, chunk_size,
                                     nblocks, stream);
}

template <typename T>
__global__ void topk_batched_stage1(const T *__restrict__ input,
                                    const float *__restrict__ inv_temperatures,
                                    float *__restrict__ block_values,
                                    uint32_t *__restrict__ block_indices,
                                    float *__restrict__ block_maxes,
                                    float *__restrict__ block_sums,
                                    const int nrows, const int ncols,
                                    const int k, const int chunk_size,
                                    const int nblocks) {
  const int chunk = blockIdx.x;
  const int row = blockIdx.y;
  if (chunk >= nblocks || row >= nrows)
    return;

  const int start = chunk * chunk_size;
  const int end = min(start + chunk_size, ncols);
  const int width = max(0, end - start);
  const int tid = threadIdx.x;
  const int block_size = blockDim.x;
  const T *row_in = input + (size_t)row * ncols;
  const float inv_temp = inv_temperatures[row];
  const size_t blk_base = ((size_t)row * nblocks + chunk) * k;

  extern __shared__ char smem[];
  bool *s_used = reinterpret_cast<bool *>(smem);

  for (int i = tid; i < chunk_size; i += block_size) {
    s_used[i] = false;
  }
  __syncthreads();

  __shared__ float warp_maxes[32];
  __shared__ int warp_indices[32];

  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int num_warps = (block_size + 31) >> 5;

  for (int ki = 0; ki < k; ++ki) {
    float local_max = -INFINITY;
    int local_idx = -1;

    for (int local = tid; local < width; local += block_size) {
      if (s_used[local])
        continue;
      const float candidate = (float)row_in[start + local];
      if (candidate == candidate && (local_idx < 0 || candidate > local_max)) {
        local_max = candidate;
        local_idx = start + local;
      }
    }

    warp_max_with_idx(local_max, local_idx);
    if (lane_id == 0) {
      warp_maxes[warp_id] = local_max;
      warp_indices[warp_id] = local_idx;
    }
    __syncthreads();

    if (tid < 32) {
      float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
      int idx = (tid < num_warps) ? warp_indices[tid] : -1;
      warp_max_with_idx(val, idx);
      if (tid == 0) {
        block_values[blk_base + ki] = val;
        block_indices[blk_base + ki] =
            idx >= 0 ? static_cast<uint32_t>(idx) : 0xFFFFFFFFu;
        if (idx >= start && idx < end) {
          s_used[idx - start] = true;
        }
      }
    }
    __syncthreads();
  }

  const bool has_valid =
      width > 0 && block_indices[blk_base] != 0xFFFFFFFFu;
  const float block_max =
      has_valid ? block_values[blk_base] * inv_temp : -INFINITY;
  float local_sum = 0.0f;
  if (has_valid && isfinite(block_max)) {
    for (int local = tid; local < width; local += block_size) {
      const float candidate = (float)row_in[start + local];
      if (candidate == candidate) {
        local_sum += expf(candidate * inv_temp - block_max);
      }
    }
  }

  const float block_sum = block_reduce_sum_f32(local_sum);
  if (tid == 0) {
    const size_t stat_pos = (size_t)row * nblocks + chunk;
    block_maxes[stat_pos] = block_max;
    block_sums[stat_pos] = block_sum;
  }
}

__global__ void topk_batched_stage2_packed(
    const float *__restrict__ block_values,
    const uint32_t *__restrict__ block_indices,
    const float *__restrict__ block_maxes,
    const float *__restrict__ block_sums, uint32_t *__restrict__ packed_out,
    const int nrows, const int nblocks, const int k) {
  const int row = blockIdx.x;
  if (row >= nrows)
    return;

  const int tid = threadIdx.x;
  const int block_size = blockDim.x;
  const int n_candidates = nblocks * k;
  const size_t stat_base = (size_t)row * nblocks;
  const size_t cand_base = (size_t)row * n_candidates;
  const size_t out_base = (size_t)row * (2 * k + 2);

  extern __shared__ char smem[];
  bool *s_used = reinterpret_cast<bool *>(smem);

  for (int i = tid; i < n_candidates; i += block_size) {
    s_used[i] = false;
  }
  __syncthreads();

  float local_global_max = -INFINITY;
  int local_global_idx = -1;
  for (int block = tid; block < nblocks; block += block_size) {
    const float m = block_maxes[stat_base + block];
    if (m == m && (local_global_idx < 0 || m > local_global_max)) {
      local_global_max = m;
      local_global_idx = block;
    }
  }

  warp_max_with_idx(local_global_max, local_global_idx);

  __shared__ float warp_maxes[32];
  __shared__ int warp_indices[32];
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int num_warps = (block_size + 31) >> 5;

  if (lane_id == 0) {
    warp_maxes[warp_id] = local_global_max;
    warp_indices[warp_id] = local_global_idx;
  }
  __syncthreads();

  __shared__ float s_global_max;
  if (tid < 32) {
    float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
    int idx = (tid < num_warps) ? warp_indices[tid] : -1;
    warp_max_with_idx(val, idx);
    if (tid == 0) {
      s_global_max = idx >= 0 ? val : -INFINITY;
    }
  }
  __syncthreads();

  float local_denom = 0.0f;
  if (isfinite(s_global_max)) {
    for (int block = tid; block < nblocks; block += block_size) {
      const float bm = block_maxes[stat_base + block];
      if (isfinite(bm)) {
        local_denom += block_sums[stat_base + block] * expf(bm - s_global_max);
      }
    }
  }
  const float denom = block_reduce_sum_f32(local_denom);
  if (tid == 0) {
    packed_out[out_base + 2 * k] = __float_as_uint(denom);
    packed_out[out_base + 2 * k + 1] = __float_as_uint(s_global_max);
  }
  __syncthreads();

  for (int ki = 0; ki < k; ++ki) {
    float local_max = -INFINITY;
    int local_pos = -1;

    for (int pos = tid; pos < n_candidates; pos += block_size) {
      if (s_used[pos])
        continue;
      const uint32_t raw_idx = block_indices[cand_base + pos];
      if (raw_idx == 0xFFFFFFFFu)
        continue;
      const float candidate = block_values[cand_base + pos];
      if (candidate == candidate &&
          (local_pos < 0 || candidate > local_max)) {
        local_max = candidate;
        local_pos = pos;
      }
    }

    warp_max_with_idx(local_max, local_pos);
    if (lane_id == 0) {
      warp_maxes[warp_id] = local_max;
      warp_indices[warp_id] = local_pos;
    }
    __syncthreads();

    if (tid < 32) {
      float val = (tid < num_warps) ? warp_maxes[tid] : -INFINITY;
      int pos = (tid < num_warps) ? warp_indices[tid] : -1;
      warp_max_with_idx(val, pos);
      if (tid == 0) {
        packed_out[out_base + ki] =
            pos >= 0 ? __float_as_uint(val) : __float_as_uint(-INFINITY);
        packed_out[out_base + k + ki] =
            pos >= 0 ? block_indices[cand_base + pos] : 0u;
        if (pos >= 0) {
          s_used[pos] = true;
        }
      }
    }
    __syncthreads();
  }
}

template <typename T>
static void launch_topk_batched_packed(const T *input,
                                       const float *inv_temperatures,
                                       float *block_values,
                                       uint32_t *block_indices,
                                       float *block_maxes, float *block_sums,
                                       uint32_t *packed_out, int nrows,
                                       int ncols, int k, int chunk_size,
                                       int nblocks, int64_t stream) {
  if (nrows <= 0 || ncols <= 0 || k <= 0 || nblocks <= 0)
    return;
  const cudaStream_t custream = (cudaStream_t)stream;
  constexpr int block_size = 256;
  const dim3 grid1(nblocks, nrows, 1);
  const size_t stage1_smem = static_cast<size_t>(chunk_size) * sizeof(bool);
  const size_t stage2_smem =
      static_cast<size_t>(nblocks) * static_cast<size_t>(k) * sizeof(bool);

  topk_batched_stage1<T><<<grid1, block_size, stage1_smem, custream>>>(
      input, inv_temperatures, block_values, block_indices, block_maxes,
      block_sums, nrows, ncols, k, chunk_size, nblocks);
  topk_batched_stage2_packed<<<nrows, block_size, stage2_smem, custream>>>(
      block_values, block_indices, block_maxes, block_sums, packed_out, nrows,
      nblocks, k);
}

extern "C" void topk_batched_f32_packed(const float *input,
                                        const float *inv_temperatures,
                                        float *block_values,
                                        uint32_t *block_indices,
                                        float *block_maxes, float *block_sums,
                                        uint32_t *packed_out, int nrows,
                                        int ncols, int k, int chunk_size,
                                        int nblocks, int64_t stream) {
  launch_topk_batched_packed<float>(input, inv_temperatures, block_values,
                                    block_indices, block_maxes, block_sums,
                                    packed_out, nrows, ncols, k, chunk_size,
                                    nblocks, stream);
}

extern "C" void topk_batched_bf16_packed(const __nv_bfloat16 *input,
                                         const float *inv_temperatures,
                                         float *block_values,
                                         uint32_t *block_indices,
                                         float *block_maxes, float *block_sums,
                                         uint32_t *packed_out, int nrows,
                                         int ncols, int k, int chunk_size,
                                         int nblocks, int64_t stream) {
  launch_topk_batched_packed<__nv_bfloat16>(
      input, inv_temperatures, block_values, block_indices, block_maxes,
      block_sums, packed_out, nrows, ncols, k, chunk_size, nblocks, stream);
}

extern "C" void topk_batched_f16_packed(const __half *input,
                                        const float *inv_temperatures,
                                        float *block_values,
                                        uint32_t *block_indices,
                                        float *block_maxes, float *block_sums,
                                        uint32_t *packed_out, int nrows,
                                        int ncols, int k, int chunk_size,
                                        int nblocks, int64_t stream) {
  launch_topk_batched_packed<__half>(input, inv_temperatures, block_values,
                                     block_indices, block_maxes, block_sums,
                                     packed_out, nrows, ncols, k, chunk_size,
                                     nblocks, stream);
}
