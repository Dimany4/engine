/*
 * Fused Hyper-Connection Decode Mixer CUDA Kernels (Unquantized BF16 / F16 / F32).
 *
 * Replaces 6–8 unfused launches per Hyper-Connection branch (combine_gated +
 * hyper_rms_norm + down_inject GEMV + split_silu_inj + up GEMV + hyper_mean)
 * with 2 fused bandwidth-bound launches matching Metal's `hc_ndn_afq` + `hc_u2_afq`:
 *
 *   Launch 1 (`hc_ndn_unquant`):
 *     Fuses deferred residual write-back (`x_cur = x + prev_gate * prev_y`),
 *     per-stream Gemma RMSNorm (`xn = x_cur * rrms * norm_w`), and stream-sharded
 *     vectorized `uint4`/`float4` down+inject GEMV (`parts[t, s, row]`).
 *
 *   Launch 2 (`hc_u2_unquant`):
 *     Reduces `parts` across streams, computes `r_act = silu(r / N)` and
 *     `inj_gate = 2 * sigmoid(inj / N)`, runs vectorized `uint4`/`float4` up GEMV
 *     against `r_act` in SMEM, and accumulates gated mean `u = (1/N) sum_s sig(g_s) * xn_s`.
 */

#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace {

constexpr int HC_WARP_SIZE = 32;
constexpr int HC_BLOCK_THREADS = 128; // 4 warps/block
constexpr int HC_WARPS_PER_BLOCK = HC_BLOCK_THREADS / HC_WARP_SIZE;

__device__ __forceinline__ float hc_warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = HC_WARP_SIZE / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

template <typename T> __device__ __forceinline__ float hc_to_f32(T v) {
  if constexpr (std::is_same_v<T, float>) {
    return v;
  } else if constexpr (std::is_same_v<T, __half>) {
    return __half2float(v);
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(v);
#else
    return 0.0f;
#endif
  }
}

template <typename T> __device__ __forceinline__ T hc_from_f32(float v) {
  if constexpr (std::is_same_v<T, float>) {
    return v;
  } else if constexpr (std::is_same_v<T, __half>) {
    return __float2half_rn(v);
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __float2bfloat16_rn(v);
#else
    T zero{};
    return zero;
#endif
  }
}

template <typename T>
__device__ __forceinline__ void hc_unpack_u4(const uint4 &v, float2 &p0,
                                             float2 &p1, float2 &p2,
                                             float2 &p3) {
  if constexpr (std::is_same_v<T, __half>) {
    const __half2 *h = reinterpret_cast<const __half2 *>(&v);
    p0 = __half22float2(h[0]);
    p1 = __half22float2(h[1]);
    p2 = __half22float2(h[2]);
    p3 = __half22float2(h[3]);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const __nv_bfloat162 *bf = reinterpret_cast<const __nv_bfloat162 *>(&v);
    p0 = __bfloat1622float2(bf[0]);
    p1 = __bfloat1622float2(bf[1]);
    p2 = __bfloat1622float2(bf[2]);
    p3 = __bfloat1622float2(bf[3]);
  }
#endif
}

template <typename T>
__device__ __forceinline__ float hc_dot_row_vec(const T *__restrict__ w_row,
                                                const T *__restrict__ x_smem,
                                                int len, int lane) {
  float acc = 0.0f;
  if constexpr (std::is_same_v<T, float>) {
    const int len4 = len >> 2;
    const float4 *w4 = reinterpret_cast<const float4 *>(w_row);
    const float4 *x4 = reinterpret_cast<const float4 *>(x_smem);
    for (int c = lane; c < len4; c += HC_WARP_SIZE) {
      float4 wv = __ldg(w4 + c);
      float4 xv = x4[c];
      acc = fmaf(wv.x, xv.x, acc);
      acc = fmaf(wv.y, xv.y, acc);
      acc = fmaf(wv.z, xv.z, acc);
      acc = fmaf(wv.w, xv.w, acc);
    }
  } else {
    const int len8 = len >> 3;
    const uint4 *w8 = reinterpret_cast<const uint4 *>(w_row);
    const uint4 *x8 = reinterpret_cast<const uint4 *>(x_smem);
    for (int c = lane; c < len8; c += HC_WARP_SIZE) {
      uint4 wv = __ldg(w8 + c);
      uint4 xv = x8[c];
      float2 w0, w1, w2, w3, x0, x1, x2, x3;
      hc_unpack_u4<T>(wv, w0, w1, w2, w3);
      hc_unpack_u4<T>(xv, x0, x1, x2, x3);
      acc = fmaf(w0.x, x0.x, acc);
      acc = fmaf(w0.y, x0.y, acc);
      acc = fmaf(w1.x, x1.x, acc);
      acc = fmaf(w1.y, x1.y, acc);
      acc = fmaf(w2.x, x2.x, acc);
      acc = fmaf(w2.y, x2.y, acc);
      acc = fmaf(w3.x, x3.x, acc);
      acc = fmaf(w3.y, x3.y, acc);
    }
  }
  return hc_warp_reduce_sum(acc);
}

// Launch 1: deferred combine (optional) + per-stream Gemma RMSNorm + stream-sharded down_inject GEMV.
// Grid:  ((down_rows + 3) / 4, n_streams, num_tokens)
// Block: (128, 1, 1)  (4 warps, 1 output row per warp)
// Dynamic SMEM: hidden * sizeof(T) bytes
template <typename T>
__global__ void hc_ndn_unquant_kernel(
    const T *__restrict__ x,          // [num_tokens, n_streams, hidden]
    const float *__restrict__ norm_w, // [n_streams, hidden]
    const T *__restrict__ w_down,     // [down_rows, n_streams * hidden]
    const T *__restrict__ prev_y,     // [num_tokens, hidden] or nullptr
    const T *__restrict__ prev_gate,  // [num_tokens, n_streams] or nullptr
    T *__restrict__ x_out,            // [num_tokens, n_streams, hidden] or nullptr
    T *__restrict__ xn_out,           // [num_tokens, n_streams, hidden]
    float *__restrict__ parts_out,    // [num_tokens, n_streams, down_rows]
    int num_tokens,
    int n_streams,
    int hidden,
    int down_rows,
    float eps) {
  const int row_tile = blockIdx.x;
  const int s = blockIdx.y;
  const int tok = blockIdx.z;
  if (s >= n_streams || tok >= num_tokens) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  T *xn_sh = reinterpret_cast<T *>(smem_raw);
  __shared__ float warp_ssq[HC_WARPS_PER_BLOCK];

  const size_t stream_off =
      (static_cast<size_t>(tok) * n_streams + s) * static_cast<size_t>(hidden);
  const T *x_stream = x + stream_off;
  const float *nw_stream = norm_w + static_cast<size_t>(s) * hidden;
  const bool has_pending = (prev_y != nullptr && prev_gate != nullptr);
  const float pg =
      has_pending ? hc_to_f32(__ldg(prev_gate + static_cast<size_t>(tok) * n_streams + s))
                  : 0.0f;
  const T *py_tok =
      has_pending ? (prev_y + static_cast<size_t>(tok) * hidden) : nullptr;
  const bool write_streams = (row_tile == 0);

  // Pass 1: optional deferred write-back + sum of squares.
  float ssq = 0.0f;
  for (int d = tid; d < hidden; d += HC_BLOCK_THREADS) {
    float xv = hc_to_f32(__ldg(x_stream + d));
    if (has_pending) {
      float yv = hc_to_f32(__ldg(py_tok + d));
      T combined = hc_from_f32<T>(fmaf(pg, yv, xv));
      if (write_streams && x_out != nullptr) {
        x_out[stream_off + d] = combined;
      }
      xn_sh[d] = combined;
      xv = hc_to_f32(combined);
    } else {
      xn_sh[d] = x_stream[d];
    }
    ssq = fmaf(xv, xv, ssq);
  }

  ssq = hc_warp_reduce_sum(ssq);
  if (lane == 0) {
    warp_ssq[warp] = ssq;
  }
  __syncthreads();

  if (warp == 0) {
    float sum = (lane < HC_WARPS_PER_BLOCK) ? warp_ssq[lane] : 0.0f;
    sum = hc_warp_reduce_sum(sum);
    if (lane == 0) {
      warp_ssq[0] = rsqrtf(sum / static_cast<float>(hidden) + eps);
    }
  }
  __syncthreads();

  const float rrms = warp_ssq[0];

  // Pass 2: apply per-stream Gemma RMSNorm weight into SMEM (and global xn_out once).
  for (int d = tid; d < hidden; d += HC_BLOCK_THREADS) {
    float nv = hc_to_f32(xn_sh[d]) * rrms * __ldg(nw_stream + d);
    T q = hc_from_f32<T>(nv);
    xn_sh[d] = q;
    if (write_streams) {
      xn_out[stream_off + d] = q;
    }
  }
  __syncthreads();

  // Pass 3: vectorized dot products for 4 rows of W_down_inj[:, s*H..(s+1)*H].
  const int row = row_tile * HC_WARPS_PER_BLOCK + warp;
  if (row < down_rows) {
    const T *w_row =
        w_down + (static_cast<size_t>(row) * n_streams + s) * hidden;
    float dot = hc_dot_row_vec<T>(w_row, xn_sh, hidden, lane);
    if (lane == 0) {
      parts_out[(static_cast<size_t>(tok) * n_streams + s) * down_rows + row] =
          dot;
    }
  }
}

// Launch 2: stream reduce -> silu(r/N) & 2*sigmoid(inj/N) -> vectorized W_up GEMV + gated mean.
// Grid:  ((hidden + 3) / 4, num_tokens, 1)
// Block: (128, 1, 1)  (4 warps, 1 hidden dim d per warp)
// Dynamic SMEM: rank * sizeof(T) bytes
template <typename T>
__global__ void hc_u2_unquant_kernel(
    const T *__restrict__ xn,          // [num_tokens, n_streams, hidden]
    const float *__restrict__ parts,   // [num_tokens, n_streams, down_rows]
    const T *__restrict__ w_up,        // [n_streams * hidden, rank]
    T *__restrict__ u_out,             // [num_tokens, hidden]
    T *__restrict__ inj_gate_out,      // [num_tokens, n_streams] or nullptr
    int num_tokens,
    int n_streams,
    int hidden,
    int rank,
    int has_inj) {
  const int d_tile = blockIdx.x;
  const int tok = blockIdx.y;
  if (tok >= num_tokens) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int down_rows = rank + (has_inj ? n_streams : 0);
  const float inv_n = 1.0f / static_cast<float>(n_streams);

  extern __shared__ __align__(16) uint8_t smem_raw[];
  T *r_act_sh = reinterpret_cast<T *>(smem_raw);

  // Step 1: reduce partial down outputs across streams and apply silu(r / N).
  const size_t parts_tok_base =
      static_cast<size_t>(tok) * n_streams * down_rows;
  for (int r = tid; r < rank; r += HC_BLOCK_THREADS) {
    float acc = 0.0f;
    for (int s = 0; s < n_streams; ++s) {
      acc += __ldg(parts + parts_tok_base + static_cast<size_t>(s) * down_rows +
                   r);
    }
    float rv = hc_to_f32(hc_from_f32<T>(acc)) * inv_n;
    float sig = 1.0f / (1.0f + expf(-rv));
    r_act_sh[r] = hc_from_f32<T>(rv * sig);
  }

  if (has_inj && d_tile == 0 && tid < n_streams && inj_gate_out != nullptr) {
    float acc = 0.0f;
    for (int s = 0; s < n_streams; ++s) {
      acc += __ldg(parts + parts_tok_base + static_cast<size_t>(s) * down_rows +
                   rank + tid);
    }
    float iv = hc_to_f32(hc_from_f32<T>(acc)) * inv_n;
    float gate = 2.0f / (1.0f + expf(-iv));
    inj_gate_out[static_cast<size_t>(tok) * n_streams + tid] =
        hc_from_f32<T>(gate);
  }
  __syncthreads();

  // Step 2: each warp computes 1 hidden dim `d` across all `n_streams` of W_up + gated mean.
  const int d = d_tile * HC_WARPS_PER_BLOCK + warp;
  if (d >= hidden) {
    return;
  }

  float u_acc = 0.0f;
  for (int s = 0; s < n_streams; ++s) {
    const T *w_row =
        w_up + (static_cast<size_t>(s) * hidden + d) * static_cast<size_t>(rank);
    float dot = hc_dot_row_vec<T>(w_row, r_act_sh, rank, lane);
    if (lane == 0) {
      float g_s = hc_to_f32(hc_from_f32<T>(dot));
      float sig = 1.0f / (1.0f + expf(-g_s));
      float xn_s = hc_to_f32(
          __ldg(xn + (static_cast<size_t>(tok) * n_streams + s) * hidden + d));
      u_acc = fmaf(sig, xn_s, u_acc);
    }
  }
  if (lane == 0) {
    u_out[static_cast<size_t>(tok) * hidden + d] = hc_from_f32<T>(u_acc * inv_n);
  }
}

template <typename T>
void launch_hc_fused_impl(
    const T *x,
    const float *norm_w,
    const T *w_down,
    const T *w_up,
    const T *prev_y,
    const T *prev_gate,
    T *x_out,
    T *xn_buf,
    float *parts_buf,
    T *u_out,
    T *inj_gate_out,
    int num_tokens,
    int n_streams,
    int hidden,
    int rank,
    int has_inj,
    float eps,
    cudaStream_t stream) {
  const int down_rows = rank + (has_inj ? n_streams : 0);
  dim3 grid1((down_rows + HC_WARPS_PER_BLOCK - 1) / HC_WARPS_PER_BLOCK,
             n_streams, num_tokens);
  dim3 block(HC_BLOCK_THREADS, 1, 1);
  const size_t smem1 = static_cast<size_t>(hidden) * sizeof(T);
  hc_ndn_unquant_kernel<T><<<grid1, block, smem1, stream>>>(
      x, norm_w, w_down, prev_y, prev_gate, x_out, xn_buf, parts_buf,
      num_tokens, n_streams, hidden, down_rows, eps);

  dim3 grid2((hidden + HC_WARPS_PER_BLOCK - 1) / HC_WARPS_PER_BLOCK, num_tokens,
             1);
  const size_t smem2 = static_cast<size_t>(rank) * sizeof(T);
  hc_u2_unquant_kernel<T><<<grid2, block, smem2, stream>>>(
      xn_buf, parts_buf, w_up, u_out, inj_gate_out, num_tokens, n_streams,
      hidden, rank, has_inj);
}

} // namespace

extern "C" {

void launch_hc_fused_decode_bf16(
    const void *x,
    const float *norm_w,
    const void *w_down,
    const void *w_up,
    const void *prev_y,
    const void *prev_gate,
    void *x_out,
    void *xn_buf,
    float *parts_buf,
    void *u_out,
    void *inj_gate_out,
    int num_tokens,
    int n_streams,
    int hidden,
    int rank,
    int has_inj,
    float eps,
    void *stream) {
  launch_hc_fused_impl<__nv_bfloat16>(
      reinterpret_cast<const __nv_bfloat16 *>(x),
      norm_w,
      reinterpret_cast<const __nv_bfloat16 *>(w_down),
      reinterpret_cast<const __nv_bfloat16 *>(w_up),
      reinterpret_cast<const __nv_bfloat16 *>(prev_y),
      reinterpret_cast<const __nv_bfloat16 *>(prev_gate),
      reinterpret_cast<__nv_bfloat16 *>(x_out),
      reinterpret_cast<__nv_bfloat16 *>(xn_buf),
      parts_buf,
      reinterpret_cast<__nv_bfloat16 *>(u_out),
      reinterpret_cast<__nv_bfloat16 *>(inj_gate_out),
      num_tokens,
      n_streams,
      hidden,
      rank,
      has_inj,
      eps,
      reinterpret_cast<cudaStream_t>(stream));
}

void launch_hc_fused_decode_f16(
    const void *x,
    const float *norm_w,
    const void *w_down,
    const void *w_up,
    const void *prev_y,
    const void *prev_gate,
    void *x_out,
    void *xn_buf,
    float *parts_buf,
    void *u_out,
    void *inj_gate_out,
    int num_tokens,
    int n_streams,
    int hidden,
    int rank,
    int has_inj,
    float eps,
    void *stream) {
  launch_hc_fused_impl<__half>(
      reinterpret_cast<const __half *>(x),
      norm_w,
      reinterpret_cast<const __half *>(w_down),
      reinterpret_cast<const __half *>(w_up),
      reinterpret_cast<const __half *>(prev_y),
      reinterpret_cast<const __half *>(prev_gate),
      reinterpret_cast<__half *>(x_out),
      reinterpret_cast<__half *>(xn_buf),
      parts_buf,
      reinterpret_cast<__half *>(u_out),
      reinterpret_cast<__half *>(inj_gate_out),
      num_tokens,
      n_streams,
      hidden,
      rank,
      has_inj,
      eps,
      reinterpret_cast<cudaStream_t>(stream));
}

void launch_hc_fused_decode_f32(
    const void *x,
    const float *norm_w,
    const void *w_down,
    const void *w_up,
    const void *prev_y,
    const void *prev_gate,
    void *x_out,
    void *xn_buf,
    float *parts_buf,
    void *u_out,
    void *inj_gate_out,
    int num_tokens,
    int n_streams,
    int hidden,
    int rank,
    int has_inj,
    float eps,
    void *stream) {
  launch_hc_fused_impl<float>(
      reinterpret_cast<const float *>(x),
      norm_w,
      reinterpret_cast<const float *>(w_down),
      reinterpret_cast<const float *>(w_up),
      reinterpret_cast<const float *>(prev_y),
      reinterpret_cast<const float *>(prev_gate),
      reinterpret_cast<float *>(x_out),
      reinterpret_cast<float *>(xn_buf),
      parts_buf,
      reinterpret_cast<float *>(u_out),
      reinterpret_cast<float *>(inj_gate_out),
      num_tokens,
      n_streams,
      hidden,
      rank,
      has_inj,
      eps,
      reinterpret_cast<cudaStream_t>(stream));
}

} // extern "C"
