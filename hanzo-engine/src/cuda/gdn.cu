#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>

// ============================================================================
// Kernel 1: gated_delta_rule_recurrence (optimized)
//
// V-tiled recurrence with compile-time K dimension for register residency.
// Grid: (ceil(V/BV), B*H), Block: (BV,). Each thread owns BK registers of
// state. Shared memory holds k_buf and q_buf (2*BK floats).
//
// Optimizations over naive version:
//   - Template BK -> float s[BK] lives in true registers (1 cycle vs ~30)
//   - #pragma unroll on all k-loops -> full ILP
//   - Fused decay+kv_mem pass and fused state_update+output pass
//   - __fmaf_rn intrinsics for guaranteed fused multiply-add
//   - BV=64 threads -> 2 warps, 6 blocks/SM on Ampere
//
// q,k: [BH, S, K]  v: [BH, S, V]  g,beta: [BH, S]
// state: [BH, K, V] (in/out)  output: [BH, S, V]
// ============================================================================

// Optimized kernel: BK known at compile time -> registers + full unrolling
template <int BK, int BV, bool SAVE_TRAIL>
__global__ void gated_delta_rule_recurrence_kernel_tiled(
    const float *__restrict__ q,            // [BH, S, K]
    const float *__restrict__ k,            // [BH, S, K]
    const float *__restrict__ v,            // [BH, S, V]
    const float *__restrict__ g,            // [BH, S]
    const float *__restrict__ beta,         // [BH, S]
    float *__restrict__ state,              // [BH, K, V]
    float *__restrict__ output,             // [BH, S, V]
    float *__restrict__ trail_states,       // [S, BH, K, V] if SAVE_TRAIL
    int seq_len, int v_dim) {

  const int v_tile = blockIdx.x;       // which V-tile
  const int bh = blockIdx.y;           // batch*head index
  const int total_bh = gridDim.y;      // total batch*head count
  const int tid = threadIdx.x;         // thread within tile [0, BV)
  const int v_idx = v_tile * BV + tid; // global V index

  if (v_idx >= v_dim)
    return;

  // Pointers for this (batch, head)
  const float *q_bh = q + bh * seq_len * BK;
  const float *k_bh = k + bh * seq_len * BK;
  const float *v_bh = v + bh * seq_len * v_dim;
  const float *g_bh = g + bh * seq_len;
  const float *beta_bh = beta + bh * seq_len;
  float *state_bh = state + bh * BK * v_dim;
  float *out_bh = output + bh * seq_len * v_dim;

  // Shared memory: k_buf[BK] + q_buf[BK]
  __shared__ float k_buf[BK];
  __shared__ float q_buf[BK];

  // Load state column into registers — BK is compile-time, so this is
  // a true register array (not spilled to local memory)
  float s[BK];
#pragma unroll
  for (int j = 0; j < BK; j++) {
    s[j] = state_bh[j * v_dim + v_idx];
  }

  for (int t = 0; t < seq_len; t++) {
// Collaboratively load k_t into shared memory
// BK / BV loads per thread (e.g. 128/64 = 2)
#pragma unroll
    for (int j = tid; j < BK; j += BV) {
      k_buf[j] = k_bh[t * BK + j];
    }
    __syncthreads();

    // Load scalars for this timestep
    float decay = expf(g_bh[t]);
    float beta_t = beta_bh[t];
    float v_t = v_bh[t * v_dim + v_idx];

    // Fused pass 1: decay state + compute kv_mem
    float kv_mem = 0.0f;
#pragma unroll
    for (int j = 0; j < BK; j++) {
      s[j] *= decay;
      kv_mem = __fmaf_rn(s[j], k_buf[j], kv_mem);
    }

    // Delta rule
    float delta = (v_t - kv_mem) * beta_t;

// Collaboratively load q_t into shared memory
#pragma unroll
    for (int j = tid; j < BK; j += BV) {
      q_buf[j] = q_bh[t * BK + j];
    }
    __syncthreads();

    // Fused pass 2: update state + compute output
    float y_t = 0.0f;
#pragma unroll
    for (int j = 0; j < BK; j++) {
      s[j] = __fmaf_rn(k_buf[j], delta, s[j]);
      y_t = __fmaf_rn(s[j], q_buf[j], y_t);
    }

    out_bh[t * v_dim + v_idx] = y_t;
    if constexpr (SAVE_TRAIL) {
      float *trail_bh = trail_states + ((size_t)t * total_bh + bh) * BK * v_dim;
#pragma unroll
      for (int j = 0; j < BK; j++) {
        trail_bh[j * v_dim + v_idx] = s[j];
      }
    }

    __syncthreads();
  }

// Write state back
#pragma unroll
  for (int j = 0; j < BK; j++) {
    state_bh[j * v_dim + v_idx] = s[j];
  }
}

// Fallback kernel: runtime k_dim, still V-tiled for occupancy
template <int BV, int MAX_K, bool SAVE_TRAIL>
__global__ void gated_delta_rule_recurrence_kernel_fallback(
    const float *__restrict__ q, const float *__restrict__ k,
    const float *__restrict__ v, const float *__restrict__ g,
    const float *__restrict__ beta, float *__restrict__ state,
    float *__restrict__ output, float *__restrict__ trail_states,
    int seq_len, int k_dim, int v_dim) {

  const int v_tile = blockIdx.x;
  const int bh = blockIdx.y;
  const int total_bh = gridDim.y;
  const int tid = threadIdx.x;
  const int v_idx = v_tile * BV + tid;

  if (v_idx >= v_dim)
    return;

  const float *q_bh = q + bh * seq_len * k_dim;
  const float *k_bh = k + bh * seq_len * k_dim;
  const float *v_bh = v + bh * seq_len * v_dim;
  const float *g_bh = g + bh * seq_len;
  const float *beta_bh = beta + bh * seq_len;
  float *state_bh = state + bh * k_dim * v_dim;
  float *out_bh = output + bh * seq_len * v_dim;

  extern __shared__ float shared[];
  float *k_buf = shared;
  float *q_buf = shared + k_dim;

  float s[MAX_K];
  for (int j = 0; j < k_dim; j++) {
    s[j] = state_bh[j * v_dim + v_idx];
  }

  for (int t = 0; t < seq_len; t++) {
    for (int j = tid; j < k_dim; j += BV) {
      k_buf[j] = k_bh[t * k_dim + j];
    }
    __syncthreads();

    float decay = expf(g_bh[t]);
    float beta_t = beta_bh[t];
    float v_t = v_bh[t * v_dim + v_idx];

    float kv_mem = 0.0f;
    for (int j = 0; j < k_dim; j++) {
      s[j] *= decay;
      kv_mem = __fmaf_rn(s[j], k_buf[j], kv_mem);
    }

    float delta = (v_t - kv_mem) * beta_t;

    for (int j = tid; j < k_dim; j += BV) {
      q_buf[j] = q_bh[t * k_dim + j];
    }
    __syncthreads();

    float y_t = 0.0f;
    for (int j = 0; j < k_dim; j++) {
      s[j] = __fmaf_rn(k_buf[j], delta, s[j]);
      y_t = __fmaf_rn(s[j], q_buf[j], y_t);
    }

    out_bh[t * v_dim + v_idx] = y_t;
    if constexpr (SAVE_TRAIL) {
      float *trail_bh =
          trail_states + ((size_t)t * total_bh + bh) * k_dim * v_dim;
      for (int j = 0; j < k_dim; j++) {
        trail_bh[j * v_dim + v_idx] = s[j];
      }
    }

    __syncthreads();
  }

  for (int j = 0; j < k_dim; j++) {
    state_bh[j * v_dim + v_idx] = s[j];
  }
}

template <bool SAVE_TRAIL>
static void launch_gated_delta_rule_recurrence(
    const float *q, const float *k, const float *v, const float *g,
    const float *beta, float *state, float *output, float *trail_states, int bh,
    int seq_len, int k_dim, int v_dim, int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;

  if (k_dim == 128) {
    constexpr int BK = 128;
    constexpr int BV = 64;
    dim3 grid((v_dim + BV - 1) / BV, bh);
    dim3 block(BV);
    gated_delta_rule_recurrence_kernel_tiled<BK, BV, SAVE_TRAIL>
        <<<grid, block, 0, custream>>>(q, k, v, g, beta, state, output,
                                       trail_states, seq_len, v_dim);
  } else if (k_dim == 64) {
    constexpr int BK = 64;
    constexpr int BV = 64;
    dim3 grid((v_dim + BV - 1) / BV, bh);
    dim3 block(BV);
    gated_delta_rule_recurrence_kernel_tiled<BK, BV, SAVE_TRAIL>
        <<<grid, block, 0, custream>>>(q, k, v, g, beta, state, output,
                                       trail_states, seq_len, v_dim);
  } else {
    constexpr int BV = 64;
    constexpr int MAX_K = 256;
    dim3 grid((v_dim + BV - 1) / BV, bh);
    dim3 block(BV);
    size_t smem = 2 * k_dim * sizeof(float);
    gated_delta_rule_recurrence_kernel_fallback<BV, MAX_K, SAVE_TRAIL>
        <<<grid, block, smem, custream>>>(q, k, v, g, beta, state, output,
                                          trail_states, seq_len, k_dim, v_dim);
  }
}

extern "C" void gated_delta_rule_recurrence(const float *q, const float *k,
                                            const float *v, const float *g,
                                            const float *beta, float *state,
                                            float *output, int bh, int seq_len,
                                            int k_dim, int v_dim,
                                            int64_t stream) {
  launch_gated_delta_rule_recurrence<false>(
      q, k, v, g, beta, state, output, nullptr, bh, seq_len, k_dim, v_dim,
      stream);
}

extern "C" void gated_delta_rule_recurrence_with_trail(
    const float *q, const float *k, const float *v, const float *g,
    const float *beta, float *state, float *output, float *trail_states, int bh,
    int seq_len, int k_dim, int v_dim, int64_t stream) {
  launch_gated_delta_rule_recurrence<true>(
      q, k, v, g, beta, state, output, trail_states, bh, seq_len, k_dim, v_dim,
      stream);
}

// ============================================================================
// Kernel 1b: chunked_gated_delta_rule_recurrence (prefill)
//
// Warp-per-V-column gated delta rule. One warp owns one output (V) column of
// the state; its 32 lanes hold contiguous K-row shards in registers across the
// whole sequence, so state never round-trips to memory inside the token loop.
// The kv and output projections are warp-shuffle reductions over the K dim.
//
// This recurrence is occupancy-bound, not compute-bound: the prior per-V-column
// *thread* kernel ran ~64 blocks of 64 threads (each thread holding all K=128
// state registers), filling ~1.3 of 48 SMs. Warp-per-column launches ~bh*V/NW
// warps -> all SMs busy at a fraction of the registers. Float4 loads coalesce
// the per-token k/q reads. (Tensor-core chunking gives no further win here: the
// recurrence is latency/occupancy-bound with k/q resident in L2, and the chunk
// triangular solve is itself O(C) sequential -- see perf/cuda-gdn-bf16 report.)
//
// q PRE-SCALED by 1/sqrt(k_dim) by the host (recurrence_flatten); no scale here.
// q,k: [BH, S, K]  v: [BH, S, V]  g,beta: [BH, S]
// state: [BH, K, V] (in/out)  output: [BH, S, V]
// ============================================================================

template <int D, int NW>
__global__ __launch_bounds__(32 * NW, 4) void gdn_warp_recurrence_kernel(
    const float *__restrict__ q,    // [BH, S, K]
    const float *__restrict__ k,    // [BH, S, K]
    const float *__restrict__ v,    // [BH, S, V]
    const float *__restrict__ g,    // [BH, S]
    const float *__restrict__ beta, // [BH, S]
    float *__restrict__ state,      // [BH, K, V]
    float *__restrict__ output,     // [BH, S, V]
    int seq_len, int v_dim) {

  constexpr int WS = 32;
  constexpr int RPL = D / WS; // K-rows per lane (4 for D=128, 2 for D=64)
  const int head = blockIdx.x;
  const int lane = threadIdx.x;
  const int col = blockIdx.y * NW + threadIdx.y; // V-column owned by this warp

  if (col >= v_dim)
    return;

  const float *q_h = q + (size_t)head * seq_len * D;
  const float *k_h = k + (size_t)head * seq_len * D;
  const float *v_h = v + (size_t)head * seq_len * v_dim;
  const float *g_h = g + (size_t)head * seq_len;
  const float *beta_h = beta + (size_t)head * seq_len;
  float *state_h = state + (size_t)head * D * v_dim;
  float *out_h = output + (size_t)head * seq_len * v_dim;

  const int row0 = lane * RPL; // this lane's contiguous K-rows [row0, row0+RPL)
  float s[RPL];
#pragma unroll
  for (int r = 0; r < RPL; r++)
    s[r] = state_h[(size_t)(row0 + r) * v_dim + col];

  for (int t = 0; t < seq_len; t++) {
    const float decay = expf(g_h[t]);
    const float beta_t = beta_h[t];

    float kr[RPL], qr[RPL];
    if constexpr (RPL == 4) {
      *reinterpret_cast<float4 *>(kr) =
          *reinterpret_cast<const float4 *>(k_h + (size_t)t * D + row0);
      *reinterpret_cast<float4 *>(qr) =
          *reinterpret_cast<const float4 *>(q_h + (size_t)t * D + row0);
    } else if constexpr (RPL == 2) {
      *reinterpret_cast<float2 *>(kr) =
          *reinterpret_cast<const float2 *>(k_h + (size_t)t * D + row0);
      *reinterpret_cast<float2 *>(qr) =
          *reinterpret_cast<const float2 *>(q_h + (size_t)t * D + row0);
    } else {
#pragma unroll
      for (int r = 0; r < RPL; r++) {
        kr[r] = k_h[(size_t)t * D + row0 + r];
        qr[r] = q_h[(size_t)t * D + row0 + r];
      }
    }

    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPL; r++)
      kv = __fmaf_rn(decay * s[r], kr[r], kv);
#pragma unroll
    for (int o = WS / 2; o > 0; o >>= 1)
      kv += __shfl_xor_sync(0xffffffffu, kv, o);

    const float delta = (v_h[(size_t)t * v_dim + col] - kv) * beta_t;

    float attn = 0.0f;
#pragma unroll
    for (int r = 0; r < RPL; r++) {
      s[r] = __fmaf_rn(decay, s[r], kr[r] * delta);
      attn = __fmaf_rn(s[r], qr[r], attn);
    }
#pragma unroll
    for (int o = WS / 2; o > 0; o >>= 1)
      attn += __shfl_xor_sync(0xffffffffu, attn, o);

    if (lane == 0)
      out_h[(size_t)t * v_dim + col] = attn;
  }

#pragma unroll
  for (int r = 0; r < RPL; r++)
    state_h[(size_t)(row0 + r) * v_dim + col] = s[r];
}

extern "C" void chunked_gated_delta_rule_recurrence(
    const float *q, const float *k, const float *v, const float *g,
    const float *beta, float *state, float *output, int bh, int seq_len,
    int k_dim, int v_dim, int64_t stream) {

  const cudaStream_t custream = (cudaStream_t)stream;
  constexpr int NW = 8; // warps (V-columns) per block
  dim3 block(32, NW);
  dim3 grid(bh, (v_dim + NW - 1) / NW);

  if (k_dim == 128) {
    gdn_warp_recurrence_kernel<128, NW><<<grid, block, 0, custream>>>(
        q, k, v, g, beta, state, output, seq_len, v_dim);
  } else if (k_dim == 64) {
    gdn_warp_recurrence_kernel<64, NW><<<grid, block, 0, custream>>>(
        q, k, v, g, beta, state, output, seq_len, v_dim);
  } else {
    gated_delta_rule_recurrence(q, k, v, g, beta, state, output, bh, seq_len,
                                k_dim, v_dim, stream);
  }
}

// ============================================================================
// Kernel 1c: layout-native chunked recurrence (prefill).
//
// Same math as `gdn_warp_recurrence_kernel`, but reads q/k/v/g/beta and writes
// output in the model's NATIVE [B, S, H, D] token-major layout instead of the
// [B*H, S, D] head-major layout. This lets `recurrence_flatten` skip the
// transpose(1,2)+contiguous reshuffle of q/k/v (the large `ucopy_f32` copies:
// ~8% of Qwen3.6 prefill GPU time) -- the kernel strides over the head axis
// directly. state stays [B*H, K, V] (small, laid out by the host once).
//
// Strides (in elements): tok_qk = H*K, tok_v = H*V, tok_gb = H (g/beta are
// [B,S,H]); the per-head base is head*K / head*V / head, plus the batch base.
// q is scaled by `qscale` = 1/sqrt(K) in-kernel (host no longer pre-scales).
// row0..row0+RPL within a head are still contiguous, so the float4 loads hold.
// ============================================================================
template <int D, int NW>
__global__ __launch_bounds__(32 * NW, 4) void gdn_warp_recurrence_native_kernel(
    const float *__restrict__ q,    // [B, S, H, K]
    const float *__restrict__ k,    // [B, S, H, K]
    const float *__restrict__ v,    // [B, S, H, V]
    const float *__restrict__ g,    // [B, S, H]
    const float *__restrict__ beta, // [B, S, H]
    float *__restrict__ state,      // [B*H, K, V]
    float *__restrict__ output,     // [B, S, H, V]
    int seq_len, int v_dim, int num_heads, float qscale) {

  constexpr int WS = 32;
  constexpr int RPL = D / WS;
  const int bh = blockIdx.x;             // flattened (batch, head)
  const int b_idx = bh / num_heads;
  const int head = bh % num_heads;
  const int lane = threadIdx.x;
  const int col = blockIdx.y * NW + threadIdx.y;

  if (col >= v_dim)
    return;

  const size_t tok_qk = (size_t)num_heads * D;
  const size_t tok_v = (size_t)num_heads * v_dim;
  const size_t tok_gb = (size_t)num_heads;
  // Batch/head base offsets into the token-major tensors.
  const float *q_h = q + (size_t)b_idx * seq_len * tok_qk + (size_t)head * D;
  const float *k_h = k + (size_t)b_idx * seq_len * tok_qk + (size_t)head * D;
  const float *v_h = v + (size_t)b_idx * seq_len * tok_v + (size_t)head * v_dim;
  const float *g_h = g + (size_t)b_idx * seq_len * tok_gb + head;
  const float *beta_h = beta + (size_t)b_idx * seq_len * tok_gb + head;
  float *state_h = state + (size_t)bh * D * v_dim;
  float *out_h = output + (size_t)b_idx * seq_len * tok_v + (size_t)head * v_dim;

  const int row0 = lane * RPL;
  float s[RPL];
#pragma unroll
  for (int r = 0; r < RPL; r++)
    s[r] = state_h[(size_t)(row0 + r) * v_dim + col];

  for (int t = 0; t < seq_len; t++) {
    const float decay = expf(g_h[t * tok_gb]);
    const float beta_t = beta_h[t * tok_gb];

    float kr[RPL], qr[RPL];
    if constexpr (RPL == 4) {
      *reinterpret_cast<float4 *>(kr) =
          *reinterpret_cast<const float4 *>(k_h + (size_t)t * tok_qk + row0);
      *reinterpret_cast<float4 *>(qr) =
          *reinterpret_cast<const float4 *>(q_h + (size_t)t * tok_qk + row0);
    } else if constexpr (RPL == 2) {
      *reinterpret_cast<float2 *>(kr) =
          *reinterpret_cast<const float2 *>(k_h + (size_t)t * tok_qk + row0);
      *reinterpret_cast<float2 *>(qr) =
          *reinterpret_cast<const float2 *>(q_h + (size_t)t * tok_qk + row0);
    } else {
#pragma unroll
      for (int r = 0; r < RPL; r++) {
        kr[r] = k_h[(size_t)t * tok_qk + row0 + r];
        qr[r] = q_h[(size_t)t * tok_qk + row0 + r];
      }
    }
#pragma unroll
    for (int r = 0; r < RPL; r++)
      qr[r] *= qscale; // host no longer pre-scales q

    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPL; r++)
      kv = __fmaf_rn(decay * s[r], kr[r], kv);
#pragma unroll
    for (int o = WS / 2; o > 0; o >>= 1)
      kv += __shfl_xor_sync(0xffffffffu, kv, o);

    const float delta = (v_h[(size_t)t * tok_v + col] - kv) * beta_t;

    float attn = 0.0f;
#pragma unroll
    for (int r = 0; r < RPL; r++) {
      s[r] = __fmaf_rn(decay, s[r], kr[r] * delta);
      attn = __fmaf_rn(s[r], qr[r], attn);
    }
#pragma unroll
    for (int o = WS / 2; o > 0; o >>= 1)
      attn += __shfl_xor_sync(0xffffffffu, attn, o);

    if (lane == 0)
      out_h[(size_t)t * tok_v + col] = attn;
  }

#pragma unroll
  for (int r = 0; r < RPL; r++)
    state_h[(size_t)(row0 + r) * v_dim + col] = s[r];
}

extern "C" void chunked_gated_delta_rule_recurrence_native(
    const float *q, const float *k, const float *v, const float *g,
    const float *beta, float *state, float *output, int batch, int num_heads,
    int seq_len, int k_dim, int v_dim, float qscale, int64_t stream) {

  const cudaStream_t custream = (cudaStream_t)stream;
  constexpr int NW = 8;
  const int bh = batch * num_heads;
  dim3 block(32, NW);
  dim3 grid(bh, (v_dim + NW - 1) / NW);

  if (k_dim == 128) {
    gdn_warp_recurrence_native_kernel<128, NW><<<grid, block, 0, custream>>>(
        q, k, v, g, beta, state, output, seq_len, v_dim, num_heads, qscale);
  } else if (k_dim == 64) {
    gdn_warp_recurrence_native_kernel<64, NW><<<grid, block, 0, custream>>>(
        q, k, v, g, beta, state, output, seq_len, v_dim, num_heads, qscale);
  } else {
    // No native fast path for this K; caller must fall back to the flattened
    // path (chunked_gated_delta_rule_recurrence).
  }
}

// ============================================================================

// ============================================================================
// Kernel 1d: 2-stage Tensor-Core Chunked WY GDN prefill (chunk=16, K=128, V=128)
//
// Exploits Ampere/Hopper/Blackwell Tensor Cores (`mma.sync.aligned.m16n8k16`,
// `ldmatrix.x4`, 2-stage `cp.async`) with split-FP16 (hi+lo, ~22-bit mantissa)
// to match sequential FP64 reference within ~5e-5 while delivering 3.5x-7.6x
// prefill speedup on GB10 (sm_121) across seq_len = 33..4096.
//
// Stage 1 (`gdn_wy_prepare_16_128_kernel`): parallel over all (chunk, bh).
//   Packs q_f16 (scaled by qscale), split-F16 k_hi/k_lo, computes lower-triangular
//   A = beta * exp(G_t - G_s) * (K K^T), D = exp(G_t - G_s) * (Q K^T), solves
//   Tb = (I + A)^{-1} diag(beta) in parallel across 16 columns, and emits gates.
// Stage 2 (`gdn_wy_scan_16_128_kernel`): 2 blocks per bh (ROWS=64 V-cols, 4 warps).
//   Keeps S^T[16 V, 128 K] resident in 16 m16n8 accumulators per warp (zero spills)
//   and pipelines chunk records with 2-stage `cp.async.cg.shared.global`.
// ============================================================================
namespace gdn_wy {

constexpr int CHUNK = 16;
constexpr int DIM = 128;
constexpr int OP_WIDTH = 4 * DIM; // 512 halfs: q_hi | q_lo | k_hi | k_lo
constexpr size_t REC_QK_BYTES = (size_t)CHUNK * OP_WIDTH * sizeof(uint16_t);     // 16384
constexpr size_t REC_TB_HI_OFF = REC_QK_BYTES;                                   // 16384
constexpr size_t REC_TB_LO_OFF = REC_TB_HI_OFF + CHUNK * CHUNK * sizeof(uint16_t);// 16896
constexpr size_t REC_D_HI_OFF = REC_TB_LO_OFF + CHUNK * CHUNK * sizeof(uint16_t); // 17408
constexpr size_t REC_D_LO_OFF = REC_D_HI_OFF + CHUNK * CHUNK * sizeof(uint16_t);  // 17920
constexpr size_t REC_GATES_OFF = REC_D_LO_OFF + CHUNK * CHUNK * sizeof(uint16_t); // 18432
constexpr int GATES_FLOATS = 36; // gamma[16], tail[16], factor, 3 pad
constexpr size_t RECORD_BYTES = REC_GATES_OFF + GATES_FLOATS * sizeof(float);    // 18576

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t *>(&h);
}

struct Split2 {
  uint32_t hi;
  uint32_t lo;
};

__device__ __forceinline__ Split2 split_f16x2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  float2 f = __half22float2(h);
  __half2 l = __floats2half2_rn(a - f.x, b - f.y);
  return Split2{*reinterpret_cast<const uint32_t *>(&h),
                *reinterpret_cast<const uint32_t *>(&l)};
}

__device__ __forceinline__ void split_f16_scalar(float x, uint16_t &hi, uint16_t &lo) {
  __half h = __float2half_rn(x);
  __half l = __float2half_rn(x - __half2float(h));
  hi = *reinterpret_cast<const uint16_t *>(&h);
  lo = *reinterpret_cast<const uint16_t *>(&l);
}

__device__ __forceinline__ void split_acc_tiles(
    const float (&left)[4], const float (&right)[4],
    uint32_t (&hi)[4], uint32_t (&lo)[4]) {
  Split2 s0 = split_f16x2(left[0], left[1]);
  Split2 s1 = split_f16x2(left[2], left[3]);
  Split2 s2 = split_f16x2(right[0], right[1]);
  Split2 s3 = split_f16x2(right[2], right[3]);
  hi[0] = s0.hi; lo[0] = s0.lo;
  hi[1] = s1.hi; lo[1] = s1.lo;
  hi[2] = s2.hi; lo[2] = s2.lo;
  hi[3] = s3.hi; lo[3] = s3.lo;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void cp_async_16(void *dst_smem, const void *src_gmem) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

template <bool NATIVE>
__global__ void gdn_wy_prepare_16_128_kernel(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ g,
    const float *__restrict__ beta,
    uint8_t *__restrict__ scratch,
    int seq_len, int num_chunks, int num_heads, float qscale) {
  const int ch = blockIdx.x;
  const int bh = blockIdx.y;
  if (ch >= num_chunks) return;

  const int chunk_start = ch * CHUNK;
  const int rem = seq_len - chunk_start;
  const int len = rem < CHUNK ? rem : CHUNK;
  if (len <= 0) return;

  const size_t tok_qk = NATIVE ? (size_t)num_heads * DIM : (size_t)DIM;
  const size_t tok_gb = NATIVE ? (size_t)num_heads : 1u;
  const int b_idx = NATIVE ? (bh / num_heads) : bh;
  const int head = NATIVE ? (bh % num_heads) : 0;

  const float *q_ch = q + ((size_t)b_idx * seq_len * tok_qk) + (size_t)head * DIM + (size_t)chunk_start * tok_qk;
  const float *k_ch = k + ((size_t)b_idx * seq_len * tok_qk) + (size_t)head * DIM + (size_t)chunk_start * tok_qk;
  const float *g_ch = g + ((size_t)b_idx * seq_len * tok_gb) + head + (size_t)chunk_start * tok_gb;
  const float *b_ch = beta + ((size_t)b_idx * seq_len * tok_gb) + head + (size_t)chunk_start * tok_gb;

  uint8_t *rec = scratch + ((size_t)bh * num_chunks + ch) * RECORD_BYTES;
  uint16_t *rec_qk = reinterpret_cast<uint16_t *>(rec);
  uint16_t *rec_tb_hi = reinterpret_cast<uint16_t *>(rec + REC_TB_HI_OFF);
  uint16_t *rec_tb_lo = reinterpret_cast<uint16_t *>(rec + REC_TB_LO_OFF);
  uint16_t *rec_d_hi = reinterpret_cast<uint16_t *>(rec + REC_D_HI_OFF);
  uint16_t *rec_d_lo = reinterpret_cast<uint16_t *>(rec + REC_D_LO_OFF);
  float *rec_gates = reinterpret_cast<float *>(rec + REC_GATES_OFF);

  __shared__ float sm_q[CHUNK][DIM + 4];
  __shared__ float sm_k[CHUNK][DIM + 4];
  __shared__ float sm_G[CHUNK];
  __shared__ float sm_beta[CHUNK];
  __shared__ float sm_A[CHUNK][CHUNK + 1];

  const int tid = threadIdx.x;
  for (int idx = tid; idx < CHUNK * (DIM / 4); idx += 256) {
    const int t = idx >> 5;
    const int c4 = (idx & 31) * 4;
    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < len) {
      qv = *reinterpret_cast<const float4 *>(q_ch + (size_t)t * tok_qk + c4);
      kv = *reinterpret_cast<const float4 *>(k_ch + (size_t)t * tok_qk + c4);
      if constexpr (NATIVE) {
        qv.x *= qscale; qv.y *= qscale; qv.z *= qscale; qv.w *= qscale;
      }
    }
    *reinterpret_cast<float4 *>(&sm_q[t][c4]) = qv;
    *reinterpret_cast<float4 *>(&sm_k[t][c4]) = kv;

    uint16_t *row_dst = rec_qk + t * OP_WIDTH;
    Split2 q0 = split_f16x2(qv.x, qv.y);
    Split2 q1 = split_f16x2(qv.z, qv.w);
    *reinterpret_cast<uint2 *>(row_dst + c4) = make_uint2(q0.hi, q1.hi);
    *reinterpret_cast<uint2 *>(row_dst + DIM + c4) = make_uint2(q0.lo, q1.lo);
    Split2 k0 = split_f16x2(kv.x, kv.y);
    Split2 k1 = split_f16x2(kv.z, kv.w);
    *reinterpret_cast<uint2 *>(row_dst + 2 * DIM + c4) = make_uint2(k0.hi, k1.hi);
    *reinterpret_cast<uint2 *>(row_dst + 3 * DIM + c4) = make_uint2(k0.lo, k1.lo);
  }

  if (tid < CHUNK) {
    float gv = (tid < len) ? g_ch[(size_t)tid * tok_gb] : 0.0f;
    float bv = (tid < len) ? b_ch[(size_t)tid * tok_gb] : 0.0f;
#pragma unroll
    for (int off = 1; off < CHUNK; off <<= 1) {
      float up = __shfl_up_sync(0xffffu, gv, off, CHUNK);
      if (tid >= off) gv += up;
    }
    sm_G[tid] = gv;
    sm_beta[tid] = bv;
  }
  __syncthreads();

  const int t = tid >> 4;
  const int s = tid & 15;
  float kk0 = 0.0f, kk1 = 0.0f, qk0 = 0.0f, qk1 = 0.0f;
  if (s <= t && t < len) {
#pragma unroll 8
    for (int c = 0; c < DIM; c += 2) {
      kk0 = __fmaf_rn(sm_k[t][c], sm_k[s][c], kk0);
      kk1 = __fmaf_rn(sm_k[t][c + 1], sm_k[s][c + 1], kk1);
      qk0 = __fmaf_rn(sm_q[t][c], sm_k[s][c], qk0);
      qk1 = __fmaf_rn(sm_q[t][c + 1], sm_k[s][c + 1], qk1);
    }
  }
  const float decay = (s <= t && t < len) ? ((s < t) ? expf(sm_G[t] - sm_G[s]) : 1.0f) : 0.0f;
  sm_A[t][s] = (s < t && t < len) ? (sm_beta[t] * decay * (kk0 + kk1)) : 0.0f;
  const float d_f32 = (s <= t && t < len) ? (decay * (qk0 + qk1)) : 0.0f;
  split_f16_scalar(d_f32, rec_d_hi[t * CHUNK + s], rec_d_lo[t * CHUNK + s]);
  __syncthreads();

  if (tid < CHUNK) {
    const int col = tid;
    float x[CHUNK];
#pragma unroll
    for (int r = 0; r < CHUNK; ++r) {
      float val = (r == col) ? 1.0f : 0.0f;
#pragma unroll
      for (int m = 0; m < r; ++m) val = __fmaf_rn(-sm_A[r][m], x[m], val);
      x[r] = val;
    }
    const float b_col = (col < len) ? sm_beta[col] : 0.0f;
#pragma unroll
    for (int r = 0; r < CHUNK; ++r) {
      const float tb_f32 = (r < len) ? (x[r] * b_col) : 0.0f;
      split_f16_scalar(tb_f32, rec_tb_hi[r * CHUNK + col], rec_tb_lo[r * CHUNK + col]);
    }
    const float g_last = sm_G[len - 1];
    rec_gates[col] = (col < len) ? expf(sm_G[col]) : 0.0f;
    rec_gates[CHUNK + col] = (col < len) ? expf(g_last - sm_G[col]) : 0.0f;
    if (col == 0) rec_gates[2 * CHUNK] = expf(g_last);
  }
}

template <int ROWS>
struct ScanStage {
  static constexpr int QK_PITCH = OP_WIDTH + 8; // 520 halfs = 1040B (16B aligned)
  alignas(16) uint16_t qk[CHUNK * QK_PITCH];    // 16640 B
  alignas(16) uint16_t td[4 * CHUNK * CHUNK];   // tb_hi | tb_lo | d_hi | d_lo (2048 B)
  alignas(16) float gates[GATES_FLOATS];        // 144 B
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int ROWS, int THREADS>
__device__ __forceinline__ void stage_record(ScanStage<ROWS> &st, const uint8_t *rec) {
  constexpr int QK_CHUNKS = CHUNK * OP_WIDTH * 2 / 16;   // 1024
  constexpr int TD_CHUNKS = 4 * CHUNK * CHUNK * 2 / 16;  // 128
  constexpr int GATE_CHUNKS = GATES_FLOATS * 4 / 16;     // 9
  const uint8_t *td_src = rec + REC_TB_HI_OFF;
  const uint8_t *g_src = rec + REC_GATES_OFF;
  for (int idx = threadIdx.x; idx < QK_CHUNKS + TD_CHUNKS + GATE_CHUNKS; idx += THREADS) {
    if (idx < QK_CHUNKS) {
      const int t = idx / (OP_WIDTH / 8);
      const int c8 = (idx % (OP_WIDTH / 8)) * 8;
      cp_async_16(st.qk + t * ScanStage<ROWS>::QK_PITCH + c8, rec + (t * OP_WIDTH + c8) * 2);
    } else if (idx < QK_CHUNKS + TD_CHUNKS) {
      const int loc = idx - QK_CHUNKS;
      cp_async_16(st.td + loc * 8, td_src + loc * 16);
    } else {
      const int loc = idx - QK_CHUNKS - TD_CHUNKS;
      cp_async_16(st.gates + loc * 4, g_src + loc * 16);
    }
  }
}
#endif

template <bool NATIVE, int ROWS, int STAGES>
__global__ void gdn_wy_scan_16_128_kernel(
    const float *__restrict__ v,
    const uint8_t *__restrict__ scratch,
    float *__restrict__ state,
    float *__restrict__ output,
    int seq_len, int num_chunks, int num_heads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int WARPS = ROWS / 16;
  constexpr int THREADS = WARPS * 32;
  constexpr int QK_PITCH = ScanStage<ROWS>::QK_PITCH;

  const int v_block = blockIdx.x * ROWS;
  const int bh = blockIdx.y;
  const int b_idx = NATIVE ? (bh / num_heads) : bh;
  const int head = NATIVE ? (bh % num_heads) : 0;
  const size_t tok_v = NATIVE ? (size_t)num_heads * DIM : (size_t)DIM;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int warp_v = v_block + warp * 16;

  const float *v_bh = v + (size_t)b_idx * seq_len * tok_v + (size_t)head * DIM;
  float *out_bh = output + (size_t)b_idx * seq_len * tok_v + (size_t)head * DIM;
  float *state_bh = state + (size_t)bh * DIM * DIM;
  const uint8_t *rec_bh = scratch + (size_t)bh * num_chunks * RECORD_BYTES;

  float st[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int k0 = 8 * j + 2 * t4;
    const int k1 = k0 + 1;
    st[j][0] = state_bh[(size_t)k0 * DIM + warp_v + g];
    st[j][1] = state_bh[(size_t)k1 * DIM + warp_v + g];
    st[j][2] = state_bh[(size_t)k0 * DIM + warp_v + g + 8];
    st[j][3] = state_bh[(size_t)k1 * DIM + warp_v + g + 8];
  }

  __shared__ ScanStage<ROWS> stages[STAGES];
  __shared__ float sm_tr[WARPS][CHUNK][17];

#pragma unroll
  for (int ahead = 0; ahead < STAGES - 1; ++ahead) {
    if (ahead < num_chunks) {
      stage_record<ROWS, THREADS>(stages[ahead], rec_bh + (size_t)ahead * RECORD_BYTES);
    }
    cp_async_commit();
  }

  for (int ch = 0; ch < num_chunks; ++ch) {
    const int chunk_start = ch * CHUNK;
    const int rem = seq_len - chunk_start;
    const int len = rem < CHUNK ? rem : CHUNK;
    const int ahead = ch + STAGES - 1;
    if (ahead < num_chunks) {
      stage_record<ROWS, THREADS>(stages[ahead % STAGES], rec_bh + (size_t)ahead * RECORD_BYTES);
    }
    cp_async_commit();
    cp_async_wait<STAGES - 1>();
    __syncthreads();

    const ScanStage<ROWS> &stg = stages[ch % STAGES];
    const uint16_t *q_hi_sm = stg.qk;
    const uint16_t *q_lo_sm = stg.qk + DIM;
    const uint16_t *k_hi_sm = stg.qk + 2 * DIM;
    const uint16_t *k_lo_sm = stg.qk + 3 * DIM;

    // 1) X^T = S^T K^T and Y^T = S^T Q^T (full 22-bit split-F16 on S, K, Q).
    float rem_acc[2][4] = {}, rem_lo[2][4] = {}, rem_klo[2][4] = {};
    float out_acc[2][4] = {}, out_lo[2][4] = {}, out_qlo[2][4] = {};
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      uint32_t a_hi[4], a_lo[4];
      split_acc_tiles(st[2 * step], st[2 * step + 1], a_hi, a_lo);
      const int t_ld = (lane & 7) + 8 * (lane >> 4);
      const int c_ld = 16 * step + 8 * ((lane >> 3) & 1);
      uint32_t kb[4], lb[4], qb[4], qlb[4];
      ldmatrix_x4(kb, k_hi_sm + t_ld * QK_PITCH + c_ld);
      ldmatrix_x4(lb, k_lo_sm + t_ld * QK_PITCH + c_ld);
      ldmatrix_x4(qb, q_hi_sm + t_ld * QK_PITCH + c_ld);
      ldmatrix_x4(qlb, q_lo_sm + t_ld * QK_PITCH + c_ld);
      const uint32_t k0[2] = {kb[0], kb[1]}, k1[2] = {kb[2], kb[3]};
      const uint32_t l0[2] = {lb[0], lb[1]}, l1[2] = {lb[2], lb[3]};
      const uint32_t q0[2] = {qb[0], qb[1]}, q1[2] = {qb[2], qb[3]};
      const uint32_t ql0[2] = {qlb[0], qlb[1]}, ql1[2] = {qlb[2], qlb[3]};
      mma_m16n8k16_f16(rem_acc[0], a_hi, k0);
      mma_m16n8k16_f16(rem_acc[1], a_hi, k1);
      mma_m16n8k16_f16(out_acc[0], a_hi, q0);
      mma_m16n8k16_f16(out_acc[1], a_hi, q1);
      mma_m16n8k16_f16(rem_lo[0], a_lo, k0);
      mma_m16n8k16_f16(rem_lo[1], a_lo, k1);
      mma_m16n8k16_f16(rem_klo[0], a_hi, l0);
      mma_m16n8k16_f16(rem_klo[1], a_hi, l1);
      mma_m16n8k16_f16(out_lo[0], a_lo, q0);
      mma_m16n8k16_f16(out_lo[1], a_lo, q1);
      mma_m16n8k16_f16(out_qlo[0], a_hi, ql0);
      mma_m16n8k16_f16(out_qlo[1], a_hi, ql1);
    }

    // 2) Z^T = V^T - gamma * X^T, Y_scaled^T = gamma * Y^T.
    const float *v_ch = v_bh + (size_t)chunk_start * tok_v;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int t = 8 * j + 2 * t4 + (e & 1);
        const int vc = warp_v + g + 8 * (e >> 1);
        const float vv = (t < len) ? v_ch[(size_t)t * tok_v + vc] : 0.0f;
        const float gam = stg.gates[t];
        const float x_val = rem_acc[j][e] + rem_lo[j][e] + rem_klo[j][e];
        const float y_val = out_acc[j][e] + out_lo[j][e] + out_qlo[j][e];
        rem_acc[j][e] = vv - x_val * gam;
        out_acc[j][e] = y_val * gam;
      }
    }

    // 3) U^T = Z^T @ Tb^T and O^T = Y_scaled^T + U^T @ D^T (22-bit split-F16 on Z, Tb, U, D).
    uint32_t za_hi[4], za_lo[4];
    split_acc_tiles(rem_acc[0], rem_acc[1], za_hi, za_lo);
    float upd[2][4] = {};
    const uint32_t *td_u32 = reinterpret_cast<const uint32_t *>(stg.td);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row_off = (8 * j + g) * 8 + t4;
      const uint32_t tb_hi[2] = {td_u32[row_off], td_u32[row_off + 4]};
      const uint32_t tb_lo[2] = {td_u32[128 + row_off], td_u32[128 + row_off + 4]};
      mma_m16n8k16_f16(upd[j], za_hi, tb_hi);
      mma_m16n8k16_f16(upd[j], za_lo, tb_hi);
      mma_m16n8k16_f16(upd[j], za_hi, tb_lo);
    }

    uint32_t ua_hi[4], ua_lo[4];
    split_acc_tiles(upd[0], upd[1], ua_hi, ua_lo);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row_off = (8 * j + g) * 8 + t4;
      const uint32_t d_hi[2] = {td_u32[256 + row_off], td_u32[256 + row_off + 4]};
      const uint32_t d_lo[2] = {td_u32[384 + row_off], td_u32[384 + row_off + 4]};
      mma_m16n8k16_f16(out_acc[j], ua_hi, d_hi);
      mma_m16n8k16_f16(out_acc[j], ua_lo, d_hi);
      mma_m16n8k16_f16(out_acc[j], ua_hi, d_lo);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        sm_tr[warp][8 * j + 2 * t4 + (e & 1)][g + 8 * (e >> 1)] = out_acc[j][e];
      }
    }
    __syncwarp();
    {
      const int t = lane >> 1;
      if (t < len) {
        const int vc8 = 8 * (lane & 1);
        float *dst = out_bh + (size_t)(chunk_start + t) * tok_v + warp_v + vc8;
        float4 o0 = make_float4(sm_tr[warp][t][vc8 + 0], sm_tr[warp][t][vc8 + 1],
                                sm_tr[warp][t][vc8 + 2], sm_tr[warp][t][vc8 + 3]);
        float4 o1 = make_float4(sm_tr[warp][t][vc8 + 4], sm_tr[warp][t][vc8 + 5],
                                sm_tr[warp][t][vc8 + 6], sm_tr[warp][t][vc8 + 7]);
        *reinterpret_cast<float4 *>(dst) = o0;
        *reinterpret_cast<float4 *>(dst + 4) = o1;
      }
    }

    // 4) S^T <- factor * S^T + (U diag(tail))^T @ K.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        upd[j][e] *= stg.gates[CHUNK + 8 * j + 2 * t4 + (e & 1)];
      }
    }
    uint32_t wa_hi[4], wa_lo[4];
    split_acc_tiles(upd[0], upd[1], wa_hi, wa_lo);
    const float factor = stg.gates[2 * CHUNK];
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      const int t_ld = (lane & 7) + 8 * ((lane >> 3) & 1);
      const int c_ld = 16 * pair + 8 * (lane >> 4);
      uint32_t kb[4], lb[4];
      ldmatrix_x4_trans(kb, k_hi_sm + t_ld * QK_PITCH + c_ld);
      ldmatrix_x4_trans(lb, k_lo_sm + t_ld * QK_PITCH + c_ld);
      const uint32_t k0[2] = {kb[0], kb[1]}, k1[2] = {kb[2], kb[3]};
      const uint32_t l0[2] = {lb[0], lb[1]}, l1[2] = {lb[2], lb[3]};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        st[2 * pair][e] *= factor;
        st[2 * pair + 1][e] *= factor;
      }
      mma_m16n8k16_f16(st[2 * pair], wa_hi, k0);
      mma_m16n8k16_f16(st[2 * pair + 1], wa_hi, k1);
      mma_m16n8k16_f16(st[2 * pair], wa_lo, k0);
      mma_m16n8k16_f16(st[2 * pair + 1], wa_lo, k1);
      mma_m16n8k16_f16(st[2 * pair], wa_hi, l0);
      mma_m16n8k16_f16(st[2 * pair + 1], wa_hi, l1);
    }
    __syncthreads();
  }

  cp_async_wait<0>();
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int k0 = 8 * j + 2 * t4;
    const int k1 = k0 + 1;
    state_bh[(size_t)k0 * DIM + warp_v + g] = st[j][0];
    state_bh[(size_t)k1 * DIM + warp_v + g] = st[j][1];
    state_bh[(size_t)k0 * DIM + warp_v + g + 8] = st[j][2];
    state_bh[(size_t)k1 * DIM + warp_v + g + 8] = st[j][3];
  }
#endif
}

static bool current_device_supports_wy_tc() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    return false;
  }
  return major >= 8;
}

} // namespace gdn_wy

extern "C" void chunked_wy_gated_delta_rule_recurrence(
    const float *q, const float *k, const float *v, const float *g,
    const float *beta, uint8_t *scratch, float *state, float *output,
    int bh, int seq_len, int64_t stream) {
  if (!gdn_wy::current_device_supports_wy_tc() || seq_len < gdn_wy::CHUNK) {
    chunked_gated_delta_rule_recurrence(
        q, k, v, g, beta, state, output, bh, seq_len, 128, 128, stream);
    return;
  }
  const cudaStream_t custream = (cudaStream_t)stream;
  const int num_chunks = (seq_len + gdn_wy::CHUNK - 1) / gdn_wy::CHUNK;
  gdn_wy::gdn_wy_prepare_16_128_kernel<false>
      <<<dim3(num_chunks, bh), 256, 0, custream>>>(
          q, k, g, beta, scratch, seq_len, num_chunks, 1, 1.0f);
  gdn_wy::gdn_wy_scan_16_128_kernel<false, 64, 2>
      <<<dim3(2, bh), 128, 0, custream>>>(
          v, scratch, state, output, seq_len, num_chunks, 1);
}

extern "C" void chunked_wy_gated_delta_rule_recurrence_native(
    const float *q, const float *k, const float *v, const float *g,
    const float *beta, uint8_t *scratch, float *state, float *output,
    int batch, int num_heads, int seq_len, float qscale, int64_t stream) {
  if (!gdn_wy::current_device_supports_wy_tc() || seq_len < gdn_wy::CHUNK) {
    chunked_gated_delta_rule_recurrence_native(
        q, k, v, g, beta, state, output, batch, num_heads, seq_len, 128, 128,
        qscale, stream);
    return;
  }
  const cudaStream_t custream = (cudaStream_t)stream;
  const int bh = batch * num_heads;
  const int num_chunks = (seq_len + gdn_wy::CHUNK - 1) / gdn_wy::CHUNK;
  gdn_wy::gdn_wy_prepare_16_128_kernel<true>
      <<<dim3(num_chunks, bh), 256, 0, custream>>>(
          q, k, g, beta, scratch, seq_len, num_chunks, num_heads, qscale);
  gdn_wy::gdn_wy_scan_16_128_kernel<true, 64, 2>
      <<<dim3(2, bh), 128, 0, custream>>>(
          v, scratch, state, output, seq_len, num_chunks, num_heads);
}

// ============================================================================
// Kernel 2a: causal_conv1d_update (decode path, single step)
//
// Each thread handles one channel: shift conv_state left by 1,
// insert new value, dot product with weight, apply SiLU.
//
// x: [B, conv_dim, 1]  weight: [conv_dim, kernel_size]
// conv_state: [B, conv_dim, kernel_size] (in/out)
// output: [B, conv_dim, 1]
// ============================================================================

template <typename T>
__global__ void causal_conv1d_update_kernel(
    const T *__restrict__ x,      // [B, conv_dim, 1]
    const T *__restrict__ weight, // [conv_dim, kernel_size]
    T *__restrict__ conv_state,   // [B, conv_dim, kernel_size]
    T *__restrict__ output,       // [B, conv_dim, 1]
    int batch_size, int conv_dim, int kernel_size) {

  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;

  if (ch >= conv_dim || b >= batch_size)
    return;

  // Pointer to this batch/channel's conv state
  T *cs = conv_state + (b * conv_dim + ch) * kernel_size;
  const T *w = weight + ch * kernel_size;

  // Shift state left by 1
  for (int i = 0; i < kernel_size - 1; i++) {
    cs[i] = cs[i + 1];
  }
  // Insert new value
  cs[kernel_size - 1] = x[b * conv_dim + ch];

  // Dot product with weight
  float acc = 0.0f;
  for (int i = 0; i < kernel_size; i++) {
    acc += (float)cs[i] * (float)w[i];
  }

  // SiLU activation: x * sigmoid(x)
  float sig = 1.0f / (1.0f + expf(-acc));
  float result = acc * sig;

  output[b * conv_dim + ch] = (T)result;
}

extern "C" void causal_conv1d_update(const void *x, const void *weight,
                                     void *conv_state, void *output,
                                     int batch_size, int conv_dim,
                                     int kernel_size, int dtype,
                                     int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  dim3 block(256);
  dim3 grid((conv_dim + 255) / 256, batch_size);

  if (dtype == 0) {
    causal_conv1d_update_kernel<__half><<<grid, block, 0, custream>>>(
        (const __half *)x, (const __half *)weight, (__half *)conv_state,
        (__half *)output, batch_size, conv_dim, kernel_size);
  } else if (dtype == 1) {
    causal_conv1d_update_kernel<__nv_bfloat16><<<grid, block, 0, custream>>>(
        (const __nv_bfloat16 *)x, (const __nv_bfloat16 *)weight,
        (__nv_bfloat16 *)conv_state, (__nv_bfloat16 *)output, batch_size,
        conv_dim, kernel_size);
  } else {
    causal_conv1d_update_kernel<float><<<grid, block, 0, custream>>>(
        (const float *)x, (const float *)weight, (float *)conv_state,
        (float *)output, batch_size, conv_dim, kernel_size);
  }
}

// ============================================================================
// Kernel 2b: causal_conv1d_full (prefill path)
//
// Each thread handles one (channel, position): causal window with
// zero-padding, dot product with weight, SiLU.
// A second pass writes the conv_state from the last kernel_size positions.
//
// x: [B, conv_dim, S]  weight: [conv_dim, kernel_size]
// conv_state_out: [B, conv_dim, kernel_size]  output: [B, conv_dim, S]
// ============================================================================

template <typename T>
__global__ void causal_conv1d_full_kernel(
    const T *__restrict__ x,      // [B, conv_dim, S]
    const T *__restrict__ weight, // [conv_dim, kernel_size]
    T *__restrict__ output,       // [B, conv_dim, S]
    int batch_size, int conv_dim, int seq_len, int kernel_size) {

  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  const int pos = blockIdx.y;
  const int b = blockIdx.z;

  if (ch >= conv_dim || pos >= seq_len || b >= batch_size)
    return;

  const T *x_bch = x + (b * conv_dim + ch) * seq_len;
  const T *w = weight + ch * kernel_size;

  // Causal convolution: sum over kernel_size window ending at pos
  float acc = 0.0f;
  for (int i = 0; i < kernel_size; i++) {
    int src_pos = pos - (kernel_size - 1) + i;
    float x_val = (src_pos >= 0) ? (float)x_bch[src_pos] : 0.0f;
    acc += x_val * (float)w[i];
  }

  // SiLU
  float sig = 1.0f / (1.0f + expf(-acc));
  float result = acc * sig;

  output[(b * conv_dim + ch) * seq_len + pos] = (T)result;
}

template <typename T>
__global__ void save_conv_state_kernel(
    const T *__restrict__ x,        // [B, conv_dim, S]
    T *__restrict__ conv_state_out, // [B, conv_dim, kernel_size]
    int batch_size, int conv_dim, int seq_len, int kernel_size) {

  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;

  if (ch >= conv_dim || b >= batch_size)
    return;

  const T *x_bch = x + (b * conv_dim + ch) * seq_len;
  T *cs = conv_state_out + (b * conv_dim + ch) * kernel_size;

  // Save last kernel_size positions (zero-pad if seq_len < kernel_size)
  int pad = kernel_size - seq_len;
  for (int i = 0; i < kernel_size; i++) {
    if (i < pad) {
      cs[i] = (T)0.0f;
    } else {
      cs[i] = x_bch[seq_len - kernel_size + i];
    }
  }
}

extern "C" void causal_conv1d_full(const void *x, const void *weight,
                                   void *conv_state_out, void *output,
                                   int batch_size, int conv_dim, int seq_len,
                                   int kernel_size, int dtype, int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;

  // Main convolution kernel
  dim3 block(256);
  dim3 grid((conv_dim + 255) / 256, seq_len, batch_size);
  dim3 grid2((conv_dim + 255) / 256, batch_size);

  if (dtype == 0) {
    causal_conv1d_full_kernel<__half><<<grid, block, 0, custream>>>(
        (const __half *)x, (const __half *)weight, (__half *)output, batch_size,
        conv_dim, seq_len, kernel_size);
    save_conv_state_kernel<__half><<<grid2, block, 0, custream>>>(
        (const __half *)x, (__half *)conv_state_out, batch_size, conv_dim,
        seq_len, kernel_size);
  } else if (dtype == 1) {
    causal_conv1d_full_kernel<__nv_bfloat16><<<grid, block, 0, custream>>>(
        (const __nv_bfloat16 *)x, (const __nv_bfloat16 *)weight,
        (__nv_bfloat16 *)output, batch_size, conv_dim, seq_len, kernel_size);
    save_conv_state_kernel<__nv_bfloat16><<<grid2, block, 0, custream>>>(
        (const __nv_bfloat16 *)x, (__nv_bfloat16 *)conv_state_out, batch_size,
        conv_dim, seq_len, kernel_size);
  } else {
    causal_conv1d_full_kernel<float><<<grid, block, 0, custream>>>(
        (const float *)x, (const float *)weight, (float *)output, batch_size,
        conv_dim, seq_len, kernel_size);
    save_conv_state_kernel<float><<<grid2, block, 0, custream>>>(
        (const float *)x, (float *)conv_state_out, batch_size, conv_dim,
        seq_len, kernel_size);
  }
}

// ============================================================================
// Kernel 3: fused_gdn_gating
//
// Fuses: beta = sigmoid(b), g = -exp(a_log) * softplus(a + dt_bias)
// a_log and dt_bias are per-head (broadcast over batch*seq).
//
// b, a: [total]  a_log, dt_bias: [num_heads]
// beta_out, g_out: [total]
// ============================================================================

template <typename T>
__global__ void
fused_gdn_gating_kernel(const T *__restrict__ b,
                        const T *__restrict__ a,
                        const float *__restrict__ neg_exp_a,
                        const float *__restrict__ dt_bias,
                        T *__restrict__ beta_out,
                        T *__restrict__ g_out,
                        int total_elements, int num_heads) {

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elements)
    return;

  int head_idx = idx % num_heads;

  float b_val = (float)b[idx];
  float beta = 1.0f / (1.0f + expf(-b_val));

  float a_val = (float)a[idx];
  float sp_input = a_val + dt_bias[head_idx];
  float softplus_val =
      (sp_input > 20.0f) ? sp_input : log1pf(expf(sp_input));
  float g_val = neg_exp_a[head_idx] * softplus_val;

  beta_out[idx] = (T)beta;
  g_out[idx] = (T)g_val;
}

extern "C" void fused_gdn_gating(const void *b, const void *a,
                                 const float *neg_exp_a, const float *dt_bias,
                                 void *beta_out, void *g_out,
                                 int total_elements, int num_heads, int dtype,
                                 int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  dim3 block(256);
  dim3 grid((total_elements + 255) / 256);

  if (dtype == 0) {
    fused_gdn_gating_kernel<__half><<<grid, block, 0, custream>>>(
        (const __half *)b, (const __half *)a, neg_exp_a, dt_bias,
        (__half *)beta_out, (__half *)g_out, total_elements, num_heads);
  } else if (dtype == 1) {
    fused_gdn_gating_kernel<__nv_bfloat16><<<grid, block, 0, custream>>>(
        (const __nv_bfloat16 *)b, (const __nv_bfloat16 *)a, neg_exp_a, dt_bias,
        (__nv_bfloat16 *)beta_out, (__nv_bfloat16 *)g_out, total_elements,
        num_heads);
  } else {
    fused_gdn_gating_kernel<float><<<grid, block, 0, custream>>>(
        (const float *)b, (const float *)a, neg_exp_a, dt_bias,
        (float *)beta_out, (float *)g_out, total_elements, num_heads);
  }
}

// ============================================================================
// Kernel 4: causal_conv1d_update_indexed (in-place pool-indexed decode update)
//
// Reads slot = slot_indices[b] and shifts/updates conv_state_pool[slot, ch, :]
// directly in place, eliminating B-row gather/scatter copies and making B > 1
// decode 100% CUDA-graph-capturable across arbitrary slot permutations.
// ============================================================================

template <typename T>
__global__ void causal_conv1d_update_indexed_kernel(
    const T *__restrict__ x,               // [B, conv_dim]
    const T *__restrict__ weight,          // [conv_dim, kernel_size]
    T *__restrict__ conv_state_pool,       // [pool_cap, conv_dim, kernel_size]
    const uint32_t *__restrict__ slot_ids, // [B]
    T *__restrict__ output,                // [B, conv_dim]
    int batch_size, int pool_cap, int conv_dim, int kernel_size) {
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (ch >= conv_dim || b >= batch_size)
    return;

  const uint32_t slot = slot_ids[b];
  if (slot >= (uint32_t)pool_cap)
    return;

  T *cs = conv_state_pool +
          ((size_t)slot * (size_t)conv_dim + (size_t)ch) * (size_t)kernel_size;
  const T *w = weight + (size_t)ch * (size_t)kernel_size;

  for (int i = 0; i < kernel_size - 1; i++) {
    cs[i] = cs[i + 1];
  }
  cs[kernel_size - 1] = x[(size_t)b * (size_t)conv_dim + (size_t)ch];

  float acc = 0.0f;
  for (int i = 0; i < kernel_size; i++) {
    acc += (float)cs[i] * (float)w[i];
  }
  float sig = 1.0f / (1.0f + expf(-acc));
  output[(size_t)b * (size_t)conv_dim + (size_t)ch] = (T)(acc * sig);
}

extern "C" void causal_conv1d_update_indexed(
    const void *x, const void *weight, void *conv_state_pool,
    const uint32_t *slot_ids, void *output, int batch_size, int pool_cap,
    int conv_dim, int kernel_size, int dtype, int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  dim3 block(256);
  dim3 grid((conv_dim + 255) / 256, batch_size);

  if (dtype == 0) {
    causal_conv1d_update_indexed_kernel<__half><<<grid, block, 0, custream>>>(
        (const __half *)x, (const __half *)weight, (__half *)conv_state_pool,
        slot_ids, (__half *)output, batch_size, pool_cap, conv_dim,
        kernel_size);
  } else if (dtype == 1) {
    causal_conv1d_update_indexed_kernel<__nv_bfloat16>
        <<<grid, block, 0, custream>>>(
            (const __nv_bfloat16 *)x, (const __nv_bfloat16 *)weight,
            (__nv_bfloat16 *)conv_state_pool, slot_ids,
            (__nv_bfloat16 *)output, batch_size, pool_cap, conv_dim,
            kernel_size);
  } else {
    causal_conv1d_update_indexed_kernel<float><<<grid, block, 0, custream>>>(
        (const float *)x, (const float *)weight, (float *)conv_state_pool,
        slot_ids, (float *)output, batch_size, pool_cap, conv_dim,
        kernel_size);
  }
}

// ============================================================================
// Kernel 5: gdn_decode_mixer_128_indexed (in-place pool-indexed GDN mixer)
//
// Fused single-token GDN decode mixer for K = V = 128 matching
// `hanzo_ml::zen6::try_gdn_decode_mixer_128`:
//   - L2 norm q (scaled by 1/sqrt(128)) and k (eps = 1e-6), kh = vh % num_k_heads
//   - beta = sigmoid(b), g = neg_exp_a[vh] * softplus(a + dt_bias[vh]), decay = exp(g)
//   - Single-read / single-write in-place update of state_pool[slot_ids[b], vh, :, :]
//   - RMSNormGated with silu or sigmoid gate on z -> output in F16 / BF16 / F32
// ============================================================================

__device__ __forceinline__ float gdn_warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

template <typename OutT>
__global__ void gdn_decode_mixer_128_indexed_kernel(
    const float *__restrict__ mixed_qkv,   // [B, 2*num_k_heads*128 + num_v_heads*128]
    const float *__restrict__ a_in,        // [B * num_v_heads]
    const float *__restrict__ b_in,        // [B * num_v_heads]
    const float *__restrict__ z_in,        // [B * num_v_heads * 128]
    const float *__restrict__ neg_exp_a,   // [num_v_heads]
    const float *__restrict__ dt_bias,     // [num_v_heads]
    const float *__restrict__ norm_w,      // [128]
    float *__restrict__ state_pool,        // [pool_cap, num_v_heads, 128, 128]
    const uint32_t *__restrict__ slot_ids, // [B]
    OutT *__restrict__ out,                // [B * num_v_heads * 128]
    int pool_cap, int num_k_heads, int num_v_heads, float eps,
    int use_sigmoid) {
  const int gvh = blockIdx.x;
  const int b_idx = gvh / num_v_heads;
  const int vh = gvh % num_v_heads;
  const int tid = threadIdx.x; // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t slot = slot_ids[b_idx];
  if (slot >= (uint32_t)pool_cap)
    return;

  const int kh = vh % num_k_heads;
  const int key_dim = num_k_heads * 128;
  const int val_dim = num_v_heads * 128;
  const size_t qkv_base = (size_t)b_idx * (size_t)(2 * key_dim + val_dim);

  const float q_raw = mixed_qkv[qkv_base + (size_t)kh * 128 + tid];
  const float k_raw = mixed_qkv[qkv_base + (size_t)key_dim + (size_t)kh * 128 + tid];
  const float v_val = mixed_qkv[qkv_base + (size_t)(2 * key_dim) + (size_t)vh * 128 + tid];
  const float zv = z_in[(size_t)gvh * 128 + tid];

  __shared__ float q_buf[128];
  __shared__ float k_buf[128];
  __shared__ float sg_q[4];
  __shared__ float sg_k[4];

  const float q_w = gdn_warp_reduce_sum(q_raw * q_raw);
  const float k_w = gdn_warp_reduce_sum(k_raw * k_raw);
  if (lane == 0) {
    sg_q[warp] = q_w;
    sg_k[warp] = k_w;
  }
  __syncthreads();

  const float q_tot = sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3];
  const float k_tot = sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3];
  // q_scale = 1 / sqrt(128) = 0.08838834764831845f
  q_buf[tid] = q_raw * rsqrtf(q_tot + 1e-6f) * 0.08838835f;
  k_buf[tid] = k_raw * rsqrtf(k_tot + 1e-6f);
  __syncthreads();

  const float beta = 1.0f / (1.0f + expf(-b_in[gvh]));
  const float xa = a_in[gvh] + dt_bias[vh];
  float sp;
  if (xa > 20.0f) {
    sp = xa;
  } else if (xa > 0.0f) {
    sp = xa + log1pf(expf(-xa));
  } else {
    sp = log1pf(expf(xa));
  }
  const float decay = expf(neg_exp_a[vh] * sp);

  float *st_ptr =
      state_pool + ((size_t)slot * (size_t)num_v_heads + (size_t)vh) * 16384ULL + tid;

  // Load state column once into registers, fuse decay + kv_mem, then update + y_val,
  // and write back once (halving global memory reads vs. 2-pass unbuffered scans).
  float s[128];
  float kv_mem = 0.0f;
#pragma unroll
  for (int j = 0; j < 128; j++) {
    float sj = st_ptr[(size_t)j * 128] * decay;
    s[j] = sj;
    kv_mem = __fmaf_rn(sj, k_buf[j], kv_mem);
  }
  const float delta = (v_val - kv_mem) * beta;

  float y_val = 0.0f;
#pragma unroll
  for (int j = 0; j < 128; j++) {
    float sj = __fmaf_rn(k_buf[j], delta, s[j]);
    st_ptr[(size_t)j * 128] = sj;
    y_val = __fmaf_rn(sj, q_buf[j], y_val);
  }

  const float y_w = gdn_warp_reduce_sum(y_val * y_val);
  if (lane == 0) {
    sg_q[warp] = y_w;
  }
  __syncthreads();

  const float y_tot = sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3];
  const float inv_rms = rsqrtf(y_tot * (1.0f / 128.0f) + eps);
  const float z_sig = 1.0f / (1.0f + expf(-zv));
  const float gate = use_sigmoid ? z_sig : (zv * z_sig);
  const float out_f32 = y_val * inv_rms * norm_w[tid] * gate;

  if constexpr (std::is_same_v<OutT, __half>) {
    out[(size_t)gvh * 128 + tid] = __float2half_rn(out_f32);
  } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
    out[(size_t)gvh * 128 + tid] = __float2bfloat16_rn(out_f32);
  } else {
    out[(size_t)gvh * 128 + tid] = out_f32;
  }
}

extern "C" void gdn_decode_mixer_128_indexed(
    const float *mixed_qkv, const float *a_in, const float *b_in,
    const float *z_in, const float *neg_exp_a, const float *dt_bias,
    const float *norm_w, float *state_pool, const uint32_t *slot_ids, void *out,
    int batch_size, int pool_cap, int num_k_heads, int num_v_heads, float eps,
    int use_sigmoid, int out_dtype, int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  const int total_heads = batch_size * num_v_heads;
  dim3 grid(total_heads);
  dim3 block(128);

  if (out_dtype == 0) {
    gdn_decode_mixer_128_indexed_kernel<__half><<<grid, block, 0, custream>>>(
        mixed_qkv, a_in, b_in, z_in, neg_exp_a, dt_bias, norm_w, state_pool,
        slot_ids, (__half *)out, pool_cap, num_k_heads, num_v_heads, eps,
        use_sigmoid);
  } else if (out_dtype == 1) {
    gdn_decode_mixer_128_indexed_kernel<__nv_bfloat16>
        <<<grid, block, 0, custream>>>(
            mixed_qkv, a_in, b_in, z_in, neg_exp_a, dt_bias, norm_w, state_pool,
            slot_ids, (__nv_bfloat16 *)out, pool_cap, num_k_heads, num_v_heads,
            eps, use_sigmoid);
  } else {
    gdn_decode_mixer_128_indexed_kernel<float><<<grid, block, 0, custream>>>(
        mixed_qkv, a_in, b_in, z_in, neg_exp_a, dt_bias, norm_w, state_pool,
        slot_ids, (float *)out, pool_cap, num_k_heads, num_v_heads, eps,
        use_sigmoid);
  }
}

// ============================================================================
// Kernel 6: scatter_rows_indexed (single-launch dim-0 scatter into state pool)
//
// Copies src[b, 0..row_elems] -> dst_pool[slot_ids[b], 0..row_elems] in one
// launch, reading slot_ids from GPU memory so PLE n-gram and fallback pooled
// scatter stay 100% CUDA-graph-capturable across arbitrary slot permutations.
// ============================================================================

template <typename T>
__global__ void scatter_rows_indexed_kernel(
    const T *__restrict__ src,             // [B, row_elems]
    T *__restrict__ dst_pool,              // [pool_cap, row_elems]
    const uint32_t *__restrict__ slot_ids, // [B]
    int batch_size, int pool_cap, size_t row_elems) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (idx >= row_elems || b >= batch_size)
    return;
  const uint32_t slot = slot_ids[b];
  if (slot >= (uint32_t)pool_cap)
    return;
  dst_pool[(size_t)slot * row_elems + idx] = src[(size_t)b * row_elems + idx];
}

extern "C" void scatter_rows_indexed(
    const void *src, void *dst_pool, const uint32_t *slot_ids, int batch_size,
    int pool_cap, size_t row_elems, int elem_bytes, int64_t stream) {
  if (batch_size <= 0 || row_elems == 0)
    return;
  const cudaStream_t custream = (cudaStream_t)stream;
  dim3 block(256);
  dim3 grid((unsigned int)((row_elems + 255) / 256), (unsigned int)batch_size);

  if (elem_bytes == 2) {
    scatter_rows_indexed_kernel<uint16_t><<<grid, block, 0, custream>>>(
        (const uint16_t *)src, (uint16_t *)dst_pool, slot_ids, batch_size,
        pool_cap, row_elems);
  } else if (elem_bytes == 4) {
    scatter_rows_indexed_kernel<uint32_t><<<grid, block, 0, custream>>>(
        (const uint32_t *)src, (uint32_t *)dst_pool, slot_ids, batch_size,
        pool_cap, row_elems);
  } else {
    const size_t total_bytes = row_elems * (size_t)elem_bytes;
    dim3 byte_grid((unsigned int)((total_bytes + 255) / 256),
                   (unsigned int)batch_size);
    scatter_rows_indexed_kernel<uint8_t><<<byte_grid, block, 0, custream>>>(
        (const uint8_t *)src, (uint8_t *)dst_pool, slot_ids, batch_size,
        pool_cap, total_bytes);
  }
}
