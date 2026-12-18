// Fused zero-sync CUDA QSA sparse prefill & speculative-verify attention kernel.
//
// Computes exact QSA sparse attention directly from GPU-resident `top_groups`
// `[sparse_n, blocks]` (u32) + eager or paged KV cache (BF16, F16, or F8E4M3 FP8
// with scalar/per-head dequant scales) without ANY GPU->CPU sync, CPU union(),
// CPU mask upload, or intermediate K/V gather buffer.
//
// Supports:
//   - Eager KV cache `[1, kv_heads, kv_stride, HD]` (BF16 / F16)
//   - Standard Paged KV cache: K `[B, kv_heads, HD/x, S, x]`, V `[B, kv_heads, HD, S]`
//     in BF16, F16, and F8E4M3 (bit-exact E4M3 -> FP16 staging in SMEM, 16 KiB/block)
//   - FlashInfer HND Paged KV cache `[B, kv_heads, S, HD]` (BF16 / F16)
//   - Split-KV (`num_splits > 1`) when `sparse_n * kv_heads` is small (e.g. DFlash 2
//     S=8/16 verify) so all SMs stay saturated.

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <type_traits>

namespace {

constexpr uint32_t QSA_TILE_TOKS = 16u;
constexpr uint32_t QSA_INVALID_GROUP = 0xFFFFFFFFu;
constexpr float QSA_LOG2_E = 1.4426950408889634f;

constexpr int QSA_LAYOUT_EAGER = 0;
constexpr int QSA_LAYOUT_PAGED_STD = 1;
constexpr int QSA_LAYOUT_PAGED_STD_FP8 = 2;
constexpr int QSA_LAYOUT_PAGED_HND = 3;

template <typename T> __device__ __forceinline__ float qsa_to_f32(T v) {
  if constexpr (std::is_same_v<T, __half>) {
    return __half2float(v);
  } else {
    return __bfloat162float(v);
  }
}

template <typename T> __device__ __forceinline__ T qsa_from_f32(float v) {
  if constexpr (std::is_same_v<T, __half>) {
    return __float2half_rn(v);
  } else {
    return __float2bfloat16_rn(v);
  }
}

// Load 2 elements from shared memory as float2 using hardware paired convert.
template <typename ST>
__device__ __forceinline__ float2 qsa_load_f2(const ST *ptr) {
  if constexpr (std::is_same_v<ST, __half>) {
    __half2 h2 = *reinterpret_cast<const __half2 *>(ptr);
    return __half22float2(h2);
  } else {
#if !defined(NO_BF16_KERNEL) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162 *>(ptr);
    return __bfloat1622float2(b2);
#else
    return make_float2(qsa_to_f32(ptr[0]), qsa_to_f32(ptr[1]));
#endif
  }
}

// Bit-exact OCP E4M3FN (`float8::F8E4M3`) -> IEEE FP16 (`__half`).
// Every finite E4M3 value (range +-448, min subnormal 2^-9) is an exact normal
// FP16 number, so staging dequantized FP8 rows in SMEM as `__half` preserves
// 100% of E4M3 precision at half the SMEM footprint of FP32.
__device__ __forceinline__ __half qsa_fp8_e4m3_to_half(uint8_t b) {
  uint16_t sign = static_cast<uint16_t>(b & 0x80u) << 8;
  uint16_t exp = static_cast<uint16_t>((b >> 3) & 0x0Fu);
  uint16_t man = static_cast<uint16_t>(b & 0x07u);
  uint16_t hbits;
  if (exp == 0u) {
    if (man == 0u) {
      hbits = sign;
    } else {
      uint32_t shift = static_cast<uint32_t>(__clz(static_cast<uint32_t>(man))) - 29u;
      uint16_t e16 = static_cast<uint16_t>(8u - shift);
      uint16_t m16 = static_cast<uint16_t>(((man << (shift + 1u)) & 0x07u) << 7);
      hbits = sign | static_cast<uint16_t>(e16 << 10) | m16;
    }
  } else if (exp == 15u && man == 7u) {
    hbits = sign | 0x7E00u;
  } else {
    hbits = sign | static_cast<uint16_t>((exp + 8u) << 10) | static_cast<uint16_t>(man << 7);
  }
  return __ushort_as_half(hbits);
}

// Cooperative global -> SMEM load of `count` K and V rows for one QSA tile.
// Shared between single-sequence prefill/verify and batched paged sparse decode.
template <typename QT, typename ST, int HD, int LAYOUT>
__device__ __forceinline__ void qsa_load_kv_tile(
    const void *__restrict__ k_raw,
    const void *__restrict__ v_raw,
    ST (*k_sh)[HD],
    ST (*v_sh)[HD + 8],
    const uint32_t *tok_ids,
    const uint32_t *phys_blk_sh,
    const uint32_t *blk_off_sh,
    uint32_t count,
    uint32_t kv_head,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t block_size,
    uint32_t x_vec,
    uint32_t ratio,
    uint32_t tid,
    uint32_t n_threads) {
  constexpr uint32_t VEC8_PER_ROW = static_cast<uint32_t>(HD) / 8u;
  constexpr uint32_t VEC16_PER_ROW = static_cast<uint32_t>(HD) / 16u;

  if constexpr (LAYOUT == QSA_LAYOUT_EAGER) {
    const QT *k_base =
        reinterpret_cast<const QT *>(k_raw) +
        static_cast<size_t>(kv_head) * kv_stride * HD;
    const QT *v_base =
        reinterpret_cast<const QT *>(v_raw) +
        static_cast<size_t>(kv_head) * kv_stride * HD;
    const uint32_t total_vec = count * VEC8_PER_ROW;
    for (uint32_t idx = tid; idx < total_vec; idx += n_threads) {
      uint32_t t = idx / VEC8_PER_ROW;
      uint32_t v_off = idx % VEC8_PER_ROW;
      uint32_t tok = tok_ids[t];
      const size_t row_off = static_cast<size_t>(tok) * HD;
      reinterpret_cast<uint4 *>(&k_sh[t][0])[v_off] =
          reinterpret_cast<const uint4 *>(k_base + row_off)[v_off];
      reinterpret_cast<uint4 *>(&v_sh[t][0])[v_off] =
          reinterpret_cast<const uint4 *>(v_base + row_off)[v_off];
    }
  } else if constexpr (LAYOUT == QSA_LAYOUT_PAGED_HND) {
    const QT *k_base = reinterpret_cast<const QT *>(k_raw);
    const QT *v_base = reinterpret_cast<const QT *>(v_raw);
    const uint32_t total_vec = count * VEC8_PER_ROW;
    for (uint32_t idx = tid; idx < total_vec; idx += n_threads) {
      uint32_t t = idx / VEC8_PER_ROW;
      uint32_t v_off = idx % VEC8_PER_ROW;
      uint32_t pb = phys_blk_sh[t];
      uint32_t bo = blk_off_sh[t];
      const size_t row_off =
          ((static_cast<size_t>(pb) * kv_heads + kv_head) * block_size + bo) *
          HD;
      reinterpret_cast<uint4 *>(&k_sh[t][0])[v_off] =
          reinterpret_cast<const uint4 *>(k_base + row_off)[v_off];
      reinterpret_cast<uint4 *>(&v_sh[t][0])[v_off] =
          reinterpret_cast<const uint4 *>(v_base + row_off)[v_off];
    }
  } else if constexpr (LAYOUT == QSA_LAYOUT_PAGED_STD) {
    const QT *k_base = reinterpret_cast<const QT *>(k_raw);
    const QT *v_base = reinterpret_cast<const QT *>(v_raw);
    // K: [num_blocks, kv_heads, HD/x_vec, block_size, x_vec]
    if (x_vec == 8u) {
      const uint32_t total_vec = count * VEC8_PER_ROW;
      for (uint32_t idx = tid; idx < total_vec; idx += n_threads) {
        uint32_t t = idx / VEC8_PER_ROW;
        uint32_t c = idx % VEC8_PER_ROW;
        uint32_t pb = phys_blk_sh[t];
        uint32_t bo = blk_off_sh[t];
        const size_t k_off =
            (((static_cast<size_t>(pb) * kv_heads + kv_head) * VEC8_PER_ROW +
              c) *
                 block_size +
             bo) *
            8u;
        reinterpret_cast<uint4 *>(&k_sh[t][0])[c] =
            *reinterpret_cast<const uint4 *>(k_base + k_off);
      }
    } else {
      const uint32_t chunks = static_cast<uint32_t>(HD) / x_vec;
      const uint32_t total_elems = count * HD;
      for (uint32_t idx = tid; idx < total_elems; idx += n_threads) {
        uint32_t t = idx / HD;
        uint32_t d = idx % HD;
        uint32_t c = d / x_vec;
        uint32_t r = d % x_vec;
        uint32_t pb = phys_blk_sh[t];
        uint32_t bo = blk_off_sh[t];
        const size_t k_off =
            (((static_cast<size_t>(pb) * kv_heads + kv_head) * chunks + c) *
                 block_size +
             bo) *
                x_vec +
            r;
        k_sh[t][d] = k_base[k_off];
      }
    }
    // V: [num_blocks, kv_heads, HD, block_size]
    // When count == 16 and 4 aligned groups of 4 sit inside blocks (block_size % 4 == 0),
    // load 4 contiguous elements (64-bit uint2) per group in 1 LDG instruction!
    const bool v_vec4_ok = (count == QSA_TILE_TOKS) && (ratio == 4u) &&
                           ((block_size & 3u) == 0u) &&
                           ((blk_off_sh[0] & 3u) == 0u) &&
                           ((blk_off_sh[4] & 3u) == 0u) &&
                           ((blk_off_sh[8] & 3u) == 0u) &&
                           ((blk_off_sh[12] & 3u) == 0u) &&
                           (phys_blk_sh[0] == phys_blk_sh[3]) &&
                           (phys_blk_sh[4] == phys_blk_sh[7]) &&
                           (phys_blk_sh[8] == phys_blk_sh[11]) &&
                           (phys_blk_sh[12] == phys_blk_sh[15]);
    if (v_vec4_ok) {
      const uint32_t total_g = 4u * HD;
      for (uint32_t idx = tid; idx < total_g; idx += n_threads) {
        uint32_t g = idx & 3u;
        uint32_t d = idx >> 2;
        uint32_t t0 = g << 2;
        uint32_t pb = phys_blk_sh[t0];
        uint32_t bo = blk_off_sh[t0];
        const size_t v_off =
            ((static_cast<size_t>(pb) * kv_heads + kv_head) * HD + d) *
                block_size +
            bo;
        uint2 raw4 = *reinterpret_cast<const uint2 *>(v_base + v_off);
        const QT *vals = reinterpret_cast<const QT *>(&raw4);
        v_sh[t0 + 0u][d] = vals[0];
        v_sh[t0 + 1u][d] = vals[1];
        v_sh[t0 + 2u][d] = vals[2];
        v_sh[t0 + 3u][d] = vals[3];
      }
    } else {
      const uint32_t total_elems = count * HD;
      for (uint32_t idx = tid; idx < total_elems; idx += n_threads) {
        uint32_t t = idx % count;
        uint32_t d = idx / count;
        uint32_t pb = phys_blk_sh[t];
        uint32_t bo = blk_off_sh[t];
        const size_t v_off =
            ((static_cast<size_t>(pb) * kv_heads + kv_head) * HD + d) *
                block_size +
            bo;
        v_sh[t][d] = v_base[v_off];
      }
    }
  } else if constexpr (LAYOUT == QSA_LAYOUT_PAGED_STD_FP8) {
    const uint8_t *k_base = reinterpret_cast<const uint8_t *>(k_raw);
    const uint8_t *v_base = reinterpret_cast<const uint8_t *>(v_raw);
    // K: [num_blocks, kv_heads, HD/x_vec, block_size, x_vec] (u8 F8E4M3)
    if (x_vec == 16u) {
      const uint32_t total_chunks = count * VEC16_PER_ROW;
      for (uint32_t idx = tid; idx < total_chunks; idx += n_threads) {
        uint32_t t = idx / VEC16_PER_ROW;
        uint32_t c = idx % VEC16_PER_ROW;
        uint32_t pb = phys_blk_sh[t];
        uint32_t bo = blk_off_sh[t];
        const size_t k_off =
            (((static_cast<size_t>(pb) * kv_heads + kv_head) * VEC16_PER_ROW +
              c) *
                 block_size +
             bo) *
            16u;
        uint4 raw16 = *reinterpret_cast<const uint4 *>(k_base + k_off);
        const uint8_t *bytes = reinterpret_cast<const uint8_t *>(&raw16);
        __half *dst = &k_sh[t][c * 16u];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          dst[i] = qsa_fp8_e4m3_to_half(bytes[i]);
        }
      }
    } else {
      const uint32_t chunks = static_cast<uint32_t>(HD) / x_vec;
      const uint32_t total_elems = count * HD;
      for (uint32_t idx = tid; idx < total_elems; idx += n_threads) {
        uint32_t t = idx / HD;
        uint32_t d = idx % HD;
        uint32_t c = d / x_vec;
        uint32_t r = d % x_vec;
        uint32_t pb = phys_blk_sh[t];
        uint32_t bo = blk_off_sh[t];
        const size_t k_off =
            (((static_cast<size_t>(pb) * kv_heads + kv_head) * chunks + c) *
                 block_size +
             bo) *
                x_vec +
            r;
        k_sh[t][d] = qsa_fp8_e4m3_to_half(k_base[k_off]);
      }
    }
    // V: [num_blocks, kv_heads, HD, block_size] (u8 F8E4M3)
    const bool v_vec4_ok = (count == QSA_TILE_TOKS) && (ratio == 4u) &&
                           ((block_size & 3u) == 0u) &&
                           ((blk_off_sh[0] & 3u) == 0u) &&
                           ((blk_off_sh[4] & 3u) == 0u) &&
                           ((blk_off_sh[8] & 3u) == 0u) &&
                           ((blk_off_sh[12] & 3u) == 0u) &&
                           (phys_blk_sh[0] == phys_blk_sh[3]) &&
                           (phys_blk_sh[4] == phys_blk_sh[7]) &&
                           (phys_blk_sh[8] == phys_blk_sh[11]) &&
                           (phys_blk_sh[12] == phys_blk_sh[15]);
    if (v_vec4_ok) {
      const uint32_t total_g = 4u * HD;
      for (uint32_t idx = tid; idx < total_g; idx += n_threads) {
        uint32_t g = idx & 3u;
        uint32_t d = idx >> 2;
        uint32_t t0 = g << 2;
        uint32_t pb = phys_blk_sh[t0];
        uint32_t bo = blk_off_sh[t0];
        const size_t v_off =
            ((static_cast<size_t>(pb) * kv_heads + kv_head) * HD + d) *
                block_size +
            bo;
        uint32_t raw4 = *reinterpret_cast<const uint32_t *>(v_base + v_off);
        v_sh[t0 + 0u][d] = qsa_fp8_e4m3_to_half(static_cast<uint8_t>(raw4 & 0xFFu));
        v_sh[t0 + 1u][d] = qsa_fp8_e4m3_to_half(static_cast<uint8_t>((raw4 >> 8) & 0xFFu));
        v_sh[t0 + 2u][d] = qsa_fp8_e4m3_to_half(static_cast<uint8_t>((raw4 >> 16) & 0xFFu));
        v_sh[t0 + 3u][d] = qsa_fp8_e4m3_to_half(static_cast<uint8_t>((raw4 >> 24) & 0xFFu));
      }
    } else {
      const uint32_t total_elems = count * HD;
      for (uint32_t idx = tid; idx < total_elems; idx += n_threads) {
        uint32_t t = idx % count;
        uint32_t d = idx / count;
        uint32_t pb = phys_blk_sh[t];
        uint32_t bo = blk_off_sh[t];
        const size_t v_off =
            ((static_cast<size_t>(pb) * kv_heads + kv_head) * HD + d) *
                block_size +
            bo;
        v_sh[t][d] = qsa_fp8_e4m3_to_half(v_base[v_off]);
      }
    }
  }
}

// Core templated kernel:
//   QT: query & output dtype (__nv_bfloat16 or __half)
//   ST: shared-memory K/V staging dtype (same as QT for BF16/F16, __half for FP8)
//   HD: head dimension (64, 128, or 256)
//   LAYOUT: QSA_LAYOUT_{EAGER, PAGED_STD, PAGED_STD_FP8, PAGED_HND}
template <typename QT, typename ST, int HD, int LAYOUT>
__global__ void qsa_sparse_prefill_kernel(
    const QT *__restrict__ q,
    const void *__restrict__ k_raw,
    const void *__restrict__ v_raw,
    const uint32_t *__restrict__ top_groups,
    const uint32_t *__restrict__ block_table,
    const float *__restrict__ k_scale_ptr,
    const float *__restrict__ v_scale_ptr,
    QT *__restrict__ out,
    float *__restrict__ partial_o,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t block_size,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale) {
  constexpr uint32_t ELEMS = static_cast<uint32_t>(HD) / 32u; // 2, 4, or 8

  const uint32_t q_idx = blockIdx.x;
  const uint32_t kv_head = blockIdx.y;
  const uint32_t split_idx = blockIdx.z;
  const uint32_t lane = threadIdx.x; // 0..31
  const uint32_t sg = threadIdx.y;   // 0..fold-1
  if (q_idx >= sparse_n || kv_head >= kv_heads || sg >= fold) {
    return;
  }

  const uint32_t n_threads = 32u * fold;
  const uint32_t tid = sg * 32u + lane;
  const uint32_t head = kv_head * fold + sg;

  // Shared memory staging (16 KiB total for HD=256, TILE_TOKS=16).
  __shared__ alignas(16) ST k_sh[QSA_TILE_TOKS][HD];
  __shared__ alignas(16) ST v_sh[QSA_TILE_TOKS][HD + 8];
  __shared__ uint32_t tok_ids[QSA_TILE_TOKS];
  __shared__ uint32_t phys_blk_sh[QSA_TILE_TOKS];
  __shared__ uint32_t blk_off_sh[QSA_TILE_TOKS];
  __shared__ uint32_t tile_count_sh;

  float k_scale = 1.0f;
  float v_scale = 1.0f;
  if constexpr (LAYOUT == QSA_LAYOUT_PAGED_STD_FP8) {
    if (k_scale_len == 1u) {
      k_scale = k_scale_ptr[0];
    } else if (k_scale_len > 1u) {
      k_scale = k_scale_ptr[kv_head];
    }
    if (v_scale_len == 1u) {
      v_scale = v_scale_ptr[0];
    } else if (v_scale_len > 1u) {
      v_scale = v_scale_ptr[kv_head];
    }
  }

  // Pre-scale Q by (1/sqrt(HD)) * log2(e) * k_scale so inner loop uses exp2f().
  const float q_scale = scale * QSA_LOG2_E * k_scale;
  const QT *q_row =
      q + (static_cast<size_t>(head) * sparse_n + q_idx) * HD + lane * ELEMS;

  float q_reg[ELEMS];
  float o_reg[ELEMS];
#pragma unroll
  for (uint32_t i = 0u; i < ELEMS; ++i) {
    q_reg[i] = qsa_to_f32(q_row[i]) * q_scale;
    o_reg[i] = 0.0f;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  const uint32_t *g_row = top_groups + static_cast<size_t>(q_idx) * blocks;
  const uint32_t pos = pos_start + q_idx;
  const uint32_t tail_start = ((pos + 1u) / ratio) * ratio;
  const uint32_t tail_len = (pos + 1u) - tail_start;

  const uint32_t blocks_per_split = (blocks + num_splits - 1u) / num_splits;
  const uint32_t b_start = min(split_idx * blocks_per_split, blocks);
  const uint32_t b_end = min(b_start + blocks_per_split, blocks);
  const bool include_tail = (split_idx + 1u == num_splits);

  uint32_t b_cursor = b_start;
  uint32_t tail_done = 0u;

  while (true) {
    if (tid == 0u) {
      uint32_t cnt = 0u;
      while (b_cursor < b_end && (cnt + ratio) <= QSA_TILE_TOKS) {
        uint32_t g = g_row[b_cursor];
        if (g == QSA_INVALID_GROUP) {
          b_cursor = b_end;
          break;
        }
        uint32_t t0 = g * ratio;
        for (uint32_t r = 0u; r < ratio; ++r) {
          tok_ids[cnt + r] = t0 + r;
        }
        cnt += ratio;
        b_cursor += 1u;
      }
      if (b_cursor >= b_end && include_tail && tail_done < tail_len) {
        while (tail_done < tail_len && cnt < QSA_TILE_TOKS) {
          tok_ids[cnt] = tail_start + tail_done;
          cnt += 1u;
          tail_done += 1u;
        }
      }
      tile_count_sh = cnt;
    }
    __syncthreads();

    const uint32_t count = tile_count_sh;
    if (count == 0u) {
      break;
    }

    // For paged layouts, translate logical token -> (phys_blk, blk_off) once per tile.
    if constexpr (LAYOUT != QSA_LAYOUT_EAGER) {
      if (tid < count) {
        uint32_t tok = tok_ids[tid];
        phys_blk_sh[tid] = block_table[tok / block_size];
        blk_off_sh[tid] = tok % block_size;
      }
      __syncthreads();
    }

    // Cooperative global -> SMEM load of K and V rows for this tile.
    qsa_load_kv_tile<QT, ST, HD, LAYOUT>(
        k_raw, v_raw, k_sh, v_sh, tok_ids, phys_blk_sh, blk_off_sh, count,
        kv_head, kv_heads, kv_stride, block_size, x_vec, ratio, tid, n_threads);
    __syncthreads();

    // Score all `count` keys in this tile across all `fold` query heads in parallel.
    float scores[QSA_TILE_TOKS];
    float m_tile = -INFINITY;
    const uint32_t lane_off = lane * ELEMS;

    for (uint32_t t = 0u; t < count; ++t) {
      const ST *k_ptr = &k_sh[t][lane_off];
      float acc = 0.0f;
#pragma unroll
      for (uint32_t i = 0u; i < ELEMS; i += 2u) {
        float2 kv = qsa_load_f2(k_ptr + i);
        acc = fmaf(q_reg[i], kv.x, acc);
        acc = fmaf(q_reg[i + 1u], kv.y, acc);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
      }
      scores[t] = acc;
      m_tile = fmaxf(m_tile, acc);
    }

    // Online FlashAttention softmax update.
    float m_new = fmaxf(m_i, m_tile);
    float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
#pragma unroll
    for (uint32_t i = 0u; i < ELEMS; ++i) {
      o_reg[i] *= alpha;
    }

    float l_tile = 0.0f;
    for (uint32_t t = 0u; t < count; ++t) {
      float p = exp2f(scores[t] - m_new);
      l_tile += p;
      const ST *v_ptr = &v_sh[t][lane_off];
#pragma unroll
      for (uint32_t i = 0u; i < ELEMS; i += 2u) {
        float2 vv = qsa_load_f2(v_ptr + i);
        o_reg[i] = fmaf(p, vv.x, o_reg[i]);
        o_reg[i + 1u] = fmaf(p, vv.y, o_reg[i + 1u]);
      }
    }
    l_i = l_i * alpha + l_tile;
    m_i = m_new;
    __syncthreads();
  }

  if (num_splits == 1u) {
    const float inv_l = (l_i > 0.0f) ? (v_scale / l_i) : 0.0f;
    QT *out_row =
        out + (static_cast<size_t>(head) * sparse_n + q_idx) * HD + lane * ELEMS;
#pragma unroll
    for (uint32_t i = 0u; i < ELEMS; ++i) {
      out_row[i] = qsa_from_f32<QT>(o_reg[i] * inv_l);
    }
  } else {
    const size_t ml_idx =
        (static_cast<size_t>(head) * sparse_n + q_idx) * num_splits + split_idx;
    if (lane == 0u) {
      partial_m[ml_idx] = m_i;
      partial_l[ml_idx] = l_i;
    }
    float *po_row = partial_o + ml_idx * HD + lane * ELEMS;
#pragma unroll
    for (uint32_t i = 0u; i < ELEMS; ++i) {
      po_row[i] = o_reg[i];
    }
  }
}

// Combine split-KV partial outputs `(partial_o, partial_m, partial_l)` across `num_splits`.
// Grid: (sparse_n, heads, 1), Block: (32, 1, 1).
template <typename QT, int HD>
__global__ void qsa_sparse_prefill_split_reduce_kernel(
    const float *__restrict__ partial_o,
    const float *__restrict__ partial_m,
    const float *__restrict__ partial_l,
    const float *__restrict__ v_scale_ptr,
    QT *__restrict__ out,
    uint32_t sparse_n,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t v_scale_len) {
  constexpr uint32_t ELEMS = static_cast<uint32_t>(HD) / 32u;
  const uint32_t q_idx = blockIdx.x;
  const uint32_t head = blockIdx.y;
  const uint32_t lane = threadIdx.x;
  if (q_idx >= sparse_n) {
    return;
  }

  const size_t base_ml =
      (static_cast<size_t>(head) * sparse_n + q_idx) * num_splits;

  float m_max = -INFINITY;
  for (uint32_t s = 0u; s < num_splits; ++s) {
    m_max = fmaxf(m_max, partial_m[base_ml + s]);
  }

  float o_acc[ELEMS];
#pragma unroll
  for (uint32_t i = 0u; i < ELEMS; ++i) {
    o_acc[i] = 0.0f;
  }
  float l_acc = 0.0f;

  for (uint32_t s = 0u; s < num_splits; ++s) {
    float ms = partial_m[base_ml + s];
    float ls = partial_l[base_ml + s];
    if (ls <= 0.0f || ms == -INFINITY) {
      continue;
    }
    float w = exp2f(ms - m_max);
    l_acc += ls * w;
    const float *po = partial_o + (base_ml + s) * HD + lane * ELEMS;
#pragma unroll
    for (uint32_t i = 0u; i < ELEMS; ++i) {
      o_acc[i] = fmaf(w, po[i], o_acc[i]);
    }
  }

  float v_scale = 1.0f;
  if (v_scale_len == 1u) {
    v_scale = v_scale_ptr[0];
  } else if (v_scale_len > 1u) {
    v_scale = v_scale_ptr[head / fold];
  }
  const float inv_l = (l_acc > 0.0f) ? (v_scale / l_acc) : 0.0f;

  QT *out_row =
      out + (static_cast<size_t>(head) * sparse_n + q_idx) * HD + lane * ELEMS;
#pragma unroll
  for (uint32_t i = 0u; i < ELEMS; ++i) {
    out_row[i] = qsa_from_f32<QT>(o_acc[i] * inv_l);
  }
}

// ============================================================================
// Tensor-Core QSA Sparse Prefill Kernel (`mma.sync.aligned.m16n8k16`, sm_80+)
//
// Specialized for `fold == 8` (e.g. Zen 7: 16 Q heads / 2 KV heads, HD=256),
// where `QSA_TILE_TOKS = 16` and `fold = 8` match the exact `m16n8k16` MMA
// shape with ZERO padding:
//   - QK^T: S^T[16, 8] = K_tile[16, HD] @ Q[8, HD]^T (4 warps split HD/4)
//   - Softmax: all 128 threads = (8 heads x 16 tokens), half-warp shfl reduce
//   - P @ V: O^T[HD, 8] += V_tile^T[HD, 16] @ P[8, 16]^T (4 warps split HD/4)
// Keeps Q permanently resident in warp registers across all KV tiles.
// ============================================================================

template <typename ST>
__device__ __forceinline__ uint32_t qsa_pack_st2(ST a, ST b) {
  uint16_t lo, hi;
  std::memcpy(&lo, &a, sizeof(uint16_t));
  std::memcpy(&hi, &b, sizeof(uint16_t));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <typename ST>
__device__ __forceinline__ void qsa_mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  if constexpr (std::is_same_v<ST, __half>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
}
#endif

template <typename QT, typename ST, int HD, int LAYOUT>
__global__ void qsa_sparse_prefill_tc8_kernel(
    const QT *__restrict__ q,
    const void *__restrict__ k_raw,
    const void *__restrict__ v_raw,
    const uint32_t *__restrict__ top_groups,
    const uint32_t *__restrict__ block_table,
    const float *__restrict__ k_scale_ptr,
    const float *__restrict__ v_scale_ptr,
    QT *__restrict__ out,
    float *__restrict__ partial_o,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t block_size,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int WARPS = 4;
  constexpr uint32_t N_THREADS = WARPS * 32u;
  constexpr int D_PER_WARP = HD / WARPS;
  constexpr int TILES_PER_WARP = D_PER_WARP / 16;

  const uint32_t q_idx = blockIdx.x;
  const uint32_t kv_head = blockIdx.y;
  const uint32_t split_idx = blockIdx.z;
  if (q_idx >= sparse_n || kv_head >= kv_heads) {
    return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t4 = lane & 3u; // 0..3

  __shared__ alignas(16) ST k_sh[QSA_TILE_TOKS][HD];
  __shared__ alignas(16) ST v_sh[QSA_TILE_TOKS][HD + 8];
  __shared__ float s_red[WARPS][8][QSA_TILE_TOKS];
  __shared__ alignas(16) ST p_sh[8][QSA_TILE_TOKS];
  __shared__ float m_sh[8];
  __shared__ float l_sh[8];
  __shared__ float alpha_sh[8];
  __shared__ uint32_t tok_ids[QSA_TILE_TOKS];
  __shared__ uint32_t phys_blk_sh[QSA_TILE_TOKS];
  __shared__ uint32_t blk_off_sh[QSA_TILE_TOKS];
  __shared__ uint32_t tile_count_sh;

  if (tid < 8u) {
    m_sh[tid] = -INFINITY;
    l_sh[tid] = 0.0f;
  }

  float k_scale = 1.0f;
  float v_scale = 1.0f;
  if constexpr (LAYOUT == QSA_LAYOUT_PAGED_STD_FP8) {
    if (k_scale_len == 1u) {
      k_scale = k_scale_ptr[0];
    } else if (k_scale_len > 1u) {
      k_scale = k_scale_ptr[kv_head];
    }
    if (v_scale_len == 1u) {
      v_scale = v_scale_ptr[0];
    } else if (v_scale_len > 1u) {
      v_scale = v_scale_ptr[kv_head];
    }
  }
  const float q_scale = scale * QSA_LOG2_E * k_scale;

  // Load this warp's HD/4 slice of Q[0..8, :] into permanent MMA B-fragments.
  const uint32_t q_head_g = kv_head * 8u + g;
  const QT *q_row_g =
      q + (static_cast<size_t>(q_head_g) * sparse_n + q_idx) * HD;

  uint32_t q_frag[TILES_PER_WARP][2];
  float o_acc[TILES_PER_WARP][4];
#pragma unroll
  for (int tile = 0; tile < TILES_PER_WARP; ++tile) {
    const uint32_t d0 = warp * static_cast<uint32_t>(D_PER_WARP) +
                        static_cast<uint32_t>(tile * 16);
    if constexpr (std::is_same_v<QT, ST>) {
      q_frag[tile][0] =
          *reinterpret_cast<const uint32_t *>(q_row_g + d0 + 2u * t4);
      q_frag[tile][1] =
          *reinterpret_cast<const uint32_t *>(q_row_g + d0 + 2u * t4 + 8u);
    } else {
      ST q0 = qsa_from_f32<ST>(qsa_to_f32(q_row_g[d0 + 2u * t4]));
      ST q1 = qsa_from_f32<ST>(qsa_to_f32(q_row_g[d0 + 2u * t4 + 1u]));
      ST q2 = qsa_from_f32<ST>(qsa_to_f32(q_row_g[d0 + 2u * t4 + 8u]));
      ST q3 = qsa_from_f32<ST>(qsa_to_f32(q_row_g[d0 + 2u * t4 + 9u]));
      q_frag[tile][0] = qsa_pack_st2(q0, q1);
      q_frag[tile][1] = qsa_pack_st2(q2, q3);
    }
    o_acc[tile][0] = 0.0f;
    o_acc[tile][1] = 0.0f;
    o_acc[tile][2] = 0.0f;
    o_acc[tile][3] = 0.0f;
  }

  const uint32_t *g_row = top_groups + static_cast<size_t>(q_idx) * blocks;
  const uint32_t pos = pos_start + q_idx;
  const uint32_t tail_start = ((pos + 1u) / ratio) * ratio;
  const uint32_t tail_len = (pos + 1u) - tail_start;

  const uint32_t blocks_per_split = (blocks + num_splits - 1u) / num_splits;
  const uint32_t b_start = min(split_idx * blocks_per_split, blocks);
  const uint32_t b_end = min(b_start + blocks_per_split, blocks);
  const bool include_tail = (split_idx + 1u == num_splits);

  uint32_t b_cursor = b_start;
  uint32_t tail_done = 0u;

  while (true) {
    if (tid == 0u) {
      uint32_t cnt = 0u;
      while (b_cursor < b_end && (cnt + ratio) <= QSA_TILE_TOKS) {
        uint32_t grp = g_row[b_cursor];
        if (grp == QSA_INVALID_GROUP) {
          b_cursor = b_end;
          break;
        }
        uint32_t t0 = grp * ratio;
        for (uint32_t r = 0u; r < ratio; ++r) {
          tok_ids[cnt + r] = t0 + r;
        }
        cnt += ratio;
        b_cursor += 1u;
      }
      if (b_cursor >= b_end && include_tail && tail_done < tail_len) {
        while (tail_done < tail_len && cnt < QSA_TILE_TOKS) {
          tok_ids[cnt] = tail_start + tail_done;
          cnt += 1u;
          tail_done += 1u;
        }
      }
      tile_count_sh = cnt;
    }
    __syncthreads();

    const uint32_t count = tile_count_sh;
    if (count == 0u) {
      break;
    }

    if constexpr (LAYOUT != QSA_LAYOUT_EAGER) {
      if (tid < count) {
        uint32_t tok = tok_ids[tid];
        phys_blk_sh[tid] = block_table[tok / block_size];
        blk_off_sh[tid] = tok % block_size;
      }
      __syncthreads();
    }

    qsa_load_kv_tile<QT, ST, HD, LAYOUT>(
        k_raw, v_raw, k_sh, v_sh, tok_ids, phys_blk_sh, blk_off_sh, count,
        kv_head, kv_heads, kv_stride, block_size, x_vec, ratio, tid, N_THREADS);
    if (count < QSA_TILE_TOKS) {
      // Zero unused rows in k_sh/v_sh so MMA never multiplies padding by NaN/Inf.
      const ST zero_st = qsa_from_f32<ST>(0.0f);
      const uint32_t pad_rows = QSA_TILE_TOKS - count;
      const uint32_t pad_elems = pad_rows * static_cast<uint32_t>(HD);
      for (uint32_t idx = tid; idx < pad_elems; idx += N_THREADS) {
        const uint32_t r = count + (idx / static_cast<uint32_t>(HD));
        const uint32_t d = idx % static_cast<uint32_t>(HD);
        k_sh[r][d] = zero_st;
        v_sh[r][d] = zero_st;
      }
    }
    __syncthreads();

    // 1) QK^T via Tensor Cores: S^T[16 tokens, 8 heads] = K[16, HD] @ Q[8, HD]^T
    float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int tile = 0; tile < TILES_PER_WARP; ++tile) {
      const uint32_t d0 = warp * static_cast<uint32_t>(D_PER_WARP) +
                          static_cast<uint32_t>(tile * 16);
      uint32_t ka[4];
      ka[0] = *reinterpret_cast<const uint32_t *>(&k_sh[g][d0 + 2u * t4]);
      ka[1] = *reinterpret_cast<const uint32_t *>(&k_sh[g + 8u][d0 + 2u * t4]);
      ka[2] = *reinterpret_cast<const uint32_t *>(&k_sh[g][d0 + 2u * t4 + 8u]);
      ka[3] =
          *reinterpret_cast<const uint32_t *>(&k_sh[g + 8u][d0 + 2u * t4 + 8u]);
      qsa_mma_m16n8k16<ST>(s_acc, ka, q_frag[tile]);
    }
    s_red[warp][2u * t4][g] = s_acc[0];
    s_red[warp][2u * t4 + 1u][g] = s_acc[1];
    s_red[warp][2u * t4][g + 8u] = s_acc[2];
    s_red[warp][2u * t4 + 1u][g + 8u] = s_acc[3];
    __syncthreads();

    // 2) Parallel online FlashAttention softmax: 128 threads = (8 heads x 16 tokens).
    {
      const uint32_t sh = tid >> 4;
      const uint32_t st = tid & 15u;
      float sv = -INFINITY;
      if (st < count) {
        sv = (s_red[0][sh][st] + s_red[1][sh][st] + s_red[2][sh][st] +
              s_red[3][sh][st]) *
             q_scale;
      }
      float m_tile = sv;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, off));
      }
      const float m_prev = m_sh[sh];
      const float m_new = fmaxf(m_prev, m_tile);
      const float alpha = (m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - m_new);
      const float p = (st < count) ? exp2f(sv - m_new) : 0.0f;
      float l_tile = p;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, off);
      }
      p_sh[sh][st] = qsa_from_f32<ST>(p);
      if (st == 0u) {
        alpha_sh[sh] = alpha;
        m_sh[sh] = m_new;
        l_sh[sh] = l_sh[sh] * alpha + l_tile;
      }
    }
    __syncthreads();

    // 3) P @ V via Tensor Cores: O^T[HD, 8] = alpha * O^T + V^T[HD, 16] @ P[8, 16]^T
    const float a0 = alpha_sh[2u * t4];
    const float a1 = alpha_sh[2u * t4 + 1u];
    uint32_t pb[2];
    pb[0] = *reinterpret_cast<const uint32_t *>(&p_sh[g][2u * t4]);
    pb[1] = *reinterpret_cast<const uint32_t *>(&p_sh[g][2u * t4 + 8u]);
#pragma unroll
    for (int tile = 0; tile < TILES_PER_WARP; ++tile) {
      o_acc[tile][0] *= a0;
      o_acc[tile][1] *= a1;
      o_acc[tile][2] *= a0;
      o_acc[tile][3] *= a1;
      const uint32_t d0 = warp * static_cast<uint32_t>(D_PER_WARP) +
                          static_cast<uint32_t>(tile * 16);
      uint32_t va[4];
      va[0] = qsa_pack_st2(v_sh[2u * t4][d0 + g], v_sh[2u * t4 + 1u][d0 + g]);
      va[1] = qsa_pack_st2(v_sh[2u * t4][d0 + g + 8u],
                           v_sh[2u * t4 + 1u][d0 + g + 8u]);
      va[2] = qsa_pack_st2(v_sh[2u * t4 + 8u][d0 + g],
                           v_sh[2u * t4 + 9u][d0 + g]);
      va[3] = qsa_pack_st2(v_sh[2u * t4 + 8u][d0 + g + 8u],
                           v_sh[2u * t4 + 9u][d0 + g + 8u]);
      qsa_mma_m16n8k16<ST>(o_acc[tile], va, pb);
    }
    __syncthreads();
  }

  const uint32_t h0 = kv_head * 8u + 2u * t4;
  const uint32_t h1 = h0 + 1u;
  if (num_splits == 1u) {
    const float l0 = l_sh[2u * t4];
    const float l1 = l_sh[2u * t4 + 1u];
    const float inv_l0 = (l0 > 0.0f) ? (v_scale / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (v_scale / l1) : 0.0f;
    QT *out_h0 = out + (static_cast<size_t>(h0) * sparse_n + q_idx) * HD;
    QT *out_h1 = out + (static_cast<size_t>(h1) * sparse_n + q_idx) * HD;
#pragma unroll
    for (int tile = 0; tile < TILES_PER_WARP; ++tile) {
      const uint32_t d0 = warp * static_cast<uint32_t>(D_PER_WARP) +
                          static_cast<uint32_t>(tile * 16);
      out_h0[d0 + g] = qsa_from_f32<QT>(o_acc[tile][0] * inv_l0);
      out_h1[d0 + g] = qsa_from_f32<QT>(o_acc[tile][1] * inv_l1);
      out_h0[d0 + g + 8u] = qsa_from_f32<QT>(o_acc[tile][2] * inv_l0);
      out_h1[d0 + g + 8u] = qsa_from_f32<QT>(o_acc[tile][3] * inv_l1);
    }
  } else {
    if (tid < 8u) {
      const uint32_t head = kv_head * 8u + tid;
      const size_t ml_idx =
          (static_cast<size_t>(head) * sparse_n + q_idx) * num_splits +
          split_idx;
      partial_m[ml_idx] = m_sh[tid];
      partial_l[ml_idx] = l_sh[tid];
    }
    const size_t ml0 =
        (static_cast<size_t>(h0) * sparse_n + q_idx) * num_splits + split_idx;
    const size_t ml1 =
        (static_cast<size_t>(h1) * sparse_n + q_idx) * num_splits + split_idx;
    float *po0 = partial_o + ml0 * HD;
    float *po1 = partial_o + ml1 * HD;
#pragma unroll
    for (int tile = 0; tile < TILES_PER_WARP; ++tile) {
      const uint32_t d0 = warp * static_cast<uint32_t>(D_PER_WARP) +
                          static_cast<uint32_t>(tile * 16);
      po0[d0 + g] = o_acc[tile][0];
      po1[d0 + g] = o_acc[tile][1];
      po0[d0 + g + 8u] = o_acc[tile][2];
      po1[d0 + g + 8u] = o_acc[tile][3];
    }
  }
#endif
}

static bool qsa_sparse_prefill_tc_enabled() {
  const char *env = std::getenv("HANZO_QSA_CUDA_TC");
  if (env && (env[0] == '0' || env[0] == 'f' || env[0] == 'F')) {
    return false;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    return false;
  }
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) !=
      cudaSuccess) {
    return false;
  }
  return major >= 8;
}

template <typename QT, int HD>
void dispatch_qsa_sparse_prefill_hd(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_table,
    const float *k_scale,
    const float *v_scale,
    void *out,
    float *partial_o,
    float *partial_m,
    float *partial_l,
    int cache_layout,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t block_size,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale,
    cudaStream_t stream) {
  dim3 grid(sparse_n, kv_heads, num_splits);
  dim3 block(32u, fold, 1u);

  const QT *q_ptr = reinterpret_cast<const QT *>(q);
  QT *out_ptr = reinterpret_cast<QT *>(out);

  if (fold == 8u && qsa_sparse_prefill_tc_enabled()) {
    dim3 tc_block(128u, 1u, 1u);
    switch (cache_layout) {
    case QSA_LAYOUT_EAGER:
      qsa_sparse_prefill_tc8_kernel<QT, QT, HD, QSA_LAYOUT_EAGER>
          <<<grid, tc_block, 0, stream>>>(
              q_ptr, k, v, top_groups, block_table, k_scale, v_scale, out_ptr,
              partial_o, partial_m, partial_l, sparse_n, kv_heads, kv_stride,
              block_size, x_vec, blocks, ratio, pos_start, num_splits,
              k_scale_len, v_scale_len, scale);
      break;
    case QSA_LAYOUT_PAGED_STD:
      qsa_sparse_prefill_tc8_kernel<QT, QT, HD, QSA_LAYOUT_PAGED_STD>
          <<<grid, tc_block, 0, stream>>>(
              q_ptr, k, v, top_groups, block_table, k_scale, v_scale, out_ptr,
              partial_o, partial_m, partial_l, sparse_n, kv_heads, kv_stride,
              block_size, x_vec, blocks, ratio, pos_start, num_splits,
              k_scale_len, v_scale_len, scale);
      break;
    case QSA_LAYOUT_PAGED_STD_FP8:
      qsa_sparse_prefill_tc8_kernel<QT, __half, HD, QSA_LAYOUT_PAGED_STD_FP8>
          <<<grid, tc_block, 0, stream>>>(
              q_ptr, k, v, top_groups, block_table, k_scale, v_scale, out_ptr,
              partial_o, partial_m, partial_l, sparse_n, kv_heads, kv_stride,
              block_size, x_vec, blocks, ratio, pos_start, num_splits,
              k_scale_len, v_scale_len, scale);
      break;
    case QSA_LAYOUT_PAGED_HND:
      qsa_sparse_prefill_tc8_kernel<QT, QT, HD, QSA_LAYOUT_PAGED_HND>
          <<<grid, tc_block, 0, stream>>>(
              q_ptr, k, v, top_groups, block_table, k_scale, v_scale, out_ptr,
              partial_o, partial_m, partial_l, sparse_n, kv_heads, kv_stride,
              block_size, x_vec, blocks, ratio, pos_start, num_splits,
              k_scale_len, v_scale_len, scale);
      break;
    default:
      return;
    }
  } else {
    switch (cache_layout) {
    case QSA_LAYOUT_EAGER:
      qsa_sparse_prefill_kernel<QT, QT, HD, QSA_LAYOUT_EAGER>
          <<<grid, block, 0, stream>>>(
              q_ptr, k, v, top_groups, block_table, k_scale, v_scale, out_ptr,
              partial_o, partial_m, partial_l, sparse_n, kv_heads, kv_stride,
              block_size, x_vec, blocks, ratio, pos_start, fold, num_splits,
              k_scale_len, v_scale_len, scale);
      break;
    case QSA_LAYOUT_PAGED_STD:
      qsa_sparse_prefill_kernel<QT, QT, HD, QSA_LAYOUT_PAGED_STD>
          <<<grid, block, 0, stream>>>(
              q_ptr, k, v, top_groups, block_table, k_scale, v_scale, out_ptr,
              partial_o, partial_m, partial_l, sparse_n, kv_heads, kv_stride,
              block_size, x_vec, blocks, ratio, pos_start, fold, num_splits,
              k_scale_len, v_scale_len, scale);
      break;
    case QSA_LAYOUT_PAGED_STD_FP8:
      qsa_sparse_prefill_kernel<QT, __half, HD, QSA_LAYOUT_PAGED_STD_FP8>
          <<<grid, block, 0, stream>>>(
              q_ptr, k, v, top_groups, block_table, k_scale, v_scale, out_ptr,
              partial_o, partial_m, partial_l, sparse_n, kv_heads, kv_stride,
              block_size, x_vec, blocks, ratio, pos_start, fold, num_splits,
              k_scale_len, v_scale_len, scale);
      break;
    case QSA_LAYOUT_PAGED_HND:
      qsa_sparse_prefill_kernel<QT, QT, HD, QSA_LAYOUT_PAGED_HND>
          <<<grid, block, 0, stream>>>(
              q_ptr, k, v, top_groups, block_table, k_scale, v_scale, out_ptr,
              partial_o, partial_m, partial_l, sparse_n, kv_heads, kv_stride,
              block_size, x_vec, blocks, ratio, pos_start, fold, num_splits,
              k_scale_len, v_scale_len, scale);
      break;
    default:
      return;
    }
  }

  if (num_splits > 1u) {
    const uint32_t heads = kv_heads * fold;
    dim3 rgrid(sparse_n, heads, 1u);
    dim3 rblock(32u, 1u, 1u);
    const uint32_t reduce_v_scale_len =
        (cache_layout == QSA_LAYOUT_PAGED_STD_FP8) ? v_scale_len : 0u;
    qsa_sparse_prefill_split_reduce_kernel<QT, HD>
        <<<rgrid, rblock, 0, stream>>>(
            partial_o, partial_m, partial_l, v_scale, out_ptr, sparse_n, fold,
            num_splits, reduce_v_scale_len);
  }
}

template <typename QT>
void dispatch_qsa_sparse_prefill(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_table,
    const float *k_scale,
    const float *v_scale,
    void *out,
    float *partial_o,
    float *partial_m,
    float *partial_l,
    int cache_layout,
    uint32_t head_dim,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t block_size,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale,
    cudaStream_t stream) {
  switch (head_dim) {
  case 256u:
    dispatch_qsa_sparse_prefill_hd<QT, 256>(
        q, k, v, top_groups, block_table, k_scale, v_scale, out, partial_o,
        partial_m, partial_l, cache_layout, sparse_n, kv_heads, kv_stride,
        block_size, x_vec, blocks, ratio, pos_start, fold, num_splits,
        k_scale_len, v_scale_len, scale, stream);
    break;
  case 128u:
    dispatch_qsa_sparse_prefill_hd<QT, 128>(
        q, k, v, top_groups, block_table, k_scale, v_scale, out, partial_o,
        partial_m, partial_l, cache_layout, sparse_n, kv_heads, kv_stride,
        block_size, x_vec, blocks, ratio, pos_start, fold, num_splits,
        k_scale_len, v_scale_len, scale, stream);
    break;
  case 64u:
    dispatch_qsa_sparse_prefill_hd<QT, 64>(
        q, k, v, top_groups, block_table, k_scale, v_scale, out, partial_o,
        partial_m, partial_l, cache_layout, sparse_n, kv_heads, kv_stride,
        block_size, x_vec, blocks, ratio, pos_start, fold, num_splits,
        k_scale_len, v_scale_len, scale, stream);
    break;
  default:
    break;
  }
}

} // namespace

extern "C" {

void qsa_sparse_prefill_bf16(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_table,
    const float *k_scale,
    const float *v_scale,
    void *out,
    float *partial_o,
    float *partial_m,
    float *partial_l,
    int cache_layout,
    uint32_t head_dim,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t block_size,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale,
    int64_t stream) {
#ifndef NO_BF16_KERNEL
  dispatch_qsa_sparse_prefill<__nv_bfloat16>(
      q, k, v, top_groups, block_table, k_scale, v_scale, out, partial_o,
      partial_m, partial_l, cache_layout, head_dim, sparse_n, kv_heads,
      kv_stride, block_size, x_vec, blocks, ratio, pos_start, fold, num_splits,
      k_scale_len, v_scale_len, scale, reinterpret_cast<cudaStream_t>(stream));
#else
  (void)q; (void)k; (void)v; (void)top_groups; (void)block_table;
  (void)k_scale; (void)v_scale; (void)out; (void)partial_o; (void)partial_m;
  (void)partial_l; (void)cache_layout; (void)head_dim; (void)sparse_n;
  (void)kv_heads; (void)kv_stride; (void)block_size; (void)x_vec; (void)blocks;
  (void)ratio; (void)pos_start; (void)fold; (void)num_splits;
  (void)k_scale_len; (void)v_scale_len; (void)scale; (void)stream;
#endif
}

void qsa_sparse_prefill_f16(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_table,
    const float *k_scale,
    const float *v_scale,
    void *out,
    float *partial_o,
    float *partial_m,
    float *partial_l,
    int cache_layout,
    uint32_t head_dim,
    uint32_t sparse_n,
    uint32_t kv_heads,
    uint32_t kv_stride,
    uint32_t block_size,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t pos_start,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale,
    int64_t stream) {
  dispatch_qsa_sparse_prefill<__half>(
      q, k, v, top_groups, block_table, k_scale, v_scale, out, partial_o,
      partial_m, partial_l, cache_layout, head_dim, sparse_n, kv_heads,
      kv_stride, block_size, x_vec, blocks, ratio, pos_start, fold, num_splits,
      k_scale_len, v_scale_len, scale, reinterpret_cast<cudaStream_t>(stream));
}

} // extern "C"

namespace {

// Single-launch batched gather of prior raw index keys `[B, num_prior, dim]` from
// a 1-head paged index V cache (Standard Value `[blocks, 1, dim, block_size]` or
// FlashInfer HND `[blocks, 1, block_size, dim]`, supporting F16/BF16/F32/F8E4M3).
// Rows with `close_mask[b] == 0.0f` write exact zeros without touching the cache,
// keeping batched dense QSA group-closing 100% CUDA-graph-capturable in ONE graph.
__device__ __forceinline__ float qsa_idx_load_f32(
    const void *cache, size_t idx, int cache_dtype, float fp8_scale) {
  if (cache_dtype == 0) {
    return __half2float(static_cast<const __half *>(cache)[idx]);
  } else if (cache_dtype == 1) {
#ifndef NO_BF16_KERNEL
    return __bfloat162float(static_cast<const __nv_bfloat16 *>(cache)[idx]);
#else
    return 0.0f;
#endif
  } else if (cache_dtype == 2) {
    return static_cast<const float *>(cache)[idx];
  } else {
    uint8_t b = static_cast<const uint8_t *>(cache)[idx];
    return __half2float(qsa_fp8_e4m3_to_half(b)) * fp8_scale;
  }
}

__device__ __forceinline__ void qsa_idx_store_f32(
    void *out, size_t idx, int out_dtype, float val) {
  if (out_dtype == 0) {
    static_cast<__half *>(out)[idx] = __float2half_rn(val);
  } else if (out_dtype == 1) {
#ifndef NO_BF16_KERNEL
    static_cast<__nv_bfloat16 *>(out)[idx] = __float2bfloat16_rn(val);
#else
    (void)out;
    (void)idx;
    (void)val;
#endif
  } else {
    static_cast<float *>(out)[idx] = val;
  }
}

__global__ void qsa_gather_batched_index_values_kernel(
    const void *__restrict__ v_cache,
    const float *__restrict__ v_scale,
    const uint32_t *__restrict__ block_tables,
    const uint32_t *__restrict__ prior_tokens,
    const float *__restrict__ close_mask,
    void *__restrict__ out,
    uint32_t batch_size,
    uint32_t num_prior,
    uint32_t dim,
    uint32_t block_size,
    uint32_t table_stride,
    int cache_layout, // 0 = Standard Value [blocks, 1, dim, block_size], 1 = HND [blocks, 1, block_size, dim]
    int cache_dtype,  // 0 = F16, 1 = BF16, 2 = F32, 3 = F8E4M3
    int out_dtype) {  // 0 = F16, 1 = BF16, 2 = F32
  const uint32_t b = blockIdx.x;
  const uint32_t p = blockIdx.y;
  if (b >= batch_size || p >= num_prior)
    return;

  const bool active = close_mask[b] != 0.0f;
  uint32_t blk = 0u;
  uint32_t off = 0u;
  bool in_bounds = false;
  if (active) {
    const uint32_t tok = prior_tokens[(size_t)b * num_prior + p];
    const uint32_t log_blk = tok / block_size;
    off = tok % block_size;
    if (log_blk < table_stride) {
      blk = block_tables[(size_t)b * table_stride + log_blk];
      in_bounds = true;
    }
  }
  const float fp8_scale =
      (cache_dtype == 3 && v_scale != nullptr) ? v_scale[0] : 1.0f;

  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float val = 0.0f;
    if (in_bounds) {
      const size_t src_idx =
          (cache_layout == 0)
              ? (((size_t)blk * (size_t)dim + (size_t)d) * (size_t)block_size +
                 (size_t)off)
              : (((size_t)blk * (size_t)block_size + (size_t)off) *
                     (size_t)dim +
                 (size_t)d);
      val = qsa_idx_load_f32(v_cache, src_idx, cache_dtype, fp8_scale);
    }
    const size_t dst_idx = ((size_t)b * num_prior + p) * dim + d;
    qsa_idx_store_f32(out, dst_idx, out_dtype, val);
  }
}

} // namespace

extern "C" void qsa_gather_batched_index_values(
    const void *v_cache,
    const float *v_scale,
    const uint32_t *block_tables,
    const uint32_t *prior_tokens,
    const float *close_mask,
    void *out,
    uint32_t batch_size,
    uint32_t num_prior,
    uint32_t dim,
    uint32_t block_size,
    uint32_t table_stride,
    int cache_layout,
    int cache_dtype,
    int out_dtype,
    int64_t stream) {
  if (batch_size == 0 || num_prior == 0 || dim == 0)
    return;
  uint32_t threads = dim < 256u ? ((dim + 31u) & ~31u) : 256u;
  if (threads < 32u)
    threads = 32u;
  dim3 grid(batch_size, num_prior);
  dim3 block(threads);
  qsa_gather_batched_index_values_kernel<<<grid, block, 0,
                                           reinterpret_cast<cudaStream_t>(stream)>>>(
      v_cache, v_scale, block_tables, prior_tokens, close_mask, out,
      batch_size, num_prior, dim, block_size, table_stride, cache_layout,
      cache_dtype, out_dtype);
}

namespace {

// Fused single-launch batched paged QSA index scoring:
//   scores[b, j] = (sum_{h=0..idx_heads-1} ReLU(dot(iq[b, h], kc[b, j]))) / sqrt(idx_dim)
// Reads compressed keys `kc[b, j]` directly from the 1-head paged index K cache at logical
// token `(j + 1) * ratio - 1` (zero intermediate `kc` gather buffer).
// Sequences with `visible_g[b] <= blocks` (dense sequences in a mixed batch) write `0.0f`
// for `j < visible_g[b]` and return immediately without touching the KV cache.
__global__ void qsa_batched_paged_index_score_kernel(
    const void *__restrict__ iq,
    const void *__restrict__ k_cache,
    const float *__restrict__ k_scale,
    const uint32_t *__restrict__ block_tables,
    const uint32_t *__restrict__ ctx_lens,
    float *__restrict__ scores_out,
    uint32_t batch_size,
    uint32_t cap_groups,
    uint32_t idx_heads,
    uint32_t idx_dim,
    uint32_t ratio,
    uint32_t blocks,
    uint32_t block_size,
    uint32_t table_stride,
    uint32_t x_vec,
    int cache_layout, // 0 = Standard Key [blocks, 1, idx_dim/x, S, x], 1 = HND [blocks, 1, S, idx_dim]
    int cache_dtype,  // 0 = F16, 1 = BF16, 2 = F32, 3 = F8E4M3
    int q_dtype) {    // 0 = F16, 1 = BF16, 2 = F32
  const uint32_t b = blockIdx.y;
  const uint32_t g_base = blockIdx.x * 8u;
  if (b >= batch_size || g_base >= cap_groups) {
    return;
  }

  const uint32_t ctx_len = ctx_lens[b];
  const uint32_t visible_g = ctx_len / ratio;
  if (g_base >= visible_g) {
    return;
  }

  const uint32_t j = g_base + threadIdx.y;
  if (visible_g <= blocks) {
    if (threadIdx.x == 0u && j < visible_g && j < cap_groups) {
      scores_out[static_cast<size_t>(b) * cap_groups + j] = 0.0f;
    }
    return;
  }

  __shared__ float iq_sh[2048];
  const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
  const uint32_t q_elems = idx_heads * idx_dim;
  const bool use_smem = (q_elems <= 2048u);
  const size_t q_base = static_cast<size_t>(b) * q_elems;
  if (use_smem) {
    for (uint32_t idx = tid; idx < q_elems; idx += 256u) {
      iq_sh[idx] = qsa_idx_load_f32(iq, q_base + idx, q_dtype, 1.0f);
    }
    __syncthreads();
  }

  if (j >= visible_g || j >= cap_groups) {
    return;
  }

  const uint32_t tok = (j + 1u) * ratio - 1u;
  const uint32_t log_blk = tok / block_size;
  const uint32_t blk_off = tok % block_size;
  if (log_blk >= table_stride) {
    if (threadIdx.x == 0u) {
      scores_out[static_cast<size_t>(b) * cap_groups + j] = 0.0f;
    }
    return;
  }

  const uint32_t phys_blk =
      block_tables[static_cast<size_t>(b) * table_stride + log_blk];
  const float fp8_scale =
      (cache_dtype == 3 && k_scale != nullptr) ? k_scale[0] : 1.0f;
  const uint32_t chunks = (cache_layout == 0) ? (idx_dim / x_vec) : 1u;
  const uint32_t lane = threadIdx.x;

  float total = 0.0f;
  for (uint32_t h0 = 0u; h0 < idx_heads; h0 += 8u) {
    const uint32_t h_cnt = min(8u, idx_heads - h0);
    float acc[8];
#pragma unroll
    for (uint32_t hi = 0u; hi < 8u; ++hi) {
      acc[hi] = 0.0f;
    }
    for (uint32_t d = lane; d < idx_dim; d += 32u) {
      size_t src_idx;
      if (cache_layout == 0) {
        uint32_t c = d / x_vec;
        uint32_t r = d % x_vec;
        src_idx =
            (((static_cast<size_t>(phys_blk) * chunks + c) * block_size +
              blk_off) *
             x_vec) +
            r;
      } else {
        src_idx = (static_cast<size_t>(phys_blk) * block_size + blk_off) *
                      idx_dim +
                  d;
      }
      float kv = qsa_idx_load_f32(k_cache, src_idx, cache_dtype, fp8_scale);
      for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
        uint32_t q_off = (h0 + hi) * idx_dim + d;
        float qv = use_smem
                       ? iq_sh[q_off]
                       : qsa_idx_load_f32(iq, q_base + q_off, q_dtype, 1.0f);
        acc[hi] = fmaf(qv, kv, acc[hi]);
      }
    }
    for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
      float dot = acc[hi];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      }
      total += fmaxf(0.0f, dot);
    }
  }
  if (lane == 0u) {
    scores_out[static_cast<size_t>(b) * cap_groups + j] =
        total / sqrtf(static_cast<float>(idx_dim));
  }
}

// Fused zero-sync batched paged QSA sparse+dense decode attention kernel.
// Processes B sequences with heterogeneous `ctx_lens[b]` (including mixed dense
// `visible_g[b] <= blocks` and sparse `visible_g[b] > blocks` sequences in the
// same batch) and per-sequence `block_tables[b, :]` in a single GPU launch
// (plus split-KV reduction when `num_splits > 1`).
//   q:   `[B, heads, 1, HD]` contiguous (`QT`: __nv_bfloat16 or __half)
//   out: `[B, 1, heads * HD]` contiguous (`QT`, same layout as `[B, heads, HD]`)
template <typename QT, typename ST, int HD, int LAYOUT>
__global__ void qsa_sparse_decode_batched_kernel(
    const QT *__restrict__ q,
    const void *__restrict__ k_raw,
    const void *__restrict__ v_raw,
    const uint32_t *__restrict__ top_groups,
    const uint32_t *__restrict__ block_tables,
    const uint32_t *__restrict__ ctx_lens,
    const float *__restrict__ k_scale_ptr,
    const float *__restrict__ v_scale_ptr,
    QT *__restrict__ out,
    float *__restrict__ partial_o,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    uint32_t batch_size,
    uint32_t kv_heads,
    uint32_t block_size,
    uint32_t table_stride,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale) {
  constexpr uint32_t ELEMS = static_cast<uint32_t>(HD) / 32u;

  const uint32_t b = blockIdx.x;
  const uint32_t kv_head = blockIdx.y;
  const uint32_t split_idx = blockIdx.z;
  const uint32_t lane = threadIdx.x; // 0..31
  const uint32_t sg = threadIdx.y;   // 0..fold-1
  if (b >= batch_size || kv_head >= kv_heads || sg >= fold) {
    return;
  }

  const uint32_t n_threads = 32u * fold;
  const uint32_t tid = sg * 32u + lane;
  const uint32_t heads = kv_heads * fold;
  const uint32_t head = kv_head * fold + sg;

  __shared__ alignas(16) ST k_sh[QSA_TILE_TOKS][HD];
  __shared__ alignas(16) ST v_sh[QSA_TILE_TOKS][HD + 8];
  __shared__ uint32_t tok_ids[QSA_TILE_TOKS];
  __shared__ uint32_t phys_blk_sh[QSA_TILE_TOKS];
  __shared__ uint32_t blk_off_sh[QSA_TILE_TOKS];
  __shared__ uint32_t tile_count_sh;

  float k_scale = 1.0f;
  float v_scale = 1.0f;
  if constexpr (LAYOUT == QSA_LAYOUT_PAGED_STD_FP8) {
    if (k_scale_len == 1u) {
      k_scale = k_scale_ptr[0];
    } else if (k_scale_len > 1u) {
      k_scale = k_scale_ptr[kv_head];
    }
    if (v_scale_len == 1u) {
      v_scale = v_scale_ptr[0];
    } else if (v_scale_len > 1u) {
      v_scale = v_scale_ptr[kv_head];
    }
  }

  const float q_scale = scale * QSA_LOG2_E * k_scale;
  const QT *q_row =
      q + (static_cast<size_t>(b) * heads + head) * HD + lane * ELEMS;

  float q_reg[ELEMS];
  float o_reg[ELEMS];
#pragma unroll
  for (uint32_t i = 0u; i < ELEMS; ++i) {
    q_reg[i] = qsa_to_f32(q_row[i]) * q_scale;
    o_reg[i] = 0.0f;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  const uint32_t ctx_len = ctx_lens[b];
  const uint32_t visible_g = ctx_len / ratio;
  const uint32_t tail_start = visible_g * ratio;
  const uint32_t tail_len = ctx_len - tail_start;
  const bool is_dense = (visible_g <= blocks);
  const uint32_t eff_blocks = is_dense ? visible_g : blocks;

  const uint32_t *g_row = top_groups + static_cast<size_t>(b) * blocks;
  const uint32_t *bt_row = block_tables + static_cast<size_t>(b) * table_stride;

  const uint32_t blocks_per_split = (eff_blocks + num_splits - 1u) / num_splits;
  const uint32_t b_start = min(split_idx * blocks_per_split, eff_blocks);
  const uint32_t b_end = min(b_start + blocks_per_split, eff_blocks);
  const bool include_tail = (split_idx + 1u == num_splits);

  uint32_t b_cursor = b_start;
  uint32_t tail_done = 0u;

  while (true) {
    if (tid == 0u) {
      uint32_t cnt = 0u;
      while (b_cursor < b_end && (cnt + ratio) <= QSA_TILE_TOKS) {
        uint32_t g = is_dense ? b_cursor : g_row[b_cursor];
        if (!is_dense && g == QSA_INVALID_GROUP) {
          b_cursor = b_end;
          break;
        }
        uint32_t t0 = g * ratio;
        for (uint32_t r = 0u; r < ratio; ++r) {
          tok_ids[cnt + r] = t0 + r;
        }
        cnt += ratio;
        b_cursor += 1u;
      }
      if (b_cursor >= b_end && include_tail && tail_done < tail_len) {
        while (tail_done < tail_len && cnt < QSA_TILE_TOKS) {
          tok_ids[cnt] = tail_start + tail_done;
          cnt += 1u;
          tail_done += 1u;
        }
      }
      tile_count_sh = cnt;
    }
    __syncthreads();

    const uint32_t count = tile_count_sh;
    if (count == 0u) {
      break;
    }

    if (tid < count) {
      uint32_t tok = tok_ids[tid];
      uint32_t lb = tok / block_size;
      phys_blk_sh[tid] = (lb < table_stride) ? bt_row[lb] : 0u;
      blk_off_sh[tid] = tok % block_size;
    }
    __syncthreads();

    qsa_load_kv_tile<QT, ST, HD, LAYOUT>(
        k_raw, v_raw, k_sh, v_sh, tok_ids, phys_blk_sh, blk_off_sh, count,
        kv_head, kv_heads, 0u, block_size, x_vec, ratio, tid, n_threads);
    __syncthreads();

    float scores[QSA_TILE_TOKS];
    float m_tile = -INFINITY;
    const uint32_t lane_off = lane * ELEMS;

    for (uint32_t t = 0u; t < count; ++t) {
      const ST *k_ptr = &k_sh[t][lane_off];
      float acc = 0.0f;
#pragma unroll
      for (uint32_t i = 0u; i < ELEMS; i += 2u) {
        float2 kv = qsa_load_f2(k_ptr + i);
        acc = fmaf(q_reg[i], kv.x, acc);
        acc = fmaf(q_reg[i + 1u], kv.y, acc);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
      }
      scores[t] = acc;
      m_tile = fmaxf(m_tile, acc);
    }

    float m_new = fmaxf(m_i, m_tile);
    float alpha = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
#pragma unroll
    for (uint32_t i = 0u; i < ELEMS; ++i) {
      o_reg[i] *= alpha;
    }

    float l_tile = 0.0f;
    for (uint32_t t = 0u; t < count; ++t) {
      float p = exp2f(scores[t] - m_new);
      l_tile += p;
      const ST *v_ptr = &v_sh[t][lane_off];
#pragma unroll
      for (uint32_t i = 0u; i < ELEMS; i += 2u) {
        float2 vv = qsa_load_f2(v_ptr + i);
        o_reg[i] = fmaf(p, vv.x, o_reg[i]);
        o_reg[i + 1u] = fmaf(p, vv.y, o_reg[i + 1u]);
      }
    }
    l_i = l_i * alpha + l_tile;
    m_i = m_new;
    __syncthreads();
  }

  if (num_splits == 1u) {
    const float inv_l = (l_i > 0.0f) ? (v_scale / l_i) : 0.0f;
    QT *out_row =
        out + (static_cast<size_t>(b) * heads + head) * HD + lane * ELEMS;
#pragma unroll
    for (uint32_t i = 0u; i < ELEMS; ++i) {
      out_row[i] = qsa_from_f32<QT>(o_reg[i] * inv_l);
    }
  } else {
    const size_t ml_idx =
        (static_cast<size_t>(b) * heads + head) * num_splits + split_idx;
    if (lane == 0u) {
      partial_m[ml_idx] = m_i;
      partial_l[ml_idx] = l_i;
    }
    float *po_row = partial_o + ml_idx * HD + lane * ELEMS;
#pragma unroll
    for (uint32_t i = 0u; i < ELEMS; ++i) {
      po_row[i] = o_reg[i];
    }
  }
}

// Combine split-KV partial outputs for batched paged QSA decode.
// Grid: (batch_size, heads, 1), Block: (32, 1, 1).
template <typename QT, int HD>
__global__ void qsa_sparse_decode_batched_split_reduce_kernel(
    const float *__restrict__ partial_o,
    const float *__restrict__ partial_m,
    const float *__restrict__ partial_l,
    const float *__restrict__ v_scale_ptr,
    QT *__restrict__ out,
    uint32_t batch_size,
    uint32_t heads,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t v_scale_len) {
  constexpr uint32_t ELEMS = static_cast<uint32_t>(HD) / 32u;
  const uint32_t b = blockIdx.x;
  const uint32_t head = blockIdx.y;
  const uint32_t lane = threadIdx.x;
  if (b >= batch_size || head >= heads) {
    return;
  }

  const size_t base_ml =
      (static_cast<size_t>(b) * heads + head) * num_splits;

  float m_max = -INFINITY;
  for (uint32_t s = 0u; s < num_splits; ++s) {
    m_max = fmaxf(m_max, partial_m[base_ml + s]);
  }

  float o_acc[ELEMS];
#pragma unroll
  for (uint32_t i = 0u; i < ELEMS; ++i) {
    o_acc[i] = 0.0f;
  }
  float l_acc = 0.0f;

  for (uint32_t s = 0u; s < num_splits; ++s) {
    float ms = partial_m[base_ml + s];
    float ls = partial_l[base_ml + s];
    if (ls <= 0.0f || ms == -INFINITY) {
      continue;
    }
    float w = exp2f(ms - m_max);
    l_acc += ls * w;
    const float *po = partial_o + (base_ml + s) * HD + lane * ELEMS;
#pragma unroll
    for (uint32_t i = 0u; i < ELEMS; ++i) {
      o_acc[i] = fmaf(w, po[i], o_acc[i]);
    }
  }

  float v_scale = 1.0f;
  if (v_scale_len == 1u) {
    v_scale = v_scale_ptr[0];
  } else if (v_scale_len > 1u) {
    v_scale = v_scale_ptr[head / fold];
  }
  const float inv_l = (l_acc > 0.0f) ? (v_scale / l_acc) : 0.0f;

  QT *out_row =
      out + (static_cast<size_t>(b) * heads + head) * HD + lane * ELEMS;
#pragma unroll
  for (uint32_t i = 0u; i < ELEMS; ++i) {
    out_row[i] = qsa_from_f32<QT>(o_acc[i] * inv_l);
  }
}

template <typename QT, int HD>
void dispatch_qsa_sparse_decode_batched_hd(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_tables,
    const uint32_t *ctx_lens,
    const float *k_scale,
    const float *v_scale,
    void *out,
    float *partial_o,
    float *partial_m,
    float *partial_l,
    int cache_layout,
    uint32_t batch_size,
    uint32_t kv_heads,
    uint32_t block_size,
    uint32_t table_stride,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale,
    cudaStream_t stream) {
  dim3 grid(batch_size, kv_heads, num_splits);
  dim3 block(32u, fold, 1u);

  const QT *q_ptr = reinterpret_cast<const QT *>(q);
  QT *out_ptr = reinterpret_cast<QT *>(out);

  switch (cache_layout) {
  case QSA_LAYOUT_PAGED_STD:
    qsa_sparse_decode_batched_kernel<QT, QT, HD, QSA_LAYOUT_PAGED_STD>
        <<<grid, block, 0, stream>>>(
            q_ptr, k, v, top_groups, block_tables, ctx_lens, k_scale, v_scale,
            out_ptr, partial_o, partial_m, partial_l, batch_size, kv_heads,
            block_size, table_stride, x_vec, blocks, ratio, fold, num_splits,
            k_scale_len, v_scale_len, scale);
    break;
  case QSA_LAYOUT_PAGED_STD_FP8:
    qsa_sparse_decode_batched_kernel<QT, __half, HD, QSA_LAYOUT_PAGED_STD_FP8>
        <<<grid, block, 0, stream>>>(
            q_ptr, k, v, top_groups, block_tables, ctx_lens, k_scale, v_scale,
            out_ptr, partial_o, partial_m, partial_l, batch_size, kv_heads,
            block_size, table_stride, x_vec, blocks, ratio, fold, num_splits,
            k_scale_len, v_scale_len, scale);
    break;
  case QSA_LAYOUT_PAGED_HND:
    qsa_sparse_decode_batched_kernel<QT, QT, HD, QSA_LAYOUT_PAGED_HND>
        <<<grid, block, 0, stream>>>(
            q_ptr, k, v, top_groups, block_tables, ctx_lens, k_scale, v_scale,
            out_ptr, partial_o, partial_m, partial_l, batch_size, kv_heads,
            block_size, table_stride, x_vec, blocks, ratio, fold, num_splits,
            k_scale_len, v_scale_len, scale);
    break;
  default:
    return;
  }

  if (num_splits > 1u) {
    const uint32_t heads = kv_heads * fold;
    dim3 rgrid(batch_size, heads, 1u);
    dim3 rblock(32u, 1u, 1u);
    const uint32_t reduce_v_scale_len =
        (cache_layout == QSA_LAYOUT_PAGED_STD_FP8) ? v_scale_len : 0u;
    qsa_sparse_decode_batched_split_reduce_kernel<QT, HD>
        <<<rgrid, rblock, 0, stream>>>(
            partial_o, partial_m, partial_l, v_scale, out_ptr, batch_size,
            heads, fold, num_splits, reduce_v_scale_len);
  }
}

template <typename QT>
void dispatch_qsa_sparse_decode_batched(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_tables,
    const uint32_t *ctx_lens,
    const float *k_scale,
    const float *v_scale,
    void *out,
    float *partial_o,
    float *partial_m,
    float *partial_l,
    int cache_layout,
    uint32_t head_dim,
    uint32_t batch_size,
    uint32_t kv_heads,
    uint32_t block_size,
    uint32_t table_stride,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale,
    cudaStream_t stream) {
  switch (head_dim) {
  case 256u:
    dispatch_qsa_sparse_decode_batched_hd<QT, 256>(
        q, k, v, top_groups, block_tables, ctx_lens, k_scale, v_scale, out,
        partial_o, partial_m, partial_l, cache_layout, batch_size, kv_heads,
        block_size, table_stride, x_vec, blocks, ratio, fold, num_splits,
        k_scale_len, v_scale_len, scale, stream);
    break;
  case 128u:
    dispatch_qsa_sparse_decode_batched_hd<QT, 128>(
        q, k, v, top_groups, block_tables, ctx_lens, k_scale, v_scale, out,
        partial_o, partial_m, partial_l, cache_layout, batch_size, kv_heads,
        block_size, table_stride, x_vec, blocks, ratio, fold, num_splits,
        k_scale_len, v_scale_len, scale, stream);
    break;
  case 64u:
    dispatch_qsa_sparse_decode_batched_hd<QT, 64>(
        q, k, v, top_groups, block_tables, ctx_lens, k_scale, v_scale, out,
        partial_o, partial_m, partial_l, cache_layout, batch_size, kv_heads,
        block_size, table_stride, x_vec, blocks, ratio, fold, num_splits,
        k_scale_len, v_scale_len, scale, stream);
    break;
  default:
    break;
  }
}

} // namespace

extern "C" {

void qsa_batched_paged_index_score(
    const void *iq,
    const void *k_cache,
    const float *k_scale,
    const uint32_t *block_tables,
    const uint32_t *ctx_lens,
    float *scores_out,
    uint32_t batch_size,
    uint32_t cap_groups,
    uint32_t idx_heads,
    uint32_t idx_dim,
    uint32_t ratio,
    uint32_t blocks,
    uint32_t block_size,
    uint32_t table_stride,
    uint32_t x_vec,
    int cache_layout,
    int cache_dtype,
    int q_dtype,
    int64_t stream) {
  if (batch_size == 0u || cap_groups == 0u || idx_heads == 0u || idx_dim == 0u) {
    return;
  }
  dim3 grid((cap_groups + 7u) / 8u, batch_size, 1u);
  dim3 block(32u, 8u, 1u);
  qsa_batched_paged_index_score_kernel<<<
      grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      iq, k_cache, k_scale, block_tables, ctx_lens, scores_out, batch_size,
      cap_groups, idx_heads, idx_dim, ratio, blocks, block_size, table_stride,
      x_vec, cache_layout, cache_dtype, q_dtype);
}

void qsa_sparse_decode_batched_bf16(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_tables,
    const uint32_t *ctx_lens,
    const float *k_scale,
    const float *v_scale,
    void *out,
    float *partial_o,
    float *partial_m,
    float *partial_l,
    int cache_layout,
    uint32_t head_dim,
    uint32_t batch_size,
    uint32_t kv_heads,
    uint32_t block_size,
    uint32_t table_stride,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale,
    int64_t stream) {
#ifndef NO_BF16_KERNEL
  dispatch_qsa_sparse_decode_batched<__nv_bfloat16>(
      q, k, v, top_groups, block_tables, ctx_lens, k_scale, v_scale, out,
      partial_o, partial_m, partial_l, cache_layout, head_dim, batch_size,
      kv_heads, block_size, table_stride, x_vec, blocks, ratio, fold,
      num_splits, k_scale_len, v_scale_len, scale,
      reinterpret_cast<cudaStream_t>(stream));
#else
  (void)q; (void)k; (void)v; (void)top_groups; (void)block_tables;
  (void)ctx_lens; (void)k_scale; (void)v_scale; (void)out; (void)partial_o;
  (void)partial_m; (void)partial_l; (void)cache_layout; (void)head_dim;
  (void)batch_size; (void)kv_heads; (void)block_size; (void)table_stride;
  (void)x_vec; (void)blocks; (void)ratio; (void)fold; (void)num_splits;
  (void)k_scale_len; (void)v_scale_len; (void)scale; (void)stream;
#endif
}

void qsa_sparse_decode_batched_f16(
    const void *q,
    const void *k,
    const void *v,
    const uint32_t *top_groups,
    const uint32_t *block_tables,
    const uint32_t *ctx_lens,
    const float *k_scale,
    const float *v_scale,
    void *out,
    float *partial_o,
    float *partial_m,
    float *partial_l,
    int cache_layout,
    uint32_t head_dim,
    uint32_t batch_size,
    uint32_t kv_heads,
    uint32_t block_size,
    uint32_t table_stride,
    uint32_t x_vec,
    uint32_t blocks,
    uint32_t ratio,
    uint32_t fold,
    uint32_t num_splits,
    uint32_t k_scale_len,
    uint32_t v_scale_len,
    float scale,
    int64_t stream) {
  dispatch_qsa_sparse_decode_batched<__half>(
      q, k, v, top_groups, block_tables, ctx_lens, k_scale, v_scale, out,
      partial_o, partial_m, partial_l, cache_layout, head_dim, batch_size,
      kv_heads, block_size, table_stride, x_vec, blocks, ratio, fold,
      num_splits, k_scale_len, v_scale_len, scale,
      reinterpret_cast<cudaStream_t>(stream));
}

} // extern "C"
