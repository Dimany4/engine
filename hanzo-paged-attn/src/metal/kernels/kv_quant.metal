// Native Metal kernels for 4-bit (Q4 RHT + Group-64 Lloyd-Max) and
// 3-bit Polar/TurboQuant (Q3 Polar-16 K / Polar-128 V) Paged KV Cache.
//
// Bit-compatible with `hanzo_paged_attn::kv_quant` across Metal, CUDA, ROCm,
// Vulkan, and CPU.

#include "function_constants.metal"
#include "utils.metal"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

namespace kvq {

constant int KVQ_MAX_HEAD_DIM = 512;
constant int KVQ_Q4_GROUP_SIZE = 64;
constant float KVQ_TAU = 6.28318530717958647692f;

constant float LM4_CENTROIDS[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f,
};

constant float LM4_THRESHOLDS[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.5224f, -0.2582f, 0.0f,
     0.2582f,  0.5224f,  0.79955f, 1.09925f,  1.4371f,   1.8435f,  2.4008f,
};

constant int POLAR16_RING_COUNTS[3] = {1, 6, 9};
constant int POLAR16_RING_BASES[3] = {0, 1, 7};
constant float POLAR16_RING_OFFSETS[3] = {0.0f, 0.0f, 0.3490658503988659f};
constant float POLAR16_RING_THRESH[2] = {0.4759216f, 1.3858287f};

constant float2 POLAR16_LUT[16] = {
    {+0.00000000f, +0.00000000f}, {+0.90900000f, +0.00000000f},
    {+0.45450000f, +0.78721709f}, {-0.45450000f, +0.78721709f},
    {-0.90900000f, +0.00000000f}, {-0.45450000f, -0.78721709f},
    {+0.45450000f, -0.78721709f}, {+1.78823506f, +0.65086433f},
    {+0.95150000f, +1.64804634f}, {-0.33045248f, +1.87408915f},
    {-1.45778258f, +1.22322482f}, {-1.90300000f, +0.00000000f},
    {-1.45778258f, -1.22322482f}, {-0.33045248f, -1.87408915f},
    {+0.95150000f, -1.64804634f}, {+1.78823506f, -0.65086433f},
};

constant int POLAR128_RING_COUNTS[8] = {1, 6, 12, 18, 22, 24, 24, 21};
constant int POLAR128_RING_BASES[8] = {0, 1, 7, 19, 37, 59, 83, 107};
constant float POLAR128_RING_OFFSETS[8] = {
    0.0f, 0.0f, 0.2617993877991494f, 0.0f,
    0.1427996660722633f, 0.0f, 0.1308996938995747f, 0.0f,
};
constant float POLAR128_RING_THRESH[7] = {
    0.1769654f, 0.4781048f, 0.8184796f, 1.1811181f,
    1.5766556f, 2.0350000f, 2.6334536f,
};

constant float2 POLAR128_LUT[128] = {
    {+0.00000000f, +0.00000000f}, {+0.33800000f, +0.00000000f}, {+0.16900000f, +0.29271659f}, {-0.16900000f, +0.29271659f},
    {-0.33800000f, +0.00000000f}, {-0.16900000f, -0.29271659f}, {+0.16900000f, -0.29271659f}, {+0.63268142f, +0.16952647f},
    {+0.46315494f, +0.46315494f}, {+0.16952647f, +0.63268142f}, {-0.16952647f, +0.63268142f}, {-0.46315494f, +0.46315494f},
    {-0.63268142f, +0.16952647f}, {-0.63268142f, -0.16952647f}, {-0.46315494f, -0.46315494f}, {-0.16952647f, -0.63268142f},
    {+0.16952647f, -0.63268142f}, {+0.46315494f, -0.46315494f}, {+0.63268142f, -0.16952647f}, {+0.99900000f, +0.00000000f},
    {+0.93875293f, +0.34167812f}, {+0.76527840f, +0.64214482f}, {+0.49950000f, +0.86515938f}, {+0.17347453f, +0.98382295f},
    {-0.17347453f, +0.98382295f}, {-0.49950000f, +0.86515938f}, {-0.76527840f, +0.64214482f}, {-0.93875293f, +0.34167812f},
    {-0.99900000f, +0.00000000f}, {-0.93875293f, -0.34167812f}, {-0.76527840f, -0.64214482f}, {-0.49950000f, -0.86515938f},
    {-0.17347453f, -0.98382295f}, {+0.17347453f, -0.98382295f}, {+0.49950000f, -0.86515938f}, {+0.76527840f, -0.64214482f},
    {+0.93875293f, -0.34167812f}, {+1.35704520f, +0.19511364f}, {+1.24710547f, +0.56953398f}, {+1.03613267f, +0.89781407f},
    {+0.74121856f, +1.15335859f}, {+0.38625534f, +1.31546487f}, {+0.00000000f, +1.37100000f}, {-0.38625534f, +1.31546487f},
    {-0.74121856f, +1.15335859f}, {-1.03613267f, +0.89781407f}, {-1.24710547f, +0.56953398f}, {-1.35704520f, +0.19511364f},
    {-1.35704520f, -0.19511364f}, {-1.24710547f, -0.56953398f}, {-1.03613267f, -0.89781407f}, {-0.74121856f, -1.15335859f},
    {-0.38625534f, -1.31546487f}, {-0.00000000f, -1.37100000f}, {+0.38625534f, -1.31546487f}, {+0.74121856f, -1.15335859f},
    {+1.03613267f, -0.89781407f}, {+1.24710547f, -0.56953398f}, {+1.35704520f, -0.19511364f}, {+1.78600000f, +0.00000000f},
    {+1.72514353f, +0.46225081f}, {+1.54672137f, +0.89300000f}, {+1.26289271f, +1.26289271f}, {+0.89300000f, +1.54672137f},
    {+0.46225081f, +1.72514353f}, {+0.00000000f, +1.78600000f}, {-0.46225081f, +1.72514353f}, {-0.89300000f, +1.54672137f},
    {-1.26289271f, +1.26289271f}, {-1.54672137f, +0.89300000f}, {-1.72514353f, +0.46225081f}, {-1.78600000f, +0.00000000f},
    {-1.72514353f, -0.46225081f}, {-1.54672137f, -0.89300000f}, {-1.26289271f, -1.26289271f}, {-0.89300000f, -1.54672137f},
    {-0.46225081f, -1.72514353f}, {-0.00000000f, -1.78600000f}, {+0.46225081f, -1.72514353f}, {+0.89300000f, -1.54672137f},
    {+1.26289271f, -1.26289271f}, {+1.54672137f, -0.89300000f}, {+1.72514353f, -0.46225081f}, {+2.26446006f, +0.29812182f},
    {+2.11014085f, +0.87404896f}, {+1.81201903f, +1.39041110f}, {+1.39041110f, +1.81201903f}, {+0.87404896f, +2.11014085f},
    {+0.29812182f, +2.26446006f}, {-0.29812182f, +2.26446006f}, {-0.87404896f, +2.11014085f}, {-1.39041110f, +1.81201903f},
    {-1.81201903f, +1.39041110f}, {-2.11014085f, +0.87404896f}, {-2.26446006f, +0.29812182f}, {-2.26446006f, -0.29812182f},
    {-2.11014085f, -0.87404896f}, {-1.81201903f, -1.39041110f}, {-1.39041110f, -1.81201903f}, {-0.87404896f, -2.11014085f},
    {-0.29812182f, -2.26446006f}, {+0.29812182f, -2.26446006f}, {+0.87404896f, -2.11014085f}, {+1.39041110f, -1.81201903f},
    {+1.81201903f, -1.39041110f}, {+2.11014085f, -0.87404896f}, {+2.26446006f, -0.29812182f}, {+2.97600000f, +0.00000000f},
    {+2.84378467f, +0.87719140f}, {+2.45888659f, +1.67644049f}, {+1.85550565f, +2.32673049f}, {+1.08725489f, +2.77028028f},
    {+0.22239676f, +2.96767850f}, {-0.66222230f, +2.90138547f}, {-1.48800000f, +2.57729160f}, {-2.18156237f, +2.02419407f},
    {-2.68128335f, +1.29123801f}, {-2.94276054f, +0.44354978f}, {-2.94276054f, -0.44354978f}, {-2.68128335f, -1.29123801f},
    {-2.18156237f, -2.02419407f}, {-1.48800000f, -2.57729160f}, {-0.66222230f, -2.90138547f}, {+0.22239676f, -2.96767850f},
    {+1.08725489f, -2.77028028f}, {+1.85550565f, -2.32673049f}, {+2.45888659f, -1.67644049f}, {+2.84378467f, -0.87719140f},
};

inline int rht_block_size(int d) {
  int lsb = d & (-d);
  return lsb > 256 ? 256 : (lsb <= 0 ? 1 : lsb);
}

inline float rht_sign(int i) {
  uint h = uint(i) * 0x9E3779B1u + 0x85EBCA6Bu;
  return ((h >> 31) != 0u) ? -1.0f : 1.0f;
}

// Cooperative threadgroup normalized FWHT over `buf[0..head_size]` in chunks of `blk`.
inline void tg_fwht(threadgroup float *buf, int head_size, uint tid, uint nt) {
  int blk = rht_block_size(head_size);
  int half_d = head_size >> 1;
  for (int h = 1; h < blk; h <<= 1) {
    int mask = h - 1;
    for (int p = int(tid); p < half_d; p += int(nt)) {
      int lo = p & mask;
      int hi = p >> ctz(h);
      int idx0 = (hi << (ctz(h) + 1)) + lo;
      int idx1 = idx0 + h;
      float a = buf[idx0];
      float b = buf[idx1];
      buf[idx0] = a + b;
      buf[idx1] = a - b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float inv = rsqrt(float(blk));
  for (int d = int(tid); d < head_size; d += int(nt)) {
    buf[d] *= inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tg_rht_forward(threadgroup float *buf, int head_size, uint tid, uint nt) {
  for (int d = int(tid); d < head_size; d += int(nt)) {
    buf[d] *= rht_sign(d);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tg_fwht(buf, head_size, tid, nt);
}

inline void tg_rht_inverse(threadgroup float *buf, int head_size, uint tid, uint nt) {
  tg_fwht(buf, head_size, tid, nt);
  for (int d = int(tid); d < head_size; d += int(nt)) {
    buf[d] *= rht_sign(d);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float tg_reduce_sum(float val, threadgroup float *red, uint simd_tid,
                           uint simd_lid, uint num_warps) {
  val = simd_sum(val);
  if (simd_lid == 0u) {
    red[simd_tid] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = (simd_lid < num_warps) ? red[simd_lid] : 0.0f;
  total = simd_sum(total);
  if (simd_tid == 0u && simd_lid == 0u) {
    red[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return red[0];
}

inline uint nearest_lm4_code(float xn) {
  int lo = 0;
  int hi = 15;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (xn > LM4_THRESHOLDS[mid]) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return uint(lo);
}

inline uint encode_polar16_pair(float x, float y) {
  float r = length(float2(x, y));
  int ri = (r < POLAR16_RING_THRESH[0]) ? 0 : ((r < POLAR16_RING_THRESH[1]) ? 1 : 2);
  int n = POLAR16_RING_COUNTS[ri];
  if (n == 1) {
    return uint(POLAR16_RING_BASES[ri]);
  }
  float th = atan2(y, x);
  if (th < 0.0f) {
    th += KVQ_TAU;
  }
  float t = (th - POLAR16_RING_OFFSETS[ri]) * (float(n) / KVQ_TAU);
  int ai = int(floor(t + 0.5f));
  ai = ((ai % n) + n) % n;
  return uint(POLAR16_RING_BASES[ri] + ai);
}

inline uint encode_polar128_pair(float x, float y) {
  float r = length(float2(x, y));
  int ri = 0;
  while (ri < 7 && r >= POLAR128_RING_THRESH[ri]) {
    ri++;
  }
  int n = POLAR128_RING_COUNTS[ri];
  if (n == 1) {
    return uint(POLAR128_RING_BASES[ri]);
  }
  float th = atan2(y, x);
  if (th < 0.0f) {
    th += KVQ_TAU;
  }
  float t = (th - POLAR128_RING_OFFSETS[ri]) * (float(n) / KVQ_TAU);
  int ai = int(floor(t + 0.5f));
  ai = ((ai % n) + n) % n;
  return uint(POLAR128_RING_BASES[ri] + ai);
}

inline float unpack_q4_group_scale(const device uint *words, int code_words, int g) {
  uint sw = words[code_words + (g >> 1)];
  ushort bits = ((g & 1) == 0) ? ushort(sw & 0xFFFFu) : ushort((sw >> 16) & 0xFFFFu);
  return float(as_type<half>(bits));
}

inline uint unpack_polar128_code(const device uint *words, int pair_idx) {
  int bit = pair_idx * 7;
  int w = bit >> 5;
  int sh = bit & 31;
  if (sh <= 25) {
    return (words[w] >> sh) & 0x7Fu;
  }
  return ((words[w] >> sh) | (words[w + 1] << (32 - sh))) & 0x7Fu;
}

// ---------------------------------------------------------------------------
// 1. reshape_and_cache_q4 (1 threadgroup per (token, kv_head), 128 threads)
// ---------------------------------------------------------------------------
template <typename KV_T>
inline void quantize_and_store_q4(
    const device KV_T *src, device uint *dst, int head_size, int wpt, bool is_key,
    threadgroup float *buf, threadgroup uint *codes, threadgroup ushort *scales,
    threadgroup float *red, uint tid, uint nt, uint simd_tid, uint simd_lid,
    uint num_warps) {
  for (int d = int(tid); d < head_size; d += int(nt)) {
    buf[d] = float(src[d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tg_rht_forward(buf, head_size, tid, nt);

  int code_words = head_size >> 3;
  int num_groups = (head_size + KVQ_Q4_GROUP_SIZE - 1) / KVQ_Q4_GROUP_SIZE;
  int scale_words = (num_groups + 1) >> 1;

  for (int g = 0; g < num_groups; g++) {
    int start = g * KVQ_Q4_GROUP_SIZE;
    int end = min(start + KVQ_Q4_GROUP_SIZE, head_size);
    int len = end - start;

    float local_sq = 0.0f;
    for (int d = start + int(tid); d < end; d += int(nt)) {
      float v = buf[d];
      local_sq += v * v;
    }
    float sum_sq = tg_reduce_sum(local_sq, red, simd_tid, simd_lid, num_warps);
    float rms = sqrt(sum_sq / float(len));
    if (rms <= 1e-12f) {
      for (int d = start + int(tid); d < end; d += int(nt)) {
        codes[d] = 0u;
      }
      if (tid == 0u) {
        scales[g] = as_type<ushort>(half(0.0f));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }
    float inv_rms = 1.0f / rms;

    float local_xc = 0.0f;
    float local_cc = 0.0f;
    for (int d = start + int(tid); d < end; d += int(nt)) {
      float v = buf[d];
      uint code = nearest_lm4_code(v * inv_rms);
      codes[d] = code;
      float c = LM4_CENTROIDS[code];
      local_xc += v * c;
      local_cc += c * c;
    }
    float dot_xc = tg_reduce_sum(local_xc, red, simd_tid, simd_lid, num_warps);
    float dot_cc = tg_reduce_sum(local_cc, red, simd_tid, simd_lid, num_warps);

    if (tid == 0u) {
      float sc = 0.0f;
      if (dot_cc > 1e-12f) {
        if (is_key) {
          sc = rms / sqrt(dot_cc / float(len));
        } else {
          sc = dot_xc / dot_cc;
        }
      }
      sc = clamp(sc, -65504.0f, 65504.0f);
      scales[g] = as_type<ushort>(half(sc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int w = int(tid); w < code_words; w += int(nt)) {
    int base = w << 3;
    uint word = 0u;
    for (int l = 0; l < 8; l++) {
      word |= (codes[base + l] & 0xFu) << (l * 4);
    }
    dst[w] = word;
  }
  for (int sw = int(tid); sw < scale_words; sw += int(nt)) {
    uint lo = uint(scales[sw * 2]);
    uint hi = (sw * 2 + 1 < num_groups) ? uint(scales[sw * 2 + 1]) : 0u;
    dst[code_words + sw] = lo | (hi << 16);
  }
  for (int w = code_words + scale_words + int(tid); w < wpt; w += int(nt)) {
    dst[w] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename KV_T>
[[kernel]] void reshape_and_cache_q4(
    const device KV_T *__restrict__ key [[buffer(0)]],
    const device KV_T *__restrict__ value [[buffer(1)]],
    device uint *__restrict__ key_cache [[buffer(2)]],
    device uint *__restrict__ value_cache [[buffer(3)]],
    const device int64_t *__restrict__ slot_mapping [[buffer(4)]],
    const constant int &key_stride [[buffer(5)]],
    const constant int &value_stride [[buffer(6)]],
    const constant int &num_heads [[buffer(7)]],
    const constant int &head_size [[buffer(8)]],
    const constant int &block_size [[buffer(9)]],
    const constant int &wpt [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 nt3 [[threads_per_threadgroup]],
    uint simd_tid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint num_warps [[simdgroups_per_threadgroup]]) {
  uint tid = tid3.x;
  uint nt = nt3.x;
  int64_t token_idx = int64_t(gid.x);
  int head_idx = int(gid.y);
  int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    return;
  }
  int64_t blk = slot_idx / block_size;
  int64_t off = slot_idx % block_size;
  int64_t dst_off = ((blk * num_heads + head_idx) * block_size + off) * wpt;

  threadgroup float buf[KVQ_MAX_HEAD_DIM];
  threadgroup uint codes[KVQ_MAX_HEAD_DIM];
  threadgroup ushort scales[16];
  threadgroup float red[16];

  const device KV_T *k_src = key + token_idx * key_stride + head_idx * head_size;
  const device KV_T *v_src = value + token_idx * value_stride + head_idx * head_size;

  quantize_and_store_q4(k_src, key_cache + dst_off, head_size, wpt, true, buf,
                        codes, scales, red, tid, nt, simd_tid, simd_lid, num_warps);
  quantize_and_store_q4(v_src, value_cache + dst_off, head_size, wpt, false, buf,
                        codes, scales, red, tid, nt, simd_tid, simd_lid, num_warps);
}

// ---------------------------------------------------------------------------
// 2. reshape_and_cache_q3 (K = Polar-16 2.0b, V = Polar-128 3.5b)
// ---------------------------------------------------------------------------
template <typename KV_T>
[[kernel]] void reshape_and_cache_q3(
    const device KV_T *__restrict__ key [[buffer(0)]],
    const device KV_T *__restrict__ value [[buffer(1)]],
    device uint *__restrict__ key_cache [[buffer(2)]],
    device uint *__restrict__ value_cache [[buffer(3)]],
    const device int64_t *__restrict__ slot_mapping [[buffer(4)]],
    const constant int &key_stride [[buffer(5)]],
    const constant int &value_stride [[buffer(6)]],
    const constant int &num_heads [[buffer(7)]],
    const constant int &head_size [[buffer(8)]],
    const constant int &block_size [[buffer(9)]],
    const constant int &k_wpt [[buffer(10)]],
    const constant int &v_wpt [[buffer(11)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 nt3 [[threads_per_threadgroup]],
    uint simd_tid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint num_warps [[simdgroups_per_threadgroup]]) {
  uint tid = tid3.x;
  uint nt = nt3.x;
  int64_t token_idx = int64_t(gid.x);
  int head_idx = int(gid.y);
  int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    return;
  }
  int64_t blk = slot_idx / block_size;
  int64_t off = slot_idx % block_size;
  int64_t slot_base = (blk * num_heads + head_idx) * block_size + off;
  device uint *k_dst = key_cache + slot_base * k_wpt;
  device uint *v_dst = value_cache + slot_base * v_wpt;

  threadgroup float buf[KVQ_MAX_HEAD_DIM];
  threadgroup uint codes[KVQ_MAX_HEAD_DIM / 2];
  threadgroup float red[16];

  int num_pairs = head_size >> 1;

  // --- Key: RHT + Polar-16 (4 bits/pair, 8 nibbles/u32 + f32 unbiased scale) ---
  {
    const device KV_T *k_src = key + token_idx * key_stride + head_idx * head_size;
    for (int d = int(tid); d < head_size; d += int(nt)) {
      buf[d] = float(k_src[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_rht_forward(buf, head_size, tid, nt);

    float local_sq = 0.0f;
    for (int d = int(tid); d < head_size; d += int(nt)) {
      local_sq += buf[d] * buf[d];
    }
    float sum_sq = tg_reduce_sum(local_sq, red, simd_tid, simd_lid, num_warps);
    float rms = sqrt(sum_sq / float(head_size));
    int k_code_words = head_size >> 4;
    if (rms <= 1e-12f) {
      for (int w = int(tid); w < k_wpt; w += int(nt)) {
        k_dst[w] = 0u;
      }
    } else {
      float inv_rms = 1.0f / rms;
      float local_xc = 0.0f;
      for (int p = int(tid); p < num_pairs; p += int(nt)) {
        float x0 = buf[p * 2];
        float x1 = buf[p * 2 + 1];
        uint code = encode_polar16_pair(x0 * inv_rms, x1 * inv_rms);
        codes[p] = code;
        float2 c = POLAR16_LUT[code];
        local_xc += x0 * c.x + x1 * c.y;
      }
      float dot_xc = tg_reduce_sum(local_xc, red, simd_tid, simd_lid, num_warps);
      float sc = (dot_xc > 1e-12f) ? (sum_sq / dot_xc) : rms;
      for (int w = int(tid); w < k_code_words; w += int(nt)) {
        int base = w << 3;
        uint word = 0u;
        for (int l = 0; l < 8; l++) {
          word |= (codes[base + l] & 0xFu) << (l * 4);
        }
        k_dst[w] = word;
      }
      if (tid == 0u) {
        k_dst[k_code_words] = as_type<uint>(sc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // --- Value: RHT + Polar-128 (7 bits/pair bit-packed + f32 L2-optimal scale) ---
  {
    const device KV_T *v_src = value + token_idx * value_stride + head_idx * head_size;
    for (int d = int(tid); d < head_size; d += int(nt)) {
      buf[d] = float(v_src[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_rht_forward(buf, head_size, tid, nt);

    float local_sq = 0.0f;
    for (int d = int(tid); d < head_size; d += int(nt)) {
      local_sq += buf[d] * buf[d];
    }
    float sum_sq = tg_reduce_sum(local_sq, red, simd_tid, simd_lid, num_warps);
    float rms = sqrt(sum_sq / float(head_size));
    int v_code_words = v_wpt - 1;
    if (rms <= 1e-12f) {
      for (int w = int(tid); w < v_wpt; w += int(nt)) {
        v_dst[w] = 0u;
      }
    } else {
      float inv_rms = 1.0f / rms;
      float local_xc = 0.0f;
      float local_cc = 0.0f;
      for (int p = int(tid); p < num_pairs; p += int(nt)) {
        float x0 = buf[p * 2];
        float x1 = buf[p * 2 + 1];
        uint code = encode_polar128_pair(x0 * inv_rms, x1 * inv_rms);
        codes[p] = code;
        float2 c = POLAR128_LUT[code];
        local_xc += x0 * c.x + x1 * c.y;
        local_cc += c.x * c.x + c.y * c.y;
      }
      float dot_xc = tg_reduce_sum(local_xc, red, simd_tid, simd_lid, num_warps);
      float dot_cc = tg_reduce_sum(local_cc, red, simd_tid, simd_lid, num_warps);
      float sc = (dot_cc > 1e-12f) ? (dot_xc / dot_cc) : 0.0f;
      // Zero-atomic deterministic 7-bit packer per output word w
      for (int w = int(tid); w < v_code_words; w += int(nt)) {
        int b0 = w * 32;
        int b1 = b0 + 31;
        int p_start = b0 / 7;
        int p_end = min(num_pairs - 1, b1 / 7);
        uint word = 0u;
        for (int p = p_start; p <= p_end; p++) {
          int rel = p * 7 - b0;
          uint c = codes[p] & 0x7Fu;
          if (rel >= 0) {
            word |= (c << rel);
          } else {
            word |= (c >> (-rel));
          }
        }
        v_dst[w] = word;
      }
      if (tid == 0u) {
        v_dst[v_code_words] = as_type<uint>(sc);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. gather_kv_cache_q4 / gather_kv_cache_q3
// ---------------------------------------------------------------------------
inline int find_batch_id(const device int *cu_seq_lens, int num_seqs, int token_id) {
  int lo = 0;
  int hi = num_seqs;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (cu_seq_lens[mid] <= token_id) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

template <typename OUT_T>
[[kernel]] void gather_kv_cache_q4(
    const device uint *__restrict__ key_cache [[buffer(0)]],
    const device uint *__restrict__ value_cache [[buffer(1)]],
    device OUT_T *__restrict__ k_out [[buffer(2)]],
    device OUT_T *__restrict__ v_out [[buffer(3)]],
    const device int *__restrict__ block_table [[buffer(4)]],
    const device int *__restrict__ cu_seq_lens [[buffer(5)]],
    const constant int &num_tokens [[buffer(6)]],
    const constant int &num_seqs [[buffer(7)]],
    const constant int &block_size [[buffer(8)]],
    const constant int &block_table_stride [[buffer(9)]],
    const constant int &num_kv_heads [[buffer(10)]],
    const constant int &head_size [[buffer(11)]],
    const constant int &wpt [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 nt3 [[threads_per_threadgroup]]) {
  uint tid = tid3.x;
  uint nt = nt3.x;
  int token_id = int(gid.x);
  int head_idx = int(gid.y);
  if (token_id >= num_tokens) {
    return;
  }
  int batch_id = find_batch_id(cu_seq_lens, num_seqs, token_id);
  int batch_off = token_id - cu_seq_lens[batch_id];
  int blk = block_table[batch_id * block_table_stride + batch_off / block_size];
  int slot = batch_off % block_size;

  int64_t src_off = ((int64_t(blk) * num_kv_heads + head_idx) * block_size + slot) * wpt;
  int64_t dst_off = (int64_t(token_id) * num_kv_heads + head_idx) * head_size;
  int code_words = head_size >> 3;

  threadgroup float buf[KVQ_MAX_HEAD_DIM];

  // Key
  const device uint *k_words = key_cache + src_off;
  for (int d = int(tid); d < head_size; d += int(nt)) {
    int g = d / KVQ_Q4_GROUP_SIZE;
    float sc = unpack_q4_group_scale(k_words, code_words, g);
    uint code = (k_words[d >> 3] >> ((d & 7) * 4)) & 0xFu;
    buf[d] = LM4_CENTROIDS[code] * sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tg_rht_inverse(buf, head_size, tid, nt);
  for (int d = int(tid); d < head_size; d += int(nt)) {
    k_out[dst_off + d] = OUT_T(buf[d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Value
  const device uint *v_words = value_cache + src_off;
  for (int d = int(tid); d < head_size; d += int(nt)) {
    int g = d / KVQ_Q4_GROUP_SIZE;
    float sc = unpack_q4_group_scale(v_words, code_words, g);
    uint code = (v_words[d >> 3] >> ((d & 7) * 4)) & 0xFu;
    buf[d] = LM4_CENTROIDS[code] * sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tg_rht_inverse(buf, head_size, tid, nt);
  for (int d = int(tid); d < head_size; d += int(nt)) {
    v_out[dst_off + d] = OUT_T(buf[d]);
  }
}

template <typename OUT_T>
[[kernel]] void gather_kv_cache_q3(
    const device uint *__restrict__ key_cache [[buffer(0)]],
    const device uint *__restrict__ value_cache [[buffer(1)]],
    device OUT_T *__restrict__ k_out [[buffer(2)]],
    device OUT_T *__restrict__ v_out [[buffer(3)]],
    const device int *__restrict__ block_table [[buffer(4)]],
    const device int *__restrict__ cu_seq_lens [[buffer(5)]],
    const constant int &num_tokens [[buffer(6)]],
    const constant int &num_seqs [[buffer(7)]],
    const constant int &block_size [[buffer(8)]],
    const constant int &block_table_stride [[buffer(9)]],
    const constant int &num_kv_heads [[buffer(10)]],
    const constant int &head_size [[buffer(11)]],
    const constant int &k_wpt [[buffer(12)]],
    const constant int &v_wpt [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 nt3 [[threads_per_threadgroup]]) {
  uint tid = tid3.x;
  uint nt = nt3.x;
  int token_id = int(gid.x);
  int head_idx = int(gid.y);
  if (token_id >= num_tokens) {
    return;
  }
  int batch_id = find_batch_id(cu_seq_lens, num_seqs, token_id);
  int batch_off = token_id - cu_seq_lens[batch_id];
  int blk = block_table[batch_id * block_table_stride + batch_off / block_size];
  int slot = batch_off % block_size;

  int64_t slot_base = (int64_t(blk) * num_kv_heads + head_idx) * block_size + slot;
  int64_t dst_off = (int64_t(token_id) * num_kv_heads + head_idx) * head_size;
  int num_pairs = head_size >> 1;

  threadgroup float buf[KVQ_MAX_HEAD_DIM];

  // Key (Polar-16)
  const device uint *k_words = key_cache + slot_base * k_wpt;
  float k_sc = as_type<float>(k_words[k_wpt - 1]);
  for (int p = int(tid); p < num_pairs; p += int(nt)) {
    uint code = (k_words[p >> 3] >> ((p & 7) * 4)) & 0xFu;
    float2 c = POLAR16_LUT[code];
    buf[p * 2] = c.x * k_sc;
    buf[p * 2 + 1] = c.y * k_sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tg_rht_inverse(buf, head_size, tid, nt);
  for (int d = int(tid); d < head_size; d += int(nt)) {
    k_out[dst_off + d] = OUT_T(buf[d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Value (Polar-128)
  const device uint *v_words = value_cache + slot_base * v_wpt;
  float v_sc = as_type<float>(v_words[v_wpt - 1]);
  for (int p = int(tid); p < num_pairs; p += int(nt)) {
    uint code = unpack_polar128_code(v_words, p);
    float2 c = POLAR128_LUT[code];
    buf[p * 2] = c.x * v_sc;
    buf[p * 2 + 1] = c.y * v_sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tg_rht_inverse(buf, head_size, tid, nt);
  for (int d = int(tid); d < head_size; d += int(nt)) {
    v_out[dst_off + d] = OUT_T(buf[d]);
  }
}

// ---------------------------------------------------------------------------
// 4. Fused FlashDecoding Online-Softmax Paged Attention for Q4 & Q3
//
// 4 warps (128 threads) per (head, seq, partition).
// Rotates Q ONCE into threadgroup memory; accumulates K dot products & V
// weighted sums directly in rotated space with O(1) threadgroup memory;
// inverse-RHTs final output ONCE (or writes rotated partial for v2 reduce).
// ---------------------------------------------------------------------------
constant int KVQ_PA_WARPS = 4;
constant int KVQ_PA_THREADS = 128;
constant int KVQ_MAX_ELEMS_PER_LANE = 16; // 512 / 32

template <typename T, int MODE> // MODE: 0 = Q4, 1 = Q3
[[kernel]] void paged_attention_packed(
    device float *exp_sums [[buffer(0), function_constant(use_partitioning)]],
    device float *max_logits [[buffer(1), function_constant(use_partitioning)]],
    device float *tmp_out [[buffer(2), function_constant(use_partitioning)]],
    device T *out [[buffer(3)]],
    const device T *__restrict__ q [[buffer(4)]],
    const device uint *__restrict__ k_cache [[buffer(5)]],
    const device uint *__restrict__ v_cache [[buffer(6)]],
    const device uint *__restrict__ block_tables [[buffer(7)]],
    const device uint *__restrict__ context_lens [[buffer(8)]],
    const device float *__restrict__ alibi_slopes [[buffer(9), function_constant(use_alibi)]],
    const device float *__restrict__ sinks [[buffer(10), function_constant(use_sinks)]],
    const constant int &num_kv_heads [[buffer(11)]],
    const constant float &scale [[buffer(12)]],
    const constant float &softcapping [[buffer(13)]],
    const constant int &block_size [[buffer(14)]],
    const constant int &head_size [[buffer(15)]],
    const constant int &max_num_blocks_per_seq [[buffer(16)]],
    const constant int &q_stride [[buffer(17)]],
    const constant int &k_wpt [[buffer(18)]],
    const constant int &v_wpt [[buffer(19)]],
    const constant int &partition_size [[buffer(20)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint simd_tid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  uint tid = tid3.x;
  int head_idx = int(gid.x);
  int seq_idx = int(gid.y);
  int part_idx = int(gid.z);
  int num_heads = int(grid_dim.x);
  int max_num_partitions = int(grid_dim.z);

  int context_len = int(context_lens[seq_idx]);
  int start_t = use_partitioning ? (part_idx * partition_size) : 0;
  int end_t = use_partitioning ? min(start_t + partition_size, context_len) : context_len;

  if (use_partitioning && start_t >= context_len) {
    if (tid == 0u) {
      int64_t stat_idx = (int64_t(seq_idx) * num_heads + head_idx) * max_num_partitions + part_idx;
      max_logits[stat_idx] = -FLT_MAX;
      exp_sums[stat_idx] = 0.0f;
    }
    return;
  }

  int kv_head_idx = head_idx / (num_heads / num_kv_heads);
  float alibi_slope = use_alibi ? alibi_slopes[head_idx] : 0.0f;

  // Load Q -> RHT ONCE -> scale by softmax_scale
  threadgroup float q_rot[KVQ_MAX_HEAD_DIM];
  const device T *q_ptr = q + int64_t(seq_idx) * q_stride + head_idx * head_size;
  for (int d = int(tid); d < head_size; d += KVQ_PA_THREADS) {
    q_rot[d] = float(q_ptr[d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tg_rht_forward(q_rot, head_size, tid, KVQ_PA_THREADS);
  for (int d = int(tid); d < head_size; d += KVQ_PA_THREADS) {
    q_rot[d] *= scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device uint *block_table = block_tables + int64_t(seq_idx) * max_num_blocks_per_seq;
  int code_words_q4 = head_size >> 3;
  int num_groups_q4 = (head_size + KVQ_Q4_GROUP_SIZE - 1) / KVQ_Q4_GROUP_SIZE;
  int scale_words_q4 = (num_groups_q4 + 1) >> 1;
  int num_pairs = head_size >> 1;

  // Single shared threadgroup reduction scratch (never duplicated per branch).
  threadgroup float tg_m[KVQ_PA_WARPS];
  threadgroup float tg_l[KVQ_PA_WARPS];
  threadgroup float tg_acc[KVQ_PA_WARPS * KVQ_MAX_HEAD_DIM];

  // Fast register-resident coalesced path for Q4 with head_size <= 256.
  if (MODE == 0 && head_size <= 256) {
    bool active = int(simd_lid) < code_words_q4;
    int base_d = int(simd_lid) << 3;
    int g = int(simd_lid) >> 3;
    int g_word = g >> 1;
    bool g_hi = (g & 1) != 0;

    float q0 = active ? q_rot[base_d + 0] : 0.0f;
    float q1 = active ? q_rot[base_d + 1] : 0.0f;
    float q2 = active ? q_rot[base_d + 2] : 0.0f;
    float q3 = active ? q_rot[base_d + 3] : 0.0f;
    float q4 = active ? q_rot[base_d + 4] : 0.0f;
    float q5 = active ? q_rot[base_d + 5] : 0.0f;
    float q6 = active ? q_rot[base_d + 6] : 0.0f;
    float q7 = active ? q_rot[base_d + 7] : 0.0f;

    float w_m = -FLT_MAX;
    float w_l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int t = start_t + int(simd_tid); t < end_t; t += KVQ_PA_WARPS) {
      int64_t phys_blk = int64_t(block_table[t / block_size]);
      int slot = t % block_size;
      int64_t slot_base = (phys_blk * num_kv_heads + kv_head_idx) * block_size + slot;
      const device uint *k_words = k_cache + slot_base * k_wpt;
      const device uint *v_words = v_cache + slot_base * v_wpt;

      uint kw = active ? k_words[simd_lid] : 0u;
      uint ksw_lane = (int(simd_lid) < scale_words_q4) ? k_words[code_words_q4 + simd_lid] : 0u;
      uint ksw = simd_shuffle(ksw_lane, ushort(g_word));
      float k_sc = float(as_type<half>(ushort(g_hi ? (ksw >> 16) : (ksw & 0xFFFFu))));

      float partial_qk = 0.0f;
      if (active) {
        float dsum = q0 * LM4_CENTROIDS[kw & 0xFu];
        dsum = fma(q1, LM4_CENTROIDS[(kw >> 4) & 0xFu], dsum);
        dsum = fma(q2, LM4_CENTROIDS[(kw >> 8) & 0xFu], dsum);
        dsum = fma(q3, LM4_CENTROIDS[(kw >> 12) & 0xFu], dsum);
        dsum = fma(q4, LM4_CENTROIDS[(kw >> 16) & 0xFu], dsum);
        dsum = fma(q5, LM4_CENTROIDS[(kw >> 20) & 0xFu], dsum);
        dsum = fma(q6, LM4_CENTROIDS[(kw >> 24) & 0xFu], dsum);
        dsum = fma(q7, LM4_CENTROIDS[(kw >> 28) & 0xFu], dsum);
        partial_qk = dsum * k_sc;
      }

      float qk = simd_sum(partial_qk);
      if (softcapping != 1.0f) {
        qk = tanh(qk / softcapping) * softcapping;
      }
      if (use_alibi && alibi_slope != 0.0f) {
        qk += alibi_slope * float(t - context_len + 1);
      }

      float new_m = max(w_m, qk);
      float alpha = (w_m > -1e30f) ? exp(w_m - new_m) : 0.0f;
      float p_wt = exp(qk - new_m);
      w_l = w_l * alpha + p_wt;

      uint vw = active ? v_words[simd_lid] : 0u;
      uint vsw_lane = (int(simd_lid) < scale_words_q4) ? v_words[code_words_q4 + simd_lid] : 0u;
      uint vsw = simd_shuffle(vsw_lane, ushort(g_word));
      float psc = p_wt * float(as_type<half>(ushort(g_hi ? (vsw >> 16) : (vsw & 0xFFFFu))));

      if (active) {
        a0 = fma(LM4_CENTROIDS[vw & 0xFu], psc, a0 * alpha);
        a1 = fma(LM4_CENTROIDS[(vw >> 4) & 0xFu], psc, a1 * alpha);
        a2 = fma(LM4_CENTROIDS[(vw >> 8) & 0xFu], psc, a2 * alpha);
        a3 = fma(LM4_CENTROIDS[(vw >> 12) & 0xFu], psc, a3 * alpha);
        a4 = fma(LM4_CENTROIDS[(vw >> 16) & 0xFu], psc, a4 * alpha);
        a5 = fma(LM4_CENTROIDS[(vw >> 20) & 0xFu], psc, a5 * alpha);
        a6 = fma(LM4_CENTROIDS[(vw >> 24) & 0xFu], psc, a6 * alpha);
        a7 = fma(LM4_CENTROIDS[(vw >> 28) & 0xFu], psc, a7 * alpha);
      }
      w_m = new_m;
    }

    if (simd_lid == 0u) {
      tg_m[simd_tid] = w_m;
      tg_l[simd_tid] = w_l;
    }
    if (active) {
      int out_b = int(simd_tid) * head_size + base_d;
      tg_acc[out_b + 0] = a0;
      tg_acc[out_b + 1] = a1;
      tg_acc[out_b + 2] = a2;
      tg_acc[out_b + 3] = a3;
      tg_acc[out_b + 4] = a4;
      tg_acc[out_b + 5] = a5;
      tg_acc[out_b + 6] = a6;
      tg_acc[out_b + 7] = a7;
    }
  } else if (MODE == 1 && head_size <= 256) {
    // Fast zero-spill coalesced path for Q3 with head_size <= 256 (k_wpt <= 17, v_wpt <= 29).
    // Stage Polar-128 & Polar-16 LUTs into threadgroup memory once (1.1 KiB total) for fast
    // parallel divergent lane lookups without constant-cache serialization.
    threadgroup float2 tg_p128[128];
    threadgroup float2 tg_p16[16];
    tg_p128[tid] = POLAR128_LUT[tid];
    if (tid < 16u) {
      tg_p16[tid] = POLAR16_LUT[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each active lane owns 4 contiguous pairs -> 8 contiguous dims (head_size is a multiple of 8).
    // 4 Polar-16 K codes = 16 bits (always in half of one K word -> 1 shuffle).
    // 4 Polar-128 V codes = 28 bits (always in <= 2 adjacent V words -> 2 unconditional shuffles).
    int n_active_lanes = num_pairs >> 2;
    bool active = int(simd_lid) < n_active_lanes;
    int base_d = int(simd_lid) << 3;
    ushort k_w_idx = ushort(simd_lid >> 1);
    bool k_hi = (simd_lid & 1u) != 0u;
    int v_bit = int(simd_lid) * 28;
    ushort v_w0_idx = ushort(min(v_bit >> 5, 31));
    ushort v_w1_idx = ushort(min((v_bit >> 5) + 1, 31));
    uint v_sh = uint(v_bit & 31);
    uint v_rsh = 32u - v_sh;

    float q0 = active ? q_rot[base_d + 0] : 0.0f;
    float q1 = active ? q_rot[base_d + 1] : 0.0f;
    float q2 = active ? q_rot[base_d + 2] : 0.0f;
    float q3 = active ? q_rot[base_d + 3] : 0.0f;
    float q4 = active ? q_rot[base_d + 4] : 0.0f;
    float q5 = active ? q_rot[base_d + 5] : 0.0f;
    float q6 = active ? q_rot[base_d + 6] : 0.0f;
    float q7 = active ? q_rot[base_d + 7] : 0.0f;

    float w_m = -FLT_MAX;
    float w_l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int t = start_t + int(simd_tid); t < end_t; t += KVQ_PA_WARPS) {
      int64_t phys_blk = int64_t(block_table[t / block_size]);
      int slot = t % block_size;
      int64_t slot_base = (phys_blk * num_kv_heads + kv_head_idx) * block_size + slot;
      const device uint *k_words = k_cache + slot_base * k_wpt;
      const device uint *v_words = v_cache + slot_base * v_wpt;

      // Single coalesced load of ALL K words + trailing f32 scale.
      uint kw_lane = (int(simd_lid) < k_wpt) ? k_words[simd_lid] : 0u;
      float k_sc = as_type<float>(simd_shuffle(kw_lane, ushort(k_wpt - 1)));
      uint kw_full = simd_shuffle(kw_lane, k_w_idx);
      uint kw16 = k_hi ? (kw_full >> 16) : (kw_full & 0xFFFFu);

      float partial_qk = 0.0f;
      if (active) {
        float2 c0 = tg_p16[kw16 & 0xFu];
        float2 c1 = tg_p16[(kw16 >> 4) & 0xFu];
        float2 c2 = tg_p16[(kw16 >> 8) & 0xFu];
        float2 c3 = tg_p16[(kw16 >> 12) & 0xFu];
        partial_qk = fma(q0, c0.x, q1 * c0.y);
        partial_qk = fma(q2, c1.x, fma(q3, c1.y, partial_qk));
        partial_qk = fma(q4, c2.x, fma(q5, c2.y, partial_qk));
        partial_qk = fma(q6, c3.x, fma(q7, c3.y, partial_qk));
      }
      float qk = simd_sum(partial_qk) * k_sc;
      if (softcapping != 1.0f) {
        qk = tanh(qk / softcapping) * softcapping;
      }
      if (use_alibi && alibi_slope != 0.0f) {
        qk += alibi_slope * float(t - context_len + 1);
      }

      float new_m = max(w_m, qk);
      float alpha = (w_m > -1e30f) ? exp(w_m - new_m) : 0.0f;
      float p_wt = exp(qk - new_m);
      w_l = w_l * alpha + p_wt;

      // Single coalesced load of ALL V words + trailing f32 scale.
      uint vw_lane = (int(simd_lid) < v_wpt) ? v_words[simd_lid] : 0u;
      float psc = p_wt * as_type<float>(simd_shuffle(vw_lane, ushort(v_wpt - 1)));
      uint vw0 = simd_shuffle(vw_lane, v_w0_idx);
      uint vw1 = simd_shuffle(vw_lane, v_w1_idx);
      uint bits28 = (v_sh == 0u) ? vw0 : ((vw0 >> v_sh) | (vw1 << v_rsh));

      if (active) {
        float2 c0 = tg_p128[bits28 & 0x7Fu];
        float2 c1 = tg_p128[(bits28 >> 7) & 0x7Fu];
        float2 c2 = tg_p128[(bits28 >> 14) & 0x7Fu];
        float2 c3 = tg_p128[(bits28 >> 21) & 0x7Fu];
        a0 = fma(c0.x, psc, a0 * alpha);
        a1 = fma(c0.y, psc, a1 * alpha);
        a2 = fma(c1.x, psc, a2 * alpha);
        a3 = fma(c1.y, psc, a3 * alpha);
        a4 = fma(c2.x, psc, a4 * alpha);
        a5 = fma(c2.y, psc, a5 * alpha);
        a6 = fma(c3.x, psc, a6 * alpha);
        a7 = fma(c3.y, psc, a7 * alpha);
      }
      w_m = new_m;
    }

    if (simd_lid == 0u) {
      tg_m[simd_tid] = w_m;
      tg_l[simd_tid] = w_l;
    }
    if (active) {
      int out_b = int(simd_tid) * head_size + base_d;
      tg_acc[out_b + 0] = a0;
      tg_acc[out_b + 1] = a1;
      tg_acc[out_b + 2] = a2;
      tg_acc[out_b + 3] = a3;
      tg_acc[out_b + 4] = a4;
      tg_acc[out_b + 5] = a5;
      tg_acc[out_b + 6] = a6;
      tg_acc[out_b + 7] = a7;
    }
  } else {
    // General fallback path for head_size > 256 (e.g. d=512).
    float w_m = -FLT_MAX;
    float w_l = 0.0f;
    float w_acc[KVQ_MAX_ELEMS_PER_LANE];
    for (int e = 0; e < KVQ_MAX_ELEMS_PER_LANE; e++) {
      w_acc[e] = 0.0f;
    }

    for (int t = start_t + int(simd_tid); t < end_t; t += KVQ_PA_WARPS) {
      int64_t phys_blk = int64_t(block_table[t / block_size]);
      int slot = t % block_size;
      int64_t slot_base = (phys_blk * num_kv_heads + kv_head_idx) * block_size + slot;
      const device uint *k_words = k_cache + slot_base * k_wpt;
      const device uint *v_words = v_cache + slot_base * v_wpt;

      float partial_qk = 0.0f;
      if (MODE == 0) {
        for (int d = int(simd_lid); d < head_size; d += 32) {
          int g = d / KVQ_Q4_GROUP_SIZE;
          float sc = unpack_q4_group_scale(k_words, code_words_q4, g);
          uint code = (k_words[d >> 3] >> ((d & 7) * 4)) & 0xFu;
          partial_qk += q_rot[d] * (LM4_CENTROIDS[code] * sc);
        }
      } else {
        float k_sc = as_type<float>(k_words[k_wpt - 1]);
        for (int p = int(simd_lid); p < num_pairs; p += 32) {
          uint code = (k_words[p >> 3] >> ((p & 7) * 4)) & 0xFu;
          float2 c = POLAR16_LUT[code];
          partial_qk += (q_rot[p * 2] * c.x + q_rot[p * 2 + 1] * c.y) * k_sc;
        }
      }
      float qk = simd_sum(partial_qk);
      if (softcapping != 1.0f) {
        qk = tanh(qk / softcapping) * softcapping;
      }
      if (use_alibi && alibi_slope != 0.0f) {
        qk += alibi_slope * float(t - context_len + 1);
      }

      float new_m = max(w_m, qk);
      float alpha = (w_m > -1e30f) ? exp(w_m - new_m) : 0.0f;
      float p_wt = exp(qk - new_m);
      w_l = w_l * alpha + p_wt;

      if (MODE == 0) {
        int e = 0;
        for (int d = int(simd_lid); d < head_size; d += 32, e++) {
          int g = d / KVQ_Q4_GROUP_SIZE;
          float sc = unpack_q4_group_scale(v_words, code_words_q4, g);
          uint code = (v_words[d >> 3] >> ((d & 7) * 4)) & 0xFu;
          w_acc[e] = w_acc[e] * alpha + p_wt * (LM4_CENTROIDS[code] * sc);
        }
      } else {
        float v_sc = as_type<float>(v_words[v_wpt - 1]);
        int e = 0;
        for (int p = int(simd_lid); p < num_pairs; p += 32, e += 2) {
          uint code = unpack_polar128_code(v_words, p);
          float2 c = POLAR128_LUT[code];
          w_acc[e] = w_acc[e] * alpha + p_wt * (c.x * v_sc);
          w_acc[e + 1] = w_acc[e + 1] * alpha + p_wt * (c.y * v_sc);
        }
      }
      w_m = new_m;
    }

    if (simd_lid == 0u) {
      tg_m[simd_tid] = w_m;
      tg_l[simd_tid] = w_l;
    }
    if (MODE == 0) {
      int e = 0;
      for (int d = int(simd_lid); d < head_size; d += 32, e++) {
        tg_acc[simd_tid * head_size + d] = w_acc[e];
      }
    } else {
      int e = 0;
      for (int p = int(simd_lid); p < num_pairs; p += 32, e += 2) {
        tg_acc[simd_tid * head_size + p * 2] = w_acc[e];
        tg_acc[simd_tid * head_size + p * 2 + 1] = w_acc[e + 1];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float global_m = -FLT_MAX;
  for (int w = 0; w < KVQ_PA_WARPS; w++) {
    global_m = max(global_m, tg_m[w]);
  }
  if (!use_partitioning && use_sinks) {
    global_m = max(global_m, sinks[head_idx]);
  }

  float scale_w[KVQ_PA_WARPS];
  float total_l = 0.0f;
  for (int w = 0; w < KVQ_PA_WARPS; w++) {
    float sw = (tg_l[w] > 0.0f && tg_m[w] > -1e30f) ? exp(tg_m[w] - global_m) : 0.0f;
    scale_w[w] = sw;
    total_l += tg_l[w] * sw;
  }
  if (!use_partitioning && use_sinks) {
    total_l += exp(sinks[head_idx] - global_m);
  }
  float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;

  // Reuse q_rot as merged output buffer
  for (int d = int(tid); d < head_size; d += KVQ_PA_THREADS) {
    float sum = 0.0f;
    for (int w = 0; w < KVQ_PA_WARPS; w++) {
      sum += tg_acc[w * head_size + d] * scale_w[w];
    }
    q_rot[d] = sum * inv_l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (use_partitioning) {
    int64_t stat_idx = (int64_t(seq_idx) * num_heads + head_idx) * max_num_partitions + part_idx;
    if (tid == 0u) {
      max_logits[stat_idx] = global_m;
      exp_sums[stat_idx] = total_l;
    }
    device float *tmp_dst = tmp_out + stat_idx * head_size;
    for (int d = int(tid); d < head_size; d += KVQ_PA_THREADS) {
      tmp_dst[d] = q_rot[d];
    }
  } else {
    tg_rht_inverse(q_rot, head_size, tid, KVQ_PA_THREADS);
    device T *out_ptr = out + (int64_t(seq_idx) * num_heads + head_idx) * head_size;
    for (int d = int(tid); d < head_size; d += KVQ_PA_THREADS) {
      out_ptr[d] = T(q_rot[d]);
    }
  }
}

// ---------------------------------------------------------------------------
// 5. v2 partition reduce kernel (merges rotated partials + inverse RHT ONCE)
// ---------------------------------------------------------------------------
template <typename T>
[[kernel]] void paged_attention_packed_reduce(
    device T *__restrict__ out [[buffer(0)]],
    const device float *__restrict__ exp_sums [[buffer(1)]],
    const device float *__restrict__ max_logits [[buffer(2)]],
    const device float *__restrict__ tmp_out [[buffer(3)]],
    const device uint *__restrict__ context_lens [[buffer(4)]],
    const device float *__restrict__ sinks [[buffer(5), function_constant(use_sinks)]],
    const constant int &max_num_partitions [[buffer(6)]],
    const constant int &partition_size [[buffer(7)]],
    const constant int &head_size [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 nt3 [[threads_per_threadgroup]]) {
  uint tid = tid3.x;
  uint nt = nt3.x;
  int head_idx = int(gid.x);
  int seq_idx = int(gid.y);
  int num_heads = int(grid_dim.x);

  int context_len = int(context_lens[seq_idx]);
  int num_parts = (context_len + partition_size - 1) / partition_size;
  if (num_parts > max_num_partitions) {
    num_parts = max_num_partitions;
  }

  int64_t stat_base = (int64_t(seq_idx) * num_heads + head_idx) * max_num_partitions;
  float global_m = -FLT_MAX;
  for (int p = 0; p < num_parts; p++) {
    global_m = max(global_m, max_logits[stat_base + p]);
  }
  if (use_sinks) {
    global_m = max(global_m, sinks[head_idx]);
  }

  float total_l = 0.0f;
  for (int p = 0; p < num_parts; p++) {
    float es = exp_sums[stat_base + p];
    if (es > 0.0f) {
      total_l += es * exp(max_logits[stat_base + p] - global_m);
    }
  }
  if (use_sinks) {
    total_l += exp(sinks[head_idx] - global_m);
  }
  float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;

  threadgroup float buf[KVQ_MAX_HEAD_DIM];
  for (int d = int(tid); d < head_size; d += int(nt)) {
    float acc = 0.0f;
    for (int p = 0; p < num_parts; p++) {
      float es = exp_sums[stat_base + p];
      if (es > 0.0f) {
        float wt = es * exp(max_logits[stat_base + p] - global_m) * inv_l;
        acc += tmp_out[(stat_base + p) * head_size + d] * wt;
      }
    }
    buf[d] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tg_rht_inverse(buf, head_size, tid, nt);
  device T *out_ptr = out + (int64_t(seq_idx) * num_heads + head_idx) * head_size;
  for (int d = int(tid); d < head_size; d += int(nt)) {
    out_ptr[d] = T(buf[d]);
  }
}

} // namespace kvq

#define INSTANTIATE_RESHAPE_Q4(TY)                                             \
  template [[host_name("reshape_and_cache_q4_" #TY)]] [[kernel]] void          \
  kvq::reshape_and_cache_q4<TY>(                                               \
      const device TY *__restrict__ key [[buffer(0)]],                         \
      const device TY *__restrict__ value [[buffer(1)]],                       \
      device uint *__restrict__ key_cache [[buffer(2)]],                       \
      device uint *__restrict__ value_cache [[buffer(3)]],                     \
      const device int64_t *__restrict__ slot_mapping [[buffer(4)]],           \
      const constant int &key_stride [[buffer(5)]],                            \
      const constant int &value_stride [[buffer(6)]],                          \
      const constant int &num_heads [[buffer(7)]],                             \
      const constant int &head_size [[buffer(8)]],                             \
      const constant int &block_size [[buffer(9)]],                            \
      const constant int &wpt [[buffer(10)]],                                  \
      uint3 gid [[threadgroup_position_in_grid]],                              \
      uint3 tid3 [[thread_position_in_threadgroup]],                           \
      uint3 nt3 [[threads_per_threadgroup]],                                   \
      uint simd_tid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]],                             \
      uint num_warps [[simdgroups_per_threadgroup]]);

#define INSTANTIATE_RESHAPE_Q3(TY)                                             \
  template [[host_name("reshape_and_cache_q3_" #TY)]] [[kernel]] void          \
  kvq::reshape_and_cache_q3<TY>(                                               \
      const device TY *__restrict__ key [[buffer(0)]],                         \
      const device TY *__restrict__ value [[buffer(1)]],                       \
      device uint *__restrict__ key_cache [[buffer(2)]],                       \
      device uint *__restrict__ value_cache [[buffer(3)]],                     \
      const device int64_t *__restrict__ slot_mapping [[buffer(4)]],           \
      const constant int &key_stride [[buffer(5)]],                            \
      const constant int &value_stride [[buffer(6)]],                          \
      const constant int &num_heads [[buffer(7)]],                             \
      const constant int &head_size [[buffer(8)]],                             \
      const constant int &block_size [[buffer(9)]],                            \
      const constant int &k_wpt [[buffer(10)]],                                \
      const constant int &v_wpt [[buffer(11)]],                                \
      uint3 gid [[threadgroup_position_in_grid]],                              \
      uint3 tid3 [[thread_position_in_threadgroup]],                           \
      uint3 nt3 [[threads_per_threadgroup]],                                   \
      uint simd_tid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]],                             \
      uint num_warps [[simdgroups_per_threadgroup]]);

#define INSTANTIATE_GATHER_Q4(TY)                                              \
  template [[host_name("gather_kv_cache_q4_" #TY)]] [[kernel]] void            \
  kvq::gather_kv_cache_q4<TY>(                                                 \
      const device uint *__restrict__ key_cache [[buffer(0)]],                 \
      const device uint *__restrict__ value_cache [[buffer(1)]],               \
      device TY *__restrict__ k_out [[buffer(2)]],                             \
      device TY *__restrict__ v_out [[buffer(3)]],                             \
      const device int *__restrict__ block_table [[buffer(4)]],                \
      const device int *__restrict__ cu_seq_lens [[buffer(5)]],                \
      const constant int &num_tokens [[buffer(6)]],                            \
      const constant int &num_seqs [[buffer(7)]],                              \
      const constant int &block_size [[buffer(8)]],                            \
      const constant int &block_table_stride [[buffer(9)]],                    \
      const constant int &num_kv_heads [[buffer(10)]],                         \
      const constant int &head_size [[buffer(11)]],                            \
      const constant int &wpt [[buffer(12)]],                                  \
      uint3 gid [[threadgroup_position_in_grid]],                              \
      uint3 tid3 [[thread_position_in_threadgroup]],                           \
      uint3 nt3 [[threads_per_threadgroup]]);

#define INSTANTIATE_GATHER_Q3(TY)                                              \
  template [[host_name("gather_kv_cache_q3_" #TY)]] [[kernel]] void            \
  kvq::gather_kv_cache_q3<TY>(                                                 \
      const device uint *__restrict__ key_cache [[buffer(0)]],                 \
      const device uint *__restrict__ value_cache [[buffer(1)]],               \
      device TY *__restrict__ k_out [[buffer(2)]],                             \
      device TY *__restrict__ v_out [[buffer(3)]],                             \
      const device int *__restrict__ block_table [[buffer(4)]],                \
      const device int *__restrict__ cu_seq_lens [[buffer(5)]],                \
      const constant int &num_tokens [[buffer(6)]],                            \
      const constant int &num_seqs [[buffer(7)]],                              \
      const constant int &block_size [[buffer(8)]],                            \
      const constant int &block_table_stride [[buffer(9)]],                    \
      const constant int &num_kv_heads [[buffer(10)]],                         \
      const constant int &head_size [[buffer(11)]],                            \
      const constant int &k_wpt [[buffer(12)]],                                \
      const constant int &v_wpt [[buffer(13)]],                                \
      uint3 gid [[threadgroup_position_in_grid]],                              \
      uint3 tid3 [[thread_position_in_threadgroup]],                           \
      uint3 nt3 [[threads_per_threadgroup]]);

#define INSTANTIATE_PA_PACKED(TY, NAME, MODE)                                  \
  template [[host_name("paged_attention_" #NAME "_" #TY)]] [[kernel]] void     \
  kvq::paged_attention_packed<TY, MODE>(                                       \
      device float *exp_sums [[buffer(0), function_constant(use_partitioning)]],\
      device float *max_logits [[buffer(1), function_constant(use_partitioning)]],\
      device float *tmp_out [[buffer(2), function_constant(use_partitioning)]],\
      device TY *out [[buffer(3)]],                                            \
      const device TY *__restrict__ q [[buffer(4)]],                           \
      const device uint *__restrict__ k_cache [[buffer(5)]],                   \
      const device uint *__restrict__ v_cache [[buffer(6)]],                   \
      const device uint *__restrict__ block_tables [[buffer(7)]],              \
      const device uint *__restrict__ context_lens [[buffer(8)]],              \
      const device float *__restrict__ alibi_slopes [[buffer(9), function_constant(use_alibi)]],\
      const device float *__restrict__ sinks [[buffer(10), function_constant(use_sinks)]],\
      const constant int &num_kv_heads [[buffer(11)]],                         \
      const constant float &scale [[buffer(12)]],                              \
      const constant float &softcapping [[buffer(13)]],                        \
      const constant int &block_size [[buffer(14)]],                           \
      const constant int &head_size [[buffer(15)]],                            \
      const constant int &max_num_blocks_per_seq [[buffer(16)]],               \
      const constant int &q_stride [[buffer(17)]],                             \
      const constant int &k_wpt [[buffer(18)]],                                \
      const constant int &v_wpt [[buffer(19)]],                                \
      const constant int &partition_size [[buffer(20)]],                       \
      uint3 gid [[threadgroup_position_in_grid]],                              \
      uint3 grid_dim [[threadgroups_per_grid]],                                \
      uint3 tid3 [[thread_position_in_threadgroup]],                           \
      uint simd_tid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);

#define INSTANTIATE_PA_REDUCE(TY)                                              \
  template [[host_name("paged_attention_packed_reduce_" #TY)]] [[kernel]] void \
  kvq::paged_attention_packed_reduce<TY>(                                      \
      device TY *__restrict__ out [[buffer(0)]],                               \
      const device float *__restrict__ exp_sums [[buffer(1)]],                 \
      const device float *__restrict__ max_logits [[buffer(2)]],               \
      const device float *__restrict__ tmp_out [[buffer(3)]],                  \
      const device uint *__restrict__ context_lens [[buffer(4)]],              \
      const device float *__restrict__ sinks [[buffer(5), function_constant(use_sinks)]],\
      const constant int &max_num_partitions [[buffer(6)]],                    \
      const constant int &partition_size [[buffer(7)]],                        \
      const constant int &head_size [[buffer(8)]],                             \
      uint3 gid [[threadgroup_position_in_grid]],                              \
      uint3 grid_dim [[threadgroups_per_grid]],                                \
      uint3 tid3 [[thread_position_in_threadgroup]],                           \
      uint3 nt3 [[threads_per_threadgroup]]);

INSTANTIATE_RESHAPE_Q4(float);
INSTANTIATE_RESHAPE_Q4(bfloat16_t);
INSTANTIATE_RESHAPE_Q4(half);

INSTANTIATE_RESHAPE_Q3(float);
INSTANTIATE_RESHAPE_Q3(bfloat16_t);
INSTANTIATE_RESHAPE_Q3(half);

INSTANTIATE_GATHER_Q4(float);
INSTANTIATE_GATHER_Q4(bfloat16_t);
INSTANTIATE_GATHER_Q4(half);

INSTANTIATE_GATHER_Q3(float);
INSTANTIATE_GATHER_Q3(bfloat16_t);
INSTANTIATE_GATHER_Q3(half);

INSTANTIATE_PA_PACKED(float, q4, 0);
INSTANTIATE_PA_PACKED(bfloat16_t, q4, 0);
INSTANTIATE_PA_PACKED(half, q4, 0);

INSTANTIATE_PA_PACKED(float, q3, 1);
INSTANTIATE_PA_PACKED(bfloat16_t, q3, 1);
INSTANTIATE_PA_PACKED(half, q3, 1);

INSTANTIATE_PA_REDUCE(float);
INSTANTIATE_PA_REDUCE(bfloat16_t);
INSTANTIATE_PA_REDUCE(half);
