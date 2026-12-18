// Native ROCm / HIP kernels for 4-bit (Q4 RHT + Group-64 Lloyd-Max) and
// 3-bit Polar/TurboQuant (Q3 Polar-16 K / Polar-128 V) Paged KV Cache.
//
// Targets RDNA3 / RDNA3.5 (gfx1151, wave32) with device-side `context_lens` so
// decode hipGraph capture works with zero host synchronization.

#include "hip/hip_bf16.h"
#include "hip/hip_fp16.h"
#include "hip/hip_runtime.h"
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace hanzo_rocm_kvq {

static constexpr int MAX_HEAD_DIM = 512;
static constexpr int Q4_GROUP_SIZE = 64;
static constexpr int WARP_SIZE = 32;
static constexpr int PA_WARPS = 4;
static constexpr int PA_THREADS = 128;
static constexpr int MAX_ELEMS_PER_LANE = 16; // 512 / 32
static constexpr float TAU = 6.28318530717958647692f;

__constant__ float LM4_CENTROIDS[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f,
};

__constant__ float LM4_THRESHOLDS[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.5224f, -0.2582f, 0.0f,
     0.2582f,  0.5224f,  0.79955f, 1.09925f,  1.4371f,   1.8435f,  2.4008f,
};

__constant__ int POLAR16_RING_COUNTS[3] = {1, 6, 9};
__constant__ int POLAR16_RING_BASES[3] = {0, 1, 7};
__constant__ float POLAR16_RING_OFFSETS[3] = {0.0f, 0.0f, 0.3490658503988659f};
__constant__ float POLAR16_RING_THRESH[2] = {0.4759216f, 1.3858287f};

__constant__ float2 POLAR16_LUT[16] = {
    {+0.00000000f, +0.00000000f}, {+0.90900000f, +0.00000000f},
    {+0.45450000f, +0.78721709f}, {-0.45450000f, +0.78721709f},
    {-0.90900000f, +0.00000000f}, {-0.45450000f, -0.78721709f},
    {+0.45450000f, -0.78721709f}, {+1.78823506f, +0.65086433f},
    {+0.95150000f, +1.64804634f}, {-0.33045248f, +1.87408915f},
    {-1.45778258f, +1.22322482f}, {-1.90300000f, +0.00000000f},
    {-1.45778258f, -1.22322482f}, {-0.33045248f, -1.87408915f},
    {+0.95150000f, -1.64804634f}, {+1.78823506f, -0.65086433f},
};

__constant__ int POLAR128_RING_COUNTS[8] = {1, 6, 12, 18, 22, 24, 24, 21};
__constant__ int POLAR128_RING_BASES[8] = {0, 1, 7, 19, 37, 59, 83, 107};
__constant__ float POLAR128_RING_OFFSETS[8] = {
    0.0f, 0.0f, 0.2617993877991494f, 0.0f,
    0.1427996660722633f, 0.0f, 0.1308996938995747f, 0.0f,
};
__constant__ float POLAR128_RING_THRESH[7] = {
    0.1769654f, 0.4781048f, 0.8184796f, 1.1811181f,
    1.5766556f, 2.0350000f, 2.6334536f,
};

__constant__ float2 POLAR128_LUT[128] = {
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

template <typename T> __device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f32<__hip_bfloat16>(__hip_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T> __device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __hip_bfloat16 from_f32<__hip_bfloat16>(float v) {
  return __float2bfloat16(v);
}

__device__ __forceinline__ int rht_block_size(int d) {
  int lsb = d & (-d);
  return lsb > 256 ? 256 : (lsb <= 0 ? 1 : lsb);
}

__device__ __forceinline__ float rht_sign(int i) {
  uint32_t h = static_cast<uint32_t>(i) * 0x9E3779B1u + 0x85EBCA6Bu;
  return ((h >> 31) != 0u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= 1; mask >>= 1) {
    v += __shfl_xor(v, mask, WARP_SIZE);
  }
  return v;
}

__device__ __forceinline__ float block_sum(float v, float *red) {
  int lane = threadIdx.x & (WARP_SIZE - 1);
  int warp = threadIdx.x / WARP_SIZE;
  int nwarps = blockDim.x / WARP_SIZE;
  v = warp_sum(v);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float tot = (lane < nwarps) ? red[lane] : 0.0f;
  tot = warp_sum(tot);
  if (threadIdx.x == 0) red[0] = tot;
  __syncthreads();
  return red[0];
}

__device__ __forceinline__ void block_fwht(float *buf, int head_size) {
  int blk = rht_block_size(head_size);
  int half_d = head_size >> 1;
  for (int shift = 0; (1 << shift) < blk; shift++) {
    int h = 1 << shift;
    int mask = h - 1;
    for (int p = threadIdx.x; p < half_d; p += blockDim.x) {
      int lo = p & mask;
      int hi = p >> shift;
      int idx0 = (hi << (shift + 1)) + lo;
      int idx1 = idx0 + h;
      float a = buf[idx0];
      float b = buf[idx1];
      buf[idx0] = a + b;
      buf[idx1] = a - b;
    }
    __syncthreads();
  }
  float inv = rsqrtf(static_cast<float>(blk));
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) buf[d] *= inv;
  __syncthreads();
}

__device__ __forceinline__ void block_rht_forward(float *buf, int head_size) {
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) buf[d] *= rht_sign(d);
  __syncthreads();
  block_fwht(buf, head_size);
}

__device__ __forceinline__ void block_rht_inverse(float *buf, int head_size) {
  block_fwht(buf, head_size);
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) buf[d] *= rht_sign(d);
  __syncthreads();
}

__device__ __forceinline__ uint32_t nearest_lm4_code(float xn) {
  int lo = 0, hi = 15;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (xn > LM4_THRESHOLDS[mid]) lo = mid + 1;
    else hi = mid;
  }
  return static_cast<uint32_t>(lo);
}

__device__ __forceinline__ uint32_t encode_polar16_pair(float x, float y) {
  float r = hypotf(x, y);
  int ri = (r < POLAR16_RING_THRESH[0]) ? 0 : ((r < POLAR16_RING_THRESH[1]) ? 1 : 2);
  int n = POLAR16_RING_COUNTS[ri];
  if (n == 1) return static_cast<uint32_t>(POLAR16_RING_BASES[ri]);
  float th = atan2f(y, x);
  if (th < 0.0f) th += TAU;
  float t = (th - POLAR16_RING_OFFSETS[ri]) * (static_cast<float>(n) / TAU);
  int ai = static_cast<int>(floorf(t + 0.5f));
  ai = ((ai % n) + n) % n;
  return static_cast<uint32_t>(POLAR16_RING_BASES[ri] + ai);
}

__device__ __forceinline__ uint32_t encode_polar128_pair(float x, float y) {
  float r = hypotf(x, y);
  int ri = 0;
  while (ri < 7 && r >= POLAR128_RING_THRESH[ri]) ri++;
  int n = POLAR128_RING_COUNTS[ri];
  if (n == 1) return static_cast<uint32_t>(POLAR128_RING_BASES[ri]);
  float th = atan2f(y, x);
  if (th < 0.0f) th += TAU;
  float t = (th - POLAR128_RING_OFFSETS[ri]) * (static_cast<float>(n) / TAU);
  int ai = static_cast<int>(floorf(t + 0.5f));
  ai = ((ai % n) + n) % n;
  return static_cast<uint32_t>(POLAR128_RING_BASES[ri] + ai);
}

__device__ __forceinline__ float unpack_q4_group_scale(const uint32_t *words, int code_words, int g) {
  uint32_t sw = words[code_words + (g >> 1)];
  uint16_t bits = ((g & 1) == 0) ? static_cast<uint16_t>(sw & 0xFFFFu)
                                 : static_cast<uint16_t>((sw >> 16) & 0xFFFFu);
  return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t unpack_polar128_code(const uint32_t *words, int pair_idx) {
  int bit = pair_idx * 7;
  int w = bit >> 5;
  int sh = bit & 31;
  if (sh <= 25) return (words[w] >> sh) & 0x7Fu;
  return ((words[w] >> sh) | (words[w + 1] << (32 - sh))) & 0x7Fu;
}

template <typename KV_T>
__device__ void quantize_store_q4(
    const KV_T *src, uint32_t *dst, int head_size, int wpt, bool is_key,
    float *buf, uint32_t *codes, uint16_t *scales, float *red) {
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) buf[d] = to_f32(src[d]);
  __syncthreads();
  block_rht_forward(buf, head_size);

  int code_words = head_size >> 3;
  int num_groups = (head_size + Q4_GROUP_SIZE - 1) / Q4_GROUP_SIZE;
  int scale_words = (num_groups + 1) >> 1;

  for (int g = 0; g < num_groups; g++) {
    int start = g * Q4_GROUP_SIZE;
    int end = min(start + Q4_GROUP_SIZE, head_size);
    int len = end - start;
    float lsq = 0.0f;
    for (int d = start + threadIdx.x; d < end; d += blockDim.x) lsq += buf[d] * buf[d];
    float sum_sq = block_sum(lsq, red);
    float rms = sqrtf(sum_sq / static_cast<float>(len));
    if (rms <= 1e-12f) {
      for (int d = start + threadIdx.x; d < end; d += blockDim.x) codes[d] = 0u;
      if (threadIdx.x == 0) scales[g] = __half_as_ushort(__float2half(0.0f));
      __syncthreads();
      continue;
    }
    float inv_rms = 1.0f / rms;
    float lxc = 0.0f, lcc = 0.0f;
    for (int d = start + threadIdx.x; d < end; d += blockDim.x) {
      float v = buf[d];
      uint32_t code = nearest_lm4_code(v * inv_rms);
      codes[d] = code;
      float c = LM4_CENTROIDS[code];
      lxc += v * c;
      lcc += c * c;
    }
    float dot_xc = block_sum(lxc, red);
    float dot_cc = block_sum(lcc, red);
    if (threadIdx.x == 0) {
      float sc = 0.0f;
      if (dot_cc > 1e-12f) {
        sc = is_key ? (rms / sqrtf(dot_cc / static_cast<float>(len))) : (dot_xc / dot_cc);
      }
      sc = fminf(65504.0f, fmaxf(-65504.0f, sc));
      scales[g] = __half_as_ushort(__float2half(sc));
    }
    __syncthreads();
  }

  for (int w = threadIdx.x; w < code_words; w += blockDim.x) {
    int base = w << 3;
    uint32_t word = 0u;
    for (int l = 0; l < 8; l++) word |= (codes[base + l] & 0xFu) << (l * 4);
    dst[w] = word;
  }
  for (int sw = threadIdx.x; sw < scale_words; sw += blockDim.x) {
    uint32_t lo = static_cast<uint32_t>(scales[sw * 2]);
    uint32_t hi = (sw * 2 + 1 < num_groups) ? static_cast<uint32_t>(scales[sw * 2 + 1]) : 0u;
    dst[code_words + sw] = lo | (hi << 16);
  }
  for (int w = code_words + scale_words + threadIdx.x; w < wpt; w += blockDim.x) dst[w] = 0u;
  __syncthreads();
}

template <typename KV_T>
__global__ void reshape_and_cache_q4_kernel(
    const KV_T *__restrict__ key, const KV_T *__restrict__ value,
    uint32_t *__restrict__ key_cache, uint32_t *__restrict__ value_cache,
    const int64_t *__restrict__ slot_mapping, int key_stride, int value_stride,
    int num_heads, int head_size, int block_size, int wpt) {
  int64_t token_idx = blockIdx.x;
  int head_idx = blockIdx.y;
  int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) return;
  int64_t blk = slot_idx / block_size;
  int64_t off = slot_idx % block_size;
  int64_t dst_off = ((blk * num_heads + head_idx) * block_size + off) * wpt;

  __shared__ float buf[MAX_HEAD_DIM];
  __shared__ uint32_t codes[MAX_HEAD_DIM];
  __shared__ uint16_t scales[16];
  __shared__ float red[16];

  quantize_store_q4(key + token_idx * key_stride + head_idx * head_size,
                    key_cache + dst_off, head_size, wpt, true, buf, codes, scales, red);
  quantize_store_q4(value + token_idx * value_stride + head_idx * head_size,
                    value_cache + dst_off, head_size, wpt, false, buf, codes, scales, red);
}

template <typename KV_T>
__global__ void reshape_and_cache_q3_kernel(
    const KV_T *__restrict__ key, const KV_T *__restrict__ value,
    uint32_t *__restrict__ key_cache, uint32_t *__restrict__ value_cache,
    const int64_t *__restrict__ slot_mapping, int key_stride, int value_stride,
    int num_heads, int head_size, int block_size, int k_wpt, int v_wpt) {
  int64_t token_idx = blockIdx.x;
  int head_idx = blockIdx.y;
  int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) return;
  int64_t blk = slot_idx / block_size;
  int64_t off = slot_idx % block_size;
  int64_t slot_base = (blk * num_heads + head_idx) * block_size + off;
  uint32_t *k_dst = key_cache + slot_base * k_wpt;
  uint32_t *v_dst = value_cache + slot_base * v_wpt;

  __shared__ float buf[MAX_HEAD_DIM];
  __shared__ uint32_t codes[MAX_HEAD_DIM / 2];
  __shared__ float red[16];
  int num_pairs = head_size >> 1;

  {
    const KV_T *k_src = key + token_idx * key_stride + head_idx * head_size;
    for (int d = threadIdx.x; d < head_size; d += blockDim.x) buf[d] = to_f32(k_src[d]);
    __syncthreads();
    block_rht_forward(buf, head_size);
    float lsq = 0.0f;
    for (int d = threadIdx.x; d < head_size; d += blockDim.x) lsq += buf[d] * buf[d];
    float sum_sq = block_sum(lsq, red);
    float rms = sqrtf(sum_sq / static_cast<float>(head_size));
    int k_code_words = head_size >> 4;
    if (rms <= 1e-12f) {
      for (int w = threadIdx.x; w < k_wpt; w += blockDim.x) k_dst[w] = 0u;
    } else {
      float inv_rms = 1.0f / rms;
      float lxc = 0.0f;
      for (int p = threadIdx.x; p < num_pairs; p += blockDim.x) {
        float x0 = buf[p * 2], x1 = buf[p * 2 + 1];
        uint32_t code = encode_polar16_pair(x0 * inv_rms, x1 * inv_rms);
        codes[p] = code;
        float2 c = POLAR16_LUT[code];
        lxc += x0 * c.x + x1 * c.y;
      }
      float dot_xc = block_sum(lxc, red);
      float sc = (dot_xc > 1e-12f) ? (sum_sq / dot_xc) : rms;
      for (int w = threadIdx.x; w < k_code_words; w += blockDim.x) {
        int base = w << 3;
        uint32_t word = 0u;
        for (int l = 0; l < 8; l++) word |= (codes[base + l] & 0xFu) << (l * 4);
        k_dst[w] = word;
      }
      if (threadIdx.x == 0) k_dst[k_code_words] = __float_as_uint(sc);
    }
    __syncthreads();
  }

  {
    const KV_T *v_src = value + token_idx * value_stride + head_idx * head_size;
    for (int d = threadIdx.x; d < head_size; d += blockDim.x) buf[d] = to_f32(v_src[d]);
    __syncthreads();
    block_rht_forward(buf, head_size);
    float lsq = 0.0f;
    for (int d = threadIdx.x; d < head_size; d += blockDim.x) lsq += buf[d] * buf[d];
    float sum_sq = block_sum(lsq, red);
    float rms = sqrtf(sum_sq / static_cast<float>(head_size));
    int v_code_words = v_wpt - 1;
    if (rms <= 1e-12f) {
      for (int w = threadIdx.x; w < v_wpt; w += blockDim.x) v_dst[w] = 0u;
    } else {
      float inv_rms = 1.0f / rms;
      float lxc = 0.0f, lcc = 0.0f;
      for (int p = threadIdx.x; p < num_pairs; p += blockDim.x) {
        float x0 = buf[p * 2], x1 = buf[p * 2 + 1];
        uint32_t code = encode_polar128_pair(x0 * inv_rms, x1 * inv_rms);
        codes[p] = code;
        float2 c = POLAR128_LUT[code];
        lxc += x0 * c.x + x1 * c.y;
        lcc += c.x * c.x + c.y * c.y;
      }
      float dot_xc = block_sum(lxc, red);
      float dot_cc = block_sum(lcc, red);
      float sc = (dot_cc > 1e-12f) ? (dot_xc / dot_cc) : 0.0f;
      for (int w = threadIdx.x; w < v_code_words; w += blockDim.x) {
        int b0 = w * 32, b1 = b0 + 31;
        int p_start = b0 / 7;
        int p_end = min(num_pairs - 1, b1 / 7);
        uint32_t word = 0u;
        for (int p = p_start; p <= p_end; p++) {
          int rel = p * 7 - b0;
          uint32_t c = codes[p] & 0x7Fu;
          word |= (rel >= 0) ? (c << rel) : (c >> (-rel));
        }
        v_dst[w] = word;
      }
      if (threadIdx.x == 0) v_dst[v_code_words] = __float_as_uint(sc);
    }
  }
}

__device__ __forceinline__ int find_batch_id(const int32_t *cu, int num_seqs, int token_id) {
  int lo = 0, hi = num_seqs;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (cu[mid] <= token_id) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

template <typename OUT_T, int MODE>
__global__ void gather_kv_cache_packed_kernel(
    const uint32_t *__restrict__ key_cache, const uint32_t *__restrict__ value_cache,
    OUT_T *__restrict__ k_out, OUT_T *__restrict__ v_out,
    const int32_t *__restrict__ block_table, const int32_t *__restrict__ cu_seq_lens,
    int num_tokens, int num_seqs, int block_size, int block_table_stride,
    int num_kv_heads, int head_size, int k_wpt, int v_wpt) {
  int token_id = blockIdx.x;
  int head_idx = blockIdx.y;
  if (token_id >= num_tokens) return;
  int batch_id = find_batch_id(cu_seq_lens, num_seqs, token_id);
  int batch_off = token_id - cu_seq_lens[batch_id];
  int blk = block_table[batch_id * block_table_stride + batch_off / block_size];
  int slot = batch_off % block_size;
  int64_t slot_base = (static_cast<int64_t>(blk) * num_kv_heads + head_idx) * block_size + slot;
  int64_t dst_off = (static_cast<int64_t>(token_id) * num_kv_heads + head_idx) * head_size;
  int code_words_q4 = head_size >> 3;
  int num_pairs = head_size >> 1;

  __shared__ float buf[MAX_HEAD_DIM];
  const uint32_t *k_words = key_cache + slot_base * k_wpt;
  if constexpr (MODE == 0) {
    for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
      float sc = unpack_q4_group_scale(k_words, code_words_q4, d / Q4_GROUP_SIZE);
      uint32_t code = (k_words[d >> 3] >> ((d & 7) * 4)) & 0xFu;
      buf[d] = LM4_CENTROIDS[code] * sc;
    }
  } else {
    float k_sc = __uint_as_float(k_words[k_wpt - 1]);
    for (int p = threadIdx.x; p < num_pairs; p += blockDim.x) {
      uint32_t code = (k_words[p >> 3] >> ((p & 7) * 4)) & 0xFu;
      float2 c = POLAR16_LUT[code];
      buf[p * 2] = c.x * k_sc;
      buf[p * 2 + 1] = c.y * k_sc;
    }
  }
  __syncthreads();
  block_rht_inverse(buf, head_size);
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) k_out[dst_off + d] = from_f32<OUT_T>(buf[d]);
  __syncthreads();

  const uint32_t *v_words = value_cache + slot_base * v_wpt;
  if constexpr (MODE == 0) {
    for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
      float sc = unpack_q4_group_scale(v_words, code_words_q4, d / Q4_GROUP_SIZE);
      uint32_t code = (v_words[d >> 3] >> ((d & 7) * 4)) & 0xFu;
      buf[d] = LM4_CENTROIDS[code] * sc;
    }
  } else {
    float v_sc = __uint_as_float(v_words[v_wpt - 1]);
    for (int p = threadIdx.x; p < num_pairs; p += blockDim.x) {
      uint32_t code = unpack_polar128_code(v_words, p);
      float2 c = POLAR128_LUT[code];
      buf[p * 2] = c.x * v_sc;
      buf[p * 2 + 1] = c.y * v_sc;
    }
  }
  __syncthreads();
  block_rht_inverse(buf, head_size);
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) v_out[dst_off + d] = from_f32<OUT_T>(buf[d]);
}

template <typename T, int MODE, bool USE_PART>
__global__ void paged_attention_packed_kernel(
    float *__restrict__ exp_sums, float *__restrict__ max_logits, float *__restrict__ tmp_out,
    T *__restrict__ out, const T *__restrict__ q,
    const uint32_t *__restrict__ k_cache, const uint32_t *__restrict__ v_cache,
    const int32_t *__restrict__ block_tables, const int32_t *__restrict__ context_lens,
    const float *__restrict__ alibi_slopes, const float *__restrict__ sinks,
    int num_kv_heads, float scale, float softcapping, int block_size, int head_size,
    int max_num_blocks_per_seq, int q_stride, int k_wpt, int v_wpt, int partition_size) {
  int head_idx = blockIdx.x;
  int seq_idx = blockIdx.y;
  int part_idx = blockIdx.z;
  int num_heads = gridDim.x;
  int max_num_partitions = gridDim.z;
  int lane = threadIdx.x & (WARP_SIZE - 1);
  int warp = threadIdx.x / WARP_SIZE;

  int context_len = context_lens[seq_idx];
  int start_t = USE_PART ? (part_idx * partition_size) : 0;
  int end_t = USE_PART ? min(start_t + partition_size, context_len) : context_len;
  if (USE_PART && start_t >= context_len) {
    if (threadIdx.x == 0) {
      int64_t stat_idx = (static_cast<int64_t>(seq_idx) * num_heads + head_idx) * max_num_partitions + part_idx;
      max_logits[stat_idx] = -FLT_MAX;
      exp_sums[stat_idx] = 0.0f;
    }
    return;
  }

  int kv_head_idx = head_idx / (num_heads / num_kv_heads);
  float alibi_slope = (alibi_slopes != nullptr) ? alibi_slopes[head_idx] : 0.0f;

  __shared__ float q_rot[MAX_HEAD_DIM];
  const T *q_ptr = q + static_cast<int64_t>(seq_idx) * q_stride + head_idx * head_size;
  for (int d = threadIdx.x; d < head_size; d += PA_THREADS) q_rot[d] = to_f32(q_ptr[d]);
  __syncthreads();
  block_rht_forward(q_rot, head_size);
  for (int d = threadIdx.x; d < head_size; d += PA_THREADS) q_rot[d] *= scale;
  __syncthreads();

  const int32_t *block_table = block_tables + static_cast<int64_t>(seq_idx) * max_num_blocks_per_seq;
  int code_words_q4 = head_size >> 3;
  int num_groups_q4 = (head_size + Q4_GROUP_SIZE - 1) / Q4_GROUP_SIZE;
  int scale_words_q4 = (num_groups_q4 + 1) >> 1;
  int num_pairs = head_size >> 1;

  __shared__ float tg_m[PA_WARPS];
  __shared__ float tg_l[PA_WARPS];
  __shared__ float tg_acc[PA_WARPS * MAX_HEAD_DIM];

  if constexpr (MODE == 0) {
    if (head_size <= 256) {
      bool active = lane < code_words_q4;
      int base_d = lane << 3;
      int g = lane >> 3;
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

      for (int t = start_t + warp; t < end_t; t += PA_WARPS) {
        int64_t phys_blk = static_cast<int64_t>(block_table[t / block_size]);
        int slot = t % block_size;
        int64_t slot_base = (phys_blk * num_kv_heads + kv_head_idx) * block_size + slot;
        const uint32_t *k_words = k_cache + slot_base * k_wpt;
        const uint32_t *v_words = v_cache + slot_base * v_wpt;

        uint32_t kw = active ? k_words[lane] : 0u;
        uint32_t ksw_lane = (lane < scale_words_q4) ? k_words[code_words_q4 + lane] : 0u;
        uint32_t ksw = static_cast<uint32_t>(__shfl(static_cast<int>(ksw_lane), g_word, WARP_SIZE));
        float k_sc = __half2float(__ushort_as_half(
            static_cast<uint16_t>(g_hi ? (ksw >> 16) : (ksw & 0xFFFFu))));

        float partial_qk = 0.0f;
        if (active) {
          float dsum = q0 * LM4_CENTROIDS[kw & 0xFu];
          dsum = fmaf(q1, LM4_CENTROIDS[(kw >> 4) & 0xFu], dsum);
          dsum = fmaf(q2, LM4_CENTROIDS[(kw >> 8) & 0xFu], dsum);
          dsum = fmaf(q3, LM4_CENTROIDS[(kw >> 12) & 0xFu], dsum);
          dsum = fmaf(q4, LM4_CENTROIDS[(kw >> 16) & 0xFu], dsum);
          dsum = fmaf(q5, LM4_CENTROIDS[(kw >> 20) & 0xFu], dsum);
          dsum = fmaf(q6, LM4_CENTROIDS[(kw >> 24) & 0xFu], dsum);
          dsum = fmaf(q7, LM4_CENTROIDS[(kw >> 28) & 0xFu], dsum);
          partial_qk = dsum * k_sc;
        }
        float qk = warp_sum(partial_qk);
        if (softcapping != 1.0f) qk = tanhf(qk / softcapping) * softcapping;
        if (alibi_slope != 0.0f) qk += alibi_slope * static_cast<float>(t - context_len + 1);

        float new_m = fmaxf(w_m, qk);
        float alpha = (w_m > -1e30f) ? __expf(w_m - new_m) : 0.0f;
        float p_wt = __expf(qk - new_m);
        w_l = w_l * alpha + p_wt;

        uint32_t vw = active ? v_words[lane] : 0u;
        uint32_t vsw_lane = (lane < scale_words_q4) ? v_words[code_words_q4 + lane] : 0u;
        uint32_t vsw = static_cast<uint32_t>(__shfl(static_cast<int>(vsw_lane), g_word, WARP_SIZE));
        float psc = p_wt * __half2float(__ushort_as_half(
            static_cast<uint16_t>(g_hi ? (vsw >> 16) : (vsw & 0xFFFFu))));

        if (active) {
          a0 = fmaf(LM4_CENTROIDS[vw & 0xFu], psc, a0 * alpha);
          a1 = fmaf(LM4_CENTROIDS[(vw >> 4) & 0xFu], psc, a1 * alpha);
          a2 = fmaf(LM4_CENTROIDS[(vw >> 8) & 0xFu], psc, a2 * alpha);
          a3 = fmaf(LM4_CENTROIDS[(vw >> 12) & 0xFu], psc, a3 * alpha);
          a4 = fmaf(LM4_CENTROIDS[(vw >> 16) & 0xFu], psc, a4 * alpha);
          a5 = fmaf(LM4_CENTROIDS[(vw >> 20) & 0xFu], psc, a5 * alpha);
          a6 = fmaf(LM4_CENTROIDS[(vw >> 24) & 0xFu], psc, a6 * alpha);
          a7 = fmaf(LM4_CENTROIDS[(vw >> 28) & 0xFu], psc, a7 * alpha);
        }
        w_m = new_m;
      }

      if (lane == 0) {
        tg_m[warp] = w_m;
        tg_l[warp] = w_l;
      }
      if (active) {
        int out_b = warp * head_size + base_d;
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
      float w_m = -FLT_MAX;
      float w_l = 0.0f;
      float w_acc[MAX_ELEMS_PER_LANE];
#pragma unroll
      for (int e = 0; e < MAX_ELEMS_PER_LANE; e++) w_acc[e] = 0.0f;

      for (int t = start_t + warp; t < end_t; t += PA_WARPS) {
        int64_t phys_blk = static_cast<int64_t>(block_table[t / block_size]);
        int slot = t % block_size;
        int64_t slot_base = (phys_blk * num_kv_heads + kv_head_idx) * block_size + slot;
        const uint32_t *k_words = k_cache + slot_base * k_wpt;
        const uint32_t *v_words = v_cache + slot_base * v_wpt;

        float partial_qk = 0.0f;
        for (int d = lane; d < head_size; d += WARP_SIZE) {
          float sc = unpack_q4_group_scale(k_words, code_words_q4, d / Q4_GROUP_SIZE);
          uint32_t code = (k_words[d >> 3] >> ((d & 7) * 4)) & 0xFu;
          partial_qk += q_rot[d] * (LM4_CENTROIDS[code] * sc);
        }
        float qk = warp_sum(partial_qk);
        if (softcapping != 1.0f) qk = tanhf(qk / softcapping) * softcapping;
        if (alibi_slope != 0.0f) qk += alibi_slope * static_cast<float>(t - context_len + 1);

        float new_m = fmaxf(w_m, qk);
        float alpha = (w_m > -1e30f) ? __expf(w_m - new_m) : 0.0f;
        float p_wt = __expf(qk - new_m);
        w_l = w_l * alpha + p_wt;

        int e = 0;
        for (int d = lane; d < head_size; d += WARP_SIZE, e++) {
          float sc = unpack_q4_group_scale(v_words, code_words_q4, d / Q4_GROUP_SIZE);
          uint32_t code = (v_words[d >> 3] >> ((d & 7) * 4)) & 0xFu;
          w_acc[e] = w_acc[e] * alpha + p_wt * (LM4_CENTROIDS[code] * sc);
        }
        w_m = new_m;
      }

      if (lane == 0) {
        tg_m[warp] = w_m;
        tg_l[warp] = w_l;
      }
      int e = 0;
      for (int d = lane; d < head_size; d += WARP_SIZE, e++) tg_acc[warp * head_size + d] = w_acc[e];
    }
  } else {
    if (head_size <= 256) {
      __shared__ float2 smem_p128[128];
      __shared__ float2 smem_p16[16];
      smem_p128[threadIdx.x] = POLAR128_LUT[threadIdx.x];
      if (threadIdx.x < 16) smem_p16[threadIdx.x] = POLAR16_LUT[threadIdx.x];
      __syncthreads();

      int n_active_lanes = num_pairs >> 2;
      bool active = lane < n_active_lanes;
      int base_d = lane << 3;
      int k_w_idx = lane >> 1;
      bool k_hi = (lane & 1) != 0;
      int v_bit = lane * 28;
      int v_w0_idx = min(v_bit >> 5, 31);
      int v_w1_idx = min((v_bit >> 5) + 1, 31);
      uint32_t v_sh = static_cast<uint32_t>(v_bit & 31);
      uint32_t v_rsh = 32u - v_sh;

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

      for (int t = start_t + warp; t < end_t; t += PA_WARPS) {
        int64_t phys_blk = static_cast<int64_t>(block_table[t / block_size]);
        int slot = t % block_size;
        int64_t slot_base = (phys_blk * num_kv_heads + kv_head_idx) * block_size + slot;
        const uint32_t *k_words = k_cache + slot_base * k_wpt;
        const uint32_t *v_words = v_cache + slot_base * v_wpt;

        uint32_t kw_lane = (lane < k_wpt) ? k_words[lane] : 0u;
        float k_sc = __uint_as_float(static_cast<uint32_t>(
            __shfl(static_cast<int>(kw_lane), k_wpt - 1, WARP_SIZE)));
        uint32_t kw_full = static_cast<uint32_t>(
            __shfl(static_cast<int>(kw_lane), k_w_idx, WARP_SIZE));
        uint32_t kw16 = k_hi ? (kw_full >> 16) : (kw_full & 0xFFFFu);

        float partial_qk = 0.0f;
        if (active) {
          float2 c0 = smem_p16[kw16 & 0xFu];
          float2 c1 = smem_p16[(kw16 >> 4) & 0xFu];
          float2 c2 = smem_p16[(kw16 >> 8) & 0xFu];
          float2 c3 = smem_p16[(kw16 >> 12) & 0xFu];
          partial_qk = fmaf(q0, c0.x, q1 * c0.y);
          partial_qk = fmaf(q2, c1.x, fmaf(q3, c1.y, partial_qk));
          partial_qk = fmaf(q4, c2.x, fmaf(q5, c2.y, partial_qk));
          partial_qk = fmaf(q6, c3.x, fmaf(q7, c3.y, partial_qk));
        }
        float qk = warp_sum(partial_qk) * k_sc;
        if (softcapping != 1.0f) qk = tanhf(qk / softcapping) * softcapping;
        if (alibi_slope != 0.0f) qk += alibi_slope * static_cast<float>(t - context_len + 1);

        float new_m = fmaxf(w_m, qk);
        float alpha = (w_m > -1e30f) ? __expf(w_m - new_m) : 0.0f;
        float p_wt = __expf(qk - new_m);
        w_l = w_l * alpha + p_wt;

        uint32_t vw_lane = (lane < v_wpt) ? v_words[lane] : 0u;
        float psc = p_wt * __uint_as_float(static_cast<uint32_t>(
            __shfl(static_cast<int>(vw_lane), v_wpt - 1, WARP_SIZE)));
        uint32_t vw0 = static_cast<uint32_t>(
            __shfl(static_cast<int>(vw_lane), v_w0_idx, WARP_SIZE));
        uint32_t vw1 = static_cast<uint32_t>(
            __shfl(static_cast<int>(vw_lane), v_w1_idx, WARP_SIZE));
        uint32_t bits28 = (v_sh == 0u) ? vw0 : ((vw0 >> v_sh) | (vw1 << v_rsh));

        if (active) {
          float2 c0 = smem_p128[bits28 & 0x7Fu];
          float2 c1 = smem_p128[(bits28 >> 7) & 0x7Fu];
          float2 c2 = smem_p128[(bits28 >> 14) & 0x7Fu];
          float2 c3 = smem_p128[(bits28 >> 21) & 0x7Fu];
          a0 = fmaf(c0.x, psc, a0 * alpha);
          a1 = fmaf(c0.y, psc, a1 * alpha);
          a2 = fmaf(c1.x, psc, a2 * alpha);
          a3 = fmaf(c1.y, psc, a3 * alpha);
          a4 = fmaf(c2.x, psc, a4 * alpha);
          a5 = fmaf(c2.y, psc, a5 * alpha);
          a6 = fmaf(c3.x, psc, a6 * alpha);
          a7 = fmaf(c3.y, psc, a7 * alpha);
        }
        w_m = new_m;
      }

      if (lane == 0) {
        tg_m[warp] = w_m;
        tg_l[warp] = w_l;
      }
      if (active) {
        int out_b = warp * head_size + base_d;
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
      float w_m = -FLT_MAX;
      float w_l = 0.0f;
      float w_acc[MAX_ELEMS_PER_LANE];
#pragma unroll
      for (int e = 0; e < MAX_ELEMS_PER_LANE; e++) w_acc[e] = 0.0f;

      for (int t = start_t + warp; t < end_t; t += PA_WARPS) {
        int64_t phys_blk = static_cast<int64_t>(block_table[t / block_size]);
        int slot = t % block_size;
        int64_t slot_base = (phys_blk * num_kv_heads + kv_head_idx) * block_size + slot;
        const uint32_t *k_words = k_cache + slot_base * k_wpt;
        const uint32_t *v_words = v_cache + slot_base * v_wpt;

        float k_sc = __uint_as_float(k_words[k_wpt - 1]);
        float partial_qk = 0.0f;
        for (int p = lane; p < num_pairs; p += WARP_SIZE) {
          uint32_t code = (k_words[p >> 3] >> ((p & 7) * 4)) & 0xFu;
          float2 c = POLAR16_LUT[code];
          partial_qk += (q_rot[p * 2] * c.x + q_rot[p * 2 + 1] * c.y) * k_sc;
        }
        float qk = warp_sum(partial_qk);
        if (softcapping != 1.0f) qk = tanhf(qk / softcapping) * softcapping;
        if (alibi_slope != 0.0f) qk += alibi_slope * static_cast<float>(t - context_len + 1);

        float new_m = fmaxf(w_m, qk);
        float alpha = (w_m > -1e30f) ? __expf(w_m - new_m) : 0.0f;
        float p_wt = __expf(qk - new_m);
        w_l = w_l * alpha + p_wt;

        float v_sc = __uint_as_float(v_words[v_wpt - 1]);
        int e = 0;
        for (int p = lane; p < num_pairs; p += WARP_SIZE, e += 2) {
          uint32_t code = unpack_polar128_code(v_words, p);
          float2 c = POLAR128_LUT[code];
          w_acc[e] = w_acc[e] * alpha + p_wt * (c.x * v_sc);
          w_acc[e + 1] = w_acc[e + 1] * alpha + p_wt * (c.y * v_sc);
        }
        w_m = new_m;
      }

      if (lane == 0) {
        tg_m[warp] = w_m;
        tg_l[warp] = w_l;
      }
      int e = 0;
      for (int p = lane; p < num_pairs; p += WARP_SIZE, e += 2) {
        tg_acc[warp * head_size + p * 2] = w_acc[e];
        tg_acc[warp * head_size + p * 2 + 1] = w_acc[e + 1];
      }
    }
  }
  __syncthreads();

  float global_m = -FLT_MAX;
  for (int w = 0; w < PA_WARPS; w++) global_m = fmaxf(global_m, tg_m[w]);
  if (!USE_PART && sinks != nullptr) global_m = fmaxf(global_m, sinks[head_idx]);

  float scale_w[PA_WARPS];
  float total_l = 0.0f;
  for (int w = 0; w < PA_WARPS; w++) {
    float sw = (tg_l[w] > 0.0f && tg_m[w] > -1e30f) ? __expf(tg_m[w] - global_m) : 0.0f;
    scale_w[w] = sw;
    total_l += tg_l[w] * sw;
  }
  if (!USE_PART && sinks != nullptr) total_l += __expf(sinks[head_idx] - global_m);
  float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;

  for (int d = threadIdx.x; d < head_size; d += PA_THREADS) {
    float sum = 0.0f;
    for (int w = 0; w < PA_WARPS; w++) sum += tg_acc[w * head_size + d] * scale_w[w];
    q_rot[d] = sum * inv_l;
  }
  __syncthreads();

  if constexpr (USE_PART) {
    int64_t stat_idx = (static_cast<int64_t>(seq_idx) * num_heads + head_idx) * max_num_partitions + part_idx;
    if (threadIdx.x == 0) {
      max_logits[stat_idx] = global_m;
      exp_sums[stat_idx] = total_l;
    }
    float *tmp_dst = tmp_out + stat_idx * head_size;
    for (int d = threadIdx.x; d < head_size; d += PA_THREADS) tmp_dst[d] = q_rot[d];
  } else {
    block_rht_inverse(q_rot, head_size);
    T *out_ptr = out + (static_cast<int64_t>(seq_idx) * num_heads + head_idx) * head_size;
    for (int d = threadIdx.x; d < head_size; d += PA_THREADS) out_ptr[d] = from_f32<T>(q_rot[d]);
  }
}

template <typename T>
__global__ void paged_attention_packed_reduce_kernel(
    T *__restrict__ out, const float *__restrict__ exp_sums,
    const float *__restrict__ max_logits, const float *__restrict__ tmp_out,
    const int32_t *__restrict__ context_lens, const float *__restrict__ sinks,
    int max_num_partitions, int partition_size, int head_size) {
  int head_idx = blockIdx.x;
  int seq_idx = blockIdx.y;
  int num_heads = gridDim.x;
  int context_len = context_lens[seq_idx];
  int num_parts = min(max_num_partitions, (context_len + partition_size - 1) / partition_size);
  int64_t stat_base = (static_cast<int64_t>(seq_idx) * num_heads + head_idx) * max_num_partitions;

  float global_m = -FLT_MAX;
  for (int p = 0; p < num_parts; p++) global_m = fmaxf(global_m, max_logits[stat_base + p]);
  if (sinks != nullptr) global_m = fmaxf(global_m, sinks[head_idx]);

  float total_l = 0.0f;
  for (int p = 0; p < num_parts; p++) {
    float es = exp_sums[stat_base + p];
    if (es > 0.0f) total_l += es * __expf(max_logits[stat_base + p] - global_m);
  }
  if (sinks != nullptr) total_l += __expf(sinks[head_idx] - global_m);
  float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;

  __shared__ float buf[MAX_HEAD_DIM];
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
    float acc = 0.0f;
    for (int p = 0; p < num_parts; p++) {
      float es = exp_sums[stat_base + p];
      if (es > 0.0f) {
        float wt = es * __expf(max_logits[stat_base + p] - global_m) * inv_l;
        acc += tmp_out[(stat_base + p) * head_size + d] * wt;
      }
    }
    buf[d] = acc;
  }
  __syncthreads();
  block_rht_inverse(buf, head_size);
  T *out_ptr = out + (static_cast<int64_t>(seq_idx) * num_heads + head_idx) * head_size;
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) out_ptr[d] = from_f32<T>(buf[d]);
}

template <typename T>
hipError_t launch_pa(
    void *out, float *exp_sums, float *max_logits, float *tmp_out,
    const void *q, const uint32_t *kc, const uint32_t *vc,
    const float *alibi, const float *sinks, int num_kv_heads, float scale,
    float softcapping, const int32_t *bt, const int32_t *cl, int block_size,
    int head_size, int num_seqs, int num_heads, int max_num_blocks_per_seq,
    int q_stride, int k_wpt, int v_wpt, int partition_size, int max_num_partitions,
    bool is_q3, hipStream_t stream) {
  dim3 grid((unsigned)num_heads, (unsigned)num_seqs, (unsigned)(max_num_partitions > 1 ? max_num_partitions : 1));
  dim3 block(PA_THREADS);
  if (max_num_partitions > 1) {
    if (is_q3) {
      paged_attention_packed_kernel<T, 1, true><<<grid, block, 0, stream>>>(
          exp_sums, max_logits, tmp_out, reinterpret_cast<T *>(out),
          reinterpret_cast<const T *>(q), kc, vc, bt, cl, alibi, sinks,
          num_kv_heads, scale, softcapping, block_size, head_size,
          max_num_blocks_per_seq, q_stride, k_wpt, v_wpt, partition_size);
    } else {
      paged_attention_packed_kernel<T, 0, true><<<grid, block, 0, stream>>>(
          exp_sums, max_logits, tmp_out, reinterpret_cast<T *>(out),
          reinterpret_cast<const T *>(q), kc, vc, bt, cl, alibi, sinks,
          num_kv_heads, scale, softcapping, block_size, head_size,
          max_num_blocks_per_seq, q_stride, k_wpt, v_wpt, partition_size);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    dim3 rgrid((unsigned)num_heads, (unsigned)num_seqs);
    paged_attention_packed_reduce_kernel<T><<<rgrid, block, 0, stream>>>(
        reinterpret_cast<T *>(out), exp_sums, max_logits, tmp_out, cl, sinks,
        max_num_partitions, partition_size, head_size);
  } else {
    if (is_q3) {
      paged_attention_packed_kernel<T, 1, false><<<grid, block, 0, stream>>>(
          nullptr, nullptr, nullptr, reinterpret_cast<T *>(out),
          reinterpret_cast<const T *>(q), kc, vc, bt, cl, alibi, sinks,
          num_kv_heads, scale, softcapping, block_size, head_size,
          max_num_blocks_per_seq, q_stride, k_wpt, v_wpt, partition_size);
    } else {
      paged_attention_packed_kernel<T, 0, false><<<grid, block, 0, stream>>>(
          nullptr, nullptr, nullptr, reinterpret_cast<T *>(out),
          reinterpret_cast<const T *>(q), kc, vc, bt, cl, alibi, sinks,
          num_kv_heads, scale, softcapping, block_size, head_size,
          max_num_blocks_per_seq, q_stride, k_wpt, v_wpt, partition_size);
    }
  }
  return hipGetLastError();
}

} // namespace hanzo_rocm_kvq

extern "C" int rocm_reshape_and_cache_packed(
    const void *key, const void *value, void *key_cache, void *value_cache,
    const int64_t *slot_mapping, int32_t num_tokens, int32_t num_heads,
    int32_t head_size, int32_t block_size, int32_t key_stride, int32_t value_stride,
    int32_t k_wpt, int32_t v_wpt, uint32_t is_q3, uint32_t dtype, int64_t stream) {
  if (num_tokens <= 0) return 0;
  hipStream_t st = reinterpret_cast<hipStream_t>(stream);
  dim3 grid((unsigned)num_tokens, (unsigned)num_heads);
  dim3 block(128);
  auto *kc = reinterpret_cast<uint32_t *>(key_cache);
  auto *vc = reinterpret_cast<uint32_t *>(value_cache);
  if (is_q3) {
    if (dtype == 0)
      hanzo_rocm_kvq::reshape_and_cache_q3_kernel<__half><<<grid, block, 0, st>>>(
          reinterpret_cast<const __half *>(key), reinterpret_cast<const __half *>(value),
          kc, vc, slot_mapping, key_stride, value_stride, num_heads, head_size, block_size, k_wpt, v_wpt);
    else if (dtype == 1)
      hanzo_rocm_kvq::reshape_and_cache_q3_kernel<__hip_bfloat16><<<grid, block, 0, st>>>(
          reinterpret_cast<const __hip_bfloat16 *>(key), reinterpret_cast<const __hip_bfloat16 *>(value),
          kc, vc, slot_mapping, key_stride, value_stride, num_heads, head_size, block_size, k_wpt, v_wpt);
    else
      hanzo_rocm_kvq::reshape_and_cache_q3_kernel<float><<<grid, block, 0, st>>>(
          reinterpret_cast<const float *>(key), reinterpret_cast<const float *>(value),
          kc, vc, slot_mapping, key_stride, value_stride, num_heads, head_size, block_size, k_wpt, v_wpt);
  } else {
    if (dtype == 0)
      hanzo_rocm_kvq::reshape_and_cache_q4_kernel<__half><<<grid, block, 0, st>>>(
          reinterpret_cast<const __half *>(key), reinterpret_cast<const __half *>(value),
          kc, vc, slot_mapping, key_stride, value_stride, num_heads, head_size, block_size, k_wpt);
    else if (dtype == 1)
      hanzo_rocm_kvq::reshape_and_cache_q4_kernel<__hip_bfloat16><<<grid, block, 0, st>>>(
          reinterpret_cast<const __hip_bfloat16 *>(key), reinterpret_cast<const __hip_bfloat16 *>(value),
          kc, vc, slot_mapping, key_stride, value_stride, num_heads, head_size, block_size, k_wpt);
    else
      hanzo_rocm_kvq::reshape_and_cache_q4_kernel<float><<<grid, block, 0, st>>>(
          reinterpret_cast<const float *>(key), reinterpret_cast<const float *>(value),
          kc, vc, slot_mapping, key_stride, value_stride, num_heads, head_size, block_size, k_wpt);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int rocm_gather_kv_cache_packed(
    const void *key_cache, const void *value_cache, void *k_out, void *v_out,
    const int32_t *block_table, const int32_t *cu_seq_lens, int32_t num_tokens,
    int32_t num_seqs, int32_t block_size, int32_t block_table_stride,
    int32_t num_kv_heads, int32_t head_size, int32_t k_wpt, int32_t v_wpt,
    uint32_t is_q3, uint32_t out_dtype, int64_t stream) {
  if (num_tokens <= 0) return 0;
  hipStream_t st = reinterpret_cast<hipStream_t>(stream);
  dim3 grid((unsigned)num_tokens, (unsigned)num_kv_heads);
  dim3 block(128);
  const auto *kc = reinterpret_cast<const uint32_t *>(key_cache);
  const auto *vc = reinterpret_cast<const uint32_t *>(value_cache);
  if (is_q3) {
    if (out_dtype == 0)
      hanzo_rocm_kvq::gather_kv_cache_packed_kernel<__half, 1><<<grid, block, 0, st>>>(
          kc, vc, reinterpret_cast<__half *>(k_out), reinterpret_cast<__half *>(v_out),
          block_table, cu_seq_lens, num_tokens, num_seqs, block_size, block_table_stride,
          num_kv_heads, head_size, k_wpt, v_wpt);
    else if (out_dtype == 1)
      hanzo_rocm_kvq::gather_kv_cache_packed_kernel<__hip_bfloat16, 1><<<grid, block, 0, st>>>(
          kc, vc, reinterpret_cast<__hip_bfloat16 *>(k_out), reinterpret_cast<__hip_bfloat16 *>(v_out),
          block_table, cu_seq_lens, num_tokens, num_seqs, block_size, block_table_stride,
          num_kv_heads, head_size, k_wpt, v_wpt);
    else
      hanzo_rocm_kvq::gather_kv_cache_packed_kernel<float, 1><<<grid, block, 0, st>>>(
          kc, vc, reinterpret_cast<float *>(k_out), reinterpret_cast<float *>(v_out),
          block_table, cu_seq_lens, num_tokens, num_seqs, block_size, block_table_stride,
          num_kv_heads, head_size, k_wpt, v_wpt);
  } else {
    if (out_dtype == 0)
      hanzo_rocm_kvq::gather_kv_cache_packed_kernel<__half, 0><<<grid, block, 0, st>>>(
          kc, vc, reinterpret_cast<__half *>(k_out), reinterpret_cast<__half *>(v_out),
          block_table, cu_seq_lens, num_tokens, num_seqs, block_size, block_table_stride,
          num_kv_heads, head_size, k_wpt, v_wpt);
    else if (out_dtype == 1)
      hanzo_rocm_kvq::gather_kv_cache_packed_kernel<__hip_bfloat16, 0><<<grid, block, 0, st>>>(
          kc, vc, reinterpret_cast<__hip_bfloat16 *>(k_out), reinterpret_cast<__hip_bfloat16 *>(v_out),
          block_table, cu_seq_lens, num_tokens, num_seqs, block_size, block_table_stride,
          num_kv_heads, head_size, k_wpt, v_wpt);
    else
      hanzo_rocm_kvq::gather_kv_cache_packed_kernel<float, 0><<<grid, block, 0, st>>>(
          kc, vc, reinterpret_cast<float *>(k_out), reinterpret_cast<float *>(v_out),
          block_table, cu_seq_lens, num_tokens, num_seqs, block_size, block_table_stride,
          num_kv_heads, head_size, k_wpt, v_wpt);
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int rocm_paged_attention_packed(
    void *out, float *exp_sums, float *max_logits, float *tmp_out,
    const void *query, const void *key_cache, const void *value_cache,
    const float *alibi_slopes, const float *sinks, int32_t num_kv_heads,
    float scale, float softcapping, const int32_t *block_tables,
    const int32_t *context_lens, int32_t block_size, int32_t head_size,
    int32_t num_seqs, int32_t num_heads, int32_t max_num_blocks_per_seq,
    int32_t q_stride, int32_t k_wpt, int32_t v_wpt, int32_t partition_size,
    int32_t max_num_partitions, uint32_t is_q3, uint32_t dtype, int64_t stream) {
  hipStream_t st = reinterpret_cast<hipStream_t>(stream);
  const auto *kc = reinterpret_cast<const uint32_t *>(key_cache);
  const auto *vc = reinterpret_cast<const uint32_t *>(value_cache);
  hipError_t err;
  if (dtype == 0)
    err = hanzo_rocm_kvq::launch_pa<__half>(
        out, exp_sums, max_logits, tmp_out, query, kc, vc, alibi_slopes, sinks,
        num_kv_heads, scale, softcapping, block_tables, context_lens, block_size,
        head_size, num_seqs, num_heads, max_num_blocks_per_seq, q_stride,
        k_wpt, v_wpt, partition_size, max_num_partitions, is_q3 != 0, st);
  else if (dtype == 1)
    err = hanzo_rocm_kvq::launch_pa<__hip_bfloat16>(
        out, exp_sums, max_logits, tmp_out, query, kc, vc, alibi_slopes, sinks,
        num_kv_heads, scale, softcapping, block_tables, context_lens, block_size,
        head_size, num_seqs, num_heads, max_num_blocks_per_seq, q_stride,
        k_wpt, v_wpt, partition_size, max_num_partitions, is_q3 != 0, st);
  else
    err = hanzo_rocm_kvq::launch_pa<float>(
        out, exp_sums, max_logits, tmp_out, query, kc, vc, alibi_slopes, sinks,
        num_kv_heads, scale, softcapping, block_tables, context_lens, block_size,
        head_size, num_seqs, num_heads, max_num_blocks_per_seq, q_stride,
        k_wpt, v_wpt, partition_size, max_num_partitions, is_q3 != 0, st);
  return static_cast<int>(err);
}
