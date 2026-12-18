// reshape_and_cache + kv_scale_update for ROCm / HIP (RDNA3.5 gfx1151, RDNA3/4, CDNA).
//
// Writes new per-token K/V into the paged KV cache at the slots given by `slot_mapping`,
// supporting both unquantized (F16/BF16/F32) and OCP FP8 E4M3FN (`cache_dtype == 3`) caches.
//
//   key/value:   [num_tokens, num_heads, head_size]   (key_stride/value_stride)
//   key_cache:   [num_blocks, num_heads, head_size/x, block_size, x]
//   value_cache: [num_blocks, num_heads, head_size, block_size]
//   slot_mapping:[num_tokens]   (int64; negative slot => padding, skipped)

#include "hip/hip_runtime.h"
#include "hip/hip_bf16.h"
#include "hip/hip_fp16.h"
#include <math.h>
#include <stdint.h>

namespace hanzo_rocm_pa {

template <typename T> __device__ __forceinline__ float rc_to_float(T v);
template <> __device__ __forceinline__ float rc_to_float<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float rc_to_float<__hip_bfloat16>(__hip_bfloat16 v) {
  return __bfloat162float(v);
}
template <> __device__ __forceinline__ float rc_to_float<float>(float v) {
  return v;
}

// Software OCP FP8 E4M3FN encoder (bias=7, max=448.0, no Inf, NaN=0x7F/0xFF).
// Portable across RDNA3/3.5 (gfx1151), RDNA4, and CDNA without arch-specific FP8 ISA.
__device__ __forceinline__ uint8_t float_to_fp8_e4m3(float f) {
  uint32_t bits;
  __builtin_memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;
  if (abs_bits > 0x7F800000u) {
    return static_cast<uint8_t>(sign | 0x7Fu); // NaN
  }
  const float af = fabsf(f);
  if (af >= 448.0f) {
    return static_cast<uint8_t>(sign | 0x7Eu); // Saturate to +/- 448.0
  }
  if (af < 1.953125e-3f) {
    // Subnormal or underflow (2^-9 = 0.001953125 is half of min subnormal 2^-9? min subnormal is 2^-9)
    const int mant = __float2int_rn(af * 512.0f); // 2^9
    if (mant <= 0) {
      return static_cast<uint8_t>(sign);
    }
    if (mant >= 8) {
      return static_cast<uint8_t>(sign | 0x08u); // Rounded up to min normal
    }
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(mant));
  }
  int e = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127 + 7; // biased E4M3 exponent
  uint32_t m = abs_bits & 0x7FFFFFu;
  if (e <= 0) {
    // Subnormal in E4M3: implicit 1 at bit 23, shift right by (1 - e) + 20.
    const int rshift = (1 - e) + 20;
    const uint32_t sig = 0x800000u | m;
    const uint32_t half_lsb = 1u << (rshift - 1);
    const uint32_t lsb = (sig >> rshift) & 1u;
    const uint32_t rem_mask = (1u << rshift) - 1u;
    const uint32_t rem = sig & rem_mask;
    uint32_t rounded = (sig >> rshift) + ((rem > half_lsb || (rem == half_lsb && lsb)) ? 1u : 0u);
    if (rounded >= 8u) {
      return static_cast<uint8_t>(sign | 0x08u);
    }
    return static_cast<uint8_t>(sign | rounded);
  }
  // Normal E4M3: round-to-nearest-even from 23 mantissa bits to 3 mantissa bits.
  uint32_t mant = m >> 20;
  const uint32_t lsb = mant & 1u;
  const uint32_t round_bit = (m >> 19) & 1u;
  const uint32_t sticky = (m & 0x7FFFFu) != 0u ? 1u : 0u;
  mant += (round_bit & (sticky | lsb));
  if (mant >= 8u) {
    mant = 0u;
    ++e;
  }
  if (e > 15 || (e == 15 && mant >= 7u)) {
    return static_cast<uint8_t>(sign | 0x7Eu); // Saturate to +/- 448.0
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e) << 3) | mant);
}

template <typename scalar_t>
__global__ void reshape_and_cache_kernel(
    const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
    scalar_t *__restrict__ key_cache, scalar_t *__restrict__ value_cache,
    const int64_t *__restrict__ slot_mapping, const int key_stride,
    const int value_stride, const int num_heads, const int head_size,
    const int block_size, const int x) {
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    return; // padding token
  }
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;

  const int n = num_heads * head_size;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int64_t src_key_idx = token_idx * key_stride + i;
    const int64_t src_value_idx = token_idx * value_stride + i;

    const int head_idx = i / head_size;
    const int head_offset = i % head_size;
    const int x_idx = head_offset / x;
    const int x_offset = head_offset % x;

    const int64_t tgt_key_idx =
        block_idx * num_heads * (head_size / x) * block_size * x +
        head_idx * (head_size / x) * block_size * x + x_idx * block_size * x +
        block_offset * x + x_offset;
    const int64_t tgt_value_idx =
        block_idx * num_heads * head_size * block_size +
        head_idx * head_size * block_size + head_offset * block_size +
        block_offset;

    key_cache[tgt_key_idx] = key[src_key_idx];
    value_cache[tgt_value_idx] = value[src_value_idx];
  }
}

template <typename scalar_t>
__global__ void reshape_and_cache_fp8_kernel(
    const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
    uint8_t *__restrict__ key_cache, uint8_t *__restrict__ value_cache,
    const int64_t *__restrict__ slot_mapping, const int key_stride,
    const int value_stride, const int num_heads, const int head_size,
    const int block_size, const int x, const float *__restrict__ k_scale,
    const float *__restrict__ v_scale) {
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    return;
  }
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;

  const float ks = (k_scale != nullptr && k_scale[0] > 0.0f) ? (1.0f / k_scale[0]) : 1.0f;
  const float vs = (v_scale != nullptr && v_scale[0] > 0.0f) ? (1.0f / v_scale[0]) : 1.0f;

  const int n = num_heads * head_size;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int64_t src_key_idx = token_idx * key_stride + i;
    const int64_t src_value_idx = token_idx * value_stride + i;

    const int head_idx = i / head_size;
    const int head_offset = i % head_size;
    const int x_idx = head_offset / x;
    const int x_offset = head_offset % x;

    const int64_t tgt_key_idx =
        block_idx * num_heads * (head_size / x) * block_size * x +
        head_idx * (head_size / x) * block_size * x + x_idx * block_size * x +
        block_offset * x + x_offset;
    const int64_t tgt_value_idx =
        block_idx * num_heads * head_size * block_size +
        head_idx * head_size * block_size + head_offset * block_size +
        block_offset;

    key_cache[tgt_key_idx] = float_to_fp8_e4m3(rc_to_float(key[src_key_idx]) * ks);
    value_cache[tgt_value_idx] = float_to_fp8_e4m3(rc_to_float(value[src_value_idx]) * vs);
  }
}

__device__ __forceinline__ void atomic_max_positive_f32(float *addr, float val) {
  if (val <= 0.0f) {
    return;
  }
  unsigned int *uaddr = reinterpret_cast<unsigned int *>(addr);
  unsigned int old = *uaddr;
  unsigned int desired;
  __builtin_memcpy(&desired, &val, sizeof(desired));
  while (true) {
    float cur;
    __builtin_memcpy(&cur, &old, sizeof(cur));
    if (cur >= val) {
      break;
    }
    unsigned int prev = atomicCAS(uaddr, old, desired);
    if (prev == old) {
      break;
    }
    old = prev;
  }
}

template <typename scalar_t>
__global__ void kv_scale_update_kernel(
    const scalar_t *__restrict__ k, const scalar_t *__restrict__ v,
    float *__restrict__ k_scale, float *__restrict__ v_scale,
    int64_t num_elements) {
  __shared__ float sh_k[256];
  __shared__ float sh_v[256];
  const int tid = threadIdx.x;
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  float lk = 0.0f;
  float lv = 0.0f;
  for (int64_t idx = gid; idx < num_elements; idx += stride) {
    lk = fmaxf(lk, fabsf(rc_to_float(k[idx])));
    lv = fmaxf(lv, fabsf(rc_to_float(v[idx])));
  }
  sh_k[tid] = lk;
  sh_v[tid] = lv;
  __syncthreads();

  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      sh_k[tid] = fmaxf(sh_k[tid], sh_k[tid + s]);
      sh_v[tid] = fmaxf(sh_v[tid], sh_v[tid + s]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomic_max_positive_f32(k_scale, sh_k[0] / 240.0f);
    atomic_max_positive_f32(v_scale, sh_v[0] / 240.0f);
  }
}

template <typename scalar_t>
void launch_reshape(void *key, void *value, void *key_cache, void *value_cache,
                    const int64_t *slot_mapping, int num_tokens, int num_heads,
                    int head_size, int block_size, int x, int key_stride,
                    int value_stride, hipStream_t stream) {
  if (num_tokens <= 0) {
    return;
  }
  dim3 grid((unsigned)num_tokens);
  int threads = num_heads * head_size;
  if (threads > 512)
    threads = 512;
  dim3 block((unsigned)threads);
  reshape_and_cache_kernel<scalar_t><<<grid, block, 0, stream>>>(
      reinterpret_cast<const scalar_t *>(key),
      reinterpret_cast<const scalar_t *>(value),
      reinterpret_cast<scalar_t *>(key_cache),
      reinterpret_cast<scalar_t *>(value_cache), slot_mapping, key_stride,
      value_stride, num_heads, head_size, block_size, x);
}

template <typename scalar_t>
void launch_reshape_fp8(void *key, void *value, void *key_cache,
                        void *value_cache, const int64_t *slot_mapping,
                        int num_tokens, int num_heads, int head_size,
                        int block_size, int x, int key_stride,
                        int value_stride, const float *k_scale,
                        const float *v_scale, hipStream_t stream) {
  if (num_tokens <= 0) {
    return;
  }
  dim3 grid((unsigned)num_tokens);
  int threads = num_heads * head_size;
  if (threads > 512)
    threads = 512;
  dim3 block((unsigned)threads);
  reshape_and_cache_fp8_kernel<scalar_t><<<grid, block, 0, stream>>>(
      reinterpret_cast<const scalar_t *>(key),
      reinterpret_cast<const scalar_t *>(value),
      reinterpret_cast<uint8_t *>(key_cache),
      reinterpret_cast<uint8_t *>(value_cache), slot_mapping, key_stride,
      value_stride, num_heads, head_size, block_size, x, k_scale, v_scale);
}

} // namespace hanzo_rocm_pa

// Mirrors src/cuda/ffi.rs `reshape_and_cache` signature exactly.
extern "C" void reshape_and_cache(
    void *key, void *value, void *key_cache, void *value_cache,
    int64_t *slot_mapping, int32_t num_tokens, int32_t num_heads,
    int32_t head_size, int32_t block_size, int32_t x, int32_t key_stride,
    int32_t value_stride, int64_t stream, uint32_t dtype, uint32_t cache_dtype,
    const float *k_scale, const float *v_scale) {
  hipStream_t st = (hipStream_t)stream;
  if (cache_dtype == 3) {
    if (dtype == 0) {
      hanzo_rocm_pa::launch_reshape_fp8<__half>(
          key, value, key_cache, value_cache, slot_mapping, num_tokens,
          num_heads, head_size, block_size, x, key_stride, value_stride,
          k_scale, v_scale, st);
    } else if (dtype == 1) {
      hanzo_rocm_pa::launch_reshape_fp8<__hip_bfloat16>(
          key, value, key_cache, value_cache, slot_mapping, num_tokens,
          num_heads, head_size, block_size, x, key_stride, value_stride,
          k_scale, v_scale, st);
    } else if (dtype == 2) {
      hanzo_rocm_pa::launch_reshape_fp8<float>(
          key, value, key_cache, value_cache, slot_mapping, num_tokens,
          num_heads, head_size, block_size, x, key_stride, value_stride,
          k_scale, v_scale, st);
    }
    return;
  }
  if (dtype == 0) {
    hanzo_rocm_pa::launch_reshape<__half>(
        key, value, key_cache, value_cache, slot_mapping, num_tokens, num_heads,
        head_size, block_size, x, key_stride, value_stride, st);
  } else if (dtype == 1) {
    hanzo_rocm_pa::launch_reshape<__hip_bfloat16>(
        key, value, key_cache, value_cache, slot_mapping, num_tokens, num_heads,
        head_size, block_size, x, key_stride, value_stride, st);
  } else if (dtype == 2) {
    hanzo_rocm_pa::launch_reshape<float>(
        key, value, key_cache, value_cache, slot_mapping, num_tokens, num_heads,
        head_size, block_size, x, key_stride, value_stride, st);
  }
}

extern "C" void kv_scale_update_rocm(
    const void *k, const void *v, float *k_scale, float *v_scale,
    int64_t num_elements, uint32_t dtype, int64_t stream) {
  if (num_elements <= 0) {
    return;
  }
  hipStream_t st = (hipStream_t)stream;
  int64_t blocks = (num_elements + 255) / 256;
  if (blocks > 256) {
    blocks = 256;
  }
  dim3 grid((unsigned)blocks);
  dim3 block(256u);
  if (dtype == 0) {
    hanzo_rocm_pa::kv_scale_update_kernel<__half><<<grid, block, 0, st>>>(
        reinterpret_cast<const __half *>(k),
        reinterpret_cast<const __half *>(v), k_scale, v_scale, num_elements);
  } else if (dtype == 1) {
    hanzo_rocm_pa::kv_scale_update_kernel<__hip_bfloat16>
        <<<grid, block, 0, st>>>(
            reinterpret_cast<const __hip_bfloat16 *>(k),
            reinterpret_cast<const __hip_bfloat16 *>(v), k_scale, v_scale,
            num_elements);
  } else if (dtype == 2) {
    hanzo_rocm_pa::kv_scale_update_kernel<float><<<grid, block, 0, st>>>(
        reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v),
        k_scale, v_scale, num_elements);
  }
}
