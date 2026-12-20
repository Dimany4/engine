// Native AMD ROCm/HIP Fused Indexed Sparse MoE Kernels for hanzo-engine.
//
// Targets 256-expert top_k=8 (Zen 7 / Zen 8 / Satori) and general sparse MoE
// decode & batched-token execution on AMD Strix Halo (RDNA3.5 gfx1151, Wave32),
// RDNA3/4 (gfx110x/gfx120x, Wave32), and Instinct CDNA2/3/4 (gfx90a/gfx942/gfx950,
// Wave64) with zero host syncs:
//
// 1. `rocm_indexed_moe_gemv_{f32,f16,bf16}`:
//    Indexed sparse expert GEMV / grouped matvec over canonical ENK weights
//    `[num_experts, out_dim, in_dim]`. Supports shared per-token inputs
//    (`input_per_route = 0`, gate/up projections) and per-route inputs
//    (`input_per_route = 1`, down projection).
//    Grid:  (ceil(out_dim / 4), top_k, num_tokens)
//    Block: (wavefront, 4, 1)  — 4 wavefronts (32 lanes RDNA / 64 lanes CDNA), 1 row/wave.
//
// 2. `rocm_indexed_moe_swiglu_act_{f32,f16,bf16}` &
//    `rocm_indexed_moe_swiglu_combine_{f32,f16,bf16}`:
//    Fused SiLU(gate) * up with optional DeepSeek-V4 / Zen 7 SwiGLU clamping
//    (`gate <= limit`, `up in [-limit, limit]`) and race-free top-k weighted
//    scatter-add combine into `[num_tokens, dim]`.
//
// 3. `rocm_indexed_moe_q4_group64_{f32,f16,bf16}`:
//    Fused MLX affine 4-bit (`group_size = 64`) dequantize + dot indexed expert
//    matvec matching `hanzo-quant` AFQ (`AfqBits::Four`, `AfqGroupSize::Med`)
//    and `Zen7-35B-A3B-mlx-4bit` storage (`w_q: [E, N, K/8] u32`,
//    `scales/biases: [E, N, K/64]`).
//    8 lanes cooperatively process one 64-element group (1 coalesced u32 word
//    = 8 nibbles per lane -> 4 groups / 256 elements per Wave32 iteration, or
//    8 groups / 512 elements per Wave64 iteration).
//
// 4. Warp-safe `rocm_safe_max_reduce` & `rocm_safe_cmp_mask` device helpers
//    avoiding the gfx1151 ROCm missing cmp/max tensor-op workaround with explicit
//    IEEE NaN handling and portable Wave32/Wave64 ballot/shuffle semantics.

#include "hip/hip_runtime.h"
#include "hip/hip_bf16.h"
#include "hip/hip_fp16.h"
#include <math.h>
#include <stdint.h>

namespace rocm_moe {

constexpr uint32_t ROWS_PER_BLOCK = 4u;
constexpr uint32_t COMBINE_BLOCK = 256u;
constexpr uint32_t Q4_GROUP_SIZE = 64u;
constexpr uint32_t Q4_PER_U32 = 8u;

struct IndexedMoeGemvParams {
    uint32_t num_tokens;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t input_per_route;
};

struct IndexedMoeSwigluParams {
    uint32_t num_tokens;
    uint32_t top_k;
    uint32_t dim;
    uint32_t apply_swiglu;
    uint32_t has_limit;
    float swiglu_limit;
};

struct IndexedMoeQ4Group64Params {
    uint32_t num_tokens;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t num_groups;
    uint32_t packed_words;
    uint32_t input_per_route;
};

template <typename T>
struct TypeTraits;

template <>
struct TypeTraits<float> {
    static constexpr uintptr_t VEC4_ALIGN_MASK = 15u;

    __device__ __forceinline__ static float to_f32(float v) {
        return v;
    }

    __device__ __forceinline__ static float from_f32(float v) {
        return v;
    }

    __device__ __forceinline__ static float4 load4(const float *ptr) {
        return *reinterpret_cast<const float4 *>(ptr);
    }
};

template <>
struct TypeTraits<__half> {
    static constexpr uintptr_t VEC4_ALIGN_MASK = 7u;

    __device__ __forceinline__ static float to_f32(__half v) {
        return __half2float(v);
    }

    __device__ __forceinline__ static __half from_f32(float v) {
        return __float2half(v);
    }

    __device__ __forceinline__ static float4 load4(const __half *ptr) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
        const __half *h = reinterpret_cast<const __half *>(&raw);
        return make_float4(
            __half2float(h[0]),
            __half2float(h[1]),
            __half2float(h[2]),
            __half2float(h[3]));
    }
};

template <>
struct TypeTraits<__hip_bfloat16> {
    static constexpr uintptr_t VEC4_ALIGN_MASK = 7u;

    __device__ __forceinline__ static float to_f32(__hip_bfloat16 v) {
        return __bfloat162float(v);
    }

    __device__ __forceinline__ static __hip_bfloat16 from_f32(float v) {
        return __float2bfloat16(v);
    }

    __device__ __forceinline__ static float4 load4(const __hip_bfloat16 *ptr) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
        const __hip_bfloat16 *b = reinterpret_cast<const __hip_bfloat16 *>(&raw);
        return make_float4(
            __bfloat162float(b[0]),
            __bfloat162float(b[1]),
            __bfloat162float(b[2]),
            __bfloat162float(b[3]));
    }
};

__device__ __forceinline__ float dot4(const float4 a, const float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float swiglu_elem_f32(
    float g,
    float u,
    uint32_t has_limit,
    float limit) {
    if (has_limit != 0u) {
        g = (g < limit) ? g : limit;
        if (u > limit) {
            u = limit;
        } else if (u < -limit) {
            u = -limit;
        }
    }
    return silu_f32(g) * u;
}

// ============================================================================
// Portable Wave32 (RDNA3/3.5 gfx1151) & Wave64 (CDNA) Reduction & Compare Helpers
// ============================================================================

__device__ __forceinline__ float rocm_safe_fmax(float a, float b) {
    // Explicit IEEE NaN-safe float max avoiding gfx1151 missing cmp/max ops.
    const bool a_nan = (a != a);
    const bool b_nan = (b != b);
    if (a_nan) {
        return b;
    }
    if (b_nan) {
        return a;
    }
    return (a > b) ? a : b;
}

// Warp-safe NaN-aware max reduction across 32 lanes (Wave32 RDNA3/3.5 gfx1151)
// or 64 lanes (Wave64 CDNA). `width` must be 32 or 64.
__device__ __forceinline__ float rocm_safe_max_reduce(float val, uint32_t width) {
    val = rocm_safe_fmax(val, __shfl_xor(val, 16, 32));
    val = rocm_safe_fmax(val, __shfl_xor(val, 8, 32));
    val = rocm_safe_fmax(val, __shfl_xor(val, 4, 32));
    val = rocm_safe_fmax(val, __shfl_xor(val, 2, 32));
    val = rocm_safe_fmax(val, __shfl_xor(val, 1, 32));
    if (width == 64u && warpSize == 64) {
        val = rocm_safe_fmax(val, __shfl_xor(val, 32, 64));
    }
    return val;
}

// Explicit IEEE NaN-safe scalar comparison predicate.
// cmp_op: 0=GT (>), 1=GE (>=), 2=LT (<), 3=LE (<=), 4=EQ (==), 5=NE (!=).
__device__ __forceinline__ bool rocm_safe_cmp_pred(float lhs, float rhs, uint32_t cmp_op) {
    const bool any_nan = (lhs != lhs) || (rhs != rhs);
    if (any_nan) {
        return cmp_op == 5u;
    }
    switch (cmp_op) {
        case 0u:
            return lhs > rhs;
        case 1u:
            return lhs >= rhs;
        case 2u:
            return lhs < rhs;
        case 3u:
            return lhs <= rhs;
        case 4u:
            return lhs == rhs;
        case 5u:
            return lhs != rhs;
        default:
            return false;
    }
}

// Warp-safe comparison ballot mask returning a 64-bit lane bitmask (high 32 bits
// explicitly zeroed on Wave32 RDNA3/3.5 gfx1151).
__device__ __forceinline__ uint64_t rocm_safe_cmp_mask(
    float lhs,
    float rhs,
    uint32_t cmp_op) {
    const int pred = rocm_safe_cmp_pred(lhs, rhs, cmp_op) ? 1 : 0;
    const uint64_t mask = static_cast<uint64_t>(__ballot(pred));
    return (warpSize == 32) ? (mask & 0xFFFFFFFFULL) : mask;
}

// Portable wavefront sum reduction supporting both Wave32 (blockDim.x=32 on RDNA
// or CDNA) and Wave64 (blockDim.x=64 on CDNA, with an LDS fallback if blockDim.x=64
// is ever launched on a Wave32 target). Must be reached uniformly by all threads in
// the block when blockDim.x > warpSize.
__device__ __forceinline__ float rocm_wave_sum(
    float v,
    uint32_t lane,
    uint32_t sg,
    float *cross_half_smem) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    if (blockDim.x == 64u) {
        if (warpSize == 64) {
            v += __shfl_xor(v, 32, 64);
        } else {
            if (lane == 32u) {
                cross_half_smem[sg] = v;
            }
            __syncthreads();
            if (lane == 0u) {
                v += cross_half_smem[sg];
            }
        }
    }
    return v;
}

// ============================================================================
// 1. Dense FP32 / FP16 / BF16 Indexed Sparse MoE GEMV
// ============================================================================

template <typename T>
__device__ __forceinline__ void indexed_moe_gemv_impl(
    const T *__restrict__ x,
    const T *__restrict__ weights,
    const uint32_t *__restrict__ topk_ids,
    T *__restrict__ out,
    const IndexedMoeGemvParams p) {
    __shared__ float cross_half[ROWS_PER_BLOCK];

    const uint32_t lane = threadIdx.x;       // 0..(wavefront-1)
    const uint32_t sg = threadIdx.y;         // 0..3
    const uint32_t wave_stride = blockDim.x; // 32 (RDNA) or 64 (CDNA)
    const uint32_t n = blockIdx.x * ROWS_PER_BLOCK + sg;
    const uint32_t slot = blockIdx.y;
    const uint32_t tok = blockIdx.z;

    const bool in_bounds = (tok < p.num_tokens) && (slot < p.top_k) && (n < p.out_dim);
    uint64_t out_idx = 0u;
    bool write_zero = false;
    float acc = 0.0f;

    if (in_bounds) {
        const uint64_t route_idx =
            static_cast<uint64_t>(tok) * static_cast<uint64_t>(p.top_k) +
            static_cast<uint64_t>(slot);
        const uint32_t expert_id = topk_ids[route_idx];
        out_idx = route_idx * static_cast<uint64_t>(p.out_dim) + static_cast<uint64_t>(n);

        if (expert_id >= p.num_experts) {
            write_zero = true;
        } else {
            const uint64_t x_row_off = (p.input_per_route != 0u)
                ? (route_idx * static_cast<uint64_t>(p.in_dim))
                : (static_cast<uint64_t>(tok) * static_cast<uint64_t>(p.in_dim));
            const T *x_row = x + x_row_off;
            const T *w_row =
                weights +
                (static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(p.out_dim) +
                 static_cast<uint64_t>(n)) *
                    static_cast<uint64_t>(p.in_dim);

            const bool vec4_ok =
                ((p.in_dim & 3u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(x_row) & TypeTraits<T>::VEC4_ALIGN_MASK) == 0u) &&
                ((reinterpret_cast<uintptr_t>(w_row) & TypeTraits<T>::VEC4_ALIGN_MASK) == 0u);

            if (vec4_ok) {
                const uint32_t vec4_count = p.in_dim >> 2;
                for (uint32_t v = lane; v < vec4_count; v += wave_stride) {
                    const uint32_t k = v << 2;
                    acc += dot4(TypeTraits<T>::load4(x_row + k), TypeTraits<T>::load4(w_row + k));
                }
            } else {
                for (uint32_t k = lane; k < p.in_dim; k += wave_stride) {
                    acc = fmaf(
                        TypeTraits<T>::to_f32(x_row[k]),
                        TypeTraits<T>::to_f32(w_row[k]),
                        acc);
                }
            }
        }
    }

    const float total = rocm_wave_sum(acc, lane, sg, cross_half);
    if (in_bounds && lane == 0u) {
        out[out_idx] = TypeTraits<T>::from_f32(write_zero ? 0.0f : total);
    }
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_gemv_f32_kernel(
    const float *__restrict__ x,
    const float *__restrict__ weights,
    const uint32_t *__restrict__ topk_ids,
    float *__restrict__ out,
    const IndexedMoeGemvParams p) {
    indexed_moe_gemv_impl<float>(x, weights, topk_ids, out, p);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_gemv_f16_kernel(
    const __half *__restrict__ x,
    const __half *__restrict__ weights,
    const uint32_t *__restrict__ topk_ids,
    __half *__restrict__ out,
    const IndexedMoeGemvParams p) {
    indexed_moe_gemv_impl<__half>(x, weights, topk_ids, out, p);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_gemv_bf16_kernel(
    const __hip_bfloat16 *__restrict__ x,
    const __hip_bfloat16 *__restrict__ weights,
    const uint32_t *__restrict__ topk_ids,
    __hip_bfloat16 *__restrict__ out,
    const IndexedMoeGemvParams p) {
    indexed_moe_gemv_impl<__hip_bfloat16>(x, weights, topk_ids, out, p);
}

// ============================================================================
// 2. Fused SwiGLU Activation & Top-K Weighted Scatter-Add Combine
// ============================================================================

template <typename T>
__device__ __forceinline__ void indexed_moe_swiglu_act_impl(
    const T *__restrict__ gate,
    const T *__restrict__ up,
    T *__restrict__ out,
    const IndexedMoeSwigluParams p) {
    const uint64_t gid =
        static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
        static_cast<uint64_t>(threadIdx.x);
    const uint64_t total =
        static_cast<uint64_t>(p.num_tokens) *
        static_cast<uint64_t>(p.top_k) *
        static_cast<uint64_t>(p.dim);
    if (gid >= total) {
        return;
    }
    const float val = swiglu_elem_f32(
        TypeTraits<T>::to_f32(gate[gid]),
        TypeTraits<T>::to_f32(up[gid]),
        p.has_limit,
        p.swiglu_limit);
    out[gid] = TypeTraits<T>::from_f32(val);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_swiglu_act_f32_kernel(
    const float *__restrict__ gate,
    const float *__restrict__ up,
    float *__restrict__ out,
    const IndexedMoeSwigluParams p) {
    indexed_moe_swiglu_act_impl<float>(gate, up, out, p);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_swiglu_act_f16_kernel(
    const __half *__restrict__ gate,
    const __half *__restrict__ up,
    __half *__restrict__ out,
    const IndexedMoeSwigluParams p) {
    indexed_moe_swiglu_act_impl<__half>(gate, up, out, p);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_swiglu_act_bf16_kernel(
    const __hip_bfloat16 *__restrict__ gate,
    const __hip_bfloat16 *__restrict__ up,
    __hip_bfloat16 *__restrict__ out,
    const IndexedMoeSwigluParams p) {
    indexed_moe_swiglu_act_impl<__hip_bfloat16>(gate, up, out, p);
}

template <typename T>
__device__ __forceinline__ void indexed_moe_swiglu_combine_impl(
    const T *__restrict__ gate,
    const T *__restrict__ up,
    const float *__restrict__ topk_weights,
    T *__restrict__ out,
    const IndexedMoeSwigluParams p) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (tok >= p.num_tokens || d >= p.dim) {
        return;
    }

    float acc = 0.0f;
    const uint64_t tok_slot_base = static_cast<uint64_t>(tok) * static_cast<uint64_t>(p.top_k);
    for (uint32_t s = 0u; s < p.top_k; ++s) {
        const float w = topk_weights[tok_slot_base + static_cast<uint64_t>(s)];
        if (w == 0.0f) {
            continue;
        }
        const uint64_t elem_idx =
            (tok_slot_base + static_cast<uint64_t>(s)) * static_cast<uint64_t>(p.dim) +
            static_cast<uint64_t>(d);
        float val = TypeTraits<T>::to_f32(gate[elem_idx]);
        if (p.apply_swiglu != 0u) {
            val = swiglu_elem_f32(
                val,
                TypeTraits<T>::to_f32(up[elem_idx]),
                p.has_limit,
                p.swiglu_limit);
        }
        acc = fmaf(w, val, acc);
    }

    out[static_cast<uint64_t>(tok) * static_cast<uint64_t>(p.dim) + static_cast<uint64_t>(d)] =
        TypeTraits<T>::from_f32(acc);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_swiglu_combine_f32_kernel(
    const float *__restrict__ gate,
    const float *__restrict__ up,
    const float *__restrict__ topk_weights,
    float *__restrict__ out,
    const IndexedMoeSwigluParams p) {
    indexed_moe_swiglu_combine_impl<float>(gate, up, topk_weights, out, p);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_swiglu_combine_f16_kernel(
    const __half *__restrict__ gate,
    const __half *__restrict__ up,
    const float *__restrict__ topk_weights,
    __half *__restrict__ out,
    const IndexedMoeSwigluParams p) {
    indexed_moe_swiglu_combine_impl<__half>(gate, up, topk_weights, out, p);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_swiglu_combine_bf16_kernel(
    const __hip_bfloat16 *__restrict__ gate,
    const __hip_bfloat16 *__restrict__ up,
    const float *__restrict__ topk_weights,
    __hip_bfloat16 *__restrict__ out,
    const IndexedMoeSwigluParams p) {
    indexed_moe_swiglu_combine_impl<__hip_bfloat16>(gate, up, topk_weights, out, p);
}

// ============================================================================
// 3. MLX Affine Q4 (group_size = 64) Fused Dequant + Dot Indexed Expert GEMV
// ============================================================================

template <typename T>
__device__ __forceinline__ void indexed_moe_q4_group64_impl(
    const T *__restrict__ x,
    const uint32_t *__restrict__ w_q,
    const T *__restrict__ scales,
    const T *__restrict__ biases,
    const uint32_t *__restrict__ topk_ids,
    T *__restrict__ out,
    const IndexedMoeQ4Group64Params p) {
    __shared__ float cross_half[ROWS_PER_BLOCK];

    const uint32_t lane = threadIdx.x;            // 0..(wavefront-1)
    const uint32_t sg = threadIdx.y;              // 0..3
    const uint32_t n = blockIdx.x * ROWS_PER_BLOCK + sg;
    const uint32_t slot = blockIdx.y;
    const uint32_t tok = blockIdx.z;

    const bool in_bounds = (tok < p.num_tokens) && (slot < p.top_k) && (n < p.out_dim);
    uint64_t out_idx = 0u;
    bool write_zero = false;
    float acc = 0.0f;

    if (in_bounds) {
        const uint64_t route_idx =
            static_cast<uint64_t>(tok) * static_cast<uint64_t>(p.top_k) +
            static_cast<uint64_t>(slot);
        const uint32_t expert_id = topk_ids[route_idx];
        out_idx = route_idx * static_cast<uint64_t>(p.out_dim) + static_cast<uint64_t>(n);

        if (expert_id >= p.num_experts) {
            write_zero = true;
        } else {
            const uint64_t x_row_off = (p.input_per_route != 0u)
                ? (route_idx * static_cast<uint64_t>(p.in_dim))
                : (static_cast<uint64_t>(tok) * static_cast<uint64_t>(p.in_dim));
            const T *x_row = x + x_row_off;

            const uint64_t expert_row =
                static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(p.out_dim) +
                static_cast<uint64_t>(n);
            const uint32_t *w_row = w_q + expert_row * static_cast<uint64_t>(p.packed_words);
            const T *s_row = scales + expert_row * static_cast<uint64_t>(p.num_groups);
            const T *b_row = biases + expert_row * static_cast<uint64_t>(p.num_groups);

            // 8 lanes per 64-element group (1 u32 word = 8 x 4-bit nibbles per lane).
            // Wave32 (32 lanes): 4 groups (256 elements) per iteration.
            // Wave64 (64 lanes): 8 groups (512 elements) per iteration.
            const uint32_t lane_in_group = lane & 7u;
            const uint32_t group_in_wave = lane >> 3;
            const uint32_t groups_per_iter = blockDim.x >> 3;
            const bool x_vec4_aligned =
                (reinterpret_cast<uintptr_t>(x_row) & TypeTraits<T>::VEC4_ALIGN_MASK) == 0u;

            for (uint32_t g = group_in_wave; g < p.num_groups; g += groups_per_iter) {
                const uint32_t packed =
                    w_row[static_cast<uint64_t>(g) * static_cast<uint64_t>(Q4_PER_U32) +
                          static_cast<uint64_t>(lane_in_group)];
                const float sc = TypeTraits<T>::to_f32(s_row[g]);
                const float bi = TypeTraits<T>::to_f32(b_row[g]);

                const T *x_ptr = x_row +
                                 static_cast<uint64_t>(g) * static_cast<uint64_t>(Q4_GROUP_SIZE) +
                                 static_cast<uint64_t>(lane_in_group) * static_cast<uint64_t>(Q4_PER_U32);

                float4 x0;
                float4 x1;
                if (x_vec4_aligned) {
                    x0 = TypeTraits<T>::load4(x_ptr);
                    x1 = TypeTraits<T>::load4(x_ptr + 4);
                } else {
                    x0 = make_float4(
                        TypeTraits<T>::to_f32(x_ptr[0]),
                        TypeTraits<T>::to_f32(x_ptr[1]),
                        TypeTraits<T>::to_f32(x_ptr[2]),
                        TypeTraits<T>::to_f32(x_ptr[3]));
                    x1 = make_float4(
                        TypeTraits<T>::to_f32(x_ptr[4]),
                        TypeTraits<T>::to_f32(x_ptr[5]),
                        TypeTraits<T>::to_f32(x_ptr[6]),
                        TypeTraits<T>::to_f32(x_ptr[7]));
                }

                const float4 q0 = make_float4(
                    static_cast<float>(packed & 0xFu),
                    static_cast<float>((packed >> 4u) & 0xFu),
                    static_cast<float>((packed >> 8u) & 0xFu),
                    static_cast<float>((packed >> 12u) & 0xFu));
                const float4 q1 = make_float4(
                    static_cast<float>((packed >> 16u) & 0xFu),
                    static_cast<float>((packed >> 20u) & 0xFu),
                    static_cast<float>((packed >> 24u) & 0xFu),
                    static_cast<float>((packed >> 28u) & 0xFu));

                const float qdot = dot4(x0, q0) + dot4(x1, q1);
                const float xsum = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                acc = fmaf(sc, qdot, fmaf(bi, xsum, acc));
            }
        }
    }

    const float total = rocm_wave_sum(acc, lane, sg, cross_half);
    if (in_bounds && lane == 0u) {
        out[out_idx] = TypeTraits<T>::from_f32(write_zero ? 0.0f : total);
    }
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_q4_group64_f32_kernel(
    const float *__restrict__ x,
    const uint32_t *__restrict__ w_q,
    const float *__restrict__ scales,
    const float *__restrict__ biases,
    const uint32_t *__restrict__ topk_ids,
    float *__restrict__ out,
    const IndexedMoeQ4Group64Params p) {
    indexed_moe_q4_group64_impl<float>(x, w_q, scales, biases, topk_ids, out, p);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_q4_group64_f16_kernel(
    const __half *__restrict__ x,
    const uint32_t *__restrict__ w_q,
    const __half *__restrict__ scales,
    const __half *__restrict__ biases,
    const uint32_t *__restrict__ topk_ids,
    __half *__restrict__ out,
    const IndexedMoeQ4Group64Params p) {
    indexed_moe_q4_group64_impl<__half>(x, w_q, scales, biases, topk_ids, out, p);
}

__global__ __launch_bounds__(256) void rocm_indexed_moe_q4_group64_bf16_kernel(
    const __hip_bfloat16 *__restrict__ x,
    const uint32_t *__restrict__ w_q,
    const __hip_bfloat16 *__restrict__ scales,
    const __hip_bfloat16 *__restrict__ biases,
    const uint32_t *__restrict__ topk_ids,
    __hip_bfloat16 *__restrict__ out,
    const IndexedMoeQ4Group64Params p) {
    indexed_moe_q4_group64_impl<__hip_bfloat16>(x, w_q, scales, biases, topk_ids, out, p);
}

// ============================================================================
// 4. Warp-Safe Row Max & Compare Mask Kernels (gfx1151 missing cmp/max guard)
// ============================================================================

__global__ __launch_bounds__(256) void rocm_safe_row_max_cmp_kernel(
    const float *__restrict__ logits,
    float *__restrict__ row_max_out,
    uint64_t *__restrict__ cmp_mask_out,
    const uint32_t num_rows,
    const uint32_t row_width,
    const float threshold,
    const uint32_t cmp_op) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t wf = blockDim.x;
    if (row >= num_rows) {
        return;
    }

    const float *row_ptr = logits + static_cast<uint64_t>(row) * static_cast<uint64_t>(row_width);
    float local_max = -INFINITY;
    for (uint32_t c = lane; c < row_width; c += wf) {
        local_max = rocm_safe_fmax(local_max, row_ptr[c]);
    }
    const float wave_max = rocm_safe_max_reduce(local_max, wf);
    const float lane_val = (lane < row_width) ? row_ptr[lane] : -INFINITY;
    const uint64_t mask = rocm_safe_cmp_mask(lane_val, threshold, cmp_op);

    if (lane == 0u) {
        if (row_max_out != nullptr) {
            row_max_out[row] = wave_max;
        }
        if (cmp_mask_out != nullptr) {
            cmp_mask_out[row] = mask;
        }
    }
}

static inline uint32_t normalize_wavefront(uint32_t wavefront_size) {
    return (wavefront_size == 64u) ? 64u : 32u;
}

} // namespace rocm_moe

// ============================================================================
// Extern "C" Host Launch Entrypoints
// ============================================================================

extern "C" int32_t rocm_indexed_moe_gemv_f32(
    const void *x,
    const void *weights,
    const uint32_t *topk_ids,
    void *out,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t input_per_route,
    uint32_t wavefront_size,
    int64_t stream) {
    if (num_tokens == 0u || top_k == 0u || out_dim == 0u) {
        return 0;
    }
    const uint32_t wf = rocm_moe::normalize_wavefront(wavefront_size);
    const dim3 grid(
        (out_dim + rocm_moe::ROWS_PER_BLOCK - 1u) / rocm_moe::ROWS_PER_BLOCK,
        top_k,
        num_tokens);
    const dim3 block(wf, rocm_moe::ROWS_PER_BLOCK, 1u);
    const rocm_moe::IndexedMoeGemvParams p{
        num_tokens, num_experts, top_k, out_dim, in_dim, input_per_route};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_gemv_f32_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const float *>(x),
        reinterpret_cast<const float *>(weights),
        topk_ids,
        reinterpret_cast<float *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_gemv_f16(
    const void *x,
    const void *weights,
    const uint32_t *topk_ids,
    void *out,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t input_per_route,
    uint32_t wavefront_size,
    int64_t stream) {
    if (num_tokens == 0u || top_k == 0u || out_dim == 0u) {
        return 0;
    }
    const uint32_t wf = rocm_moe::normalize_wavefront(wavefront_size);
    const dim3 grid(
        (out_dim + rocm_moe::ROWS_PER_BLOCK - 1u) / rocm_moe::ROWS_PER_BLOCK,
        top_k,
        num_tokens);
    const dim3 block(wf, rocm_moe::ROWS_PER_BLOCK, 1u);
    const rocm_moe::IndexedMoeGemvParams p{
        num_tokens, num_experts, top_k, out_dim, in_dim, input_per_route};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_gemv_f16_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const __half *>(x),
        reinterpret_cast<const __half *>(weights),
        topk_ids,
        reinterpret_cast<__half *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_gemv_bf16(
    const void *x,
    const void *weights,
    const uint32_t *topk_ids,
    void *out,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t input_per_route,
    uint32_t wavefront_size,
    int64_t stream) {
    if (num_tokens == 0u || top_k == 0u || out_dim == 0u) {
        return 0;
    }
    const uint32_t wf = rocm_moe::normalize_wavefront(wavefront_size);
    const dim3 grid(
        (out_dim + rocm_moe::ROWS_PER_BLOCK - 1u) / rocm_moe::ROWS_PER_BLOCK,
        top_k,
        num_tokens);
    const dim3 block(wf, rocm_moe::ROWS_PER_BLOCK, 1u);
    const rocm_moe::IndexedMoeGemvParams p{
        num_tokens, num_experts, top_k, out_dim, in_dim, input_per_route};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_gemv_bf16_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const __hip_bfloat16 *>(x),
        reinterpret_cast<const __hip_bfloat16 *>(weights),
        topk_ids,
        reinterpret_cast<__hip_bfloat16 *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_swiglu_act_f32(
    const void *gate,
    const void *up,
    void *out,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t dim,
    uint32_t has_limit,
    float swiglu_limit,
    int64_t stream) {
    const uint64_t total =
        static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(top_k) * static_cast<uint64_t>(dim);
    if (total == 0u) {
        return 0;
    }
    const uint32_t grid_x =
        static_cast<uint32_t>((total + rocm_moe::COMBINE_BLOCK - 1u) / rocm_moe::COMBINE_BLOCK);
    const rocm_moe::IndexedMoeSwigluParams p{num_tokens, top_k, dim, 1u, has_limit, swiglu_limit};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_swiglu_act_f32_kernel,
        dim3(grid_x, 1u, 1u),
        dim3(rocm_moe::COMBINE_BLOCK, 1u, 1u),
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const float *>(gate),
        reinterpret_cast<const float *>(up),
        reinterpret_cast<float *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_swiglu_act_f16(
    const void *gate,
    const void *up,
    void *out,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t dim,
    uint32_t has_limit,
    float swiglu_limit,
    int64_t stream) {
    const uint64_t total =
        static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(top_k) * static_cast<uint64_t>(dim);
    if (total == 0u) {
        return 0;
    }
    const uint32_t grid_x =
        static_cast<uint32_t>((total + rocm_moe::COMBINE_BLOCK - 1u) / rocm_moe::COMBINE_BLOCK);
    const rocm_moe::IndexedMoeSwigluParams p{num_tokens, top_k, dim, 1u, has_limit, swiglu_limit};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_swiglu_act_f16_kernel,
        dim3(grid_x, 1u, 1u),
        dim3(rocm_moe::COMBINE_BLOCK, 1u, 1u),
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const __half *>(gate),
        reinterpret_cast<const __half *>(up),
        reinterpret_cast<__half *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_swiglu_act_bf16(
    const void *gate,
    const void *up,
    void *out,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t dim,
    uint32_t has_limit,
    float swiglu_limit,
    int64_t stream) {
    const uint64_t total =
        static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(top_k) * static_cast<uint64_t>(dim);
    if (total == 0u) {
        return 0;
    }
    const uint32_t grid_x =
        static_cast<uint32_t>((total + rocm_moe::COMBINE_BLOCK - 1u) / rocm_moe::COMBINE_BLOCK);
    const rocm_moe::IndexedMoeSwigluParams p{num_tokens, top_k, dim, 1u, has_limit, swiglu_limit};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_swiglu_act_bf16_kernel,
        dim3(grid_x, 1u, 1u),
        dim3(rocm_moe::COMBINE_BLOCK, 1u, 1u),
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const __hip_bfloat16 *>(gate),
        reinterpret_cast<const __hip_bfloat16 *>(up),
        reinterpret_cast<__hip_bfloat16 *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_swiglu_combine_f32(
    const void *gate,
    const void *up,
    const float *topk_weights,
    void *out,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t dim,
    uint32_t apply_swiglu,
    uint32_t has_limit,
    float swiglu_limit,
    int64_t stream) {
    if (num_tokens == 0u || dim == 0u) {
        return 0;
    }
    const dim3 grid(
        (dim + rocm_moe::COMBINE_BLOCK - 1u) / rocm_moe::COMBINE_BLOCK,
        num_tokens,
        1u);
    const dim3 block(rocm_moe::COMBINE_BLOCK, 1u, 1u);
    const rocm_moe::IndexedMoeSwigluParams p{
        num_tokens, top_k, dim, apply_swiglu, has_limit, swiglu_limit};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_swiglu_combine_f32_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const float *>(gate),
        reinterpret_cast<const float *>(up),
        topk_weights,
        reinterpret_cast<float *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_swiglu_combine_f16(
    const void *gate,
    const void *up,
    const float *topk_weights,
    void *out,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t dim,
    uint32_t apply_swiglu,
    uint32_t has_limit,
    float swiglu_limit,
    int64_t stream) {
    if (num_tokens == 0u || dim == 0u) {
        return 0;
    }
    const dim3 grid(
        (dim + rocm_moe::COMBINE_BLOCK - 1u) / rocm_moe::COMBINE_BLOCK,
        num_tokens,
        1u);
    const dim3 block(rocm_moe::COMBINE_BLOCK, 1u, 1u);
    const rocm_moe::IndexedMoeSwigluParams p{
        num_tokens, top_k, dim, apply_swiglu, has_limit, swiglu_limit};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_swiglu_combine_f16_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const __half *>(gate),
        reinterpret_cast<const __half *>(up),
        topk_weights,
        reinterpret_cast<__half *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_swiglu_combine_bf16(
    const void *gate,
    const void *up,
    const float *topk_weights,
    void *out,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t dim,
    uint32_t apply_swiglu,
    uint32_t has_limit,
    float swiglu_limit,
    int64_t stream) {
    if (num_tokens == 0u || dim == 0u) {
        return 0;
    }
    const dim3 grid(
        (dim + rocm_moe::COMBINE_BLOCK - 1u) / rocm_moe::COMBINE_BLOCK,
        num_tokens,
        1u);
    const dim3 block(rocm_moe::COMBINE_BLOCK, 1u, 1u);
    const rocm_moe::IndexedMoeSwigluParams p{
        num_tokens, top_k, dim, apply_swiglu, has_limit, swiglu_limit};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_swiglu_combine_bf16_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const __hip_bfloat16 *>(gate),
        reinterpret_cast<const __hip_bfloat16 *>(up),
        topk_weights,
        reinterpret_cast<__hip_bfloat16 *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_q4_group64_f32(
    const void *x,
    const uint32_t *w_q,
    const void *scales,
    const void *biases,
    const uint32_t *topk_ids,
    void *out,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t num_groups,
    uint32_t packed_words,
    uint32_t input_per_route,
    uint32_t wavefront_size,
    int64_t stream) {
    if (num_tokens == 0u || top_k == 0u || out_dim == 0u) {
        return 0;
    }
    const uint32_t wf = rocm_moe::normalize_wavefront(wavefront_size);
    const dim3 grid(
        (out_dim + rocm_moe::ROWS_PER_BLOCK - 1u) / rocm_moe::ROWS_PER_BLOCK,
        top_k,
        num_tokens);
    const dim3 block(wf, rocm_moe::ROWS_PER_BLOCK, 1u);
    const rocm_moe::IndexedMoeQ4Group64Params p{
        num_tokens, num_experts, top_k, out_dim, in_dim, num_groups, packed_words, input_per_route};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_q4_group64_f32_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const float *>(x),
        w_q,
        reinterpret_cast<const float *>(scales),
        reinterpret_cast<const float *>(biases),
        topk_ids,
        reinterpret_cast<float *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_q4_group64_f16(
    const void *x,
    const uint32_t *w_q,
    const void *scales,
    const void *biases,
    const uint32_t *topk_ids,
    void *out,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t num_groups,
    uint32_t packed_words,
    uint32_t input_per_route,
    uint32_t wavefront_size,
    int64_t stream) {
    if (num_tokens == 0u || top_k == 0u || out_dim == 0u) {
        return 0;
    }
    const uint32_t wf = rocm_moe::normalize_wavefront(wavefront_size);
    const dim3 grid(
        (out_dim + rocm_moe::ROWS_PER_BLOCK - 1u) / rocm_moe::ROWS_PER_BLOCK,
        top_k,
        num_tokens);
    const dim3 block(wf, rocm_moe::ROWS_PER_BLOCK, 1u);
    const rocm_moe::IndexedMoeQ4Group64Params p{
        num_tokens, num_experts, top_k, out_dim, in_dim, num_groups, packed_words, input_per_route};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_q4_group64_f16_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const __half *>(x),
        w_q,
        reinterpret_cast<const __half *>(scales),
        reinterpret_cast<const __half *>(biases),
        topk_ids,
        reinterpret_cast<__half *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_indexed_moe_q4_group64_bf16(
    const void *x,
    const uint32_t *w_q,
    const void *scales,
    const void *biases,
    const uint32_t *topk_ids,
    void *out,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t num_groups,
    uint32_t packed_words,
    uint32_t input_per_route,
    uint32_t wavefront_size,
    int64_t stream) {
    if (num_tokens == 0u || top_k == 0u || out_dim == 0u) {
        return 0;
    }
    const uint32_t wf = rocm_moe::normalize_wavefront(wavefront_size);
    const dim3 grid(
        (out_dim + rocm_moe::ROWS_PER_BLOCK - 1u) / rocm_moe::ROWS_PER_BLOCK,
        top_k,
        num_tokens);
    const dim3 block(wf, rocm_moe::ROWS_PER_BLOCK, 1u);
    const rocm_moe::IndexedMoeQ4Group64Params p{
        num_tokens, num_experts, top_k, out_dim, in_dim, num_groups, packed_words, input_per_route};
    hipLaunchKernelGGL(
        rocm_moe::rocm_indexed_moe_q4_group64_bf16_kernel,
        grid,
        block,
        0,
        reinterpret_cast<hipStream_t>(stream),
        reinterpret_cast<const __hip_bfloat16 *>(x),
        w_q,
        reinterpret_cast<const __hip_bfloat16 *>(scales),
        reinterpret_cast<const __hip_bfloat16 *>(biases),
        topk_ids,
        reinterpret_cast<__hip_bfloat16 *>(out),
        p);
    return static_cast<int32_t>(hipGetLastError());
}

extern "C" int32_t rocm_safe_row_max_cmp_f32(
    const float *logits,
    float *row_max_out,
    uint64_t *cmp_mask_out,
    uint32_t num_rows,
    uint32_t row_width,
    float threshold,
    uint32_t cmp_op,
    uint32_t wavefront_size,
    int64_t stream) {
    if (num_rows == 0u || row_width == 0u) {
        return 0;
    }
    const uint32_t wf = rocm_moe::normalize_wavefront(wavefront_size);
    hipLaunchKernelGGL(
        rocm_moe::rocm_safe_row_max_cmp_kernel,
        dim3(num_rows, 1u, 1u),
        dim3(wf, 1u, 1u),
        0,
        reinterpret_cast<hipStream_t>(stream),
        logits,
        row_max_out,
        cmp_mask_out,
        num_rows,
        row_width,
        threshold,
        cmp_op);
    return static_cast<int32_t>(hipGetLastError());
}
