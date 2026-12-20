// Native Apple Metal Fused Sparse MoE Kernels for hanzo-engine.
//
// Targets 256-expert top_k=8 (Zen 7 / Zen 8 / Satori) and general sparse MoE
// decode & batched-token execution on Apple Silicon with zero host syncs:
//
// 1. `indexed_moe_gemv_{f32,f16,bf16}`:
//    Indexed sparse expert GEMV / grouped matvec over canonical ENK weights
//    `[num_experts, out_dim, in_dim]`. Supports shared per-token inputs
//    (`input_per_route = 0`, gate/up projections) and per-route inputs
//    (`input_per_route = 1`, down projection).
//    Grid:        (ceil(out_dim / 4), top_k, num_tokens)
//    Threadgroup: (32, 4, 1)  — 4 simdgroups, 1 output row per simdgroup.
//
// 2. `indexed_moe_swiglu_act_{f32,f16,bf16}` & `indexed_moe_swiglu_combine{,_f16,_bf16}`:
//    Fused SiLU(gate) * up with optional DeepSeek-V4 / Zen 7 SwiGLU clamping
//    (`gate <= limit`, `up in [-limit, limit]`) and race-free top-k weighted
//    scatter-add combine into `[num_tokens, dim]`.
//
// 3. `indexed_moe_q4_group64{,_f16,_bf16}`:
//    Fused MLX affine 4-bit (`group_size = 64`) dequantize + dot indexed expert
//    matvec matching `hanzo-quant` AFQ (`AfqBits::Four`, `AfqGroupSize::Med`)
//    and `Zen7-35B-A3B-mlx-4bit` storage (`w_q: [E, N, K/8] u32`,
//    `scales/biases: [E, N, K/64]`).
//    8 lanes cooperatively process one 64-element group (1 coalesced u32 word
//    = 8 nibbles per lane -> 4 groups / 256 elements per simdgroup iteration).

#include <metal_stdlib>
using namespace metal;

struct IndexedMoeGemvParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint out_dim;
    uint in_dim;
    uint input_per_route;
};

struct IndexedMoeSwigluParams {
    uint num_tokens;
    uint top_k;
    uint dim;
    uint apply_swiglu;
    uint has_limit;
    float swiglu_limit;
};

struct IndexedMoeQ4Group64Params {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint out_dim;
    uint in_dim;
    uint num_groups;
    uint packed_words;
    uint input_per_route;
};

static inline float indexed_moe_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float indexed_moe_swiglu_elem(
    float g,
    float u,
    uint has_limit,
    float limit)
{
    if (has_limit != 0u) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    return indexed_moe_silu(g) * u;
}

// ============================================================================
// 1. Dense FP32 / FP16 / BF16 Indexed Sparse MoE GEMV
// ============================================================================

template <typename T, typename T4>
static inline void indexed_moe_gemv_impl(
    const device T *x,
    const device T *weights,
    const device uint *topk_ids,
    device T *out,
    constant IndexedMoeGemvParams &p,
    uint3 tgpig,
    uint3 tpitg)
{
    constexpr uint ROWS_PER_TG = 4u;
    const uint lane = tpitg.x; // 0..31
    const uint sg = tpitg.y;   // 0..3
    const uint n = tgpig.x * ROWS_PER_TG + sg;
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;

    // Simdgroup-uniform bounds guard.
    if (tok >= p.num_tokens || slot >= p.top_k || n >= p.out_dim) {
        return;
    }

    const ulong route_idx = (ulong)tok * (ulong)p.top_k + (ulong)slot;
    const uint expert_id = topk_ids[route_idx];
    const ulong out_idx = route_idx * (ulong)p.out_dim + (ulong)n;

    if (expert_id >= p.num_experts) {
        if (lane == 0u) {
            out[out_idx] = T(0.0f);
        }
        return;
    }

    const ulong x_row_off = (p.input_per_route != 0u)
        ? (route_idx * (ulong)p.in_dim)
        : ((ulong)tok * (ulong)p.in_dim);
    const device T *x_row = x + x_row_off;
    const device T *w_row =
        weights + ((ulong)expert_id * (ulong)p.out_dim + (ulong)n) * (ulong)p.in_dim;

    float acc = 0.0f;
    if ((p.in_dim & 3u) == 0u) {
        const uint vec4_count = p.in_dim >> 2;
        const device T4 *x4 = (const device T4 *)x_row;
        const device T4 *w4 = (const device T4 *)w_row;
        for (uint v = lane; v < vec4_count; v += 32u) {
            acc += dot(float4(x4[v]), float4(w4[v]));
        }
    } else {
        for (uint k = lane; k < p.in_dim; k += 32u) {
            acc = fma(float(x_row[k]), float(w_row[k]), acc);
        }
    }

    const float total = simd_sum(acc);
    if (lane == 0u) {
        out[out_idx] = T(total);
    }
}

[[kernel]] void indexed_moe_gemv_f32(
    const device float *x [[buffer(0)]],
    const device float *weights [[buffer(1)]],
    const device uint *topk_ids [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant IndexedMoeGemvParams &p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    indexed_moe_gemv_impl<float, float4>(x, weights, topk_ids, out, p, tgpig, tpitg);
}

[[kernel]] void indexed_moe_gemv_f16(
    const device half *x [[buffer(0)]],
    const device half *weights [[buffer(1)]],
    const device uint *topk_ids [[buffer(2)]],
    device half *out [[buffer(3)]],
    constant IndexedMoeGemvParams &p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    indexed_moe_gemv_impl<half, half4>(x, weights, topk_ids, out, p, tgpig, tpitg);
}

#if defined(__HAVE_BFLOAT__)
[[kernel]] void indexed_moe_gemv_bf16(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *weights [[buffer(1)]],
    const device uint *topk_ids [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant IndexedMoeGemvParams &p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    indexed_moe_gemv_impl<bfloat, bfloat4>(x, weights, topk_ids, out, p, tgpig, tpitg);
}
#endif

// ============================================================================
// 2. Fused SwiGLU Activation & Top-K Weighted Scatter-Add Combine
// ============================================================================

template <typename T>
static inline void indexed_moe_swiglu_act_impl(
    const device T *gate,
    const device T *up,
    device T *out,
    constant IndexedMoeSwigluParams &p,
    uint gid)
{
    const ulong total = (ulong)p.num_tokens * (ulong)p.top_k * (ulong)p.dim;
    if ((ulong)gid >= total) {
        return;
    }
    const float val = indexed_moe_swiglu_elem(
        float(gate[gid]),
        float(up[gid]),
        p.has_limit,
        p.swiglu_limit
    );
    out[gid] = T(val);
}

[[kernel]] void indexed_moe_swiglu_act_f32(
    const device float *gate [[buffer(0)]],
    const device float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant IndexedMoeSwigluParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    indexed_moe_swiglu_act_impl<float>(gate, up, out, p, gid);
}

[[kernel]] void indexed_moe_swiglu_act_f16(
    const device half *gate [[buffer(0)]],
    const device half *up [[buffer(1)]],
    device half *out [[buffer(2)]],
    constant IndexedMoeSwigluParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    indexed_moe_swiglu_act_impl<half>(gate, up, out, p, gid);
}

#if defined(__HAVE_BFLOAT__)
[[kernel]] void indexed_moe_swiglu_act_bf16(
    const device bfloat *gate [[buffer(0)]],
    const device bfloat *up [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant IndexedMoeSwigluParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    indexed_moe_swiglu_act_impl<bfloat>(gate, up, out, p, gid);
}
#endif

template <typename T>
static inline void indexed_moe_swiglu_combine_impl(
    const device T *gate,
    const device T *up,
    const device float *topk_weights,
    device T *out,
    constant IndexedMoeSwigluParams &p,
    uint2 gid)
{
    const uint d = gid.x;
    const uint tok = gid.y;
    if (tok >= p.num_tokens || d >= p.dim) {
        return;
    }

    float acc = 0.0f;
    const ulong tok_slot_base = (ulong)tok * (ulong)p.top_k;
    for (uint s = 0u; s < p.top_k; ++s) {
        const float w = topk_weights[tok_slot_base + (ulong)s];
        if (w == 0.0f) {
            continue;
        }
        const ulong elem_idx = (tok_slot_base + (ulong)s) * (ulong)p.dim + (ulong)d;
        float val = float(gate[elem_idx]);
        if (p.apply_swiglu != 0u) {
            val = indexed_moe_swiglu_elem(val, float(up[elem_idx]), p.has_limit, p.swiglu_limit);
        }
        acc = fma(w, val, acc);
    }

    out[(ulong)tok * (ulong)p.dim + (ulong)d] = T(acc);
}

[[kernel]] void indexed_moe_swiglu_combine(
    const device float *gate [[buffer(0)]],
    const device float *up [[buffer(1)]],
    const device float *topk_weights [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant IndexedMoeSwigluParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    indexed_moe_swiglu_combine_impl<float>(gate, up, topk_weights, out, p, gid);
}

[[kernel]] void indexed_moe_swiglu_combine_f16(
    const device half *gate [[buffer(0)]],
    const device half *up [[buffer(1)]],
    const device float *topk_weights [[buffer(2)]],
    device half *out [[buffer(3)]],
    constant IndexedMoeSwigluParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    indexed_moe_swiglu_combine_impl<half>(gate, up, topk_weights, out, p, gid);
}

#if defined(__HAVE_BFLOAT__)
[[kernel]] void indexed_moe_swiglu_combine_bf16(
    const device bfloat *gate [[buffer(0)]],
    const device bfloat *up [[buffer(1)]],
    const device float *topk_weights [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant IndexedMoeSwigluParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    indexed_moe_swiglu_combine_impl<bfloat>(gate, up, topk_weights, out, p, gid);
}
#endif

// ============================================================================
// 3. MLX Affine Q4 (group_size = 64) Fused Dequant + Dot Indexed Expert GEMV
// ============================================================================

template <typename T, typename T4>
static inline void indexed_moe_q4_group64_impl(
    const device T *x,
    const device uint *w_q,
    const device T *scales,
    const device T *biases,
    const device uint *topk_ids,
    device T *out,
    constant IndexedMoeQ4Group64Params &p,
    uint3 tgpig,
    uint3 tpitg)
{
    constexpr uint ROWS_PER_TG = 4u;
    const uint lane = tpitg.x;          // 0..31
    const uint sg = tpitg.y;            // 0..3
    const uint n = tgpig.x * ROWS_PER_TG + sg;
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;

    // Simdgroup-uniform bounds guard.
    if (tok >= p.num_tokens || slot >= p.top_k || n >= p.out_dim) {
        return;
    }

    const ulong route_idx = (ulong)tok * (ulong)p.top_k + (ulong)slot;
    const uint expert_id = topk_ids[route_idx];
    const ulong out_idx = route_idx * (ulong)p.out_dim + (ulong)n;

    if (expert_id >= p.num_experts) {
        if (lane == 0u) {
            out[out_idx] = T(0.0f);
        }
        return;
    }

    const ulong x_row_off = (p.input_per_route != 0u)
        ? (route_idx * (ulong)p.in_dim)
        : ((ulong)tok * (ulong)p.in_dim);
    const device T *x_row = x + x_row_off;

    const ulong expert_row = (ulong)expert_id * (ulong)p.out_dim + (ulong)n;
    const device uint *w_row = w_q + expert_row * (ulong)p.packed_words;
    const device T *s_row = scales + expert_row * (ulong)p.num_groups;
    const device T *b_row = biases + expert_row * (ulong)p.num_groups;

    // 8 lanes per 64-element group (1 u32 word = 8 x 4-bit nibbles per lane).
    // 32 lanes process 4 groups (256 elements) per stride with coalesced 128B loads.
    const uint lane_in_group = lane & 7u;
    const uint group_in_simd = lane >> 3;

    float acc = 0.0f;
    for (uint g = group_in_simd; g < p.num_groups; g += 4u) {
        const uint packed = w_row[(ulong)g * 8ul + (ulong)lane_in_group];
        const float sc = float(s_row[g]);
        const float bi = float(b_row[g]);

        const device T4 *x_vec =
            (const device T4 *)(x_row + (ulong)g * 64ul + (ulong)lane_in_group * 8ul);
        const float4 x0 = float4(x_vec[0]);
        const float4 x1 = float4(x_vec[1]);

        const float4 q0 = float4(
            float(packed & 0xFu),
            float((packed >> 4u) & 0xFu),
            float((packed >> 8u) & 0xFu),
            float((packed >> 12u) & 0xFu)
        );
        const float4 q1 = float4(
            float((packed >> 16u) & 0xFu),
            float((packed >> 20u) & 0xFu),
            float((packed >> 24u) & 0xFu),
            float((packed >> 28u) & 0xFu)
        );

        const float qdot = dot(x0, q0) + dot(x1, q1);
        const float xsum = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
        acc = fma(sc, qdot, fma(bi, xsum, acc));
    }

    const float total = simd_sum(acc);
    if (lane == 0u) {
        out[out_idx] = T(total);
    }
}

[[kernel]] void indexed_moe_q4_group64(
    const device float *x [[buffer(0)]],
    const device uint *w_q [[buffer(1)]],
    const device float *scales [[buffer(2)]],
    const device float *biases [[buffer(3)]],
    const device uint *topk_ids [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant IndexedMoeQ4Group64Params &p [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    indexed_moe_q4_group64_impl<float, float4>(
        x, w_q, scales, biases, topk_ids, out, p, tgpig, tpitg
    );
}

[[kernel]] void indexed_moe_q4_group64_f16(
    const device half *x [[buffer(0)]],
    const device uint *w_q [[buffer(1)]],
    const device half *scales [[buffer(2)]],
    const device half *biases [[buffer(3)]],
    const device uint *topk_ids [[buffer(4)]],
    device half *out [[buffer(5)]],
    constant IndexedMoeQ4Group64Params &p [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    indexed_moe_q4_group64_impl<half, half4>(
        x, w_q, scales, biases, topk_ids, out, p, tgpig, tpitg
    );
}

#if defined(__HAVE_BFLOAT__)
[[kernel]] void indexed_moe_q4_group64_bf16(
    const device bfloat *x [[buffer(0)]],
    const device uint *w_q [[buffer(1)]],
    const device bfloat *scales [[buffer(2)]],
    const device bfloat *biases [[buffer(3)]],
    const device uint *topk_ids [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    constant IndexedMoeQ4Group64Params &p [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]])
{
    indexed_moe_q4_group64_impl<bfloat, bfloat4>(
        x, w_q, scales, biases, topk_ids, out, p, tgpig, tpitg
    );
}
#endif
