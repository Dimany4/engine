// Fused zero-sync Metal QSA sparse prefill attention kernel.
//
// Computes exact QSA sparse attention directly from GPU-resident `top_groups`
// `[sparse_n, blocks]` (u32) + eager KV cache `[kv_heads, kv_stride, 256]`
// without any GPU->CPU sync, CPU union(), CPU mask upload, or K/V index_select copy.
//
// Grid:        (sparse_n, kv_heads, 1)
// Threadgroup: (32, fold, 1)   where fold = heads / kv_heads (e.g. 8 -> 256 threads)
// Shared SRAM: 8 KiB (`k_sh[8][256]` + `v_sh[8][256]`) -> max occupancy, 2 barriers/tile.

#include <metal_stdlib>
using namespace metal;

struct QsaSparsePrefillParams {
    uint sparse_n;
    uint kv_stride;
    uint blocks;
    uint ratio;
    uint pos_start;
    uint fold;
    float scale;
};

template <typename T, typename T4>
static inline void qsa_sparse_prefill_hd256_impl(
    const device T *q,
    const device T *k,
    const device T *v,
    const device uint *top_groups,
    device T *out,
    constant QsaSparsePrefillParams &p,
    threadgroup T (*k_sh)[256],
    threadgroup T (*v_sh)[256],
    threadgroup uint *tok_ids,
    threadgroup uint &tile_count_sh,
    uint2 tgpig,
    uint2 tpitg)
{
    constexpr uint TILE_TOKS = 8u;
    constexpr uint HD = 256u;
    constexpr uint VEC_PER_ROW = HD / 4u; // 64
    constexpr float LOG2_E = 1.4426950408889634f;

    const uint q_idx = tgpig.x;
    const uint kv_head = tgpig.y;
    const uint lane = tpitg.x; // 0..31
    const uint sg = tpitg.y;   // 0..fold-1
    if (q_idx >= p.sparse_n || sg >= p.fold) {
        return;
    }

    const uint n_threads = 32u * p.fold;
    const uint tid = sg * 32u + lane;
    const uint head = kv_head * p.fold + sg;

    // Load Q[head, q_idx, lane*8 .. lane*8 + 8] into float4 registers, pre-scaled by
    // (1/sqrt(HD)) * log2(e) so the inner loop uses single-cycle hardware exp2().
    const device T4 *q_ptr = (const device T4 *)(
        q + ((ulong)head * (ulong)p.sparse_n + (ulong)q_idx) * (ulong)HD
    );
    const float q_scale = p.scale * LOG2_E;
    float4 q0 = float4(q_ptr[lane * 2u]) * q_scale;
    float4 q1 = float4(q_ptr[lane * 2u + 1u]) * q_scale;

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;

    const device T *k_base = k + (ulong)kv_head * (ulong)p.kv_stride * (ulong)HD;
    const device T *v_base = v + (ulong)kv_head * (ulong)p.kv_stride * (ulong)HD;
    const device uint *g_row = top_groups + (ulong)q_idx * (ulong)p.blocks;

    const uint pos = p.pos_start + q_idx;
    const uint tail_start = ((pos + 1u) / p.ratio) * p.ratio;
    const uint tail_len = (pos + 1u) - tail_start;
    const uint groups_per_tile = max(1u, TILE_TOKS / p.ratio);

    uint b_cursor = 0u;
    uint tail_done = 0u;

    while (true) {
        if (tid == 0u) {
            uint cnt = 0u;
            while (b_cursor < p.blocks && (cnt + p.ratio) <= TILE_TOKS) {
                uint g = g_row[b_cursor];
                if (g == 0xFFFFFFFFu) {
                    b_cursor = p.blocks;
                    break;
                }
                uint t0 = g * p.ratio;
                for (uint r = 0u; r < p.ratio; ++r) {
                    tok_ids[cnt + r] = t0 + r;
                }
                cnt += p.ratio;
                b_cursor += 1u;
                if (cnt >= groups_per_tile * p.ratio) {
                    break;
                }
            }
            if (b_cursor >= p.blocks && tail_done < tail_len) {
                while (tail_done < tail_len && cnt < TILE_TOKS) {
                    tok_ids[cnt] = tail_start + tail_done;
                    cnt += 1u;
                    tail_done += 1u;
                }
            }
            tile_count_sh = cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint count = tile_count_sh;
        if (count == 0u) {
            break;
        }

        // Cooperatively load BOTH K and V rows for this tile in one pass before a single barrier.
        const uint total_vec = count * VEC_PER_ROW;
        for (uint idx = tid; idx < total_vec; idx += n_threads) {
            uint t = idx >> 6;
            uint v_off = idx & 63u;
            uint tok = tok_ids[t];
            const ulong row_off = (ulong)tok * (ulong)HD;
            ((threadgroup T4 *)(&k_sh[t][0]))[v_off] =
                ((const device T4 *)(k_base + row_off))[v_off];
            ((threadgroup T4 *)(&v_sh[t][0]))[v_off] =
                ((const device T4 *)(v_base + row_off))[v_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Score all `count` keys across all `fold` query heads in parallel.
        float scores[TILE_TOKS];
        float m_tile = -INFINITY;
        for (uint t = 0u; t < count; ++t) {
            const threadgroup T4 *k_row = (const threadgroup T4 *)(&k_sh[t][lane * 8u]);
            float d = dot(q0, float4(k_row[0])) + dot(q1, float4(k_row[1]));
            float s = simd_sum(d);
            scores[t] = s;
            m_tile = max(m_tile, s);
        }

        // Online FlashAttention softmax update using 1-cycle hardware exp2() (1 rescale/tile).
        float m_new = max(m_i, m_tile);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp2(m_i - m_new);
        l_i *= alpha;
        o0 *= alpha;
        o1 *= alpha;
        for (uint t = 0u; t < count; ++t) {
            float prob = exp2(scores[t] - m_new);
            l_i += prob;
            const threadgroup T4 *v_row = (const threadgroup T4 *)(&v_sh[t][lane * 8u]);
            o0 = fma(prob, float4(v_row[0]), o0);
            o1 = fma(prob, float4(v_row[1]), o1);
        }
        m_i = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize and store output[head, q_idx, lane*8 .. lane*8 + 8].
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device T4 *out_ptr = (device T4 *)(
        out + ((ulong)head * (ulong)p.sparse_n + (ulong)q_idx) * (ulong)HD
    );
    out_ptr[lane * 2u] = T4(o0 * inv_l);
    out_ptr[lane * 2u + 1u] = T4(o1 * inv_l);
}

#if defined(__HAVE_BFLOAT__)
[[kernel]] void qsa_sparse_prefill_bf16_hd256(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]],
    const device uint *top_groups [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant QsaSparsePrefillParams &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup bfloat k_sh[8][256];
    threadgroup bfloat v_sh[8][256];
    threadgroup uint tok_ids[8];
    threadgroup uint tile_count_sh;
    qsa_sparse_prefill_hd256_impl<bfloat, bfloat4>(
        q, k, v, top_groups, out, p, k_sh, v_sh, tok_ids, tile_count_sh, tgpig, tpitg
    );
}
#endif

[[kernel]] void qsa_sparse_prefill_f16_hd256(
    const device half *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    const device uint *top_groups [[buffer(3)]],
    device half *out [[buffer(4)]],
    constant QsaSparsePrefillParams &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup half k_sh[8][256];
    threadgroup half v_sh[8][256];
    threadgroup uint tok_ids[8];
    threadgroup uint tile_count_sh;
    qsa_sparse_prefill_hd256_impl<half, half4>(
        q, k, v, top_groups, out, p, k_sh, v_sh, tok_ids, tile_count_sh, tgpig, tpitg
    );
}
