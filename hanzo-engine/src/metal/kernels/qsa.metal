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

// ---------------------------------------------------------------------------
// Paged KV variants (`Layout::Key` / `Layout::Value` and `Layout::Hnd`),
// supporting native BF16/F16 as well as fused F8E4M3 dequantization + scale.
// ---------------------------------------------------------------------------

struct QsaSparsePrefillPagedParams {
    uint sparse_n;
    uint kv_heads;
    uint blocks;
    uint ratio;
    uint pos_start;
    uint fold;
    uint block_size;
    uint k_layout; // 0 = Key [B, H, 256/x, S, x], 2 = Hnd [B, H, S, 256]
    uint v_layout; // 1 = Value [B, H, 256, S], 2 = Hnd [B, H, S, 256]
    uint x_vec;
    float scale;
};

static inline float fp8_e4m3_to_float(uchar byte) {
    uint b = uint(byte);
    uint sign = (b & 0x80u) << 24;
    uint exp = (b >> 3) & 0x0Fu;
    uint mant = b & 0x07u;
    if (exp == 0u) {
        float mag = float(mant) * 0.001953125f; // 2^-9
        return (sign != 0u) ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        return as_type<float>(sign | 0x7FC00000u);
    }
    uint f32_exp = (exp + 120u) << 23;
    uint f32_mant = mant << 20;
    return as_type<float>(sign | f32_exp | f32_mant);
}

static inline uint qsa_fill_paged_tile(
    const device uint *g_row,
    const device uint *block_table,
    uint blocks,
    uint ratio,
    uint block_size,
    uint tail_start,
    uint tail_len,
    uint groups_per_tile,
    thread uint &b_cursor,
    thread uint &tail_done,
    threadgroup uint *blk_ids,
    threadgroup uint *off_ids)
{
    constexpr uint TILE_TOKS = 8u;
    uint cnt = 0u;
    while (b_cursor < blocks && (cnt + ratio) <= TILE_TOKS) {
        uint g = g_row[b_cursor];
        if (g == 0xFFFFFFFFu) {
            b_cursor = blocks;
            break;
        }
        uint t0 = g * ratio;
        for (uint r = 0u; r < ratio; ++r) {
            uint tok = t0 + r;
            blk_ids[cnt + r] = block_table[tok / block_size];
            off_ids[cnt + r] = tok % block_size;
        }
        cnt += ratio;
        b_cursor += 1u;
        if (cnt >= groups_per_tile * ratio) {
            break;
        }
    }
    if (b_cursor >= blocks && tail_done < tail_len) {
        while (tail_done < tail_len && cnt < TILE_TOKS) {
            uint tok = tail_start + tail_done;
            blk_ids[cnt] = block_table[tok / block_size];
            off_ids[cnt] = tok % block_size;
            cnt += 1u;
            tail_done += 1u;
        }
    }
    return cnt;
}

template <typename T, typename T4>
static inline void qsa_sparse_prefill_paged_hd256_impl(
    const device T *q,
    const device T *k,
    const device T *v,
    const device uint *top_groups,
    const device uint *block_table,
    device T *out,
    constant QsaSparsePrefillPagedParams &p,
    threadgroup T (*k_sh)[256],
    threadgroup T (*v_sh)[256],
    threadgroup uint *blk_ids,
    threadgroup uint *off_ids,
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
    const uint lane = tpitg.x;
    const uint sg = tpitg.y;
    if (q_idx >= p.sparse_n || sg >= p.fold) {
        return;
    }

    const uint n_threads = 32u * p.fold;
    const uint tid = sg * 32u + lane;
    const uint head = kv_head * p.fold + sg;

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

    const device uint *g_row = top_groups + (ulong)q_idx * (ulong)p.blocks;
    const uint pos = p.pos_start + q_idx;
    const uint tail_start = ((pos + 1u) / p.ratio) * p.ratio;
    const uint tail_len = (pos + 1u) - tail_start;
    const uint groups_per_tile = max(1u, TILE_TOKS / p.ratio);
    const uint k_chunks = (p.k_layout == 0u) ? (HD / p.x_vec) : 0u;

    uint b_cursor = 0u;
    uint tail_done = 0u;

    while (true) {
        if (tid == 0u) {
            tile_count_sh = qsa_fill_paged_tile(
                g_row, block_table, p.blocks, p.ratio, p.block_size,
                tail_start, tail_len, groups_per_tile, b_cursor, tail_done, blk_ids, off_ids
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint count = tile_count_sh;
        if (count == 0u) {
            break;
        }

        // Load K tile into shared memory.
        // Coalesced across consecutive tokens within each 4-token QSA group:
        // - For `Key [B, H, 256/x, S, x]` with `x_vec == 8` and 4 consecutive tokens in the same
        //   block (`blk_ids[t0..t0+3]` equal, `off` consecutive), all 4 tokens of chunk `c` sit in
        //   64 contiguous bytes (`4 * 8 * 2 B`). Ordering threads `(c, t_in_grp, half)` turns
        //   scattered stride-256B loads into 100% coalesced 64B cache-line reads!
        if (p.k_layout == 2u) {
            const uint total_vec = count * VEC_PER_ROW;
            for (uint idx = tid; idx < total_vec; idx += n_threads) {
                uint t = idx >> 6;
                uint v_off = idx & 63u;
                ulong row = ((ulong)blk_ids[t] * (ulong)p.kv_heads + (ulong)kv_head) * (ulong)p.block_size + (ulong)off_ids[t];
                ((threadgroup T4 *)(&k_sh[t][0]))[v_off] =
                    ((const device T4 *)(k + row * (ulong)HD))[v_off];
            }
        } else if (p.x_vec == 8u) {
            uint t_base = 0u;
            while (t_base < count) {
                if ((t_base + 4u) <= count
                    && blk_ids[t_base] == blk_ids[t_base + 3u]
                    && (off_ids[t_base] + 3u) == off_ids[t_base + 3u]) {
                    // 32 chunks * 4 tokens * 2 T4 = 256 T4 loads total -> 1 load/thread for fold=8!
                    const ulong bh_base =
                        ((ulong)blk_ids[t_base] * (ulong)p.kv_heads + (ulong)kv_head) * 32ul;
                    const ulong off0 = (ulong)off_ids[t_base];
                    for (uint idx = tid; idx < 256u; idx += n_threads) {
                        uint c = idx >> 3;          // 0..31
                        uint dt = (idx >> 1) & 3u;  // 0..3 (consecutive token in group)
                        uint h4 = idx & 1u;         // 0..1 (first/second T4 of x_vec=8)
                        ulong k_off = ((bh_base + (ulong)c) * (ulong)p.block_size + (off0 + (ulong)dt)) * 8ul + (ulong)(h4 * 4u);
                        ((threadgroup T4 *)(&k_sh[t_base + dt][0]))[c * 2u + h4] =
                            *(const device T4 *)(k + k_off);
                    }
                    t_base += 4u;
                } else {
                    const ulong bh_base =
                        ((ulong)blk_ids[t_base] * (ulong)p.kv_heads + (ulong)kv_head) * 32ul;
                    const ulong off = (ulong)off_ids[t_base];
                    for (uint v_off = tid; v_off < VEC_PER_ROW; v_off += n_threads) {
                        uint c = v_off >> 1;
                        uint h4 = v_off & 1u;
                        ulong k_off = ((bh_base + (ulong)c) * (ulong)p.block_size + off) * 8ul + (ulong)(h4 * 4u);
                        ((threadgroup T4 *)(&k_sh[t_base][0]))[v_off] =
                            *(const device T4 *)(k + k_off);
                    }
                    t_base += 1u;
                }
            }
        } else if ((p.x_vec & 3u) == 0u) {
            const uint total_vec = count * VEC_PER_ROW;
            for (uint idx = tid; idx < total_vec; idx += n_threads) {
                uint t = idx >> 6;
                uint v_off = idx & 63u;
                uint d = v_off << 2;
                uint c = d / p.x_vec;
                uint xi = d % p.x_vec;
                ulong k_off = ((((ulong)blk_ids[t] * (ulong)p.kv_heads + (ulong)kv_head) * (ulong)k_chunks + (ulong)c) * (ulong)p.block_size + (ulong)off_ids[t]) * (ulong)p.x_vec + (ulong)xi;
                ((threadgroup T4 *)(&k_sh[t][0]))[v_off] = *(const device T4 *)(k + k_off);
            }
        } else {
            const uint total_el = count * HD;
            for (uint idx = tid; idx < total_el; idx += n_threads) {
                uint t = idx >> 8;
                uint d = idx & 255u;
                uint c = d / p.x_vec;
                uint xi = d % p.x_vec;
                ulong k_off = ((((ulong)blk_ids[t] * (ulong)p.kv_heads + (ulong)kv_head) * (ulong)k_chunks + (ulong)c) * (ulong)p.block_size + (ulong)off_ids[t]) * (ulong)p.x_vec + (ulong)xi;
                k_sh[t][d] = k[k_off];
            }
        }

        // Load V tile into shared memory.
        // For `Value [B, H, 256, S]`, 4 consecutive aligned tokens in a group (`off0 % 4 == 0`,
        // same block, `off0 + 3 == off3`) sit contiguously along the innermost axis -> single T4
        // load per dim `d` (4x fewer loads and 4x higher cache-line utilization)!
        if (p.v_layout == 2u) {
            const uint total_vec = count * VEC_PER_ROW;
            for (uint idx = tid; idx < total_vec; idx += n_threads) {
                uint t = idx >> 6;
                uint v_off = idx & 63u;
                ulong row = ((ulong)blk_ids[t] * (ulong)p.kv_heads + (ulong)kv_head) * (ulong)p.block_size + (ulong)off_ids[t];
                ((threadgroup T4 *)(&v_sh[t][0]))[v_off] =
                    ((const device T4 *)(v + row * (ulong)HD))[v_off];
            }
        } else {
            uint t_base = 0u;
            while (t_base < count) {
                if ((t_base + 4u) <= count
                    && (off_ids[t_base] & 3u) == 0u
                    && blk_ids[t_base] == blk_ids[t_base + 3u]
                    && (off_ids[t_base] + 3u) == off_ids[t_base + 3u]) {
                    const ulong bh_base =
                        ((ulong)blk_ids[t_base] * (ulong)p.kv_heads + (ulong)kv_head) * (ulong)HD;
                    const ulong off0 = (ulong)off_ids[t_base];
                    for (uint d = tid; d < HD; d += n_threads) {
                        ulong v_off = (bh_base + (ulong)d) * (ulong)p.block_size + off0;
                        T4 v4 = *(const device T4 *)(v + v_off);
                        v_sh[t_base + 0u][d] = v4[0];
                        v_sh[t_base + 1u][d] = v4[1];
                        v_sh[t_base + 2u][d] = v4[2];
                        v_sh[t_base + 3u][d] = v4[3];
                    }
                    t_base += 4u;
                } else {
                    const ulong bh_base =
                        ((ulong)blk_ids[t_base] * (ulong)p.kv_heads + (ulong)kv_head) * (ulong)HD;
                    const ulong off = (ulong)off_ids[t_base];
                    for (uint d = tid; d < HD; d += n_threads) {
                        ulong v_off = (bh_base + (ulong)d) * (ulong)p.block_size + off;
                        v_sh[t_base][d] = v[v_off];
                    }
                    t_base += 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scores[TILE_TOKS];
        float m_tile = -INFINITY;
        for (uint t = 0u; t < count; ++t) {
            const threadgroup T4 *k_row = (const threadgroup T4 *)(&k_sh[t][lane * 8u]);
            float d = dot(q0, float4(k_row[0])) + dot(q1, float4(k_row[1]));
            float s = simd_sum(d);
            scores[t] = s;
            m_tile = max(m_tile, s);
        }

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

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device T4 *out_ptr = (device T4 *)(
        out + ((ulong)head * (ulong)p.sparse_n + (ulong)q_idx) * (ulong)HD
    );
    out_ptr[lane * 2u] = T4(o0 * inv_l);
    out_ptr[lane * 2u + 1u] = T4(o1 * inv_l);
}

template <typename T, typename T4>
static inline void qsa_sparse_prefill_paged_fp8_hd256_impl(
    const device T *q,
    const device uchar *k,
    const device uchar *v,
    const device float *k_scale,
    const device float *v_scale,
    const device uint *top_groups,
    const device uint *block_table,
    device T *out,
    constant QsaSparsePrefillPagedParams &p,
    threadgroup T (*k_sh)[256],
    threadgroup T (*v_sh)[256],
    threadgroup uint *blk_ids,
    threadgroup uint *off_ids,
    threadgroup uint &tile_count_sh,
    uint2 tgpig,
    uint2 tpitg)
{
    constexpr uint TILE_TOKS = 8u;
    constexpr uint HD = 256u;
    constexpr float LOG2_E = 1.4426950408889634f;

    const uint q_idx = tgpig.x;
    const uint kv_head = tgpig.y;
    const uint lane = tpitg.x;
    const uint sg = tpitg.y;
    if (q_idx >= p.sparse_n || sg >= p.fold) {
        return;
    }

    const uint n_threads = 32u * p.fold;
    const uint tid = sg * 32u + lane;
    const uint head = kv_head * p.fold + sg;
    const float ks = k_scale[0];
    const float vs = v_scale[0];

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

    const device uint *g_row = top_groups + (ulong)q_idx * (ulong)p.blocks;
    const uint pos = p.pos_start + q_idx;
    const uint tail_start = ((pos + 1u) / p.ratio) * p.ratio;
    const uint tail_len = (pos + 1u) - tail_start;
    const uint groups_per_tile = max(1u, TILE_TOKS / p.ratio);
    const uint k_chunks = (p.k_layout == 0u) ? (HD / p.x_vec) : 0u;

    uint b_cursor = 0u;
    uint tail_done = 0u;

    while (true) {
        if (tid == 0u) {
            tile_count_sh = qsa_fill_paged_tile(
                g_row, block_table, p.blocks, p.ratio, p.block_size,
                tail_start, tail_len, groups_per_tile, b_cursor, tail_done, blk_ids, off_ids
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint count = tile_count_sh;
        if (count == 0u) {
            break;
        }

        const uint total_el = count * HD;
        for (uint idx = tid; idx < total_el; idx += n_threads) {
            uint t = idx >> 8;
            uint d = idx & 255u;
            ulong bh = (ulong)blk_ids[t] * (ulong)p.kv_heads + (ulong)kv_head;
            ulong off = (ulong)off_ids[t];
            ulong k_off;
            if (p.k_layout == 2u) {
                k_off = (bh * (ulong)p.block_size + off) * (ulong)HD + (ulong)d;
            } else {
                uint c = d / p.x_vec;
                uint xi = d % p.x_vec;
                k_off = ((bh * (ulong)k_chunks + (ulong)c) * (ulong)p.block_size + off) * (ulong)p.x_vec + (ulong)xi;
            }
            ulong v_off;
            if (p.v_layout == 2u) {
                v_off = (bh * (ulong)p.block_size + off) * (ulong)HD + (ulong)d;
            } else {
                v_off = (bh * (ulong)HD + (ulong)d) * (ulong)p.block_size + off;
            }
            k_sh[t][d] = T(fp8_e4m3_to_float(k[k_off]) * ks);
            v_sh[t][d] = T(fp8_e4m3_to_float(v[v_off]) * vs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scores[TILE_TOKS];
        float m_tile = -INFINITY;
        for (uint t = 0u; t < count; ++t) {
            const threadgroup T4 *k_row = (const threadgroup T4 *)(&k_sh[t][lane * 8u]);
            float d = dot(q0, float4(k_row[0])) + dot(q1, float4(k_row[1]));
            float s = simd_sum(d);
            scores[t] = s;
            m_tile = max(m_tile, s);
        }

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

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device T4 *out_ptr = (device T4 *)(
        out + ((ulong)head * (ulong)p.sparse_n + (ulong)q_idx) * (ulong)HD
    );
    out_ptr[lane * 2u] = T4(o0 * inv_l);
    out_ptr[lane * 2u + 1u] = T4(o1 * inv_l);
}

#if defined(__HAVE_BFLOAT__)
[[kernel]] void qsa_sparse_prefill_paged_bf16_hd256(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]],
    const device uint *top_groups [[buffer(3)]],
    const device uint *block_table [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    constant QsaSparsePrefillPagedParams &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup bfloat k_sh[8][256];
    threadgroup bfloat v_sh[8][256];
    threadgroup uint blk_ids[8];
    threadgroup uint off_ids[8];
    threadgroup uint tile_count_sh;
    qsa_sparse_prefill_paged_hd256_impl<bfloat, bfloat4>(
        q, k, v, top_groups, block_table, out, p, k_sh, v_sh, blk_ids, off_ids, tile_count_sh, tgpig, tpitg
    );
}

[[kernel]] void qsa_sparse_prefill_paged_fp8_bf16_hd256(
    const device bfloat *q [[buffer(0)]],
    const device uchar *k [[buffer(1)]],
    const device uchar *v [[buffer(2)]],
    const device float *k_scale [[buffer(3)]],
    const device float *v_scale [[buffer(4)]],
    const device uint *top_groups [[buffer(5)]],
    const device uint *block_table [[buffer(6)]],
    device bfloat *out [[buffer(7)]],
    constant QsaSparsePrefillPagedParams &p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup bfloat k_sh[8][256];
    threadgroup bfloat v_sh[8][256];
    threadgroup uint blk_ids[8];
    threadgroup uint off_ids[8];
    threadgroup uint tile_count_sh;
    qsa_sparse_prefill_paged_fp8_hd256_impl<bfloat, bfloat4>(
        q, k, v, k_scale, v_scale, top_groups, block_table, out, p, k_sh, v_sh, blk_ids, off_ids, tile_count_sh, tgpig, tpitg
    );
}
#endif

[[kernel]] void qsa_sparse_prefill_paged_f16_hd256(
    const device half *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    const device uint *top_groups [[buffer(3)]],
    const device uint *block_table [[buffer(4)]],
    device half *out [[buffer(5)]],
    constant QsaSparsePrefillPagedParams &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup half k_sh[8][256];
    threadgroup half v_sh[8][256];
    threadgroup uint blk_ids[8];
    threadgroup uint off_ids[8];
    threadgroup uint tile_count_sh;
    qsa_sparse_prefill_paged_hd256_impl<half, half4>(
        q, k, v, top_groups, block_table, out, p, k_sh, v_sh, blk_ids, off_ids, tile_count_sh, tgpig, tpitg
    );
}

[[kernel]] void qsa_sparse_prefill_paged_fp8_f16_hd256(
    const device half *q [[buffer(0)]],
    const device uchar *k [[buffer(1)]],
    const device uchar *v [[buffer(2)]],
    const device float *k_scale [[buffer(3)]],
    const device float *v_scale [[buffer(4)]],
    const device uint *top_groups [[buffer(5)]],
    const device uint *block_table [[buffer(6)]],
    device half *out [[buffer(7)]],
    constant QsaSparsePrefillPagedParams &p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]])
{
    threadgroup half k_sh[8][256];
    threadgroup half v_sh[8][256];
    threadgroup uint blk_ids[8];
    threadgroup uint off_ids[8];
    threadgroup uint tile_count_sh;
    qsa_sparse_prefill_paged_fp8_hd256_impl<half, half4>(
        q, k, v, k_scale, v_scale, top_groups, block_table, out, p, k_sh, v_sh, blk_ids, off_ids, tile_count_sh, tgpig, tpitg
    );
}
