// 2-stage Chunked WY GDN prefill kernels for ROCm/HIP (`chunk=16`, `K=128`, `V=128`).
//
// Accelerates Gated Delta Net (Zen 7 / Qwen3.5) prefill across all AMD GPU generations
// (RDNA3.5 gfx1151, RDNA3 gfx1100, RDNA4 gfx1201, CDNA3 gfx942) with Wave32/Wave64-portable
// 32-lane subwarp reductions (`__shfl_xor(..., 32)`) and full IEEE FP32 precision.
//
// Modes:
//   0 = Head-major (`q,k,v,out`: `[BH, S, 128]`, `q` pre-scaled by `1/sqrt(128)`)
//   1 = Layout-native (`q,k,v,out`: `[B, S, H, 128]`, `q` unscaled -> scaled in-kernel)
//   2 = Fused QGatedDeltaNet mixer prefill (`qkv`: `[B, S, (2*hk+hv)*128]` with tiled K-heads
//       `kh = h % hk`, raw `a, b` -> fused L2-norm + gating + WY recurrence + gated RMSNorm).
//
// Stage 1 (`gdn_wy_prepare_16_128_kernel<MODE>`):
//   Grid `(num_chunks, bh)`, Block `256`. Computes per-chunk cumulative decay G, lower-triangular
//   `A = beta * exp(G_t - G_s) * (K K^T)`, `D = exp(G_t - G_s) * (Q K^T)`, solves
//   `(I + A) Tb = diag(beta)` in parallel across 16 columns, and emits a compact 2320-byte
//   per-chunk record (`Tb`, `D`, `gates`, and `inv_q/inv_k` for MODE=2).
//
// Stage 2 (`gdn_wy_scan_16_128_kernel<MODE>`):
//   Grid `(4, bh)`, Block `128` (`4` logical 32-lane subwarps owning `V_BLK = 32` V-columns ->
//   `128` workgroups for 32-head Zen 7, saturating all 40 CUs on `gfx1151`).
//   Holds state `S[128, 32]` in `float4 s[8]` (32 VGPRs/lane, zero spills) and computes
//   `X = K @ S`, `Y = Q @ S`, `Z = V - gamma * X`, `U = Tb @ Z`, `O = gamma * Y + D @ U`,
//   `S <- factor * S + K^T @ (tail * U)` with bank-conflict-free 128-bit `float4` LDS reads.
//
// Stage 3 (`gdn_gated_rms_norm_128_inplace_kernel`, MODE=2 only):
//   Grid `(ceil(S/4), bh)`, Block `128` (4 subwarps x 32 lanes). Applies gated RMSNorm
//   `rms_norm(y, norm_w, eps) * act(z)` in-place on `out` with zero extra allocations.

#include "hip/hip_runtime.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace gdn_wy {

constexpr int CHUNK = 16;
constexpr int DIM = 128;
constexpr int QK_STRIDE = 132;      // 128 + 4 pad (16B aligned, bank-conflict free)
constexpr int V_BLK = 32;           // 32 V-cols per workgroup (4 WGs/head)
constexpr int V_STRIDE = 36;        // 32 + 4 pad (16B aligned)
constexpr int REC_TB_OFF = 0;       // 256 floats (16x16)
constexpr int REC_D_OFF = 256;      // 256 floats (16x16)
constexpr int REC_GATES_OFF = 512;  // 36 floats: gamma[16], tail[16], factor, 3 pad
constexpr int REC_INVQ_OFF = 548;   // 16 floats: inv_norm_q * qscale (MODE == 2)
constexpr int REC_INVK_OFF = 564;   // 16 floats: inv_norm_k (MODE == 2)
constexpr int REC_FLOATS = 580;     // 2320 bytes per (bh, chunk) record (16B aligned)
constexpr float L2_NORM_EPS = 1e-6f;

__device__ __forceinline__ float dot4(const float4 a, const float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float4 scale4(const float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__device__ __forceinline__ float subwarp32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float subwarp16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

template <int MODE>
__global__ __launch_bounds__(256) void gdn_wy_prepare_16_128_kernel(
    const float *__restrict__ q_or_qkv,
    const float *__restrict__ k,
    const float *__restrict__ g_or_a,
    const float *__restrict__ beta_or_b,
    const float *__restrict__ a_coef,
    const float *__restrict__ dt_bias,
    float *__restrict__ scratch,
    int seq_len,
    int num_chunks,
    int hk,
    int hv,
    float qscale) {
    const int ch = static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    if (ch >= num_chunks) {
        return;
    }

    const int chunk_start = ch * CHUNK;
    const int rem = seq_len - chunk_start;
    const int len = rem < CHUNK ? rem : CHUNK;
    if (len <= 0) {
        return;
    }

    const int b_idx = (MODE == 0) ? bh : (bh / hv);
    const int h = (MODE == 0) ? 0 : (bh % hv);
    const int kh = (MODE == 2) ? (h % hk) : h;

    const size_t tok_q = (MODE == 0)
                             ? static_cast<size_t>(DIM)
                             : ((MODE == 1) ? static_cast<size_t>(hv) * DIM
                                            : static_cast<size_t>(2 * hk + hv) * DIM);
    const size_t tok_gb = (MODE == 0) ? static_cast<size_t>(1) : static_cast<size_t>(hv);
    const size_t row_base = static_cast<size_t>(b_idx) * static_cast<size_t>(seq_len) +
                            static_cast<size_t>(chunk_start);

    const float *q_ch =
        q_or_qkv + row_base * tok_q + static_cast<size_t>(kh) * DIM;
    const float *k_ch =
        (MODE == 2)
            ? (q_or_qkv + row_base * tok_q + static_cast<size_t>(hk + kh) * DIM)
            : (k + row_base * tok_q + static_cast<size_t>(h) * DIM);
    const float *g_ch = g_or_a + row_base * tok_gb + h;
    const float *b_ch = beta_or_b + row_base * tok_gb + h;

    float *rec = scratch + (static_cast<size_t>(bh) * num_chunks + ch) * REC_FLOATS;

    __shared__ alignas(16) float sm_q[CHUNK][QK_STRIDE];
    __shared__ alignas(16) float sm_k[CHUNK][QK_STRIDE];
    __shared__ float sm_G[CHUNK];
    __shared__ float sm_beta[CHUNK];
    __shared__ float sm_A[CHUNK][CHUNK + 1];
    __shared__ float sm_invq[CHUNK];
    __shared__ float sm_invk[CHUNK];

    const int tid = static_cast<int>(threadIdx.x);

    // Cooperative float4 load of Q and K (512 float4s across 256 threads = 2 loads/thread).
    for (int idx = tid; idx < CHUNK * (DIM / 4); idx += 256) {
        const int t = idx >> 5;
        const int c4 = (idx & 31) * 4;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < len) {
            qv = *reinterpret_cast<const float4 *>(q_ch + static_cast<size_t>(t) * tok_q + c4);
            kv = *reinterpret_cast<const float4 *>(k_ch + static_cast<size_t>(t) * tok_q + c4);
            if constexpr (MODE == 1) {
                qv = scale4(qv, qscale);
            }
        }
        *reinterpret_cast<float4 *>(&sm_q[t][c4]) = qv;
        *reinterpret_cast<float4 *>(&sm_k[t][c4]) = kv;
    }

    if (tid < CHUNK) {
        float gv = 0.0f;
        float bv = 0.0f;
        if (tid < len) {
            const float raw_g = g_ch[static_cast<size_t>(tid) * tok_gb];
            const float raw_b = b_ch[static_cast<size_t>(tid) * tok_gb];
            if constexpr (MODE == 2) {
                bv = 1.0f / (1.0f + expf(-raw_b));
                const float sp_in = raw_g + dt_bias[h];
                const float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
                gv = a_coef[h] * sp;
            } else {
                gv = raw_g;
                bv = raw_b;
            }
        }
        sm_G[tid] = gv;
        sm_beta[tid] = bv;
    }
    __syncthreads();

    // Fused mixer mode: L2-normalize Q (with qscale) and K in LDS across 16 threads/row.
    if constexpr (MODE == 2) {
        const int row = tid >> 4;     // 0..15
        const int lane16 = tid & 15;  // 0..15
        const int c0 = lane16 * 8;
        const int c1 = c0 + 4;
        float4 q0 = *reinterpret_cast<const float4 *>(&sm_q[row][c0]);
        float4 q1 = *reinterpret_cast<const float4 *>(&sm_q[row][c1]);
        float4 k0 = *reinterpret_cast<const float4 *>(&sm_k[row][c0]);
        float4 k1 = *reinterpret_cast<const float4 *>(&sm_k[row][c1]);
        const float ssq = subwarp16_sum(dot4(q0, q0) + dot4(q1, q1));
        const float ssk = subwarp16_sum(dot4(k0, k0) + dot4(k1, k1));
        const float iq = (row < len) ? (rsqrtf(ssq + L2_NORM_EPS) * qscale) : 0.0f;
        const float ik = (row < len) ? rsqrtf(ssk + L2_NORM_EPS) : 0.0f;
        *reinterpret_cast<float4 *>(&sm_q[row][c0]) = scale4(q0, iq);
        *reinterpret_cast<float4 *>(&sm_q[row][c1]) = scale4(q1, iq);
        *reinterpret_cast<float4 *>(&sm_k[row][c0]) = scale4(k0, ik);
        *reinterpret_cast<float4 *>(&sm_k[row][c1]) = scale4(k1, ik);
        if (lane16 == 0) {
            sm_invq[row] = iq;
            sm_invk[row] = ik;
        }
    }

    if (tid == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            acc += sm_G[i];
            sm_G[i] = acc;
        }
    }
    __syncthreads();

    // 1 thread per (t, s) entry of 16x16 lower-triangular K K^T and Q K^T.
    const int t = tid >> 4;
    const int s = tid & 15;
    float kk = 0.0f;
    float qk = 0.0f;
    if (s <= t && t < len) {
        const float4 *kt4 = reinterpret_cast<const float4 *>(&sm_k[t][0]);
        const float4 *ks4 = reinterpret_cast<const float4 *>(&sm_k[s][0]);
        const float4 *qt4 = reinterpret_cast<const float4 *>(&sm_q[t][0]);
#pragma unroll 8
        for (int c = 0; c < DIM / 4; ++c) {
            const float4 kt = kt4[c];
            const float4 ks = ks4[c];
            const float4 qt = qt4[c];
            kk = fmaf(kt.x, ks.x, fmaf(kt.y, ks.y, fmaf(kt.z, ks.z, fmaf(kt.w, ks.w, kk))));
            qk = fmaf(qt.x, ks.x, fmaf(qt.y, ks.y, fmaf(qt.z, ks.z, fmaf(qt.w, ks.w, qk))));
        }
    }
    const float decay = (s <= t && t < len) ? ((s < t) ? expf(sm_G[t] - sm_G[s]) : 1.0f) : 0.0f;
    sm_A[t][s] = (s < t && t < len) ? (sm_beta[t] * decay * kk) : 0.0f;
    rec[REC_D_OFF + t * CHUNK + s] = (s <= t && t < len) ? (decay * qk) : 0.0f;
    __syncthreads();

    // Solve unit lower-triangular (I + A) * Tb = diag(beta) in parallel across 16 columns.
    if (tid < CHUNK) {
        const int col = tid;
        const float b_col = (col < len) ? sm_beta[col] : 0.0f;
        float x[CHUNK];
#pragma unroll
        for (int r = 0; r < CHUNK; ++r) {
            if (r < col) {
                x[r] = 0.0f;
                rec[REC_TB_OFF + r * CHUNK + col] = 0.0f;
            } else if (r == col) {
                x[r] = b_col;
                rec[REC_TB_OFF + r * CHUNK + col] = b_col;
            } else {
                float acc = 0.0f;
                for (int m = col; m < r; ++m) {
                    acc = fmaf(sm_A[r][m], x[m], acc);
                }
                const float val = (r < len) ? -acc : 0.0f;
                x[r] = val;
                rec[REC_TB_OFF + r * CHUNK + col] = val;
            }
        }
        const float g_last = sm_G[len - 1];
        rec[REC_GATES_OFF + col] = (col < len) ? expf(sm_G[col]) : 0.0f;
        rec[REC_GATES_OFF + CHUNK + col] = (col < len) ? expf(g_last - sm_G[col]) : 0.0f;
        if (col == 0) {
            rec[REC_GATES_OFF + 2 * CHUNK] = expf(g_last);
        }
        if constexpr (MODE == 2) {
            rec[REC_INVQ_OFF + col] = sm_invq[col];
            rec[REC_INVK_OFF + col] = sm_invk[col];
        }
    }
}

template <int MODE>
__global__ __launch_bounds__(128) void gdn_wy_scan_16_128_kernel(
    const float *__restrict__ q_or_qkv,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ scratch,
    float *__restrict__ state,
    float *__restrict__ output,
    int seq_len,
    int num_chunks,
    int hk,
    int hv,
    float qscale) {
    const int v_block = static_cast<int>(blockIdx.x) * V_BLK;
    const int bh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int sg = tid >> 5;       // 0..3 (4 logical 32-lane subwarps)
    const int lane = tid & 31;     // 0..31
    const int v_lane = lane & 7;   // 0..7
    const int k_lane = lane >> 3;  // 0..3
    const int v_local = sg * 8 + v_lane;
    const int v_col = v_block + v_local;

    const int b_idx = (MODE == 0) ? bh : (bh / hv);
    const int h = (MODE == 0) ? 0 : (bh % hv);
    const int kh = (MODE == 2) ? (h % hk) : h;

    const size_t tok_q = (MODE == 0)
                             ? static_cast<size_t>(DIM)
                             : ((MODE == 1) ? static_cast<size_t>(hv) * DIM
                                            : static_cast<size_t>(2 * hk + hv) * DIM);
    const size_t tok_v = (MODE == 0)
                             ? static_cast<size_t>(DIM)
                             : ((MODE == 1) ? static_cast<size_t>(hv) * DIM
                                            : static_cast<size_t>(2 * hk + hv) * DIM);
    const size_t tok_out = (MODE == 0) ? static_cast<size_t>(DIM) : static_cast<size_t>(hv) * DIM;
    const size_t b_seq = static_cast<size_t>(b_idx) * static_cast<size_t>(seq_len);

    const float *q_bh = q_or_qkv + b_seq * tok_q + static_cast<size_t>(kh) * DIM;
    const float *k_bh =
        (MODE == 2)
            ? (q_or_qkv + b_seq * tok_q + static_cast<size_t>(hk + kh) * DIM)
            : (k + b_seq * tok_q + static_cast<size_t>(h) * DIM);
    const float *v_bh =
        (MODE == 2)
            ? (q_or_qkv + b_seq * tok_v + static_cast<size_t>(2 * hk + h) * DIM)
            : (v + b_seq * tok_v + static_cast<size_t>(h) * DIM);
    float *out_bh = output + b_seq * tok_out + static_cast<size_t>(h) * DIM;
    float *state_bh = state + static_cast<size_t>(bh) * DIM * DIM;
    const float *rec_bh = scratch + static_cast<size_t>(bh) * num_chunks * REC_FLOATS;

    // Load resident state S[128, v_col] into 8 float4 registers (32 VGPRs/lane).
    // Interleaved layout: s[r] holds K-rows [r*16 + k_lane*4 .. +3] for bank-conflict-free float4 LDS loads.
    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int k0 = r * 16 + k_lane * 4;
        s[r].x = state_bh[static_cast<size_t>(k0 + 0) * DIM + v_col];
        s[r].y = state_bh[static_cast<size_t>(k0 + 1) * DIM + v_col];
        s[r].z = state_bh[static_cast<size_t>(k0 + 2) * DIM + v_col];
        s[r].w = state_bh[static_cast<size_t>(k0 + 3) * DIM + v_col];
    }

    __shared__ alignas(16) float sm_q[CHUNK][QK_STRIDE];
    __shared__ alignas(16) float sm_k[CHUNK][QK_STRIDE];
    __shared__ alignas(16) float sm_v[CHUNK][V_STRIDE];
    __shared__ alignas(16) float sm_u[CHUNK][V_STRIDE];
    __shared__ float sm_tb[CHUNK][CHUNK + 1];
    __shared__ float sm_d[CHUNK][CHUNK + 1];
    __shared__ float sm_gates[36];

    for (int ch = 0; ch < num_chunks; ++ch) {
        const int chunk_start = ch * CHUNK;
        const int rem = seq_len - chunk_start;
        const int len = rem < CHUNK ? rem : CHUNK;
        const float *q_ch = q_bh + static_cast<size_t>(chunk_start) * tok_q;
        const float *k_ch = k_bh + static_cast<size_t>(chunk_start) * tok_q;
        const float *v_ch = v_bh + static_cast<size_t>(chunk_start) * tok_v;
        float *out_ch = out_bh + static_cast<size_t>(chunk_start) * tok_out;
        const float *rec = rec_bh + static_cast<size_t>(ch) * REC_FLOATS;

        // Stage Q and K (512 float4s across 128 threads = 4 loads/thread).
        for (int idx = tid; idx < CHUNK * (DIM / 4); idx += 128) {
            const int t = idx >> 5;
            const int c4 = (idx & 31) * 4;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < len) {
                qv = *reinterpret_cast<const float4 *>(q_ch + static_cast<size_t>(t) * tok_q + c4);
                kv = *reinterpret_cast<const float4 *>(k_ch + static_cast<size_t>(t) * tok_q + c4);
                if constexpr (MODE == 1) {
                    qv = scale4(qv, qscale);
                } else if constexpr (MODE == 2) {
                    const float iq = rec[REC_INVQ_OFF + t];
                    const float ik = rec[REC_INVK_OFF + t];
                    qv = scale4(qv, iq);
                    kv = scale4(kv, ik);
                }
            }
            *reinterpret_cast<float4 *>(&sm_q[t][c4]) = qv;
            *reinterpret_cast<float4 *>(&sm_k[t][c4]) = kv;
        }
        // Stage V[16, 32] (128 float4s across 128 threads = 1 load/thread).
        {
            const int tv = tid >> 3;
            const int vc4 = (tid & 7) * 4;
            const float4 vv =
                (tv < len)
                    ? *reinterpret_cast<const float4 *>(
                          v_ch + static_cast<size_t>(tv) * tok_v + v_block + vc4)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4 *>(&sm_v[tv][vc4]) = vv;
        }
        // Stage Tb[16,16], D[16,16], and gates[33].
        for (int idx = tid; idx < CHUNK * CHUNK; idx += 128) {
            const int r = idx >> 4;
            const int c = idx & 15;
            sm_tb[r][c] = rec[REC_TB_OFF + idx];
            sm_d[r][c] = rec[REC_D_OFF + idx];
        }
        if (tid < 33) {
            sm_gates[tid] = rec[REC_GATES_OFF + tid];
        }
        __syncthreads();

        // 1) X = K @ S and Z = V - gamma * X stored in-place into sm_v.
        // Only float4 s[8] lives in registers (~52 VGPRs total, guaranteed 0 stack spills on
        // RDNA3/3.5, RDNA4, CDNA, and Blackwell).
#pragma unroll 1
        for (int t = 0; t < len; ++t) {
            float xt = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 kv =
                    *reinterpret_cast<const float4 *>(&sm_k[t][r * 16 + k_lane * 4]);
                xt = fmaf(
                    kv.x, s[r].x, fmaf(kv.y, s[r].y, fmaf(kv.z, s[r].z, fmaf(kv.w, s[r].w, xt))));
            }
            xt += __shfl_xor(xt, 8, 32);
            xt += __shfl_xor(xt, 16, 32);
            if (k_lane == 0) {
                sm_v[t][v_local] = sm_v[t][v_local] - xt * sm_gates[t];
            }
        }
        __syncthreads();

        // 2) U = Tb @ Z (lower-triangular): split 16 rows across 4 k_lanes (4 rows/lane).
        for (int t = k_lane; t < len; t += 4) {
            float ut = 0.0f;
            for (int m = 0; m <= t; ++m) {
                ut = fmaf(sm_tb[t][m], sm_v[m][v_local], ut);
            }
            sm_u[t][v_local] = ut;
        }
        __syncthreads();

        // 3) Y = Q @ S and O = gamma * Y + D @ U, streamed per token with zero Y/U register arrays.
#pragma unroll 1
        for (int t = 0; t < len; ++t) {
            float yt = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 qv =
                    *reinterpret_cast<const float4 *>(&sm_q[t][r * 16 + k_lane * 4]);
                yt = fmaf(
                    qv.x, s[r].x, fmaf(qv.y, s[r].y, fmaf(qv.z, s[r].z, fmaf(qv.w, s[r].w, yt))));
            }
            yt += __shfl_xor(yt, 8, 32);
            yt += __shfl_xor(yt, 16, 32);
            if (k_lane == 0) {
                float ot = yt * sm_gates[t];
                for (int m = 0; m <= t; ++m) {
                    ot = fmaf(sm_d[t][m], sm_u[m][v_local], ot);
                }
                out_ch[static_cast<size_t>(t) * tok_out + v_col] = ot;
            }
        }

        // 4) S <- factor * S + K^T @ (tail * U).
        const float factor = sm_gates[2 * CHUNK];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r] = scale4(s[r], factor);
        }
#pragma unroll 1
        for (int t = 0; t < len; ++t) {
            const float ut = sm_u[t][v_local] * sm_gates[CHUNK + t];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 kv =
                    *reinterpret_cast<const float4 *>(&sm_k[t][r * 16 + k_lane * 4]);
                s[r].x = fmaf(kv.x, ut, s[r].x);
                s[r].y = fmaf(kv.y, ut, s[r].y);
                s[r].z = fmaf(kv.z, ut, s[r].z);
                s[r].w = fmaf(kv.w, ut, s[r].w);
            }
        }

        if (ch + 1 < num_chunks) {
            __syncthreads();
        }
    }

    // Write final state back to global memory.
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int k0 = r * 16 + k_lane * 4;
        state_bh[static_cast<size_t>(k0 + 0) * DIM + v_col] = s[r].x;
        state_bh[static_cast<size_t>(k0 + 1) * DIM + v_col] = s[r].y;
        state_bh[static_cast<size_t>(k0 + 2) * DIM + v_col] = s[r].z;
        state_bh[static_cast<size_t>(k0 + 3) * DIM + v_col] = s[r].w;
    }
}

__device__ __forceinline__ float gate_act(float zv, int sigmoid_gate) {
    const float sig = 1.0f / (1.0f + expf(-zv));
    return sigmoid_gate ? sig : (zv * sig);
}

// Stage 3 (fused mixer only): in-place gated RMSNorm over D=128 (4 tokens per 128-thread WG).
__global__ __launch_bounds__(128) void gdn_gated_rms_norm_128_inplace_kernel(
    float *__restrict__ out,
    const float *__restrict__ z,
    const float *__restrict__ norm_w,
    int seq_len,
    int hv,
    float eps,
    int sigmoid_gate) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int t = static_cast<int>(blockIdx.x) * 4 + sg;
    const int bh = static_cast<int>(blockIdx.y);
    if (t >= seq_len) {
        return;
    }

    const int b_idx = bh / hv;
    const int h = bh % hv;
    const size_t row = static_cast<size_t>(b_idx) * static_cast<size_t>(seq_len) + t;
    const size_t off = (row * static_cast<size_t>(hv) + h) * DIM + lane * 4;

    const float4 y4 = *reinterpret_cast<const float4 *>(out + off);
    const float4 z4 = *reinterpret_cast<const float4 *>(z + off);
    const float4 w4 = *reinterpret_cast<const float4 *>(norm_w + lane * 4);

    const float ss = subwarp32_sum(dot4(y4, y4));
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(DIM)) + eps);

    const float4 res = make_float4(
        y4.x * inv_rms * w4.x * gate_act(z4.x, sigmoid_gate),
        y4.y * inv_rms * w4.y * gate_act(z4.y, sigmoid_gate),
        y4.z * inv_rms * w4.z * gate_act(z4.z, sigmoid_gate),
        y4.w * inv_rms * w4.w * gate_act(z4.w, sigmoid_gate));
    *reinterpret_cast<float4 *>(out + off) = res;
}

} // namespace gdn_wy

extern "C" int chunked_wy_gdn_recurrence_rocm(
    const float *q,
    const float *k,
    const float *v,
    const float *g,
    const float *beta,
    float *scratch,
    float *state,
    float *output,
    int bh,
    int seq_len,
    int64_t stream) {
    if (bh <= 0 || seq_len <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    const int num_chunks = (seq_len + gdn_wy::CHUNK - 1) / gdn_wy::CHUNK;
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_prepare_16_128_kernel<0>),
        dim3(num_chunks, bh, 1),
        dim3(256, 1, 1),
        0,
        hip_stream,
        q, k, g, beta, nullptr, nullptr, scratch, seq_len, num_chunks, 1, 1, 1.0f);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int>(err);
    }
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_scan_16_128_kernel<0>),
        dim3(4, bh, 1),
        dim3(128, 1, 1),
        0,
        hip_stream,
        q, k, v, scratch, state, output, seq_len, num_chunks, 1, 1, 1.0f);
    return static_cast<int>(hipGetLastError());
}

extern "C" int chunked_wy_gdn_recurrence_native_rocm(
    const float *q,
    const float *k,
    const float *v,
    const float *g,
    const float *beta,
    float *scratch,
    float *state,
    float *output,
    int batch,
    int num_heads,
    int seq_len,
    float qscale,
    int64_t stream) {
    if (batch <= 0 || num_heads <= 0 || seq_len <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    const int bh = batch * num_heads;
    const int num_chunks = (seq_len + gdn_wy::CHUNK - 1) / gdn_wy::CHUNK;
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_prepare_16_128_kernel<1>),
        dim3(num_chunks, bh, 1),
        dim3(256, 1, 1),
        0,
        hip_stream,
        q, k, g, beta, nullptr, nullptr, scratch, seq_len, num_chunks, num_heads, num_heads,
        qscale);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int>(err);
    }
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_scan_16_128_kernel<1>),
        dim3(4, bh, 1),
        dim3(128, 1, 1),
        0,
        hip_stream,
        q, k, v, scratch, state, output, seq_len, num_chunks, num_heads, num_heads, qscale);
    return static_cast<int>(hipGetLastError());
}

extern "C" int chunked_wy_gdn_mixer_prefill_rocm(
    const float *qkv,
    const float *a,
    const float *bgate,
    const float *z,
    const float *a_coef,
    const float *dt_bias,
    const float *norm_w,
    float *scratch,
    float *state,
    float *output,
    int batch,
    int seq_len,
    int hk,
    int hv,
    float eps,
    int sigmoid_gate,
    int64_t stream) {
    if (batch <= 0 || seq_len <= 0 || hk <= 0 || hv <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    const int bh = batch * hv;
    const int num_chunks = (seq_len + gdn_wy::CHUNK - 1) / gdn_wy::CHUNK;
    const float qscale = 0.08838834764831845f; // 1 / sqrt(128)
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_prepare_16_128_kernel<2>),
        dim3(num_chunks, bh, 1),
        dim3(256, 1, 1),
        0,
        hip_stream,
        qkv, nullptr, a, bgate, a_coef, dt_bias, scratch, seq_len, num_chunks, hk, hv, qscale);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int>(err);
    }
    hipLaunchKernelGGL(
        (gdn_wy::gdn_wy_scan_16_128_kernel<2>),
        dim3(4, bh, 1),
        dim3(128, 1, 1),
        0,
        hip_stream,
        qkv, nullptr, nullptr, scratch, state, output, seq_len, num_chunks, hk, hv, qscale);
    err = hipGetLastError();
    if (err != hipSuccess) {
        return static_cast<int>(err);
    }
    hipLaunchKernelGGL(
        gdn_wy::gdn_gated_rms_norm_128_inplace_kernel,
        dim3((seq_len + 3) / 4, bh, 1),
        dim3(128, 1, 1),
        0,
        hip_stream,
        output, z, norm_w, seq_len, hv, eps, sigmoid_gate);
    return static_cast<int>(hipGetLastError());
}
