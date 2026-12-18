// GDN (Gated Delta Net) Metal kernels for hanzo
// Ported from CUDA kernels in cuda/gdn.cu

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if defined(__HAVE_BFLOAT__)
typedef bfloat bfloat16_t;
#endif

// ============================================================================
// Kernel 1: gated_delta_rule_recurrence
//
// V-tiled recurrence with compile-time K dimension for register residency.
// Grid: (ceil(V/BV), B*H), Block: (BV,). Each thread owns BK registers of
// state. Threadgroup memory holds k_buf and q_buf (2*BK floats).
//
// q,k: [BH, S, K]  v: [BH, S, V]  g,beta: [BH, S]
// state: [BH, K, V] (in/out)  output: [BH, S, V]
// ============================================================================

template <int BK, int BV>
[[kernel]] void gated_delta_rule_kernel(
    const device float *q [[buffer(0)]], const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], device float *state [[buffer(5)]],
    device float *output [[buffer(6)]], constant int &seq_len [[buffer(7)]],
    constant int &v_dim [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int v_tile = tgpig.x;
  const int bh = tgpig.y;
  const int v_idx = v_tile * BV + (int)tid;

  if (v_idx >= v_dim)
    return;

  const device float *q_bh = q + bh * seq_len * BK;
  const device float *k_bh = k + bh * seq_len * BK;
  const device float *v_bh = v + bh * seq_len * v_dim;
  const device float *g_bh = g + bh * seq_len;
  const device float *beta_bh = beta + bh * seq_len;
  device float *state_bh = state + bh * BK * v_dim;
  device float *out_bh = output + bh * seq_len * v_dim;

  threadgroup float k_buf[BK];
  threadgroup float q_buf[BK];

  // Load state column into registers
  float s[BK];
  for (int j = 0; j < BK; j++) {
    s[j] = state_bh[j * v_dim + v_idx];
  }

  for (int t = 0; t < seq_len; t++) {
    // Collaboratively load k_t into threadgroup memory
    for (int j = (int)tid; j < BK; j += BV) {
      k_buf[j] = k_bh[t * BK + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = exp(g_bh[t]);
    float beta_t = beta_bh[t];
    float v_t = v_bh[t * v_dim + v_idx];

    // Fused pass 1: decay state + compute kv_mem
    float kv_mem = 0.0f;
    for (int j = 0; j < BK; j++) {
      s[j] *= decay;
      kv_mem = fma(s[j], k_buf[j], kv_mem);
    }

    float delta = (v_t - kv_mem) * beta_t;

    // Collaboratively load q_t into threadgroup memory
    for (int j = (int)tid; j < BK; j += BV) {
      q_buf[j] = q_bh[t * BK + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused pass 2: update state + compute output
    float y_t = 0.0f;
    for (int j = 0; j < BK; j++) {
      s[j] = fma(k_buf[j], delta, s[j]);
      y_t = fma(s[j], q_buf[j], y_t);
    }

    out_bh[t * v_dim + v_idx] = y_t;

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write state back
  for (int j = 0; j < BK; j++) {
    state_bh[j * v_dim + v_idx] = s[j];
  }
}

// Fallback kernel: runtime k_dim, still V-tiled
template <int BV, int MAX_K>
[[kernel]] void gated_delta_rule_kernel_fallback(
    const device float *q [[buffer(0)]], const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], device float *state [[buffer(5)]],
    device float *output [[buffer(6)]], constant int &seq_len [[buffer(7)]],
    constant int &k_dim [[buffer(8)]], constant int &v_dim [[buffer(9)]],
    threadgroup float *shared_mem [[threadgroup(0)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int v_tile = tgpig.x;
  const int bh = tgpig.y;
  const int v_idx = v_tile * BV + (int)tid;

  if (v_idx >= v_dim)
    return;

  const device float *q_bh = q + bh * seq_len * k_dim;
  const device float *k_bh = k + bh * seq_len * k_dim;
  const device float *v_bh = v + bh * seq_len * v_dim;
  const device float *g_bh = g + bh * seq_len;
  const device float *beta_bh = beta + bh * seq_len;
  device float *state_bh = state + bh * k_dim * v_dim;
  device float *out_bh = output + bh * seq_len * v_dim;

  threadgroup float *k_buf = shared_mem;
  threadgroup float *q_buf = shared_mem + k_dim;

  float s[MAX_K];
  for (int j = 0; j < k_dim; j++) {
    s[j] = state_bh[j * v_dim + v_idx];
  }

  for (int t = 0; t < seq_len; t++) {
    for (int j = (int)tid; j < k_dim; j += BV) {
      k_buf[j] = k_bh[t * k_dim + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = exp(g_bh[t]);
    float beta_t = beta_bh[t];
    float v_t = v_bh[t * v_dim + v_idx];

    float kv_mem = 0.0f;
    for (int j = 0; j < k_dim; j++) {
      s[j] *= decay;
      kv_mem = fma(s[j], k_buf[j], kv_mem);
    }

    float delta = (v_t - kv_mem) * beta_t;

    for (int j = (int)tid; j < k_dim; j += BV) {
      q_buf[j] = q_bh[t * k_dim + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_t = 0.0f;
    for (int j = 0; j < k_dim; j++) {
      s[j] = fma(k_buf[j], delta, s[j]);
      y_t = fma(s[j], q_buf[j], y_t);
    }

    out_bh[t * v_dim + v_idx] = y_t;

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int j = 0; j < k_dim; j++) {
    state_bh[j * v_dim + v_idx] = s[j];
  }
}

// Explicit instantiations
template [[host_name("gated_delta_rule_128_64")]] [[kernel]]
void gated_delta_rule_kernel<128, 64>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    constant int &, constant int &, uint2, uint);

template [[host_name("gated_delta_rule_64_64")]] [[kernel]]
void gated_delta_rule_kernel<64, 64>(const device float *, const device float *,
                                     const device float *, const device float *,
                                     const device float *, device float *,
                                     device float *, constant int &,
                                     constant int &, uint2, uint);

template [[host_name("gated_delta_rule_fallback")]] [[kernel]]
void gated_delta_rule_kernel_fallback<64, 256>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    constant int &, constant int &, constant int &, threadgroup float *, uint2,
    uint);

// ============================================================================
// Kernel 1b: prefill recurrence, one V row per 8 lanes.
//
// The gated delta rule is sequential over tokens, so the way to fill the GPU is to split the
// state, not the sequence: each V row of the K x V state is owned by LANES = 8 lanes of a
// simdgroup, which hold BK / 8 of its entries in registers. Per token a lane decays its entries,
// forms its part of S^T k, and a three-step shuffle sums the 8 parts; the row is then corrected
// and read back the same way with q. A simdgroup covers 4 rows, so a (head, 128-row) state is
// 4096 threads that never touch threadgroup memory or a barrier.
//
// Layout and per-lane split follow ggml-metal's kernel_gated_delta_net (ggml-org/llama.cpp,
// MIT; as carried in PrismML-Eng/llama.cpp).
//
// q,k: [BH, S, K]  v: [BH, S, V]  g,beta: [BH, S]  state: [BH, K, V] (in/out)  out: [BH, S, V]
// q is expected pre-scaled by 1/sqrt(K); g is the log decay; beta is the write strength.
// ============================================================================

template <int BK, int NSG>
[[kernel]] void gated_delta_rule_rows_kernel(
    const device float *q [[buffer(0)]], const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], device float *state [[buffer(5)]],
    device float *output [[buffer(6)]], constant int &seq_len [[buffer(7)]],
    constant int &v_dim [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]) {
  constexpr int LANES = 8;
  constexpr int ROWS_PER_SG = 32 / LANES;
  constexpr int SEG = BK / LANES;

  const int bh = tgpig.y;
  const int lane = (int)tiisg % LANES;
  const int row = ((int)tgpig.x * NSG + (int)sg) * ROWS_PER_SG + (int)tiisg / LANES;
  // v_dim is a multiple of ROWS_PER_SG, so a simdgroup is entirely in or out.
  if (row >= v_dim)
    return;

  const device float *q_bh = q + bh * seq_len * BK + lane * SEG;
  const device float *k_bh = k + bh * seq_len * BK + lane * SEG;
  const device float *v_bh = v + bh * seq_len * v_dim + row;
  const device float *g_bh = g + bh * seq_len;
  const device float *b_bh = beta + bh * seq_len;
  device float *state_bh = state + bh * BK * v_dim;
  device float *out_bh = output + bh * seq_len * v_dim + row;

  float ls[SEG];
  for (int j = 0; j < SEG; j++) {
    ls[j] = state_bh[(lane * SEG + j) * v_dim + row];
  }

  for (int t = 0; t < seq_len; t++) {
    const float g_exp = exp(g_bh[t]);
    float s_k = 0.0f;
    for (int j = 0; j < SEG; j++) {
      ls[j] *= g_exp;
      s_k = fma(ls[j], k_bh[j], s_k);
    }
    for (int offset = 1; offset < LANES; offset <<= 1) {
      s_k += simd_shuffle_xor(s_k, offset);
    }

    const float d = (v_bh[0] - s_k) * b_bh[t];

    float y = 0.0f;
    for (int j = 0; j < SEG; j++) {
      ls[j] = fma(k_bh[j], d, ls[j]);
      y = fma(ls[j], q_bh[j], y);
    }
    for (int offset = 1; offset < LANES; offset <<= 1) {
      y += simd_shuffle_xor(y, offset);
    }

    if (lane == 0) {
      out_bh[0] = y;
    }

    q_bh += BK;
    k_bh += BK;
    v_bh += v_dim;
    out_bh += v_dim;
  }

  for (int j = 0; j < SEG; j++) {
    state_bh[(lane * SEG + j) * v_dim + row] = ls[j];
  }
}

template [[host_name("gated_delta_rule_rows_128_4")]] [[kernel]]
void gated_delta_rule_rows_kernel<128, 4>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    constant int &, constant int &, uint2, uint, uint);

template [[host_name("gated_delta_rule_rows_64_4")]] [[kernel]]
void gated_delta_rule_rows_kernel<64, 4>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    constant int &, constant int &, uint2, uint, uint);

// ============================================================================
// Kernel 1d: Chunked WY GDN prefill (chunk=16, K=128, V=128) using native F32
//            simdgroup_float8x8 MMA on Apple Silicon (M1-M5).
//
// Stage 1 (`gdn_wy_prepare_16_128`): parallel across all (chunk, bh).
//   Computes per-chunk cumulative decay G, lower-triangular A = beta * exp(G_t - G_s) * (K K^T),
//   D = exp(G_t - G_s) * (Q K^T), solves Tb = (I + A)^{-1} diag(beta), and stores gates
//   [gamma(16), tail(16), factor(1)] into scratch[bh, chunk, 548].
//
// Stage 2 (`gdn_wy_scan_16_128`): 4 threadgroups per bh (32 V-cols per TG, 4 simdgroups x 8 V-cols).
//   Holds state S[128, 8] in 16 simdgroup_float8x8 tiles per simdgroup (zero spills),
//   scanning chunks with native F32 simdgroup_multiply_accumulate for:
//     X = K @ S, Y = Q @ S, Z = V - gamma * X,
//     U = Tb @ Z, O = gamma * Y + D @ U,
//     S <- factor * S + K^T @ (tail * U).
// ============================================================================

constant constexpr uint WY_CHUNK = 16u;
constant constexpr uint WY_DIM = 128u;
constant constexpr uint WY_QK_STRIDE = 132u;  // 128 + 4 pad (16-byte aligned, bank-conflict free)
constant constexpr uint WY_V_COLS = 32u;      // 32 V-cols per TG (4 TGs/head -> 16 st tiles/sg, 0 spills)
constant constexpr uint WY_V_STRIDE = 36u;    // 32 + 4 pad (16-byte aligned, bank-conflict free)
constant constexpr uint WY_REC_FLOATS = 548u; // 256 (Tb) + 256 (D) + 36 (gates)

template <bool NATIVE>
[[kernel]] void gdn_wy_prepare_16_128_kernel(
    const device float *q [[buffer(0)]],
    const device float *k [[buffer(1)]],
    const device float *g [[buffer(2)]],
    const device float *beta [[buffer(3)]],
    device float *scratch [[buffer(4)]],
    constant int &seq_len [[buffer(5)]],
    constant int &num_chunks [[buffer(6)]],
    constant int &num_heads [[buffer(7)]],
    constant float &qscale [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ch = tgpig.x;
  const uint bh = tgpig.y;
  if (int(ch) >= num_chunks)
    return;

  const uint chunk_start = ch * WY_CHUNK;
  const uint rem = (uint(seq_len) > chunk_start) ? (uint(seq_len) - chunk_start) : 0u;
  const uint len = min(WY_CHUNK, rem);
  if (len == 0u)
    return;

  const uint b_idx = NATIVE ? (bh / uint(num_heads)) : bh;
  const uint head = NATIVE ? (bh % uint(num_heads)) : 0u;
  const ulong tok_d = NATIVE ? (ulong(num_heads) * WY_DIM) : ulong(WY_DIM);
  const ulong tok_gb = NATIVE ? ulong(num_heads) : ulong(1u);
  const ulong row_base = ulong(b_idx) * ulong(seq_len) + ulong(chunk_start);

  const device float *q_ch = q + row_base * tok_d + ulong(head) * WY_DIM;
  const device float *k_ch = k + row_base * tok_d + ulong(head) * WY_DIM;
  const device float *g_ch = g + row_base * tok_gb + ulong(head);
  const device float *b_ch = beta + row_base * tok_gb + ulong(head);

  threadgroup float tg_q[WY_CHUNK * WY_QK_STRIDE];
  threadgroup float tg_k[WY_CHUNK * WY_QK_STRIDE];
  threadgroup float tg_kk[WY_CHUNK * WY_CHUNK];
  threadgroup float tg_qk[WY_CHUNK * WY_CHUNK];
  threadgroup float tg_A[WY_CHUNK][WY_CHUNK];
  threadgroup float tg_G[WY_CHUNK];
  threadgroup float tg_beta[WY_CHUNK];

  // Cooperative float4 load of Q and K (16 * 32 = 512 float4s across 256 threads = 2 loads/thread).
  for (uint idx = tid; idx < WY_CHUNK * (WY_DIM / 4u); idx += 256u) {
    const uint t = idx >> 5;
    const uint c4 = (idx & 31u) * 4u;
    float4 qv = float4(0.0f);
    float4 kv = float4(0.0f);
    if (t < len) {
      qv = *reinterpret_cast<const device float4 *>(q_ch + ulong(t) * tok_d + c4);
      if (NATIVE) {
        qv *= qscale;
      }
      kv = *reinterpret_cast<const device float4 *>(k_ch + ulong(t) * tok_d + c4);
    }
    *reinterpret_cast<threadgroup float4 *>(tg_q + t * WY_QK_STRIDE + c4) = qv;
    *reinterpret_cast<threadgroup float4 *>(tg_k + t * WY_QK_STRIDE + c4) = kv;
  }

  if (tid < WY_CHUNK) {
    tg_G[tid] = (tid < len) ? g_ch[ulong(tid) * tok_gb] : 0.0f;
    tg_beta[tid] = (tid < len) ? b_ch[ulong(tid) * tok_gb] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float acc = 0.0f;
    for (uint t = 0u; t < WY_CHUNK; ++t) {
      acc += tg_G[t];
      tg_G[t] = acc;
    }
  }

  // Simdgroups 0..3 compute K @ K^T (4 8x8 tiles); simdgroups 4..7 compute Q @ K^T (4 8x8 tiles).
  const bool is_qk = (sg >= 4u);
  const uint tile_id = sg & 3u;
  const uint tp = tile_id >> 1;
  const uint sp = tile_id & 1u;
  const threadgroup float *lhs_base = is_qk ? tg_q : tg_k;

  simdgroup_float8x8 dot_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint c = 0u; c < (WY_DIM / 8u); ++c) {
    simdgroup_float8x8 a_tile, bt_tile;
    simdgroup_load(a_tile, lhs_base + (8u * tp) * WY_QK_STRIDE + 8u * c, WY_QK_STRIDE);
    simdgroup_load(bt_tile, tg_k + (8u * sp) * WY_QK_STRIDE + 8u * c, WY_QK_STRIDE, ulong2(0), true);
    simdgroup_multiply_accumulate(dot_acc, a_tile, bt_tile, dot_acc);
  }
  threadgroup float *dst_mat = is_qk ? tg_qk : tg_kk;
  simdgroup_store(dot_acc, dst_mat + (8u * tp) * WY_CHUNK + 8u * sp, WY_CHUNK);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float *rec = scratch + (ulong(bh) * ulong(num_chunks) + ulong(ch)) * WY_REC_FLOATS;
  device float *rec_tb = rec;
  device float *rec_d = rec + 256u;
  device float *rec_gates = rec + 512u;

  const uint t = tid >> 4;
  const uint s = tid & 15u;
  const float decay =
      (s <= t && t < len) ? ((s < t) ? metal::exp(tg_G[t] - tg_G[s]) : 1.0f) : 0.0f;
  tg_A[t][s] = (s < t && t < len) ? (tg_beta[t] * decay * tg_kk[t * WY_CHUNK + s]) : 0.0f;
  rec_d[t * WY_CHUNK + s] = (s <= t && t < len) ? (decay * tg_qk[t * WY_CHUNK + s]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Solve lower-triangular (I + A) * Tb = diag(beta) in parallel across 16 columns.
  if (tid < WY_CHUNK) {
    const uint col = tid;
    const float b_col = (col < len) ? tg_beta[col] : 0.0f;
    float x[WY_CHUNK];
    for (uint r = 0u; r < col; ++r) {
      x[r] = 0.0f;
      rec_tb[r * WY_CHUNK + col] = 0.0f;
    }
    x[col] = b_col;
    rec_tb[col * WY_CHUNK + col] = b_col;
    for (uint r = col + 1u; r < WY_CHUNK; ++r) {
      float acc = 0.0f;
      for (uint m = col; m < r; ++m) {
        acc = metal::fma(tg_A[r][m], x[m], acc);
      }
      const float val = (r < len) ? -acc : 0.0f;
      x[r] = val;
      rec_tb[r * WY_CHUNK + col] = val;
    }
    const float g_last = tg_G[len - 1u];
    rec_gates[col] = (col < len) ? metal::exp(tg_G[col]) : 0.0f;
    rec_gates[WY_CHUNK + col] = (col < len) ? metal::exp(g_last - tg_G[col]) : 0.0f;
    if (col == 0u) {
      rec_gates[2u * WY_CHUNK] = metal::exp(g_last);
    }
  }
}

template [[host_name("gdn_wy_prepare_16_128")]] [[kernel]]
void gdn_wy_prepare_16_128_kernel<false>(
    const device float *, const device float *, const device float *, const device float *,
    device float *, constant int &, constant int &, constant int &, constant float &,
    uint2, uint, uint);

template [[host_name("gdn_wy_prepare_16_128_native")]] [[kernel]]
void gdn_wy_prepare_16_128_kernel<true>(
    const device float *, const device float *, const device float *, const device float *,
    device float *, constant int &, constant int &, constant int &, constant float &,
    uint2, uint, uint);

template <bool NATIVE>
[[kernel]] void gdn_wy_scan_16_128_kernel(
    const device float *q [[buffer(0)]],
    const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]],
    const device float *scratch [[buffer(3)]],
    device float *state [[buffer(4)]],
    device float *output [[buffer(5)]],
    constant int &seq_len [[buffer(6)]],
    constant int &num_chunks [[buffer(7)]],
    constant int &num_heads [[buffer(8)]],
    constant float &qscale [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane_index [[thread_index_in_simdgroup]]) {
  const uint v_block = tgpig.x * WY_V_COLS;
  const uint bh = tgpig.y;
  const uint v0 = v_block + sg * 8u;

  // Apple Silicon simdgroup_float8x8 thread-element coordinate mapping (2 adjacent cols per lane).
  const ushort lane = ushort(lane_index);
  const ushort quad = lane >> 2;
  const ushort sg_row = (quad & 4u) + ((lane >> 1) & 3u);
  const ushort sg_col = (quad & 2u) * 2u + (lane & 1u) * 2u;

  const uint b_idx = NATIVE ? (bh / uint(num_heads)) : bh;
  const uint head = NATIVE ? (bh % uint(num_heads)) : 0u;
  const ulong tok_d = NATIVE ? (ulong(num_heads) * WY_DIM) : ulong(WY_DIM);
  const ulong b_seq = ulong(b_idx) * ulong(seq_len);

  device float *state_bh = state + ulong(bh) * WY_DIM * WY_DIM;
  const device float *q_bh = q + b_seq * tok_d + ulong(head) * WY_DIM;
  const device float *k_bh = k + b_seq * tok_d + ulong(head) * WY_DIM;
  const device float *v_bh = v + b_seq * tok_d + ulong(head) * WY_DIM;
  device float *out_bh = output + b_seq * tok_d + ulong(head) * WY_DIM;
  const device float *rec_bh = scratch + ulong(bh) * ulong(num_chunks) * WY_REC_FLOATS;

  threadgroup float tg_q[WY_CHUNK * WY_QK_STRIDE];
  threadgroup float tg_k[WY_CHUNK * WY_QK_STRIDE];
  threadgroup float tg_v[WY_CHUNK * WY_V_STRIDE];
  threadgroup float tg_tb[WY_CHUNK * WY_CHUNK];
  threadgroup float tg_d[WY_CHUNK * WY_CHUNK];
  threadgroup float tg_gates[36];

  // Load initial state S[128, 8] into 16 simdgroup_float8x8 tiles (32 floats/lane -> zero spills).
  simdgroup_float8x8 st[16];
  for (uint c = 0u; c < 16u; ++c) {
    simdgroup_load(st[c], state_bh + (8u * c) * WY_DIM + v0, WY_DIM);
  }

  for (uint ch = 0u; ch < uint(num_chunks); ++ch) {
    const uint chunk_start = ch * WY_CHUNK;
    const uint len = min(WY_CHUNK, uint(seq_len) - chunk_start);
    const device float *q_ch = q_bh + ulong(chunk_start) * tok_d;
    const device float *k_ch = k_bh + ulong(chunk_start) * tok_d;
    const device float *v_ch = v_bh + ulong(chunk_start) * tok_d;
    device float *out_ch = out_bh + ulong(chunk_start) * tok_d;
    const device float *rec = rec_bh + ulong(ch) * WY_REC_FLOATS;

    // Stage Q, K (512 float4s -> 4/thread) and V (128 float4s -> 1/thread).
    for (uint idx = tid; idx < WY_CHUNK * (WY_DIM / 4u); idx += 128u) {
      const uint t = idx >> 5;
      const uint c4 = (idx & 31u) * 4u;
      float4 qv = float4(0.0f);
      float4 kv = float4(0.0f);
      if (t < len) {
        qv = *reinterpret_cast<const device float4 *>(q_ch + ulong(t) * tok_d + c4);
        if (NATIVE) {
          qv *= qscale;
        }
        kv = *reinterpret_cast<const device float4 *>(k_ch + ulong(t) * tok_d + c4);
      }
      *reinterpret_cast<threadgroup float4 *>(tg_q + t * WY_QK_STRIDE + c4) = qv;
      *reinterpret_cast<threadgroup float4 *>(tg_k + t * WY_QK_STRIDE + c4) = kv;
    }
    {
      const uint t = tid >> 3;
      const uint c4 = (tid & 7u) * 4u;
      float4 vv = (t < len)
                      ? *reinterpret_cast<const device float4 *>(v_ch + ulong(t) * tok_d + v_block + c4)
                      : float4(0.0f);
      *reinterpret_cast<threadgroup float4 *>(tg_v + t * WY_V_STRIDE + c4) = vv;
    }
    for (uint idx = tid; idx < 256u; idx += 128u) {
      tg_tb[idx] = rec[idx];
      tg_d[idx] = rec[256u + idx];
    }
    if (tid < 33u) {
      tg_gates[tid] = rec[512u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1) X = K @ S and Y = Q @ S ([16, 128] @ [128, 8] -> [16, 8]).
    simdgroup_float8x8 rem0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 rem1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 out0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 out1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_float8x8 k0, k1, q0, q1;
      simdgroup_load(k0, tg_k + 8u * c, WY_QK_STRIDE);
      simdgroup_load(k1, tg_k + 8u * WY_QK_STRIDE + 8u * c, WY_QK_STRIDE);
      simdgroup_load(q0, tg_q + 8u * c, WY_QK_STRIDE);
      simdgroup_load(q1, tg_q + 8u * WY_QK_STRIDE + 8u * c, WY_QK_STRIDE);
      simdgroup_multiply_accumulate(rem0, k0, st[c], rem0);
      simdgroup_multiply_accumulate(rem1, k1, st[c], rem1);
      simdgroup_multiply_accumulate(out0, q0, st[c], out0);
      simdgroup_multiply_accumulate(out1, q1, st[c], out1);
    }

    // 2) Z = V - gamma * X, Y_scaled = gamma * Y — zero threadgroup round-trip!
    {
      const float g0 = tg_gates[sg_row];
      const float g1 = tg_gates[8u + sg_row];
      simdgroup_float8x8 v0m, v1m;
      simdgroup_load(v0m, tg_v + sg * 8u, WY_V_STRIDE);
      simdgroup_load(v1m, tg_v + 8u * WY_V_STRIDE + sg * 8u, WY_V_STRIDE);
      rem0.thread_elements()[0] = v0m.thread_elements()[0] - rem0.thread_elements()[0] * g0;
      rem0.thread_elements()[1] = v0m.thread_elements()[1] - rem0.thread_elements()[1] * g0;
      rem1.thread_elements()[0] = v1m.thread_elements()[0] - rem1.thread_elements()[0] * g1;
      rem1.thread_elements()[1] = v1m.thread_elements()[1] - rem1.thread_elements()[1] * g1;
      out0.thread_elements()[0] *= g0;
      out0.thread_elements()[1] *= g0;
      out1.thread_elements()[0] *= g1;
      out1.thread_elements()[1] *= g1;
    }

    // 3) U = Tb @ Z and O = gamma * Y + D @ U (lower-triangular -> skip upper-right tile).
    simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 tb00, tb10, tb11;
    simdgroup_load(tb00, tg_tb, WY_CHUNK);
    simdgroup_load(tb10, tg_tb + 8u * WY_CHUNK, WY_CHUNK);
    simdgroup_load(tb11, tg_tb + 8u * WY_CHUNK + 8u, WY_CHUNK);
    simdgroup_multiply_accumulate(u0, tb00, rem0, u0);
    simdgroup_multiply_accumulate(u1, tb10, rem0, u1);
    simdgroup_multiply_accumulate(u1, tb11, rem1, u1);

    simdgroup_float8x8 d00, d10, d11;
    simdgroup_load(d00, tg_d, WY_CHUNK);
    simdgroup_load(d10, tg_d + 8u * WY_CHUNK, WY_CHUNK);
    simdgroup_load(d11, tg_d + 8u * WY_CHUNK + 8u, WY_CHUNK);
    simdgroup_multiply_accumulate(out0, d00, u0, out0);
    simdgroup_multiply_accumulate(out1, d10, u0, out1);
    simdgroup_multiply_accumulate(out1, d11, u1, out1);

    // 4) Emit O[t, v] directly from registers (packed float2) and scale U_tail = tail * U.
    {
      const uint r0 = sg_row;
      const uint r1 = 8u + sg_row;
      if (r0 < len) {
        *reinterpret_cast<device float2 *>(out_ch + ulong(r0) * tok_d + v0 + sg_col) =
            float2(out0.thread_elements()[0], out0.thread_elements()[1]);
      }
      if (r1 < len) {
        *reinterpret_cast<device float2 *>(out_ch + ulong(r1) * tok_d + v0 + sg_col) =
            float2(out1.thread_elements()[0], out1.thread_elements()[1]);
      }
      const float tl0 = tg_gates[WY_CHUNK + r0];
      const float tl1 = tg_gates[WY_CHUNK + r1];
      u0.thread_elements()[0] *= tl0;
      u0.thread_elements()[1] *= tl0;
      u1.thread_elements()[0] *= tl1;
      u1.thread_elements()[1] *= tl1;
    }

    // 5) S <- factor * S + K^T @ U_tail.
    const float factor = tg_gates[2u * WY_CHUNK];
    for (uint c = 0u; c < 16u; ++c) {
      st[c].thread_elements()[0] *= factor;
      st[c].thread_elements()[1] *= factor;
      simdgroup_float8x8 kt0, kt1;
      simdgroup_load(kt0, tg_k + 8u * c, WY_QK_STRIDE, ulong2(0), true);
      simdgroup_load(kt1, tg_k + 8u * WY_QK_STRIDE + 8u * c, WY_QK_STRIDE, ulong2(0), true);
      simdgroup_multiply_accumulate(st[c], kt0, u0, st[c]);
      simdgroup_multiply_accumulate(st[c], kt1, u1, st[c]);
    }

    if (ch + 1u < uint(num_chunks)) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (uint c = 0u; c < 16u; ++c) {
    simdgroup_store(st[c], state_bh + (8u * c) * WY_DIM + v0, WY_DIM);
  }
}

template [[host_name("gdn_wy_scan_16_128")]] [[kernel]]
void gdn_wy_scan_16_128_kernel<false>(
    const device float *, const device float *, const device float *, const device float *,
    device float *, device float *, constant int &, constant int &, constant int &,
    constant float &, uint2, uint, uint, uint);

template [[host_name("gdn_wy_scan_16_128_native")]] [[kernel]]
void gdn_wy_scan_16_128_kernel<true>(
    const device float *, const device float *, const device float *, const device float *,
    device float *, device float *, constant int &, constant int &, constant int &,
    constant float &, uint2, uint, uint, uint);

// ============================================================================
// Kernel 2a: causal_conv1d_update (decode path, single step)
// ============================================================================

template <typename T>
[[kernel]] void causal_conv1d_update_kernel(
    const device T *x [[buffer(0)]], const device T *weight [[buffer(1)]],
    device T *conv_state [[buffer(2)]], device T *output [[buffer(3)]],
    constant int &batch_size [[buffer(4)]],
    constant int &conv_dim [[buffer(5)]],
    constant int &kernel_size [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int ch = gid.x;
  const int b = gid.y;

  if (ch >= conv_dim || b >= batch_size)
    return;

  device T *cs = conv_state + (b * conv_dim + ch) * kernel_size;
  const device T *w = weight + ch * kernel_size;

  // Shift state left by 1
  for (int i = 0; i < kernel_size - 1; i++) {
    cs[i] = cs[i + 1];
  }
  cs[kernel_size - 1] = x[b * conv_dim + ch];

  // Dot product with weight
  float acc = 0.0f;
  for (int i = 0; i < kernel_size; i++) {
    acc += (float)cs[i] * (float)w[i];
  }

  // SiLU activation
  float sig = 1.0f / (1.0f + exp(-acc));
  float result = acc * sig;

  output[b * conv_dim + ch] = (T)result;
}

#define instantiate_conv1d_update(type)                                        \
  template [[host_name("causal_conv1d_update_" #type)]] [[kernel]]             \
  void causal_conv1d_update_kernel<type>(                                      \
      const device type *, const device type *, device type *, device type *,  \
      constant int &, constant int &, constant int &, uint2);

instantiate_conv1d_update(half);
instantiate_conv1d_update(bfloat16_t);
instantiate_conv1d_update(float);

// ============================================================================
// Kernel 2b: causal_conv1d_full (prefill path)
// ============================================================================

template <typename T>
[[kernel]] void causal_conv1d_full_kernel(
    const device T *x [[buffer(0)]], const device T *weight [[buffer(1)]],
    device T *output [[buffer(2)]], constant int &batch_size [[buffer(3)]],
    constant int &conv_dim [[buffer(4)]], constant int &seq_len [[buffer(5)]],
    constant int &kernel_size [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int ch = gid.x;
  const int pos = gid.y;
  const int b = gid.z;

  if (ch >= conv_dim || pos >= seq_len || b >= batch_size)
    return;

  const device T *x_bch = x + (b * conv_dim + ch) * seq_len;
  const device T *w = weight + ch * kernel_size;

  float acc = 0.0f;
  for (int i = 0; i < kernel_size; i++) {
    int src_pos = pos - (kernel_size - 1) + i;
    float x_val = (src_pos >= 0) ? (float)x_bch[src_pos] : 0.0f;
    acc += x_val * (float)w[i];
  }

  // SiLU
  float sig = 1.0f / (1.0f + exp(-acc));
  float result = acc * sig;

  output[(b * conv_dim + ch) * seq_len + pos] = (T)result;
}

template <typename T>
[[kernel]] void save_conv_state_kernel(const device T *x [[buffer(0)]],
                                       device T *conv_state_out [[buffer(1)]],
                                       constant int &batch_size [[buffer(2)]],
                                       constant int &conv_dim [[buffer(3)]],
                                       constant int &seq_len [[buffer(4)]],
                                       constant int &kernel_size [[buffer(5)]],
                                       uint2 gid [[thread_position_in_grid]]) {
  const int ch = gid.x;
  const int b = gid.y;

  if (ch >= conv_dim || b >= batch_size)
    return;

  const device T *x_bch = x + (b * conv_dim + ch) * seq_len;
  device T *cs = conv_state_out + (b * conv_dim + ch) * kernel_size;

  int pad = kernel_size - seq_len;
  for (int i = 0; i < kernel_size; i++) {
    if (i < pad) {
      cs[i] = (T)0.0f;
    } else {
      cs[i] = x_bch[seq_len - kernel_size + i];
    }
  }
}

#define instantiate_conv1d_full(type)                                          \
  template [[host_name("causal_conv1d_full_" #type)]] [[kernel]]               \
  void causal_conv1d_full_kernel<type>(                                        \
      const device type *, const device type *, device type *, constant int &, \
      constant int &, constant int &, constant int &, uint3);                  \
  template [[host_name("save_conv_state_" #type)]] [[kernel]]                  \
  void save_conv_state_kernel<type>(const device type *, device type *,        \
                                    constant int &, constant int &,            \
                                    constant int &, constant int &, uint2);

instantiate_conv1d_full(half);
instantiate_conv1d_full(bfloat16_t);
instantiate_conv1d_full(float);

// ============================================================================
// Kernel 3: fused_gdn_gating
//
// Fuses: beta = sigmoid(b), g = -exp(a_log) * softplus(a + dt_bias)
// ============================================================================

template <typename T>
[[kernel]] void fused_gdn_gating_kernel(
    const device T *b_in [[buffer(0)]], const device T *a_in [[buffer(1)]],
    const device float *a_log [[buffer(2)]],
    const device float *dt_bias [[buffer(3)]], device T *beta_out [[buffer(4)]],
    device T *g_out [[buffer(5)]], constant int &total_elements [[buffer(6)]],
    constant int &num_heads [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = gid;
  if (idx >= total_elements)
    return;

  int head_idx = idx % num_heads;

  // beta = sigmoid(b)
  float b_val = (float)b_in[idx];
  float beta_val = 1.0f / (1.0f + exp(-b_val));

  // g = -exp(a_log) * softplus(a + dt_bias)
  float a_val = (float)a_in[idx];
  float a_log_val = a_log[head_idx];
  float dt_bias_val = dt_bias[head_idx];

  float sp_input = a_val + dt_bias_val;
  float softplus_val = log(1.0f + exp(sp_input));
  float g_val = -exp(a_log_val) * softplus_val;

  beta_out[idx] = (T)beta_val;
  g_out[idx] = (T)g_val;
}

#define instantiate_gdn_gating(type)                                           \
  template [[host_name("fused_gdn_gating_" #type)]] [[kernel]]                 \
  void fused_gdn_gating_kernel<type>(                                          \
      const device type *, const device type *, const device float *,          \
      const device float *, device type *, device type *, constant int &,      \
      constant int &, uint);

instantiate_gdn_gating(half);
instantiate_gdn_gating(bfloat16_t);

// ============================================================================
// Kernel 3b: fused_gdn_gating_neg_exp_f32 (GGUF path: neg_exp_a = -exp(A_log))
//
// Fuses: beta = sigmoid(b), g = neg_exp_a[h] * softplus(a + dt_bias[h])
// Uses numerically stable softplus with threshold 20.0 matching QGatedDeltaNet.
// ============================================================================
[[kernel]] void fused_gdn_gating_neg_exp_f32(
    const device float *b_in [[buffer(0)]],
    const device float *a_in [[buffer(1)]],
    const device float *neg_exp_a [[buffer(2)]],
    const device float *dt_bias [[buffer(3)]],
    device float *beta_out [[buffer(4)]],
    device float *g_out [[buffer(5)]],
    constant int &total_elements [[buffer(6)]],
    constant int &num_heads [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = (int)gid;
  if (idx >= total_elements)
    return;

  const int head_idx = idx % num_heads;
  const float b_val = b_in[idx];
  const float beta_val = 1.0f / (1.0f + exp(-b_val));

  const float xa = a_in[idx] + dt_bias[head_idx];
  float sp;
  if (xa > 20.0f) {
    sp = xa;
  } else if (xa > 0.0f) {
    sp = xa + log(1.0f + exp(-xa));
  } else {
    sp = log(1.0f + exp(xa));
  }

  beta_out[idx] = beta_val;
  g_out[idx] = neg_exp_a[head_idx] * sp;
}
