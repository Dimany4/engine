#include "utils.metal"
#include <metal_stdlib>
using namespace metal;

// Fused topk-weighted reduce across MoE expert assignments.
// Input rows are in (token, slot)-major order: row `t*topk + s` is token `t`'s
// `s`-th expert contribution. Output row `t` is the topk-weighted sum across
// slots. Accumulation happens in fp32 regardless of T to preserve precision.
template <typename T>
[[kernel]] void moe_weighted_reduce_flat(
    const device T *inputs [[buffer(0)]],
    const device float *topk_weights [[buffer(1)]],
    device T *outputs [[buffer(2)]],
    const constant int &num_tokens [[buffer(3)]],
    const constant int &hidden [[buffer(4)]],
    const constant int &topk [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int h = int(gid.x);
  const int t = int(gid.y);
  if (h >= hidden || t >= num_tokens) {
    return;
  }
  const size_t assignment_base = size_t(t) * size_t(topk);
  float acc = 0.0f;
  for (int s = 0; s < topk; ++s) {
    const size_t assignment = assignment_base + size_t(s);
    acc += static_cast<float>(inputs[assignment * size_t(hidden) + size_t(h)]) *
           topk_weights[assignment];
  }
  outputs[size_t(t) * size_t(hidden) + size_t(h)] = static_cast<T>(acc);
}

#define instantiate_moe_weighted_reduce(type)                                  \
  template [[host_name("moe_weighted_reduce_flat_" #type)]] [[kernel]] void    \
  moe_weighted_reduce_flat<type>(                                              \
      const device type *inputs [[buffer(0)]],                                 \
      const device float *topk_weights [[buffer(1)]],                          \
      device type *outputs [[buffer(2)]],                                      \
      const constant int &num_tokens [[buffer(3)]],                            \
      const constant int &hidden [[buffer(4)]],                                \
      const constant int &topk [[buffer(5)]],                                  \
      uint2 gid [[thread_position_in_grid]]);

instantiate_moe_weighted_reduce(float)
instantiate_moe_weighted_reduce(bfloat)
instantiate_moe_weighted_reduce(half)

// ============================================================================
// Fused MoE Router: Softmax + Top-K + Optional Renorm (1 threadgroup per token)
// Supports num_experts <= 512, topk <= 16. Output: indices (u32), weights (f32).
// ============================================================================
template <typename T>
[[kernel]] void moe_softmax_topk_renorm(
    const device T *logits [[buffer(0)]],
    device uint32_t *out_indices [[buffer(1)]],
    device float *out_weights [[buffer(2)]],
    const constant int &num_tokens [[buffer(3)]],
    const constant int &num_experts [[buffer(4)]],
    const constant int &topk [[buffer(5)]],
    const constant int &renorm [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int t = int(tg_id);
  if (t >= num_tokens) {
    return;
  }
  const device T *row = logits + size_t(t) * size_t(num_experts);
  threadgroup float vals[512];
  threadgroup float sg_val[8];
  threadgroup int sg_idx[8];

  // Load logits (up to 2 per thread for num_experts <= 512, 256 threads/TG)
  float local_max = -INFINITY;
  for (int i = int(tid); i < num_experts; i += 256) {
    float v = float(row[i]);
    vals[i] = v;
    local_max = max(local_max, v);
  }
  local_max = simd_max(local_max);
  if (lane == 0) {
    sg_val[sg_id] = local_max;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float row_max = sg_val[0];
  for (int s = 1; s < 8; ++s) {
    row_max = max(row_max, sg_val[s]);
  }

  // Exponentiate and compute softmax denominator
  float local_sum = 0.0f;
  for (int i = int(tid); i < num_experts; i += 256) {
    float e = exp(vals[i] - row_max);
    vals[i] = e;
    local_sum += e;
  }
  local_sum = simd_sum(local_sum);
  if (lane == 0) {
    sg_val[sg_id] = local_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float denom = 0.0f;
  for (int s = 0; s < 8; ++s) {
    denom += sg_val[s];
  }
  float inv_denom = 1.0f / denom;
  for (int i = int(tid); i < num_experts; i += 256) {
    vals[i] *= inv_denom;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Iterative top-k selection (k <= 16)
  threadgroup uint32_t sel_idx[16];
  threadgroup float sel_val[16];
  for (int k = 0; k < topk; ++k) {
    float best_v = -INFINITY;
    int best_i = -1;
    for (int i = int(tid); i < num_experts; i += 256) {
      float v = vals[i];
      if (v > best_v) {
        best_v = v;
        best_i = i;
      }
    }
    // Simdgroup argmax (break ties by smaller index)
    for (ushort offset = 16; offset > 0; offset >>= 1) {
      float ov = simd_shuffle_down(best_v, offset);
      int oi = simd_shuffle_down(best_i, offset);
      if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      sg_val[sg_id] = best_v;
      sg_idx[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float bv = sg_val[0];
      int bi = sg_idx[0];
      for (int s = 1; s < 8; ++s) {
        float ov = sg_val[s];
        int oi = sg_idx[s];
        if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
          bv = ov;
          bi = oi;
        }
      }
      sel_idx[k] = uint32_t(bi);
      sel_val[k] = bv;
      vals[bi] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < uint(topk)) {
    float w = sel_val[tid];
    if (renorm != 0) {
      float s = 0.0f;
      for (int k = 0; k < topk; ++k) {
        s += sel_val[k];
      }
      w /= s;
    }
    out_indices[size_t(t) * size_t(topk) + tid] = sel_idx[tid];
    out_weights[size_t(t) * size_t(topk) + tid] = w;
  }
}

#define instantiate_moe_softmax_topk_renorm(type)                              \
  template [[host_name("moe_softmax_topk_renorm_" #type)]] [[kernel]] void     \
  moe_softmax_topk_renorm<type>(                                               \
      const device type *logits [[buffer(0)]],                                 \
      device uint32_t *out_indices [[buffer(1)]],                              \
      device float *out_weights [[buffer(2)]],                                 \
      const constant int &num_tokens [[buffer(3)]],                            \
      const constant int &num_experts [[buffer(4)]],                           \
      const constant int &topk [[buffer(5)]],                                  \
      const constant int &renorm [[buffer(6)]],                                \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint tg_id [[threadgroup_position_in_grid]],                             \
      uint sg_id [[simdgroup_index_in_threadgroup]],                           \
      uint lane [[thread_index_in_simdgroup]]);

instantiate_moe_softmax_topk_renorm(float)
instantiate_moe_softmax_topk_renorm(bfloat)
instantiate_moe_softmax_topk_renorm(half)

// ============================================================================
// Fused MoE combine + gated shared expert:
//   out[t, h] = sum_s(topk_weights[t, s] * routed[t, s, h])
//             + sigmoid(shared_gate[t]) * shared[t, h]
// ============================================================================
template <typename T>
[[kernel]] void moe_weighted_reduce_add_shared(
    const device T *routed [[buffer(0)]],
    const device float *topk_weights [[buffer(1)]],
    const device T *shared [[buffer(2)]],
    const device T *shared_gate [[buffer(3)]],
    device T *outputs [[buffer(4)]],
    const constant int &num_tokens [[buffer(5)]],
    const constant int &hidden [[buffer(6)]],
    const constant int &topk [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int h = int(gid.x);
  const int t = int(gid.y);
  if (h >= hidden || t >= num_tokens) {
    return;
  }
  const size_t base = size_t(t) * size_t(topk);
  float acc = 0.0f;
  for (int s = 0; s < topk; ++s) {
    acc += float(routed[(base + size_t(s)) * size_t(hidden) + size_t(h)]) *
           topk_weights[base + size_t(s)];
  }
  float g = 1.0f / (1.0f + exp(-float(shared_gate[t])));
  float sh = g * float(shared[size_t(t) * size_t(hidden) + size_t(h)]);
  outputs[size_t(t) * size_t(hidden) + size_t(h)] = T(acc + sh);
}

#define instantiate_moe_weighted_reduce_add_shared(type)                       \
  template [[host_name("moe_weighted_reduce_add_shared_" #type)]]              \
  [[kernel]] void moe_weighted_reduce_add_shared<type>(                        \
      const device type *routed [[buffer(0)]],                                 \
      const device float *topk_weights [[buffer(1)]],                          \
      const device type *shared [[buffer(2)]],                                 \
      const device type *shared_gate [[buffer(3)]],                            \
      device type *outputs [[buffer(4)]],                                      \
      const constant int &num_tokens [[buffer(5)]],                            \
      const constant int &hidden [[buffer(6)]],                                \
      const constant int &topk [[buffer(7)]],                                  \
      uint2 gid [[thread_position_in_grid]]);

instantiate_moe_weighted_reduce_add_shared(float)
instantiate_moe_weighted_reduce_add_shared(bfloat)
instantiate_moe_weighted_reduce_add_shared(half)

// ============================================================================
// Fused Hyper-Connection (Gated Residual) Metal Kernels
// Replaces ~26 tiny Metal launches/branch (2,080/tok) with 4 launches/branch.
// ============================================================================

// 1. Per-stream RMSNorm: xn[t, s, h] = x[t, s, h] * rsqrt(mean(x^2)+eps) * w[s, h]
// Grid: (n_streams, num_tokens, 1), Group: (256, 1, 1)
template <typename T>
[[kernel]] void hc_stream_norm(
    const device T *x [[buffer(0)]],
    const device float *weight [[buffer(1)]],
    device T *out [[buffer(2)]],
    const constant int &n_streams [[buffer(3)]],
    const constant int &hidden [[buffer(4)]],
    const constant float &eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int s = int(tgid.x);
  const int t = int(tgid.y);
  const size_t row_off = (size_t(t) * size_t(n_streams) + size_t(s)) * size_t(hidden);
  const device T *xp = x + row_off;
  const device float *wp = weight + size_t(s) * size_t(hidden);
  device T *op = out + row_off;

  threadgroup float part[8];
  float ss = 0.0f;
  for (int i = int(tid); i < hidden; i += 256) {
    float v = float(xp[i]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) {
    part[sg_id] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) {
    tot += part[i];
  }
  const float inv = rsqrt(tot / float(hidden) + eps);
  for (int i = int(tid); i < hidden; i += 256) {
    op[i] = T(float(xp[i]) * inv * wp[i]);
  }
}

#define instantiate_hc_stream_norm(type)                                       \
  template [[host_name("hc_stream_norm_" #type)]] [[kernel]] void              \
  hc_stream_norm<type>(                                                        \
      const device type *x [[buffer(0)]],                                      \
      const device float *weight [[buffer(1)]],                                \
      device type *out [[buffer(2)]],                                          \
      const constant int &n_streams [[buffer(3)]],                             \
      const constant int &hidden [[buffer(4)]],                                \
      const constant float &eps [[buffer(5)]],                                 \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint sg_id [[simdgroup_index_in_threadgroup]],                           \
      uint lane [[thread_index_in_simdgroup]]);

instantiate_hc_stream_norm(float)
instantiate_hc_stream_norm(bfloat)
instantiate_hc_stream_norm(half)

// 2. Split merged down_inject [T, rank + n]:
//    r_act[t, c] = T(silu(di[t, c] / n))       for c < rank
//    inj_gate[t, s] = 2 * sigmoid(di[t, rank+s] / n)  (f32) for s < n
template <typename T>
[[kernel]] void hc_split_silu_div(
    const device T *di [[buffer(0)]],
    device T *r_act [[buffer(1)]],
    device float *inj_gate [[buffer(2)]],
    const constant int &num_tokens [[buffer(3)]],
    const constant int &rank [[buffer(4)]],
    const constant int &n_streams [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int t = int(gid.y);
  const int total = rank + n_streams;
  if (c >= total || t >= num_tokens) {
    return;
  }
  float x = float(di[size_t(t) * size_t(total) + size_t(c)]) / float(n_streams);
  float sig = 1.0f / (1.0f + exp(-x));
  if (c < rank) {
    r_act[size_t(t) * size_t(rank) + size_t(c)] = T(x * sig);
  } else {
    inj_gate[size_t(t) * size_t(n_streams) + size_t(c - rank)] = 2.0f * sig;
  }
}

#define instantiate_hc_split_silu_div(type)                                    \
  template [[host_name("hc_split_silu_div_" #type)]] [[kernel]] void           \
  hc_split_silu_div<type>(                                                     \
      const device type *di [[buffer(0)]],                                     \
      device type *r_act [[buffer(1)]],                                        \
      device float *inj_gate [[buffer(2)]],                                    \
      const constant int &num_tokens [[buffer(3)]],                            \
      const constant int &rank [[buffer(4)]],                                  \
      const constant int &n_streams [[buffer(5)]],                             \
      uint2 gid [[thread_position_in_grid]]);

instantiate_hc_split_silu_div(float)
instantiate_hc_split_silu_div(bfloat)
instantiate_hc_split_silu_div(half)

// 3. Fused silu(r / n) standalone (for Mixer::mix without inject)
template <typename T>
[[kernel]] void hc_silu_div(
    const device T *r [[buffer(0)]],
    device T *r_act [[buffer(1)]],
    const constant int &n_elems [[buffer(2)]],
    const constant float &inv_n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n_elems) {
    return;
  }
  float x = float(r[gid]) * inv_n;
  r_act[gid] = T(x / (1.0f + exp(-x)));
}

#define instantiate_hc_silu_div(type)                                          \
  template [[host_name("hc_silu_div_" #type)]] [[kernel]] void                 \
  hc_silu_div<type>(                                                           \
      const device type *r [[buffer(0)]],                                      \
      device type *r_act [[buffer(1)]],                                        \
      const constant int &n_elems [[buffer(2)]],                               \
      const constant float &inv_n [[buffer(3)]],                               \
      uint gid [[thread_position_in_grid]]);

instantiate_hc_silu_div(float)
instantiate_hc_silu_div(bfloat)
instantiate_hc_silu_div(half)

// 4. Fused gated mean: u[t, h] = (1/n) * sum_s sigmoid(g[t, s, h]) * xn[t, s, h]
template <typename T>
[[kernel]] void hc_gated_mean(
    const device T *xn [[buffer(0)]],
    const device T *g [[buffer(1)]],
    device T *out [[buffer(2)]],
    const constant int &num_tokens [[buffer(3)]],
    const constant int &n_streams [[buffer(4)]],
    const constant int &hidden [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int h = int(gid.x);
  const int t = int(gid.y);
  if (h >= hidden || t >= num_tokens) {
    return;
  }
  float acc = 0.0f;
  const size_t base = size_t(t) * size_t(n_streams);
  for (int s = 0; s < n_streams; ++s) {
    size_t idx = (base + size_t(s)) * size_t(hidden) + size_t(h);
    float gv = float(g[idx]);
    float sig = 1.0f / (1.0f + exp(-gv));
    acc += sig * float(xn[idx]);
  }
  out[size_t(t) * size_t(hidden) + size_t(h)] = T(acc / float(n_streams));
}

#define instantiate_hc_gated_mean(type)                                        \
  template [[host_name("hc_gated_mean_" #type)]] [[kernel]] void               \
  hc_gated_mean<type>(                                                         \
      const device type *xn [[buffer(0)]],                                     \
      const device type *g [[buffer(1)]],                                      \
      device type *out [[buffer(2)]],                                          \
      const constant int &num_tokens [[buffer(3)]],                            \
      const constant int &n_streams [[buffer(4)]],                             \
      const constant int &hidden [[buffer(5)]],                                \
      uint2 gid [[thread_position_in_grid]]);

instantiate_hc_gated_mean(float)
instantiate_hc_gated_mean(bfloat)
instantiate_hc_gated_mean(half)

// 5. Fused combine: out[t, s, h] = x[t, s, h] + gate[t, s] * y[t, h]
//    where gate is either precomputed `2*sigmoid(inj/n)` (gate_is_precomputed=1)
//    or raw `inj` logits (gate_is_precomputed=0).
template <typename T>
[[kernel]] void hc_combine(
    const device T *x [[buffer(0)]],
    const device T *y [[buffer(1)]],
    const device float *gate_or_inj [[buffer(2)]],
    device T *out [[buffer(3)]],
    const constant int &num_tokens [[buffer(4)]],
    const constant int &n_streams [[buffer(5)]],
    const constant int &hidden [[buffer(6)]],
    const constant int &precomputed [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int h = int(gid.x);
  const int s = int(gid.y);
  const int t = int(gid.z);
  if (h >= hidden || s >= n_streams || t >= num_tokens) {
    return;
  }
  float g = gate_or_inj[size_t(t) * size_t(n_streams) + size_t(s)];
  if (precomputed == 0) {
    g = 2.0f / (1.0f + exp(-g / float(n_streams)));
  }
  size_t idx = (size_t(t) * size_t(n_streams) + size_t(s)) * size_t(hidden) + size_t(h);
  float yv = float(y[size_t(t) * size_t(hidden) + size_t(h)]);
  out[idx] = T(float(x[idx]) + g * yv);
}

#define instantiate_hc_combine(type)                                           \
  template [[host_name("hc_combine_" #type)]] [[kernel]] void                  \
  hc_combine<type>(                                                            \
      const device type *x [[buffer(0)]],                                      \
      const device type *y [[buffer(1)]],                                      \
      const device float *gate_or_inj [[buffer(2)]],                           \
      device type *out [[buffer(3)]],                                          \
      const constant int &num_tokens [[buffer(4)]],                            \
      const constant int &n_streams [[buffer(5)]],                             \
      const constant int &hidden [[buffer(6)]],                                \
      const constant int &precomputed [[buffer(7)]],                           \
      uint3 gid [[thread_position_in_grid]]);

instantiate_hc_combine(float)
instantiate_hc_combine(bfloat)
instantiate_hc_combine(half)
