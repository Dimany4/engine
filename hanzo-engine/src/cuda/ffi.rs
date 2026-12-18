use std::ffi::c_void;

#[allow(dead_code)]
extern "C" {
    pub(crate) fn apply_sparse_penalties_f32(
        x: *const c_void,
        dst: *mut c_void,
        token_ids: *const u32,
        counts: *const f32,
        n: i32,
        n_tokens: i32,
        frequency_penalty: f32,
        presence_penalty: f32,
        repetition_penalty: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_residual_f32(
        x: *const c_void,
        residual: *const c_void,
        weight: *const c_void,
        scale: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_residual_f16(
        x: *const c_void,
        residual: *const c_void,
        weight: *const c_void,
        scale: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_residual_bf16(
        x: *const c_void,
        residual: *const c_void,
        weight: *const c_void,
        scale: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_residual_then_rms_norm_f32(
        x: *const c_void,
        residual: *const c_void,
        residual_weight: *const c_void,
        scale: *const c_void,
        norm_weight: *const c_void,
        residual_dst: *mut c_void,
        norm_dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        residual_eps: f32,
        norm_eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_residual_then_rms_norm_f16(
        x: *const c_void,
        residual: *const c_void,
        residual_weight: *const c_void,
        scale: *const c_void,
        norm_weight: *const c_void,
        residual_dst: *mut c_void,
        norm_dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        residual_eps: f32,
        norm_eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_residual_then_rms_norm_bf16(
        x: *const c_void,
        residual: *const c_void,
        residual_weight: *const c_void,
        scale: *const c_void,
        norm_weight: *const c_void,
        residual_dst: *mut c_void,
        norm_dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        residual_eps: f32,
        norm_eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_of_sum_f32(
        x: *const c_void,
        residual: *const c_void,
        weight: *const c_void,
        sum_dst: *mut c_void,
        norm_dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_of_sum_f16(
        x: *const c_void,
        residual: *const c_void,
        weight: *const c_void,
        sum_dst: *mut c_void,
        norm_dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_of_sum_bf16(
        x: *const c_void,
        residual: *const c_void,
        weight: *const c_void,
        sum_dst: *mut c_void,
        norm_dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        eps: f32,
        stream: i64,
    );

    pub(crate) fn rms_norm_strided_4d_f32(
        x: *const c_void,
        weight: *const c_void,
        dst: *mut c_void,
        stride_b: i64,
        stride_h: i64,
        stride_s: i64,
        stride_d: i64,
        batch: i32,
        heads: i32,
        seq_len: i32,
        head_dim: i32,
        eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_strided_4d_f16(
        x: *const c_void,
        weight: *const c_void,
        dst: *mut c_void,
        stride_b: i64,
        stride_h: i64,
        stride_s: i64,
        stride_d: i64,
        batch: i32,
        heads: i32,
        seq_len: i32,
        head_dim: i32,
        eps: f32,
        stream: i64,
    );
    pub(crate) fn rms_norm_strided_4d_bf16(
        x: *const c_void,
        weight: *const c_void,
        dst: *mut c_void,
        stride_b: i64,
        stride_h: i64,
        stride_s: i64,
        stride_d: i64,
        batch: i32,
        heads: i32,
        seq_len: i32,
        head_dim: i32,
        eps: f32,
        stream: i64,
    );
    pub(crate) fn qk_rms_norm_rope(
        q: *const c_void,
        k: *const c_void,
        q_weight: *const c_void,
        k_weight: *const c_void,
        cos: *const c_void,
        sin: *const c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        q_stride_b: i64,
        q_stride_h: i64,
        q_stride_s: i64,
        q_stride_d: i64,
        k_stride_b: i64,
        k_stride_h: i64,
        k_stride_s: i64,
        k_stride_d: i64,
        batch: i32,
        q_heads: i32,
        k_heads: i32,
        seq_len: i32,
        head_dim: i32,
        rot_dim: i32,
        cos_batch_stride: i32,
        q_eps: f32,
        k_eps: f32,
        is_neox: i32,
        dtype: i32,
        stream: i64,
    );

    pub(crate) fn qk_rms_norm_rope_positions(
        q: *const c_void,
        k: *const c_void,
        q_weight: *const c_void,
        k_weight: *const c_void,
        cos: *const c_void,
        sin: *const c_void,
        positions: *const c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        q_stride_b: i64,
        q_stride_h: i64,
        q_stride_s: i64,
        q_stride_d: i64,
        k_stride_b: i64,
        k_stride_h: i64,
        k_stride_s: i64,
        k_stride_d: i64,
        batch: i32,
        q_heads: i32,
        k_heads: i32,
        seq_len: i32,
        head_dim: i32,
        rot_dim: i32,
        q_eps: f32,
        k_eps: f32,
        is_neox: i32,
        dtype: i32,
        stream: i64,
    );

    pub(crate) fn qkv_rms_norm_rope_positions(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        q_weight: *const c_void,
        k_weight: *const c_void,
        v_weight: *const c_void,
        cos: *const c_void,
        sin: *const c_void,
        positions: *const c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        q_stride_b: i64,
        q_stride_h: i64,
        q_stride_s: i64,
        q_stride_d: i64,
        k_stride_b: i64,
        k_stride_h: i64,
        k_stride_s: i64,
        k_stride_d: i64,
        v_stride_b: i64,
        v_stride_h: i64,
        v_stride_s: i64,
        v_stride_d: i64,
        batch: i32,
        q_heads: i32,
        k_heads: i32,
        seq_len: i32,
        head_dim: i32,
        rot_dim: i32,
        q_eps: f32,
        k_eps: f32,
        v_eps: f32,
        is_neox: i32,
        dtype: i32,
        stream: i64,
    );

    pub(crate) fn asort_asc_f32(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_asc_f16(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_asc_bf16(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_asc_f64(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_asc_u8(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_asc_u32(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_asc_i64(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_desc_f32(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_desc_f16(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_desc_bf16(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_desc_f64(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_desc_u8(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_desc_u32(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );
    pub(crate) fn asort_desc_i64(
        x: *const c_void,
        dst: *mut c_void,
        nrows: i32,
        ncols: i32,
        inplace: bool,
        stream: i64,
    );

    // for unquntized models (decoding)
    pub fn moe_gemm(
        input: *const c_void,   // input [size_m, size_k]
        weights: *const c_void, // weights [num_experts, size_n, size_k]
        sorted_token_ids: *const i32,
        expert_ids: *const i32,
        topk_weights: *const f32, // device ptr or nullptr
        output: *mut c_void,      // output [size_m, size_n]
        num_experts: i32,
        topk: i32,
        size_m: i32,
        size_n: i32,
        size_k: i32,
        dtype: i32, // 0=float16, 1=bf16 (for input)
        stream: i64,
    );

    // for unquntized models (prefill)
    pub fn moe_gemm_wmma(
        input: *const c_void,         // device pointer [size_m, size_k]
        weights: *const c_void,       // device pointer [num_experts, size_n, size_k]
        sorted_token_ids: *const i32, // device pointer [size_m]
        expert_ids: *const i32,       // host array [size_m] (expert id per sorted token)
        topk_weights: *const f32,
        output: *mut c_void, // device pointer [size_m, size_n]
        num_experts: i32,
        topk: i32,
        size_m: i32,
        size_n: i32,
        size_k: i32,
        dtype: i32, // 0=float16, 1=bf16 (for input/output)
        stream: i64,
    );

    // MoE GEMV for decode phase (optimized for small batch sizes M <= 8)
    pub fn moe_gemv(
        input: *const c_void,   // input [size_m or size_m / topk, size_k]
        weights: *const c_void, // weights [num_experts, size_n, size_k]
        sorted_token_ids: *const i32,
        expert_ids: *const i32,
        topk_weights: *const f32, // device ptr or nullptr
        output: *mut c_void,      // output [size_m, size_n]
        num_experts: i32,
        topk: i32,
        size_m: i32,
        size_n: i32,
        size_k: i32,
        dtype: i32, // 0=float16, 1=bf16 (for input)
        stream: i64,
    );

    // Row-wise top-k of any width; each returns the launch's CUDA error (0 = success).
    pub(crate) fn topk_f32(
        input: *const c_void,
        values_out: *mut c_void,  // [nrows, k]
        indices_out: *mut c_void, // [nrows, k] as u32
        nrows: i32,
        ncols: i32,
        k: i32,
        stream: i64,
    ) -> i32;
    pub(crate) fn topk_bf16(
        input: *const c_void,
        values_out: *mut c_void,  // [nrows, k]
        indices_out: *mut c_void, // [nrows, k] as u32
        nrows: i32,
        ncols: i32,
        k: i32,
        stream: i64,
    ) -> i32;
    pub(crate) fn topk_f16(
        input: *const c_void,
        values_out: *mut c_void,  // [nrows, k]
        indices_out: *mut c_void, // [nrows, k] as u32
        nrows: i32,
        ncols: i32,
        k: i32,
        stream: i64,
    ) -> i32;
    pub(crate) fn topk_multiblock_f32(
        input: *const c_void,
        stage1_vals: *mut c_void, // [nrows, num_chunks, k] as f32
        stage1_idxs: *mut c_void, // [nrows, num_chunks, k] as u32
        values_out: *mut c_void,
        indices_out: *mut c_void,
        nrows: i32,
        ncols: i32,
        k: i32,
        stream: i64,
    ) -> i32;
    pub(crate) fn topk_multiblock_bf16(
        input: *const c_void,
        stage1_vals: *mut c_void,
        stage1_idxs: *mut c_void,
        values_out: *mut c_void,
        indices_out: *mut c_void,
        nrows: i32,
        ncols: i32,
        k: i32,
        stream: i64,
    ) -> i32;
    pub(crate) fn topk_multiblock_f16(
        input: *const c_void,
        stage1_vals: *mut c_void,
        stage1_idxs: *mut c_void,
        values_out: *mut c_void,
        indices_out: *mut c_void,
        nrows: i32,
        ncols: i32,
        k: i32,
        stream: i64,
    ) -> i32;

    // exact/route.cu: the ported topkGating. Returns 0, 1 for an unsupported
    // expert count or score, 2 for a launch error.
    pub(crate) fn route_experts(table: *mut *const i32) -> i32;
    // exact/shared.cu: the shared expert's SiluAndMul and sigmoid gate. Return 0, or 2 for a
    // launch error.
    pub(crate) fn shared_act_bf16(
        gu: *const c_void,
        h: *mut c_void,
        rows: i64,
        inter: i64,
        stream: i64,
    ) -> i32;
    pub(crate) fn shared_gate_bf16(
        g: *const c_void,
        d: *const c_void,
        y: *mut c_void,
        rows: i64,
        hidden: i64,
        stream: i64,
    ) -> i32;
    pub(crate) fn route_f32(
        logits: *const c_void,
        weights: *mut f32,
        ids: *mut u32,
        bias: *const f32,
        expert_scale: *const f32,
        rows: i32,
        experts: i32,
        k: i32,
        score: i32,
        weight: i32,
        renormalize: bool,
        clip: bool,
        lo: f32,
        hi: f32,
        norm_min: f32,
        scale: f32,
        stream: i64,
    ) -> i32;
    pub(crate) fn route_bf16(
        logits: *const c_void,
        weights: *mut f32,
        ids: *mut u32,
        bias: *const f32,
        expert_scale: *const f32,
        rows: i32,
        experts: i32,
        k: i32,
        score: i32,
        weight: i32,
        renormalize: bool,
        clip: bool,
        lo: f32,
        hi: f32,
        norm_min: f32,
        scale: f32,
        stream: i64,
    ) -> i32;
    pub(crate) fn route_f16(
        logits: *const c_void,
        weights: *mut f32,
        ids: *mut u32,
        bias: *const f32,
        expert_scale: *const f32,
        rows: i32,
        experts: i32,
        k: i32,
        score: i32,
        weight: i32,
        renormalize: bool,
        clip: bool,
        lo: f32,
        hi: f32,
        norm_min: f32,
        scale: f32,
        stream: i64,
    ) -> i32;

    pub(crate) fn topk_large_f32(
        input: *const f32,
        block_values: *mut f32,
        block_indices: *mut u32,
        block_maxes: *mut f32,
        block_sums: *mut f32,
        values_out: *mut f32,
        indices_out: *mut u32,
        softmax_info_out: *mut f32,
        ncols: i32,
        k: i32,
        chunk_size: i32,
        nblocks: i32,
        inv_temperature: f32,
        stream: i64,
    );
    pub(crate) fn topk_large_f32_packed(
        input: *const f32,
        block_values: *mut f32,
        block_indices: *mut u32,
        block_maxes: *mut f32,
        block_sums: *mut f32,
        packed_out: *mut f32,
        ncols: i32,
        k: i32,
        chunk_size: i32,
        nblocks: i32,
        inv_temperature: f32,
        stream: i64,
    );
    pub(crate) fn top1_large_f32_packed(
        input: *const f32,
        block_values: *mut f32,
        block_indices: *mut u32,
        packed_out: *mut f32,
        ncols: i32,
        chunk_size: i32,
        nblocks: i32,
        stream: i64,
    );
    pub(crate) fn top1_batched_f32_packed(
        input: *const f32,
        block_values: *mut f32,
        block_indices: *mut u32,
        packed_out: *mut u32,
        nrows: i32,
        ncols: i32,
        chunk_size: i32,
        nblocks: i32,
        stream: i64,
    );
    pub(crate) fn top1_batched_bf16_packed(
        input: *const c_void,
        block_values: *mut f32,
        block_indices: *mut u32,
        packed_out: *mut u32,
        nrows: i32,
        ncols: i32,
        chunk_size: i32,
        nblocks: i32,
        stream: i64,
    );
    pub(crate) fn top1_batched_f16_packed(
        input: *const c_void,
        block_values: *mut f32,
        block_indices: *mut u32,
        packed_out: *mut u32,
        nrows: i32,
        ncols: i32,
        chunk_size: i32,
        nblocks: i32,
        stream: i64,
    );
    pub(crate) fn topk_batched_f32_packed(
        input: *const f32,
        inv_temperatures: *const f32,
        block_values: *mut f32,
        block_indices: *mut u32,
        block_maxes: *mut f32,
        block_sums: *mut f32,
        packed_out: *mut u32,
        nrows: i32,
        ncols: i32,
        k: i32,
        chunk_size: i32,
        nblocks: i32,
        stream: i64,
    );
    pub(crate) fn topk_batched_bf16_packed(
        input: *const c_void,
        inv_temperatures: *const f32,
        block_values: *mut f32,
        block_indices: *mut u32,
        block_maxes: *mut f32,
        block_sums: *mut f32,
        packed_out: *mut u32,
        nrows: i32,
        ncols: i32,
        k: i32,
        chunk_size: i32,
        nblocks: i32,
        stream: i64,
    );
    pub(crate) fn topk_batched_f16_packed(
        input: *const c_void,
        inv_temperatures: *const f32,
        block_values: *mut f32,
        block_indices: *mut u32,
        block_maxes: *mut f32,
        block_sums: *mut f32,
        packed_out: *mut u32,
        nrows: i32,
        ncols: i32,
        k: i32,
        chunk_size: i32,
        nblocks: i32,
        stream: i64,
    );

    // Mamba SSM selective scan kernel
    pub(crate) fn selective_scan_cuda(
        x: *const f32,       // (batch, seq_len, n_heads * head_dim)
        dt: *const f32,      // (batch, seq_len, n_heads)
        a: *const f32,       // (n_heads,) - negative exp of A_log
        b: *const f32,       // (batch, seq_len, n_heads * d_state)
        c: *const f32,       // (batch, seq_len, n_heads * d_state)
        d: *const f32,       // (n_heads,)
        dt_bias: *const f32, // (n_heads,)
        state: *mut f32,     // (batch, n_heads, head_dim, d_state)
        y: *mut f32,         // (batch, seq_len, n_heads * head_dim)
        batch_size: i32,
        n_heads: i32,
        head_dim: i32,
        d_state: i32,
        seq_len: i32,
        dt_min: f32,
        dt_max: f32,
        stream: i64,
    );

    // GDN (Gated Delta Net) kernels for qwen3_next
    pub(crate) fn gated_delta_rule_recurrence(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        state: *mut f32,
        output: *mut f32,
        bh: i32,
        seq_len: i32,
        k_dim: i32,
        v_dim: i32,
        stream: i64,
    );
    pub(crate) fn gated_delta_rule_recurrence_with_trail(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        state: *mut f32,
        output: *mut f32,
        trail_states: *mut f32,
        bh: i32,
        seq_len: i32,
        k_dim: i32,
        v_dim: i32,
        stream: i64,
    );
    // Chunked GDN recurrence for prefill (processes tokens in BT=64 chunks)
    pub(crate) fn chunked_gated_delta_rule_recurrence(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        state: *mut f32,
        output: *mut f32,
        bh: i32,
        seq_len: i32,
        k_dim: i32,
        v_dim: i32,
        stream: i64,
    );
    // Layout-native prefill recurrence: q/k/v/g/beta/output stay in the model's
    // [B, S, H, D] token-major layout (no transpose), so the host skips the
    // flatten reshuffle. state is [B*H, K, V]. q scaled by qscale in-kernel.
    pub(crate) fn chunked_gated_delta_rule_recurrence_native(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        state: *mut f32,
        output: *mut f32,
        batch: i32,
        num_heads: i32,
        seq_len: i32,
        k_dim: i32,
        v_dim: i32,
        qscale: f32,
        stream: i64,
    );
    // 2-stage Tensor-Core Chunked WY GDN prefill (chunk=16, K=128, V=128).
    pub(crate) fn chunked_wy_gated_delta_rule_recurrence(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        scratch: *mut u8,
        state: *mut f32,
        output: *mut f32,
        bh: i32,
        seq_len: i32,
        stream: i64,
    );
    pub(crate) fn chunked_wy_gated_delta_rule_recurrence_native(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        scratch: *mut u8,
        state: *mut f32,
        output: *mut f32,
        batch: i32,
        num_heads: i32,
        seq_len: i32,
        qscale: f32,
        stream: i64,
    );
    // Fused MoE expert-combine: out[t,:] = sum_e scores[t,e] * routed[t,e,:].
    // Replaces the strided `broadcast_mul(scores).sum(topk)` (fast_sum_f32).
    // dtype: 0=f32, 1=bf16 (routed/out); scores always f32; accum always f32.
    pub(crate) fn moe_combine_f32(
        routed: *const c_void, // [T, topk, N] contiguous
        scores: *const f32,    // [T, topk] contiguous
        out: *mut c_void,      // [T, N]
        num_tokens: i32,
        topk: i32,
        n: i32,
        dtype: i32,
        stream: i64,
    );
    pub(crate) fn causal_conv1d_update(
        x: *const c_void,
        weight: *const c_void,
        conv_state: *mut c_void,
        output: *mut c_void,
        batch_size: i32,
        conv_dim: i32,
        kernel_size: i32,
        dtype: i32,
        stream: i64,
    );
    pub(crate) fn causal_conv1d_full(
        x: *const c_void,
        weight: *const c_void,
        conv_state_out: *mut c_void,
        output: *mut c_void,
        batch_size: i32,
        conv_dim: i32,
        seq_len: i32,
        kernel_size: i32,
        dtype: i32,
        stream: i64,
    );
    pub(crate) fn fused_gdn_gating(
        b: *const c_void,
        a: *const c_void,
        neg_exp_a: *const f32,
        dt_bias: *const f32,
        beta_out: *mut c_void,
        g_out: *mut c_void,
        total_elements: i32,
        num_heads: i32,
        dtype: i32,
        stream: i64,
    );
    pub(crate) fn dflash2_block_conv_f16(
        x: *const c_void,
        dynamic: *const c_void,
        base_kernel: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        slots: i32,
        hidden: i32,
        kernel_size: i32,
        group_size: i32,
        half_idx: i32,
        stream: i64,
    );
    pub(crate) fn dflash2_block_conv_bf16(
        x: *const c_void,
        dynamic: *const c_void,
        base_kernel: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        slots: i32,
        hidden: i32,
        kernel_size: i32,
        group_size: i32,
        half_idx: i32,
        stream: i64,
    );
    pub(crate) fn dflash2_block_conv_f32(
        x: *const c_void,
        dynamic: *const c_void,
        base_kernel: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        slots: i32,
        hidden: i32,
        kernel_size: i32,
        group_size: i32,
        half_idx: i32,
        stream: i64,
    );
    pub(crate) fn dflash2_topk_f16(
        logits: *const c_void,
        values_out: *mut f32,
        indices_out: *mut u32,
        nrows: i32,
        ncols: i32,
        k: i32,
        stream: i64,
    );
    pub(crate) fn dflash2_topk_bf16(
        logits: *const c_void,
        values_out: *mut f32,
        indices_out: *mut u32,
        nrows: i32,
        ncols: i32,
        k: i32,
        stream: i64,
    );
    pub(crate) fn dflash2_topk_f32(
        logits: *const c_void,
        values_out: *mut f32,
        indices_out: *mut u32,
        nrows: i32,
        ncols: i32,
        k: i32,
        stream: i64,
    );
    pub(crate) fn dflash2_greedy_walk_f16(
        topk_vals: *const f32,
        topk_ids: *const u32,
        gate_hidden: *const c_void,
        pred_codebook: *const c_void,
        succ_codebook: *const c_void,
        out_tokens: *mut u32,
        anchor_token: u32,
        slots: i32,
        top_k: i32,
        rank: i32,
        stream: i64,
    );
    pub(crate) fn dflash2_greedy_walk_bf16(
        topk_vals: *const f32,
        topk_ids: *const u32,
        gate_hidden: *const c_void,
        pred_codebook: *const c_void,
        succ_codebook: *const c_void,
        out_tokens: *mut u32,
        anchor_token: u32,
        slots: i32,
        top_k: i32,
        rank: i32,
        stream: i64,
    );
    pub(crate) fn dflash2_greedy_walk_f32(
        topk_vals: *const f32,
        topk_ids: *const u32,
        gate_hidden: *const c_void,
        pred_codebook: *const c_void,
        succ_codebook: *const c_void,
        out_tokens: *mut u32,
        anchor_token: u32,
        slots: i32,
        top_k: i32,
        rank: i32,
        stream: i64,
    );

    pub(crate) fn qsa_sparse_prefill_bf16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        top_groups: *const u32,
        block_table: *const u32,
        k_scale: *const f32,
        v_scale: *const f32,
        out: *mut c_void,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        cache_layout: i32,
        head_dim: u32,
        sparse_n: u32,
        kv_heads: u32,
        kv_stride: u32,
        block_size: u32,
        x_vec: u32,
        blocks: u32,
        ratio: u32,
        pos_start: u32,
        fold: u32,
        num_splits: u32,
        k_scale_len: u32,
        v_scale_len: u32,
        scale: f32,
        stream: i64,
    );
    pub(crate) fn qsa_sparse_prefill_f16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        top_groups: *const u32,
        block_table: *const u32,
        k_scale: *const f32,
        v_scale: *const f32,
        out: *mut c_void,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        cache_layout: i32,
        head_dim: u32,
        sparse_n: u32,
        kv_heads: u32,
        kv_stride: u32,
        block_size: u32,
        x_vec: u32,
        blocks: u32,
        ratio: u32,
        pos_start: u32,
        fold: u32,
        num_splits: u32,
        k_scale_len: u32,
        v_scale_len: u32,
        scale: f32,
        stream: i64,
    );

    pub(crate) fn causal_conv1d_update_indexed(
        x: *const c_void,
        weight: *const c_void,
        conv_state_pool: *mut c_void,
        slot_ids: *const u32,
        output: *mut c_void,
        batch_size: i32,
        pool_cap: i32,
        conv_dim: i32,
        kernel_size: i32,
        dtype: i32,
        stream: i64,
    );

    pub(crate) fn gdn_decode_mixer_128_indexed(
        mixed_qkv: *const f32,
        a_in: *const f32,
        b_in: *const f32,
        z_in: *const f32,
        neg_exp_a: *const f32,
        dt_bias: *const f32,
        norm_w: *const f32,
        state_pool: *mut f32,
        slot_ids: *const u32,
        out: *mut c_void,
        batch_size: i32,
        pool_cap: i32,
        num_k_heads: i32,
        num_v_heads: i32,
        eps: f32,
        use_sigmoid: i32,
        out_dtype: i32,
        stream: i64,
    );

    pub(crate) fn scatter_rows_indexed(
        src: *const c_void,
        dst_pool: *mut c_void,
        slot_ids: *const u32,
        batch_size: i32,
        pool_cap: i32,
        row_elems: usize,
        elem_bytes: i32,
        stream: i64,
    );

    pub(crate) fn qsa_gather_batched_index_values(
        v_cache: *const c_void,
        v_scale: *const f32,
        block_tables: *const u32,
        prior_tokens: *const u32,
        close_mask: *const f32,
        out: *mut c_void,
        batch_size: u32,
        num_prior: u32,
        dim: u32,
        block_size: u32,
        table_stride: u32,
        cache_layout: i32,
        cache_dtype: i32,
        out_dtype: i32,
        stream: i64,
    );

    pub(crate) fn qsa_batched_paged_index_score(
        iq: *const c_void,
        k_cache: *const c_void,
        k_scale: *const f32,
        block_tables: *const u32,
        ctx_lens: *const u32,
        scores_out: *mut f32,
        batch_size: u32,
        cap_groups: u32,
        idx_heads: u32,
        idx_dim: u32,
        ratio: u32,
        blocks: u32,
        block_size: u32,
        table_stride: u32,
        x_vec: u32,
        cache_layout: i32,
        cache_dtype: i32,
        q_dtype: i32,
        stream: i64,
    );

    pub(crate) fn qsa_sparse_decode_batched_bf16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        top_groups: *const u32,
        block_tables: *const u32,
        ctx_lens: *const u32,
        k_scale: *const f32,
        v_scale: *const f32,
        out: *mut c_void,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        cache_layout: i32,
        head_dim: u32,
        batch_size: u32,
        kv_heads: u32,
        block_size: u32,
        table_stride: u32,
        x_vec: u32,
        blocks: u32,
        ratio: u32,
        fold: u32,
        num_splits: u32,
        k_scale_len: u32,
        v_scale_len: u32,
        scale: f32,
        stream: i64,
    );

    pub(crate) fn qsa_sparse_decode_batched_f16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        top_groups: *const u32,
        block_tables: *const u32,
        ctx_lens: *const u32,
        k_scale: *const f32,
        v_scale: *const f32,
        out: *mut c_void,
        partial_o: *mut f32,
        partial_m: *mut f32,
        partial_l: *mut f32,
        cache_layout: i32,
        head_dim: u32,
        batch_size: u32,
        kv_heads: u32,
        block_size: u32,
        table_stride: u32,
        x_vec: u32,
        blocks: u32,
        ratio: u32,
        fold: u32,
        num_splits: u32,
        k_scale_len: u32,
        v_scale_len: u32,
        scale: f32,
        stream: i64,
    );
}
