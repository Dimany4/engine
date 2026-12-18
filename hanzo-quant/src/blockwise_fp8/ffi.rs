use float8::F8E4M3;
use half::{bf16, f16};

extern "C" {
    pub(crate) fn launch_dequant_fp8_blockwise_kernel_f32(
        d_weight: *const F8E4M3,
        d_scale: *const f32,
        d_output: *mut f32,
        weight_height: i32,
        weight_width: i32,
        weight_row_stride: i32,
        scale_stride: i32,
        weight_block_size_y: i32,
        weight_block_size_x: i32,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );

    pub(crate) fn launch_dequant_fp8_blockwise_kernel_f16(
        d_weight: *const F8E4M3,
        d_scale: *const f32,
        d_output: *mut f16,
        weight_height: i32,
        weight_width: i32,
        weight_row_stride: i32,
        scale_stride: i32,
        weight_block_size_y: i32,
        weight_block_size_x: i32,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );

    pub(crate) fn launch_dequant_fp8_blockwise_kernel_bf16(
        d_weight: *const F8E4M3,
        d_scale: *const f32,
        d_output: *mut bf16,
        weight_height: i32,
        weight_width: i32,
        weight_row_stride: i32,
        scale_stride: i32,
        weight_block_size_y: i32,
        weight_block_size_x: i32,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );

    pub(crate) fn launch_quant_fp8_blockwise_kernel_f32(
        d_input: *const f32,
        d_weight: *mut F8E4M3,
        d_scale: *mut f32,
        weight_height: i32,
        weight_width: i32,
        weight_row_stride: i32,
        scale_stride: i32,
        weight_block_size_y: i32,
        weight_block_size_x: i32,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );

    pub(crate) fn launch_quant_fp8_blockwise_kernel_f16(
        d_input: *const f16,
        d_weight: *mut F8E4M3,
        d_scale: *mut f32,
        weight_height: i32,
        weight_width: i32,
        weight_row_stride: i32,
        scale_stride: i32,
        weight_block_size_y: i32,
        weight_block_size_x: i32,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );

    pub(crate) fn launch_quant_fp8_blockwise_kernel_bf16(
        d_input: *const bf16,
        d_weight: *mut F8E4M3,
        d_scale: *mut f32,
        weight_height: i32,
        weight_width: i32,
        weight_row_stride: i32,
        scale_stride: i32,
        weight_block_size_y: i32,
        weight_block_size_x: i32,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );

    // W8A8: per-group FP8 activations (codes, f32 scales [M, K/128]) times block-FP8 weights.
    pub(crate) fn launch_fp8_matmul_f32(
        qa: *const u8,
        sa: *const f32,
        weight: *const u8,
        weight_scale: *const f32,
        output: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        scale_row_stride: i32,
        block_size_y: i32,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );
    pub(crate) fn launch_fp8_matmul_f16(
        qa: *const u8,
        sa: *const f32,
        weight: *const u8,
        weight_scale: *const f32,
        output: *mut f16,
        m: i32,
        n: i32,
        k: i32,
        scale_row_stride: i32,
        block_size_y: i32,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );
    pub(crate) fn launch_fp8_matmul_bf16(
        qa: *const u8,
        sa: *const f32,
        weight: *const u8,
        weight_scale: *const f32,
        output: *mut bf16,
        m: i32,
        n: i32,
        k: i32,
        scale_row_stride: i32,
        block_size_y: i32,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );

    // W8A8 indexed MoE GEMM (for gather_forward).
    pub(crate) fn launch_fp8_indexed_moe_gemm_f32(
        qa: *const u8,
        sa: *const f32,
        weights: *const u8,
        weight_scales: *const f32,
        indices: *const u32,
        output: *mut f32,
        num_tokens: i32,
        topk: i32,
        num_experts: i32,
        n: i32,
        k: i32,
        scale_row_stride: i32,
        block_size_y: i32,
        input_has_topk_dim: bool,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );
    pub(crate) fn launch_fp8_indexed_moe_gemm_f16(
        qa: *const u8,
        sa: *const f32,
        weights: *const u8,
        weight_scales: *const f32,
        indices: *const u32,
        output: *mut f16,
        num_tokens: i32,
        topk: i32,
        num_experts: i32,
        n: i32,
        k: i32,
        scale_row_stride: i32,
        block_size_y: i32,
        input_has_topk_dim: bool,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );
    pub(crate) fn launch_fp8_indexed_moe_gemm_bf16(
        qa: *const u8,
        sa: *const f32,
        weights: *const u8,
        weight_scales: *const f32,
        indices: *const u32,
        output: *mut bf16,
        num_tokens: i32,
        topk: i32,
        num_experts: i32,
        n: i32,
        k: i32,
        scale_row_stride: i32,
        block_size_y: i32,
        input_has_topk_dim: bool,
        stream: hanzo_ml::cuda::cudarc::driver::sys::CUstream,
    );
}
