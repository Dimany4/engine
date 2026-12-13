// Fused sparse CSR residual accumulation kernel for ROCm HIP (Zen 7 low-bit residual linear):
//   Y[m, n] += gain * sum_{p = row_ptr[n] .. row_ptr[n+1]} X[m, col_idx[p]] * values[p]
//
// Accumulates strictly in FP32 without materializing the dense [N, K] residual matrix S.
// Supports F32, F16, and BF16 activations/outputs with in-place residual addition into Y.

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

template <typename T>
__device__ __forceinline__ float load_f32(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_f32<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_f32<__half>(const __half* ptr, int64_t idx) {
    return __half2float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_f32<__hip_bfloat16>(
    const __hip_bfloat16* ptr, int64_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <typename T>
__device__ __forceinline__ void add_store_f32(T* ptr, int64_t idx, float delta);

template <>
__device__ __forceinline__ void add_store_f32<float>(float* ptr, int64_t idx, float delta) {
    ptr[idx] += delta;
}

template <>
__device__ __forceinline__ void add_store_f32<__half>(__half* ptr, int64_t idx, float delta) {
    ptr[idx] = __float2half(__half2float(ptr[idx]) + delta);
}

template <>
__device__ __forceinline__ void add_store_f32<__hip_bfloat16>(
    __hip_bfloat16* ptr, int64_t idx, float delta) {
    ptr[idx] = __float2bfloat16(__bfloat162float(ptr[idx]) + delta);
}

template <typename T>
__global__ void csr_residual_add_kernel(
    const T* __restrict__ x,              // [M, K]
    const uint32_t* __restrict__ row_ptr, // [N + 1]
    const uint32_t* __restrict__ col_idx, // [nnz]
    const float* __restrict__ values,     // [nnz]
    T* __restrict__ y,                    // [M, N] (updated in-place)
    int32_t m_rows,
    int32_t n_out,
    int32_t k_in,
    float gain) {
    const int32_t n = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t m = static_cast<int32_t>(blockIdx.y);
    if (n >= n_out || m >= m_rows) {
        return;
    }
    const uint32_t start = row_ptr[n];
    const uint32_t end = row_ptr[n + 1];
    if (start >= end) {
        return;
    }
    const int64_t x_base = static_cast<int64_t>(m) * static_cast<int64_t>(k_in);
    float acc = 0.0f;
    for (uint32_t p = start; p < end; ++p) {
        const uint32_t col = col_idx[p];
        acc += load_f32<T>(x, x_base + static_cast<int64_t>(col)) * values[p];
    }
    const int64_t y_idx = static_cast<int64_t>(m) * static_cast<int64_t>(n_out) + static_cast<int64_t>(n);
    add_store_f32<T>(y, y_idx, gain * acc);
}

}  // namespace

extern "C" void hanzo_rocm_csr_residual_add_f32(
    const float* x,
    const uint32_t* row_ptr,
    const uint32_t* col_idx,
    const float* values,
    float* y,
    int32_t m_rows,
    int32_t n_out,
    int32_t k_in,
    float gain,
    hipStream_t stream) {
    if (m_rows <= 0 || n_out <= 0 || k_in <= 0) return;
    dim3 block(256);
    dim3 grid((n_out + 255) / 256, m_rows);
    csr_residual_add_kernel<float><<<grid, block, 0, stream>>>(
        x, row_ptr, col_idx, values, y, m_rows, n_out, k_in, gain);
}

extern "C" void hanzo_rocm_csr_residual_add_f16(
    const void* x,
    const uint32_t* row_ptr,
    const uint32_t* col_idx,
    const float* values,
    void* y,
    int32_t m_rows,
    int32_t n_out,
    int32_t k_in,
    float gain,
    hipStream_t stream) {
    if (m_rows <= 0 || n_out <= 0 || k_in <= 0) return;
    dim3 block(256);
    dim3 grid((n_out + 255) / 256, m_rows);
    csr_residual_add_kernel<__half><<<grid, block, 0, stream>>>(
        static_cast<const __half*>(x),
        row_ptr,
        col_idx,
        values,
        static_cast<__half*>(y),
        m_rows,
        n_out,
        k_in,
        gain);
}

extern "C" void hanzo_rocm_csr_residual_add_bf16(
    const void* x,
    const uint32_t* row_ptr,
    const uint32_t* col_idx,
    const float* values,
    void* y,
    int32_t m_rows,
    int32_t n_out,
    int32_t k_in,
    float gain,
    hipStream_t stream) {
    if (m_rows <= 0 || n_out <= 0 || k_in <= 0) return;
    dim3 block(256);
    dim3 grid((n_out + 255) / 256, m_rows);
    csr_residual_add_kernel<__hip_bfloat16><<<grid, block, 0, stream>>>(
        static_cast<const __hip_bfloat16*>(x),
        row_ptr,
        col_idx,
        values,
        static_cast<__hip_bfloat16*>(y),
        m_rows,
        n_out,
        k_in,
        gain);
}
