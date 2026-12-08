#pragma once

#include <array>
#include <optional>
#include <string_view>

#include "cuda_utils.cuh"
#include "kernels/01_naive.cuh"

using SgemmFn = void (*)(
    int M, int N, int K, float alpha,
    const float* A, const float* B, float beta, float* C,
    cudaStream_t stream
);

struct KernelEntry {
    int id;
    std::string_view name;
    SgemmFn launch;
};

// Register each new kernel here as you implement 02_coalesced .. 08_tensorcore.
inline constexpr std::array kKernels = {
    KernelEntry{1, "01_naive", launch_naive_sgemm},
};

inline std::optional<KernelEntry> find_kernel(int id) noexcept {
    for (const auto& entry : kKernels) {
        if (entry.id == id) {
            return entry;
        }
    }
    return std::nullopt;
}

// Compute row-major C = alpha * (A * B) + beta * C using column-major cuBLAS.
// Uses the identity: C^T = (A * B)^T = B^T * A^T.
// A row-major R x C matrix in memory is identical to a column-major C x R matrix (ld = C).
inline void run_cublas_sgemm(
    cublasHandle_t handle,
    int M, int N, int K, float alpha,
    const float* A, const float* B, float beta, float* C
) {
    CUBLAS_CHECK(cublasSgemm(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, N,
        A, K,
        &beta,
        C, N
    ));
}
