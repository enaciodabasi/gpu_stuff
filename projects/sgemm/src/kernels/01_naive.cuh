#pragma once

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include "cuda_utils.cuh"

__global__ void naive_sgemm_kernel(
    int M, int N, int K, float alpha,
    const float* A, const float* B, float beta, float* C
) {

    const int rowId = blockIdx.x * blockDim.x + threadIdx.x;
    const int colId = blockIdx.y * blockDim.y + threadIdx.y;

    // Out of bounds check
    if(rowId < M && colId < N) {
        float accu = 0.0f;
        for(int k = 0; k < K; ++k){
            accu += A[rowId*K + k] * B[k*N+colId];
        }
        C[rowId * N + colId] = alpha * accu + beta * C[rowId * N + colId];
    }

}

inline void launch_naive_sgemm(
    int M, int N, int K, float alpha,
    const float* A, const float* B, float beta, float* C,
    cudaStream_t stream = nullptr
) {
    // rowId uses .x and colId uses .y, so grid.x covers M and grid.y covers N.
    const dim3 block(32, 32);
    const dim3 grid(ceil_div(M, block.x), ceil_div(N, block.y));
    naive_sgemm_kernel<<<grid, block, 0, stream>>>(M, N, K, alpha, A, B, beta, C);
}
