#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        const cudaError_t err_ = (expr);                                      \
        if (err_ != cudaSuccess) {                                            \
            throw std::runtime_error(                                         \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +      \
                " CUDA error: " + cudaGetErrorString(err_));                  \
        }                                                                     \
    } while (0)

#define CUBLAS_CHECK(expr)                                                    \
    do {                                                                      \
        const cublasStatus_t status_ = (expr);                                \
        if (status_ != CUBLAS_STATUS_SUCCESS) {                               \
            throw std::runtime_error(                                         \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +      \
                " cuBLAS error: " + cublasGetStatusString(status_));          \
        }                                                                     \
    } while (0)

constexpr int ceil_div(int a, int b) noexcept {
    return (a + b - 1) / b;
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t count) : size_(count) {
        if (size_ > 0) {
            CUDA_CHECK(cudaMalloc(&ptr_, size_ * sizeof(T)));
        }
    }

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_ != nullptr) {
                cudaFree(ptr_);
            }
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    [[nodiscard]] T* data() noexcept { return ptr_; }
    [[nodiscard]] const T* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    void copy_from_host(std::span<const T> src) {
        if (src.size() != size_) {
            throw std::invalid_argument("DeviceBuffer::copy_from_host size mismatch");
        }
        if (size_ > 0) {
            CUDA_CHECK(cudaMemcpy(ptr_, src.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void copy_to_host(std::span<T> dst) const {
        if (dst.size() != size_) {
            throw std::invalid_argument("DeviceBuffer::copy_to_host size mismatch");
        }
        if (size_ > 0) {
            CUDA_CHECK(cudaMemcpy(dst.data(), ptr_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void copy_from_device(const DeviceBuffer<T>& src) {
        if (src.size() != size_) {
            throw std::invalid_argument("DeviceBuffer::copy_from_device size mismatch");
        }
        if (size_ > 0) {
            CUDA_CHECK(cudaMemcpy(ptr_, src.data(), size_ * sizeof(T), cudaMemcpyDeviceToDevice));
        }
    }

private:
    T* ptr_ = nullptr;
    std::size_t size_ = 0;
};

class CublasHandle {
public:
    CublasHandle() { CUBLAS_CHECK(cublasCreate(&handle_)); }

    ~CublasHandle() {
        if (handle_ != nullptr) {
            cublasDestroy(handle_);
        }
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    CublasHandle(CublasHandle&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    CublasHandle& operator=(CublasHandle&& other) noexcept {
        if (this != &other) {
            if (handle_ != nullptr) {
                cublasDestroy(handle_);
            }
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] cublasHandle_t get() const noexcept { return handle_; }

private:
    cublasHandle_t handle_ = nullptr;
};

class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~GpuTimer() {
        if (start_ != nullptr) cudaEventDestroy(start_);
        if (stop_ != nullptr) cudaEventDestroy(stop_);
    }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start(cudaStream_t stream = nullptr) {
        CUDA_CHECK(cudaEventRecord(start_, stream));
    }

    [[nodiscard]] float stop_ms(cudaStream_t stream = nullptr) {
        CUDA_CHECK(cudaEventRecord(stop_, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_, stop_));
        return elapsed_ms;
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};
