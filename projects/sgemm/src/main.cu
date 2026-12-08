#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cuda_utils.cuh"
#include "runner.cuh"

namespace {

struct Config {
    int kernel_id = 1;  // 0 = cuBLAS only
    int M = 4096;
    int N = 4096;
    int K = 4096;
    int warmup = 5;
    int iters = 20;
    bool verify = true;
    bool list_kernels = false;
};

void print_usage(std::string_view prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --kernel <id>   Kernel ID to run (0 = cuBLAS only, default: 1)\n"
        << "  --size <N>      Set M = N = K = size (default: 4096)\n"
        << "  --m <M>         Matrix M dimension\n"
        << "  --n <N>         Matrix N dimension\n"
        << "  --k <K>         Matrix K dimension\n"
        << "  --warmup <W>    Warmup iterations (default: 5)\n"
        << "  --iters <I>     Timed iterations (default: 20)\n"
        << "  --no-verify     Skip numerical verification (useful for ncu)\n"
        << "  --list          List available kernels\n"
        << "  --help          Show this help\n";
}

Config parse_args(int argc, char** argv) {
    Config cfg;
    auto require_int = [&](int& idx, std::string_view flag) -> int {
        if (idx + 1 >= argc) {
            throw std::invalid_argument("Missing value for " + std::string(flag));
        }
        return std::stoi(argv[++idx]);
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--kernel") {
            cfg.kernel_id = require_int(i, arg);
        } else if (arg == "--size") {
            const int s = require_int(i, arg);
            cfg.M = cfg.N = cfg.K = s;
        } else if (arg == "--m") {
            cfg.M = require_int(i, arg);
        } else if (arg == "--n") {
            cfg.N = require_int(i, arg);
        } else if (arg == "--k") {
            cfg.K = require_int(i, arg);
        } else if (arg == "--warmup") {
            cfg.warmup = require_int(i, arg);
        } else if (arg == "--iters") {
            cfg.iters = require_int(i, arg);
        } else if (arg == "--no-verify") {
            cfg.verify = false;
        } else if (arg == "--list") {
            cfg.list_kernels = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + std::string(arg));
        }
    }
    return cfg;
}

void fill_random(std::span<float> data, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : data) {
        x = dist(rng);
    }
}

struct VerifyResult {
    bool passed = true;
    float max_abs_err = 0.0f;
    std::size_t first_fail_idx = 0;
    float ref_val = 0.0f;
    float out_val = 0.0f;
};

VerifyResult verify_against_ref(
    std::span<const float> ref,
    std::span<const float> out,
    float atol = 1e-3f,
    float rtol = 1e-3f
) {
    VerifyResult res;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const float diff = std::fabs(out[i] - ref[i]);
        if (diff > res.max_abs_err) {
            res.max_abs_err = diff;
        }
        const float tol = atol + rtol * std::fabs(ref[i]);
        if (res.passed && (diff > tol || std::isnan(out[i]))) {
            res.passed = false;
            res.first_fail_idx = i;
            res.ref_val = ref[i];
            res.out_val = out[i];
        }
    }
    return res;
}

template <typename Fn>
float benchmark_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    timer.start();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    const float total_ms = timer.stop_ms();
    CUDA_CHECK(cudaGetLastError());
    return total_ms / static_cast<float>(iters);
}

double compute_gflops(int M, int N, int K, float ms) {
    const double flops = 2.0 * static_cast<double>(M) * N * K;
    return flops / (static_cast<double>(ms) * 1e6);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);

        if (cfg.list_kernels) {
            std::cout << "Available kernels:\n";
            std::cout << "  0 : cuBLAS (reference)\n";
            for (const auto& k : kKernels) {
                std::cout << "  " << k.id << " : " << k.name << "\n";
            }
            return 0;
        }

        std::optional<KernelEntry> kernel;
        if (cfg.kernel_id != 0) {
            kernel = find_kernel(cfg.kernel_id);
            if (!kernel) {
                std::cerr << "Unknown kernel id: " << cfg.kernel_id
                          << " (use --list to see registered kernels)\n";
                return 1;
            }
        }

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::cout << "GPU: " << prop.name
                  << " (sm_" << prop.major << prop.minor << ")\n";
        std::cout << "Problem: M=" << cfg.M << ", N=" << cfg.N << ", K=" << cfg.K << "\n";

        const std::size_t size_a = static_cast<std::size_t>(cfg.M) * cfg.K;
        const std::size_t size_b = static_cast<std::size_t>(cfg.K) * cfg.N;
        const std::size_t size_c = static_cast<std::size_t>(cfg.M) * cfg.N;

        std::vector<float> h_A(size_a);
        std::vector<float> h_B(size_b);
        std::vector<float> h_C_init(size_c);
        fill_random(h_A, 42);
        fill_random(h_B, 43);
        fill_random(h_C_init, 44);

        DeviceBuffer<float> d_A(size_a);
        DeviceBuffer<float> d_B(size_b);
        DeviceBuffer<float> d_C_ref(size_c);
        DeviceBuffer<float> d_C_out(size_c);

        d_A.copy_from_host(h_A);
        d_B.copy_from_host(h_B);
        d_C_ref.copy_from_host(h_C_init);
        d_C_out.copy_from_host(h_C_init);

        CublasHandle cublas;

        // 1. Numerical verification against cuBLAS using non-trivial alpha/beta.
        if (kernel && cfg.verify) {
            constexpr float alpha = 1.5f;
            constexpr float beta = 0.5f;

            run_cublas_sgemm(
                cublas.get(), cfg.M, cfg.N, cfg.K,
                alpha, d_A.data(), d_B.data(), beta, d_C_ref.data());

            kernel->launch(
                cfg.M, cfg.N, cfg.K,
                alpha, d_A.data(), d_B.data(), beta, d_C_out.data(), nullptr);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> h_ref(size_c);
            std::vector<float> h_out(size_c);
            d_C_ref.copy_to_host(h_ref);
            d_C_out.copy_to_host(h_out);

            const auto res = verify_against_ref(h_ref, h_out);
            if (!res.passed) {
                std::cerr << "[FAIL] " << kernel->name
                          << " mismatch at idx " << res.first_fail_idx
                          << " (ref=" << res.ref_val << ", out=" << res.out_val
                          << ", max_abs_err=" << res.max_abs_err << ")\n";
                return 1;
            }
            std::cout << "[PASS] " << kernel->name
                      << " verified against cuBLAS (max_abs_err=" << res.max_abs_err << ")\n";
        }

        // 2. Benchmarking (beta = 0 avoids overflow across repeated iterations).
        constexpr float bench_alpha = 1.0f;
        constexpr float bench_beta = 0.0f;

        const float cublas_ms = benchmark_ms(
            [&] {
                run_cublas_sgemm(
                    cublas.get(), cfg.M, cfg.N, cfg.K,
                    bench_alpha, d_A.data(), d_B.data(), bench_beta, d_C_ref.data());
            },
            cfg.warmup, cfg.iters);
        const double cublas_gflops = compute_gflops(cfg.M, cfg.N, cfg.K, cublas_ms);

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "cuBLAS       : " << std::setw(8) << cublas_ms << " ms | "
                  << std::setw(9) << std::setprecision(1) << cublas_gflops << " GFLOP/s\n";

        if (kernel) {
            const float kern_ms = benchmark_ms(
                [&] {
                    kernel->launch(
                        cfg.M, cfg.N, cfg.K,
                        bench_alpha, d_A.data(), d_B.data(), bench_beta, d_C_out.data(), nullptr);
                },
                cfg.warmup, cfg.iters);
            const double kern_gflops = compute_gflops(cfg.M, cfg.N, cfg.K, kern_ms);
            const double pct = 100.0 * (kern_gflops / cublas_gflops);

            std::cout << std::left << std::setw(12) << kernel->name << std::right << " : "
                      << std::setw(8) << std::setprecision(3) << kern_ms << " ms | "
                      << std::setw(9) << std::setprecision(1) << kern_gflops << " GFLOP/s ("
                      << std::setprecision(2) << pct << "% of cuBLAS)\n";
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
