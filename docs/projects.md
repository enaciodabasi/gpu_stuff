# CUDA & GPU Programming Project Roadmap

A progressive list of beginner-to-intermediate CUDA projects designed for the current ML systems, GPU kernel engineering, and HPC research market.

**Available Hardware:**
- **Google Colab / Notebook GPUs:** Fast prototyping, correctness verification, and OpenAI Triton experiments.
- **NVIDIA RTX 5070 Ti (Blackwell, `sm_120`):** Local profiling with Nsight Compute (`ncu`) / Nsight Systems (`nsys`), real memory bandwidth benchmarking, and 5th-generation Tensor Core features (FP8 / native FP4).

---

## 1. Progressive SGEMM Optimization (Beginner → Intermediate)

**Goal:** Implement matrix multiplication (`C = alpha * A * B + beta * C`) through a sequence of increasingly optimized kernels:
1. Naive global memory kernel
2. Global memory coalescing
3. Shared-memory tiling
4. 1D and 2D register blocking (thread coarsening)
5. Vectorized memory loads (`float4`) and double buffering
6. Tensor Core implementation (`wmma` / CUTLASS)

**Why it matters:**
- Core benchmark and interview rite of passage for NVIDIA, AI labs, and ML compiler teams.
- Directly teaches memory hierarchy, shared-memory bank conflicts, register pressure, occupancy, and roofline analysis.

**Target Metric:** Reach 75–90% of `cuBLAS` FP32/FP16 throughput (TFLOPs) on the RTX 5070 Ti.

---

## 2. Fused LLM Kernels + PyTorch Extension (Beginner → Intermediate)

**Goal:** Implement single-pass fused kernels used in modern transformer architectures:
1. **Online Safe Softmax** (warp-shuffle reductions via `__shfl_down_sync`)
2. **Fused RMSNorm + Residual Add**
3. **Fused RoPE** (Rotary Positional Embedding)

Wrap the kernels as a Python extension using `torch.utils.cpp_extension` / PyBind11 and benchmark against PyTorch eager and `torch.compile`.

**Why it matters:**
- LLM inference is heavily memory-bandwidth bound; kernel fusion eliminates redundant HBM reads/writes.
- Wrapping CUDA kernels cleanly in PyTorch demonstrates production-ready ML systems skills.

**Hardware Workflow:** Prototype and verify numerical correctness in Google Colab; measure achieved memory bandwidth (GB/s) on the RTX 5070 Ti.

---

## 3. Minimal FlashAttention-2 Forward Pass (Intermediate)

**Goal:** Implement tiled attention in on-chip SRAM using online softmax rescaling so the `N × N` attention matrix is never materialized in global memory.

**Stretch Goal:** Write a parallel implementation in **OpenAI Triton** and compare code complexity, register usage, and runtime against your raw CUDA C++ kernel.

**Why it matters:**
- The most recognized kernel in modern ML systems and research.
- Combines shared-memory tiling, numerical stability, and warp-level synchronization in one cohesive project.

---

## 4. Quantized Inference Kernel: W4A16 & Blackwell FP8/FP4 (Intermediate)

**Goal:**
1. Implement a weight-only quantized GEMV/GEMM kernel (**W4A16**, dequantizing 4-bit weights on-the-fly in registers) targeting memory-bound LLM decode.
2. Explore Blackwell's native **FP8 and FP4** formats on 5th-generation Tensor Cores (`sm_120`) using CUTLASS / CuTe.

**Why it matters:**
- Post-training quantization and sub-8-bit inference are central topics in current MLSys/OSDI research and serving engines (vLLM, TensorRT-LLM, llama.cpp).
- Access to consumer Blackwell (`sm_120`) hardware lets you benchmark and profile modern low-precision Tensor Core workloads that most learners cannot run locally.

---

## 5. Intermediate Capstone (Choose One Track)

### Track A: HPC / Systems — Parallel Primitives Library
Implement work-efficient parallel primitives from scratch and benchmark them against NVIDIA CUB / Thrust:
- Parallel Reduction
- Prefix Sum (Blelloch Scan)
- Radix Sort

### Track B: AI / ML Systems — Mini LLM Inference Engine
Build a minimal C++/CUDA inference engine for a small open-weights model (e.g., Llama-3 or Qwen) powered by your own kernels from Projects 1–4, adding:
- KV-cache management
- Simple PagedAttention or continuous batching

---

## Portfolio Standards (What Separates Strong Repos from Toy Code)

1. **Profile Every Optimization Step:** Use NVIDIA Nsight Compute (`ncu`) and Nsight Systems (`nsys`) locally on the RTX 5070 Ti (Colab often restricts hardware performance counters). Record achieved memory bandwidth (GB/s), TFLOPs, occupancy, and roofline position.
2. **Compare Against Real Baselines:** Benchmark against `cuBLAS`, `cuDNN`, PyTorch eager, or `torch.compile` rather than only a naive CPU loop.
3. **Verify Numerics Rigorously:** Test edge cases (non-power-of-two dimensions, unaligned sizes, large dynamic ranges) against FP64/FP32 reference outputs.
4. **Write Short Engineering Logs:** For each optimization iteration, document the bottleneck identified by the profiler, the code change, and the measured speedup (e.g., *"Added shared-memory padding to eliminate 32-way bank conflicts: 1.8x speedup"*).
