# Project 1: Progressive SGEMM Optimization in CUDA

This project implements Single-Precision General Matrix Multiplication (**SGEMM**) from scratch in CUDA C++, progressing from a naive kernel to a high-performance implementation that approaches `cuBLAS` throughput.

---

## 1. Problem Definition

SGEMM computes:

```text
C = α · (A × B) + β · C
```

Where:
- `A` has dimensions `M × K`
- `B` has dimensions `K × N`
- `C` has dimensions `M × N`
- `α, β` are FP32 scalars

```text
        K                     N                        N
   ┌─────────┐           ┌─────────┐              ┌─────────┐
   │         │           │    │    │              │         │
 M │────A────│     ×   K │    B    │      =     M │    C    │
   │  row i  │           │  col j  │              │  (i, j) │
   └─────────┘           └─────────┘              └─────────┘
```

In **row-major** layout (standard C/C++), element `(r, c)` of an `R × C_cols` matrix is stored at linear index `r * C_cols + c`.

> **Note on `cuBLAS`:** `cuBLAS` assumes **column-major** storage. To verify a row-major `C = A × B` against `cublasSgemm` without transposing memory, use the identity:
>
> `C^T = (A × B)^T = B^T × A^T`
>
> Passing row-major `B` as the first matrix (`N × K` col-major) and row-major `A` as the second matrix (`K × M` col-major) produces row-major `C` directly.

---

## 2. Performance Fundamentals & The Roofline Model

### Arithmetic Work (FLOPs)
Each output element `C[i, j] = sum_{k=0..K-1} A[i, k] * B[k, j]` requires `K` multiplications and `K` additions (`K` FMA instructions = `2 * K` FLOPs). Across `M × N` outputs:

```text
Total FLOPs ≈ 2 * M * N * K
GFLOP/s     = (2 * M * N * K) / (time_in_seconds * 1e9)
```

### Arithmetic Intensity (AI)
Arithmetic Intensity is the ratio of compute operations to bytes transferred from global memory (HBM/GDDR):

```text
AI = FLOPs / Bytes Transferred
```

- **Minimum possible traffic (ideal):** Read `A` (`4*M*K` bytes), read `B` (`4*K*N` bytes), read/write `C` (`4*M*N` bytes). For a `4096 × 4096` square matrix, ideal `AI ≈ 2*N^3 / (12*N^2) = N / 6 ≈ 682 FLOP/byte`.
- **Naive kernel traffic:** Each thread reads `K` elements from `A` and `K` elements from `B` directly from global memory without reuse: `8*K` bytes per `2*K` FLOPs → `AI = 0.25 FLOP/byte`.

```text
  GFLOP/s (log)
     ▲
     │                      _____________________ Peak FP32 Compute Ceiling
     │                    ╱        (Compute-Bound)
     │                  ╱
     │                ╱  ◄── Ridge Point (~40–60 FLOP/byte)
     │              ╱
     │            ╱   Memory Bandwidth Roof
     │          ╱     (Memory-Bound)
     │        ╱
     │  [K1] ╱   [K3]       [K5]      [K7]
     └──────────────────────────────────────────► Arithmetic Intensity (FLOP/byte)
```

Every optimization below moves the kernel rightward on the roofline by reusing data at faster levels of the GPU memory hierarchy:

```text
┌───────────────────┐   ~1 TB/s    ┌──────────────┐   ~10+ TB/s   ┌─────────────────┐   ~100+ TB/s   ┌───────────────┐
│ Global Mem (GDDR7)│ ───────────► │   L2 Cache   │ ────────────► │ Shared Mem (SM) │ ─────────────► │ Registers/SM  │
│  16 GB, ~400 cyc  │              │  ~48–64 MB   │               │ ~100 KB, ~25 cyc│                │ 256 KB, ~1 cyc│
└───────────────────┘              └──────────────┘               └─────────────────┘                └───────────────┘
```

---

## 3. Step-by-Step Optimization Progression

Implement each kernel in its own file/function and benchmark it at `M = N = K = 4096` (plus non-multiple sizes like `4097` for correctness).

### Kernel 1: Naive Global Memory
- **Algorithm:** Launch a 2D grid where each thread computes one output element `C[row, col]` by looping `k = 0 .. K-1` and accumulating `A[row, k] * B[k, col]`.
- **Bottleneck:** Every element of `A` is loaded `N` times and every element of `B` is loaded `M` times from global memory. Depending on how `threadIdx.x` is mapped to `row` vs `col`, accesses may also be uncoalesced.
- **Expected Performance:** ~1–3% of `cuBLAS`.

### Kernel 2: Global Memory Coalescing
- **Algorithm:** Ensure consecutive threads in a warp (`threadIdx.x = 0..31`) access consecutive addresses in memory.
  - Map `col = blockIdx.x * blockDim.x + threadIdx.x` and `row = blockIdx.y * blockDim.y + threadIdx.y`.
  - For fixed `k`, `B[k * N + col]` is contiguous across the warp (coalesced into one 128-byte cache line transaction), and `A[row * K + k]` is broadcast to threads sharing the same `row`.

```text
Uncoalesced (threadIdx.x -> row):          Coalesced (threadIdx.x -> col):
  T0 reads B[k, c0]  (addr + 0)              T0 reads B[k, c0]  (addr + 0)
  T1 reads B[k, c0]  or strided rows         T1 reads B[k, c1]  (addr + 4)
  ... scattered across cache lines           T2 reads B[k, c2]  (addr + 8)
  => Multiple 128B memory transactions       ... T31            (addr + 124)
                                             => Single 128B memory transaction!
```

- **Bottleneck:** Global memory traffic is still redundant across thread blocks.
- **Expected Performance:** ~5–10% of `cuBLAS`.

### Kernel 3: Shared-Memory Tiling (SMEM Blocking)
- **Algorithm:** Partition `A` and `B` into square tiles of size `BLOCK_SIZE × BLOCK_SIZE` (e.g., `32 × 32`).
  1. Loop over tiles along the `K` dimension (`t = 0 .. K / BLOCK_SIZE - 1`).
  2. Cooperatively load one tile of `A` (`As[ty][tx]`) and one tile of `B` (`Bs[ty][tx]`) from global memory into `__shared__` memory.
  3. Call `__syncthreads()` so all threads see the completed tile.
  4. Accumulate the partial dot product from `As` and `Bs` in a register.
  5. Call `__syncthreads()` before overwriting shared memory in the next iteration.

```text
            Matrix B (K × N)
              ┌──────┐
              │  Bs  │ ◄── Tile slides DOWN along K
              │(BK×BN│
              └──────┘
                 │
                 ▼
Matrix A      Matrix C (M × N)
┌──────┐      ┌──────┐
│  As  │ ───► │C_tile│  Each thread block computes one BM × BN tile of C
│(BM×BK│      │(BM×BN│  by accumulating partial products over K/BK steps.
└──────┘      └──────┘
   ▲
   └── Tile slides RIGHT along K
```

- **Why it works:** Each global memory element is loaded once per tile instead of `BLOCK_SIZE` times, cutting global memory traffic by a factor of `BLOCK_SIZE` (32x).
- **Bottleneck:** Now limited by **shared memory bandwidth** (2 SMEM loads per 1 FMA instruction: `AI_SMEM = 0.25 FLOP/byte`).
- **Expected Performance:** ~10–15% of `cuBLAS`.

### Kernel 4: 1D Blocktiling (Register Blocking / Thread Coarsening)
- **Algorithm:** Instead of 1 output element per thread, each thread computes a vertical column of `TM` output elements (e.g., `TM = 8`) stored in a register array `float threadResults[TM]`.
  - Block tile size: `BM = 64`, `BN = 64`, `BK = 8`.
  - Inside the inner loop over `BK`, load `Bs[dotIdx][tx]` **once** into a register `tmpB`, then multiply-accumulate it against `TM` elements of `As`.
- **Why it works:** Reuses `tmpB` across `TM` FMAs, reducing SMEM loads for `B` by a factor of `TM` and increasing arithmetic intensity per thread.
- **Expected Performance:** ~25–40% of `cuBLAS`.

### Kernel 5: 2D Blocktiling (Outer-Product Register Tiling)
- **Algorithm:** Each thread computes a `TM × TN` sub-tile of `C` (e.g., `8 × 8 = 64` outputs per thread in registers).
  - Block tile size: `BM = 128`, `BN = 128`, `BK = 8` (256 threads per block).
  - For each step `dotIdx` in `0 .. BK-1`:
    1. Load a column vector of `TM` values from `As` into `regM[TM]`.
    2. Load a row vector of `TN` values from `Bs` into `regN[TN]`.
    3. Compute the `TM × TN` **outer product** in registers (`TM * TN` FMAs using only `TM + TN` SMEM loads).

```text
                  regN[0..TN-1]  (TN floats from Bs)
                 ┌───┬───┬───┬───┐
                 │b0 │b1 │...│b7 │
                 └───┴───┴───┴───┘
                       │
regM[0..TM-1]          ▼  Outer Product in Registers
(TM floats)      ┌───────────────┐
   ┌───┐         │ a0*b0 ... a0*b7│
   │a0 │ ──────► │   .   ...   .  │  threadResults[TM][TN]
   │a1 │         │   .   ...   .  │  (64 FMAs from only 16 SMEM loads!)
   │...│         │ a7*b0 ... a7*b7│
   │a7 │         └───────────────┘
   └───┘
```

- **Why it works:** For `TM = TN = 8`, 16 SMEM loads feed 64 FMAs (128 FLOPs). Shared memory bandwidth is no longer the bottleneck; execution shifts toward compute-bound.
- **Watch out for:** Register pressure (spilling to local memory kills performance—check with `nvcc --ptxas-options=-v`).
- **Expected Performance:** ~50–70% of `cuBLAS`.

### Kernel 6: Vectorized Loads (`float4`) & SMEM Bank-Conflict Avoidance
- **Algorithm:**
  1. Cast pointers to `float4*` to issue 128-bit load/store instructions (`LDG.E.128` / `LDS.128`), reducing instruction issue overhead by 4x.
  2. Transpose `As` while writing it into shared memory (`As[col][row]`) so that inner-loop loads into `regM` are contiguous and can also use `float4` loads without shared-memory bank conflicts.
  3. Pad shared memory columns if stride causes 32-way bank conflicts (e.g., `As[BK][BM + 4]`).
- **Expected Performance:** ~65–80% of `cuBLAS`.

### Kernel 7: Warp-Level Tiling & Double Buffering (Pipelining)
- **Algorithm:**
  - **Warp Tiling:** Explicitly partition the `BM × BN` block tile into `WM × WN` warp tiles, and partition each warp tile into thread sub-tiles. This improves L1/SMEM locality and reduces bank conflicts.
  - **Double Buffering / Software Pipelining:** Allocate two shared-memory buffers (`As[2][...]`, `Bs[2][...]`). While computing on tile `t` from buffer 0, asynchronously prefetch tile `t + 1` into buffer 1 (using `cp.async` on Ampere+ / Blackwell).

```text
Single Buffer (stalls waiting for global memory):
  Time ──► [ Load T0 ]──[ Compute T0 ]──[ Load T1 ]──[ Compute T1 ]──[ Load T2 ]

Double Buffer (overlaps global loads with compute):
  Buf 0:   [ Load T0 ]──[ Compute T0 ]──[ Load T2 ]──[ Compute T2 ]
  Buf 1:                [ Load T1 ]──[ Compute T1 ]──[ Load T3 ]
                         ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
                         Memory latency hidden behind FMA compute
```

- **Expected Performance:** ~75–90% of `cuBLAS` FP32.

### Kernel 8 (Stretch): Tensor Cores (FP16 / BF16 / FP8 via `wmma` or CUTLASS/CuTe)
- **Algorithm:** Switch from scalar FP32 FMA (`FFMA`) to Tensor Core matrix-multiply-accumulate instructions (`wmma` API or CUTLASS/CuTe `mma` atoms).
- **Why it matters:** On modern GPUs like the RTX 5070 Ti (`sm_120`), Tensor Core throughput is an order of magnitude higher than scalar FP32 throughput, and real ML workloads run in BF16/FP16/FP8/FP4.

---

## 4. Verification & Edge Cases

Never trust a fast kernel until it is numerically verified.

1. **Reference Check:** Compare your output `C_custom` against `cublasSgemm` (or an FP64 CPU reference for small sizes).
2. **Tolerance:** Floating-point addition is non-associative, so different reduction orders produce tiny differences. Check:
   ```text
   |C_custom - C_ref| <= atol + rtol * |C_ref|
   ```
   Typical values for FP32 with `K = 4096`: `atol = 1e-3`, `rtol = 1e-3` (with inputs drawn from `Uniform(-1, 1)`).
3. **Edge Cases to Test:**
   - Small matrices (`M, N, K` in `{1, 7, 16, 31, 33}`)
   - Non-square matrices (`M = 128, N = 4096, K = 512`)
   - Non-multiples of tile sizes (`M = 4097, N = 4095, K = 1025`)
   - Non-trivial `α, β` (e.g., `α = 1.5, β = 0.5` to verify `C` accumulation)

---

## 5. Benchmarking & Profiling Guide

### Accurate Timing
- Always run **warmup iterations** (e.g., 5–10 runs) to bring GPU clocks up and warm caches.
- Measure over **20–50 timed iterations** using `cudaEventRecord` / `cudaEventElapsedTime` (never wall-clock timers without `cudaDeviceSynchronize()`).
- Flush L2 cache between iterations (or allocate buffers larger than L2) if you want cold-cache numbers.

### Profiling with Nsight Compute (`ncu`) on RTX 5070 Ti
Run targeted kernel profiling locally (Google Colab typically restricts hardware performance counters):

```bash
ncu --set full -o profile_k5 ./build/sgemm --kernel 5 --size 4096
```

Key metrics to inspect for every kernel version:
- **Speed of Light (SOL):** Compute (SM) Throughput % vs. Memory Throughput %
- **Roofline Chart:** Where your kernel sits relative to the hardware ceiling
- **Memory Workload Analysis:** Global load/store coalescing efficiency, L2 hit rate, Shared Memory bank conflicts (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared`)
- **Warp State Statistics:** Top stall reasons (`Stall Long Scoreboard` = waiting on global memory, `Stall Short Scoreboard` = waiting on SMEM, `Stall Barrier` = `__syncthreads()` imbalance, `Stall Math Pipe Throttle` = compute-bound!)
- **Occupancy & Registers:** Registers per thread, achieved occupancy vs. theoretical occupancy, and register spills (`local_mem`).

---

## 6. Suggested Directory Layout

```text
projects/sgemm/
├── README.md              # This guide + your benchmark table & optimization log
├── CMakeLists.txt         # Builds targeting sm_120 (RTX 5070 Ti) or Colab arch
├── src/
│   ├── main.cu            # CLI runner, cuBLAS reference, verification, timing
│   ├── kernels.cuh        # Kernel declarations & launch wrappers
│   ├── 01_naive.cuh
│   ├── 02_coalesced.cuh
│   ├── 03_smem_tiled.cuh
│   ├── 04_blocktile_1d.cuh
│   ├── 05_blocktile_2d.cuh
│   ├── 06_vectorized.cuh
│   └── 07_warptiled.cuh
└── scripts/
    └── plot_benchmarks.py # Plot GFLOP/s & % of cuBLAS across kernels
```

---

## 7. Benchmark Log Template

Fill this in as you implement each kernel on your RTX 5070 Ti (`M = N = K = 4096`):

| Kernel | Time (ms) | GFLOP/s | % of cuBLAS | Primary Bottleneck (from `ncu`) |
| :--- | :---: | :---: | :---: | :--- |
| `01_naive` | — | — | — | Uncoalesced global memory |
| `02_coalesced` | — | — | — | Redundant global memory reads |
| `03_smem_tiled` | — | — | — | Shared memory bandwidth |
| `04_blocktile_1d` | — | — | — | SMEM loads / register reuse |
| `05_blocktile_2d` | — | — | — | Bank conflicts / instruction issue |
| `06_vectorized` | — | — | — | Latency hiding / stall scoreboard |
| `07_warptiled` | — | — | — | Near compute ceiling |
| `cuBLAS` (ref) | — | — | 100% | Baseline |

---

## References
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj) — Chapters 4–6
- Simon Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance* (siboehm.com)
- NVIDIA CUDA C++ Programming Guide & Nsight Compute Kernel Profiling Guide
