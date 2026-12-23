# Experiment 6: Memory Optimization in CUDA

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Objectives](#objectives)
3. [Hardware and Software Requirements](#hardware-and-software-requirements)
4. [Concepts](#concepts)
5. [Implementation](#implementation)
6. [Execution](#execution)
7. [Experimental Results](#experimental-results)
8. [Performance Analysis](#performance-analysis)
9. [Conclusion](#conclusion)
10. [Repository Structure](#repository-structure)

---

## Executive Summary

This experiment studies GPU memory-access optimization using CUDA. It compares uncoalesced and coalesced matrix transpose implementations and evaluates a naive matrix multiplication kernel.

The experiment focuses on memory coalescing, shared memory, and kernel performance measurement.

## Objectives

- Understand coalesced and uncoalesced memory access.
- Implement and compare CUDA matrix-transpose kernels.
- Use shared memory to improve memory-access efficiency.
- Implement naive CUDA matrix multiplication.
- Measure execution time, memory bandwidth, and GFLOPS.
- Verify GPU computation results.

## Hardware and Software Requirements

### Hardware

| Component | Details |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Compute Capability | 12.0 |

### Software

| Component | Details |
|---|---|
| Operating System | Windows |
| Driver Version | 610.88 |
| CUDA Version (NVIDIA-SMI) | 13.3 |
| CUDA Toolkit | 13.4 |
| NVCC Compiler | V13.4.92 |
| Development Environment | Windows x64 Native Tools Command Prompt |

## Concepts

### 1. CUDA Programming

CUDA is NVIDIA's parallel computing platform that allows programs to execute parallel operations on an NVIDIA GPU. GPU functions are called kernels and are executed by multiple threads organized into blocks and grids.

### 2. Memory Coalescing

Memory coalescing occurs when threads in a warp access consecutive or nearby global-memory locations. These accesses can be combined into fewer memory transactions, improving memory bandwidth utilization.

Uncoalesced access occurs when threads access memory locations separated by large strides, potentially increasing memory transactions and reducing performance.

### 3. Shared Memory

Shared memory is a fast memory space shared by threads within a CUDA block. It allows threads to reuse and rearrange data before writing it back to global memory.

### 4. Matrix Transpose

Matrix transpose exchanges the rows and columns of a matrix.

For an input matrix:

```text
out[j][i] = in[i][j]
```

- **Uncoalesced Transpose:** Reads consecutive elements but performs strided global-memory writes.
- **Coalesced Transpose:** Uses shared memory to rearrange matrix tiles, allowing efficient global-memory reads and writes.

The shared-memory tile uses padding (`TILE + 1`) to reduce bank conflicts.

### 5. Matrix Multiplication

Matrix multiplication computes the product of two matrices:

```text
C = A × B
```

In the naive implementation, each CUDA thread calculates one output element by multiplying corresponding row and column elements and accumulating their products.

Unlike optimized tiled multiplication, this implementation does not use shared memory for data reuse.

## Implementation

The experiment consists of two parts.

### Part A: Matrix Transpose

Two CUDA kernels are implemented:

1. **Uncoalesced Transpose:** Uses direct global-memory access with strided writes.
2. **Coalesced Transpose:** Uses shared-memory tiles and synchronization (`__syncthreads()`) to rearrange elements before writing them to global memory.

Both implementations are executed using the same matrix size to compare their performance.

### Part B: Naive Matrix Multiplication

A CUDA kernel performs matrix multiplication using one thread per output element.

Each thread calculates the dot product of one row of matrix A and one column of matrix B.

No shared-memory tiling is used in this implementation.

## Execution

The experiment was compiled and executed using the Windows x64 Native Tools Command Prompt.

### 1. Verify CUDA Installation

```bat
nvidia-smi
nvcc --version
```

### 2. Create Experiment Directory

```bat
mkdir Experiment6_CUDA_Memory_Optimization
cd Experiment6_CUDA_Memory_Optimization
```

### 3. Compile the CUDA Program

Save the implementation as `exp6.cu` and compile:

```bat
nvcc -O2 -o exp6.exe exp6.cu
```

### 4. Run the Program

```bat
exp6.exe
```

### Matrix Sizes

| Operation | Matrix Size |
|---|---:|
| Matrix Transpose | 4096 × 4096 |
| Matrix Multiplication | 1024 × 1024 |

CUDA events are used to measure kernel execution time. A warm-up launch and repeated executions are used to obtain more consistent timing measurements.

## Experimental Results

The following results are recorded from the three experiment runs.

### Part A: Matrix Transpose

<img width="735" height="266" alt="run1" src="https://github.com/user-attachments/assets/7a68ec46-9114-427d-bd62-c4eb665d2145" />

<img width="716" height="272" alt="run2" src="https://github.com/user-attachments/assets/e175bd0f-0cae-449d-a410-d4ffa490f530" />

<img width="715" height="269" alt="run3" src="https://github.com/user-attachments/assets/87a52db9-87d0-4eb7-95be-3bddb3e6fbe4" />

| Run | Uncoalesced Time (ms) | Uncoalesced bandwidth (GB/s) | Coalesced Time (ms) | Coalesced BW (GB/s) | Speedup |
|---|---:|---:|---:|---:|---:|
| 1 | 0.837 | 160.4 | 0.414 | 324.1 | 2.02× |
| 2 | 0.803 | 167.1 | 0.415 | 323.6 | 1.94× |
| 3 | 0.803 | 167.1 | 0.416 | 323.0 | 1.93× |

**Verification:** PASS for all three runs.

### Part B: Naive Matrix Multiplication

| Run | Matrix Size | Execution Time (ms) | Performance (GFLOPS) |
|---|---|---:|---:|
| 1 | 1024 × 1024 | 1.385 | 1550.1 |
| 2 | 1024 × 1024 | 1.385 | 1550.4 |
| 3 | 1024 × 1024 | 1.385 | 1550.5 |

**Verification:** PASS for all three runs.

## Performance Analysis

- The coalesced transpose performed faster than the uncoalesced transpose in all three runs.
- The coalesced implementation achieved a speedup between **1.93× and 2.02×**.
- Its effective memory bandwidth was approximately **323 GB/s**, compared with **160–167 GB/s** for the uncoalesced implementation.
- Shared memory helped rearrange matrix tiles and improve global-memory access patterns.
- Naive matrix multiplication achieved approximately **1550 GFLOPS**, providing a baseline for CUDA computation performance.
- All implementations passed result verification.

  <img width="615" height="379" alt="execution-time" src="https://github.com/user-attachments/assets/8d509413-035a-4644-8938-f6dc4142d9bb" />

<img width="631" height="371" alt="matrix-multiplication" src="https://github.com/user-attachments/assets/694ae543-c477-4d4c-935c-74871d098c04" />

## Conclusion

This experiment demonstrates the importance of efficient memory access in CUDA programming.

The coalesced matrix transpose using shared memory performed significantly better than the uncoalesced implementation, achieving approximately twice the performance.

The naive matrix multiplication kernel provided an additional understanding of GPU computation and performance measurement.

Overall, the experiment highlights how memory coalescing, shared memory, and synchronization contribute to efficient GPU execution.

## Repository Structure

```text
PGC-06-CUDA-Memory-Optimization/
│
├── exp6.cu
├── README.md
└── screenshots/
    |__nvidia-smi.jpeg
    |__run1.jpeg
    |__run2.jpeg
    |__run3.jpeg

```
