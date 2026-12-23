# Experiment 7: Profiling and GPU Utilization


---

## Table of Contents

1. [Aim](#1-aim)
2. [Objectives](#2-objectives)
3. [Theory](#3-theory)
4. [Requirements and Tools](#4-requirements-and-tools)
5. [Procedure (Commands)](#5-procedure-commands)
   - [Step 0: Setup Check](#step-0-setup-check)
   - [Step 1: Run the Baseline and Profile It](#step-1-run-the-baseline-and-profile-it)
   - [Step 2: Read the Timeline and Mark Idle Gaps](#step-2-read-the-timeline-and-mark-idle-gaps)
   - [Step 3: Label Each Kernel](#step-3-label-each-kernel-compute-bound--memory-bound)
   - [Step 4: Optimize with Pinned Memory + Two CUDA Streams](#step-4-optimize-with-pinned-memory--two-cuda-streams)
   - [Step 5: Profile Again and Compare](#step-5-profile-again-and-compare)
6. [Results](#6-results)
7. [Quick Command Summary](#7-quick-command-summary)
8. [Folder Structure](#8-folder-structure)

---

## 1. Aim

Profile a GPU workload to find where time is lost, then improve GPU utilization by overlapping data transfer (copy) with computation.

## 2. Objectives

- To capture a timeline of a GPU program and identify idle GPU gaps and host-device data transfers.
- To classify each kernel as compute-bound or memory-bound using arithmetic intensity.
- To apply pinned host memory and two CUDA streams to overlap copy with compute.
- To quantify the improvement using GPU utilization and total run time.

---

## 3. Theory

### 3.1 GPU Utilization
A GPU is useful only while a kernel is running. Time spent waiting for data, the CPU, or a previous step is **idle time**. Since GPU jobs are billed per hour, idle time is wasted money.

### 3.2 Where Time Is Lost
In a simple program, every batch does: **copy to GPU -> run kernels -> copy result back**, and each step waits for the previous one. While the copy engine moves data, the compute units sit idle; while kernels run, the copy engine sits idle.

### 3.3 Pageable vs Pinned Memory
- **Pageable memory**: the OS may move it, so the driver first copies it to a hidden pinned staging buffer, then DMAs it to the GPU. Slower and cannot be asynchronous.
- **Pinned (page-locked) memory**: read directly by the GPU's DMA engine. Faster and allows `non_blocking=True` copies that return immediately.

### 3.4 CUDA Streams
Work in one stream runs in order; work in different streams may run concurrently. With a **copy stream** and a **compute stream**, the copy of batch `i+1` runs while kernels process batch `i`. Two device buffers (**double buffering**) and **CUDA events** keep the streams correct.

### 3.5 Compute-bound vs Memory-bound
- **Arithmetic Intensity (AI)** = FLOPs performed / bytes moved from GPU memory.
- **Ridge point** = peak FLOP/s / peak memory bandwidth.
- AI > ridge point -> **compute-bound**; AI < ridge point -> **memory-bound**.

| Kernel | FLOPs | Bytes moved | AI (FLOP/byte) | Expected label |
|---|---|---|---|---|
| GEMM (16384x1024 @ 1024x1024) | 2*R*N*N = 34.4 G | ~138 MB | ~249 | Compute-bound |
| ReLU / multiply / add | R*N = 16.8 M | 134 MB | 0.125 | Memory-bound |
| Sum reduction | R*N = 16.8 M | ~67 MB | 0.25 | Memory-bound |

*Example ridge point: 12.7 TFLOP/s FP32 / 360 GB/s = 12700 / 360 = ~35 FLOP/byte. Find your own GPU's values on its spec sheet.*

---

## 4. Requirements and Tools

| Item | Purpose |
|---|---|
| NVIDIA GPU + up-to-date driver | Runs the workload (about 2 GB free GPU memory) |
| Python 3.9+ | Runs scripts |
| PyTorch with CUDA + `torch.profiler` | Runs workload, records timeline (Chrome trace JSON) |
| `nvidia-smi` | Live GPU-Util %, memory use, clocks |
| Perfetto (https://ui.perfetto.dev) or `chrome://tracing` | Open the `trace_*.json` timelines |
| Nsight Systems (optional) | GUI timeline viewer; alternative to `torch.profiler` |

Close other GPU applications (games, video players, other notebooks) so they do not disturb the readings.

---

## 5. Procedure (Commands)

### Step 0: Setup Check

**1. Check the GPU and driver**

```bash
nvidia-smi
```
*Use: Shows the GPU model, driver version, memory and current utilization. Confirms the GPU is detected and idle.*

**2. Check the Python version**

```bash
python --version
```
*Use: Confirms Python 3.9 or newer is installed.*

**3. Install PyTorch with CUDA support**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```
*Use: Installs the GPU build of PyTorch, which provides CUDA, streams and `torch.profiler`. Pick the exact command for your CUDA version from pytorch.org if `cu121` does not match your driver.*

**4. Verify PyTorch can see the GPU**

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
*Use: Must print `True` and your GPU name. If it prints `False`, the driver is old or a CPU-only PyTorch is installed.*

**5. Create the experiment folder**

```bash
mkdir exp7
cd exp7
```
*Use: Creates a working folder. Save `gpu_workload.py` and `analyze_trace.py` inside it.*

**Screenshot: nvidia-smi output**

![nvidia-smi output](screenshots/nvisi-smi.png)

---

### Step 1: Run the Baseline and Profile It

**Terminal 2 - start GPU utilization logging**

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
```
*Use: Logs GPU utilization % and memory used every 100 ms into `smi_baseline.csv`. Press `Ctrl+C` after the run finishes to stop logging.*

**Terminal 1 - run the baseline with profiling**

```bash
python gpu_workload.py --mode baseline --profile
```
*Use: Runs the baseline workload (pageable memory, one stream, blocking copies) and saves the timeline as `trace_baseline.json`. Note down Total time, Per batch time and Checksum. Do not run anything else on the GPU meanwhile.*

**Optional - Nsight Systems route**

```bash
nsys profile --trace=cuda,nvtx -o baseline python gpu_workload.py --mode baseline --batches 20
```
*Use: Alternative profiler. Produces `baseline.nsys-rep`, which you open in the Nsight Systems GUI.*

**Screenshot: baseline workload execution**

![Baseline workload execution](screenshots/baseline_workload_execution.png)

---

### Step 2: Read the Timeline and Mark Idle Gaps

1. Open `trace_baseline.json` at https://ui.perfetto.dev (**Open trace file**).
2. Zoom to about 3 batches.
3. Find the GPU rows: `memcpy` rows = data transfers, `kernel` rows = computation.
4. Take a screenshot with idle gaps marked (this is your **Before timeline**).

*Pattern to look for: copy -> kernels -> tiny copy back -> gap -> next copy. The kernel row is empty while the copy runs; that empty space is idle GPU time.*

**Screenshot: Before timeline (gaps marked)**

![Baseline timeline](screenshots/baseline_timeline.png)

**Run the analyzer**

```bash
python analyze_trace.py trace_baseline.json
```
*Use: Reads the trace and reports profiled window, kernel busy time, GPU utilization %, idle gaps, copy overlap, and the name of every kernel and copy.*

Record:
- Profiled window
- Kernel busy time
- GPU utilization %
- Number and total length of idle gaps
- Name of the copy (`Pageable` appears in its name)
- Average of the `utilization.gpu` column in `smi_baseline.csv` while the job was running

**Screenshot: baseline trace analysis**

![Baseline trace analysis](screenshots/baseline_trace_analysis.png)

---

### Step 3: Label Each Kernel (Compute-bound / Memory-bound)

The analyzer prints every kernel with its total time. Copy them into **Table 2** (Section 6). Calculate:

```
AI = FLOPs / bytes
Ridge point = peak FP32 FLOP/s / peak memory bandwidth
```
*Use: AI above the ridge point means compute-bound; below it means memory-bound. Your calculated label must agree with the analyzer's name-based hint, or explain why not.*

**Worked example (GEMM):**

```
FLOPs = 2 x 16384 x 1024 x 1024                    = 34.4 G
Bytes = (16384x1024 + 1024x1024 + 16384x1024) x 4  = 138 MB
AI    = 249 FLOP/byte  >  ridge (~35)              -> compute-bound
```

---

### Step 4: Optimize with Pinned Memory + Two CUDA Streams

The optimized version is already in `run_optimized()`. Read it and answer in your notebook:

- Which lines allocate pinned memory? (`.pin_memory()`)
- Which stream does the copy and which does the compute?
- What goes wrong if the `freed[k]` and `copied[k]` events are removed? (Data race: a buffer may be overwritten while kernels still read it, or read before it is filled.)

**Terminal 2 - start GPU utilization logging**

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
```
*Use: Logs GPU utilization % and memory used every 100 ms into `smi_optimized.csv`. Stop with `Ctrl+C` after the run.*

**Terminal 1 - run the optimized version**

```bash
python gpu_workload.py --mode optimized --profile
```
*Use: Runs the optimized workload (pinned memory, two CUDA streams, double buffering) and saves `trace_optimized.json`.*

**Correctness check:** the Checksum must match the baseline (tiny differences in the last digits are acceptable). A faster program that gives different results is wrong.

**Screenshot: optimized workload execution**

![Optimized workload execution](screenshots/optimised_workload_execution.png)

---

### Step 5: Profile Again and Compare

**Compare both runs**

```bash
python analyze_trace.py trace_baseline.json trace_optimized.json
```
*Use: Analyzes both traces and prints a SUMMARY table comparing window, utilization %, overlap and idle gaps.*

Open `trace_optimized.json` in Perfetto and take a screenshot (**After timeline**): the memcpy and kernel rows should now overlap.

**Screenshot: After timeline (overlap marked)**

![Optimized timeline](screenshots/optimized_timeline.png)

**Screenshot: optimized trace analysis**

![Optimized trace analysis](screenshots/optimised_trace_analysis.png)

Fill **Table 1** with total time, per-batch time, speedup (= baseline time / optimized time), and utilization from both `nvidia-smi` and the analyzer.

**Optional experiments - vary compute per batch**

```bash
python gpu_workload.py --mode baseline --reps 1
python gpu_workload.py --mode optimized --reps 1
python gpu_workload.py --mode baseline --reps 8
python gpu_workload.py --mode optimized --reps 8
```
*Use: `--reps` sets how many GEMM repetitions run per batch. Low reps = little compute, so copy time limits performance. High reps = lots of compute, so the GEMM limits performance and copy is fully hidden.*

- When compute per batch is much smaller than copy time, what limits the optimized version?
- What if compute is much larger?

---

## 6. Results

### Graphs

**GPU utilization comparison**

<img width="1240" height="788" alt="exp7_gpu_utilization_comparison" src="https://github.com/user-attachments/assets/fe614721-2407-42b8-a51c-af62585a2c7d" />


**Execution time comparison**

<img width="1241" height="788" alt="exp7_execution_time_comparison" src="https://github.com/user-attachments/assets/6df4ac50-6d6a-4a4d-bcb5-90837dc2386d" />


**Copy overlap comparison**

<img width="1240" height="788" alt="exp7_copy_overlap_comparison" src="https://github.com/user-attachments/assets/da89be19-a112-4b8e-aa4f-28dbb63cc378" />


**Idle gap comparison**

<img width="1240" height="788" alt="exp7_idle_gap_comparison" src="https://github.com/user-attachments/assets/9f5e7a25-78a7-4afc-98e3-99e121e75908" />


### Table 1: GPU Utilization and Run Time

| Metric (200 batches) | Baseline | Optimized | Speedup / Change |
|---|---|---|---|
| GPU model | NVIDIA GeForce RTX 5060 Ti | NVIDIA GeForce RTX 5060 Ti | - |
| Total time (s) | 3.877 | 1.865 | **2.08x faster** |
| Time per batch (ms) | 19.39 | 9.32 | -10.07 ms |
| Throughput (batches/s) | 51.6 | 107.2 | +108 % |
| GPU-Util, nvidia-smi avg (%) | 76.1 | 100.0 | +23.9 points |
| Kernel busy / window (%) (analyzer, 10 batches) | 47.2 | 94.3 | +47.1 points |
| Profiled window (ms, 10 batches) | 206.41 | 104.09 | 1.98x shorter |
| Idle gaps > 50 us (count / ms) | 10 / 97.15 | 0 / 0.00 | removed |
| Copy overlapped with kernels (ms) | 0.00 | 45.48 | overlap achieved |
| Host-to-device copy type | Pageable | Pinned | - |
| Host-to-device copy time (ms per batch) | 10.41 | 5.11 | 2.04x faster copy |
| Checksum | 4.198830e+09 | 4.198830e+09 | results identical |

*nvidia-smi average is taken over the main timed run only (36 samples for baseline, 18 samples for optimized), leaving out the idle samples before and after the run and the short profiling run.*

### Table 2: Kernel Classification

Ridge point of my GPU = peak FP32 FLOP/s / peak memory bandwidth = 23700 GFLOP/s / 448 GB/s = **about 53 FLOP/byte** (RTX 5060 Ti spec-sheet values: about 23.7 TFLOP/s FP32, 448 GB/s; please verify on the official spec sheet).

Kernel data is from the baseline run (10 profiled batches).

| Kernel (profiler name) | Calls | Total ms | AI (FLOP/B) | Label |
|---|---|---|---|---|
| sgemm (cutlass_80_simt_sgemm_128x128_8x4_nn_a, GEMM) | 30 | 60.23 | ~249 | Compute-bound |
| elementwise: relu | 30 | 11.24 | 0.125 | Memory-bound |
| elementwise: mul | 30 | 11.55 | 0.125 | Memory-bound |
| elementwise: add | 30 | 12.57 | 0.125 | Memory-bound |
| reduce (sum over columns) | 10 | 1.79 | 0.25 | Memory-bound |
| **Total kernel time** | | **97.38** | | |

The GEMM (AI about 249) is far above the ridge point (about 53), so it is compute-bound. All other kernels (AI 0.125 to 0.25) are far below it, so they are memory-bound. Together the memory-bound kernels take 37.15 ms, about 38 % of kernel time, even though they do almost no arithmetic. The analyzer's name-based labels agree with these calculated labels. In the optimized run the same kernels take 98.17 ms in total (GEMM 64.28 ms), so the kernel work itself did not change; only the waiting was removed.



### Conclusion

Profiling the baseline on an NVIDIA GeForce RTX 5060 Ti showed that the GPU kernels were busy for only 47.2 % of the profiled window. Host-to-device copies from pageable memory and the kernels ran one after another, with 10 idle gaps totalling 97.15 ms and no copy-compute overlap. Using pinned memory and two CUDA streams with double buffering hid the copy behind the computation. GPU utilization from the trace rose from 47.2 % to 94.3 % (nvidia-smi average 76.1 % to 100 %), the idle gaps disappeared, and the total run time fell from 3.877 s to 1.865 s, a 2.08x speedup. The checksum was identical (4.198830e+09), so the results are correct. After the fix the program is limited by the GEMM kernels, which are compute-bound; this is the desired state because the GPU is doing useful work instead of waiting.

---

## 7. Quick Command Summary

| Command | Use |
|---|---|
| `nvidia-smi` | Check GPU model, driver, memory and utilization |
| `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` | Verify PyTorch can use the GPU |
| `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv` | Log GPU utilization during the baseline run |
| `python gpu_workload.py --mode baseline --profile` | Run and profile the baseline |
| `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv` | Log GPU utilization during the optimized run |
| `python gpu_workload.py --mode optimized --profile` | Run and profile the optimized version |
| `python analyze_trace.py trace_baseline.json trace_optimized.json` | Compare utilization, overlap and idle gaps |

---

## 8. Folder Structure

```
Profiling and Gpu utilization/
├── gpu_workload.py          # workload (baseline + optimized)
├── analyze_trace.py         # utilization and idle-gap report
├── smi_baseline.csv         # nvidia-smi log (baseline)
├── smi_optimized.csv        # nvidia-smi log (optimized)
├── trace_baseline.json      # profiler trace (baseline)
├── trace_optimized.json     # profiler trace (optimized)
├── graphs/
│   ├── copy_overlap_comparison.png
│   ├── execution_time_comparison.png
│   ├── gpu_utilization_comparison.png
│   └── idle_gap_comparison.png
└── screenshots/
    ├── baseline_timeline.png
    ├── baseline_trace_analysis.png
    ├── baseline_workload_execution.png
    ├── nvisi-smi.png
    ├── optimised_trace_analysis.png
    ├── optimised_workload_execution.png
    └── optimized_timeline.png
```
