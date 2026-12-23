# CUDA Copy–Compute Overlap Experiment

## 1. Problem Statement

In a GPU-based deep learning workload, input batches must be transferred from host (CPU) memory to device (GPU) memory before the GPU can process them. In a serialized execution pipeline, data transfer and model computation may happen one after another, leaving opportunities for the GPU or transfer engine to remain underused.

This experiment investigates whether **asynchronous host-to-device (H2D) data transfers can overlap with GPU computation**. A baseline CIFAR-10 CNN inference pipeline is compared with an optimized pipeline that uses pinned host memory, CUDA streams, CUDA events, and double buffering to upload the next batch while the current batch is being processed.

## 2. Objectives

- Implement a repeatable CNN inference workload using the CIFAR-10 test dataset.
- Establish a serialized baseline for CPU-to-GPU data transfer and GPU inference.
- Implement asynchronous H2D transfers using pinned host memory.
- Use separate CUDA streams for data transfer and computation.
- Apply double buffering so that one batch can be uploaded while another batch is processed.
- Profile both implementations using NVIDIA Perfetto Systems.
- Measure H2D transfer duration and determine how much transfer time overlaps with GPU kernel execution.
- Compare the baseline and optimized execution traces.

## 3. Experiment Overview

The experiment uses a small convolutional neural network (CNN) for CIFAR-10 image classification inference.

### Baseline execution

The baseline processes each batch serially:

1. Prepare and normalize a batch in CPU memory.
2. Copy the batch to GPU memory.
3. Run CNN inference on the GPU.
4. Copy the output back to CPU memory.
5. Continue with the next batch.

### Optimized execution

The optimized version uses a one-batch lookahead pipeline:

1. Allocate two reusable pinned host-memory buffers.
2. Allocate two reusable GPU-memory buffers.
3. Create a CUDA stream for data transfers and another for computation.
4. Upload the next batch asynchronously on the copy stream.
5. Process the current batch on the compute stream.
6. Use CUDA events to coordinate buffer availability and execution dependencies.
7. Reuse the buffers for subsequent batches.

The goal is to overlap data transfer and computation rather than execute them as fully serialized stages.

## 4. Hardware and Software Setup

### Hardware

| Component | Recorded configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU architecture | GB206 |
| CUDA capability | 12.0 (recorded device capability) |

### Software requirements

- Python 3
- NVIDIA GPU driver
- CUDA-enabled PyTorch installation
- PyTorch
- Torchvision
- NumPy
- Perfetto Systems
- NVIDIA System Management Interface (`nvidia-smi`)

> Install a PyTorch build compatible with the installed NVIDIA driver and the CUDA runtime supported by that PyTorch build. A separately installed CUDA Toolkit is not necessarily required to run PyTorch.

### Python environment setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\\Scripts\\activate
```

Linux:

```bash
source .venv/bin/activate
```

Install the Python dependencies:

```bash
pip install numpy torch torchvision
```

Install PyTorch using the official installation selector if a CUDA-enabled build is needed:
https://pytorch.org/get-started/locally/

Verify that PyTorch can access the GPU:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU detected')"
```

Verify that NVIDIA tools are available:

```bash
nvidia-smi
nsys --version
```

<img width="1862" height="663" alt="01_setup_check" src="https://github.com/user-attachments/assets/9d5dc418-fed2-4c7b-a5e6-7deec1eccf1d" />


## 5. Dataset and Model

- **Dataset:** CIFAR-10 test split (10,000 images).
- **Input dimensions:** 3 × 32 × 32.
- **Model:** Small CNN with two convolutional layers and two fully connected layers.
- **Output:** 10 class logits.
- **Default batch size:** 128.
- **Default number of batches:** 100.

The script downloads the CIFAR-10 test dataset automatically on its first execution and stores it under `data/`.

## 6. Execution Steps

Run the commands from the project root directory.

### Step 1: Run the baseline implementation

```bash
python cifar_overlap_fixed.py --mode baseline --batches 100 --batch-size 128
```

The baseline uses pageable host memory and serialized transfer, inference, and output retrieval.

Record the following output:

- Total execution time
- Time per batch
- Throughput in batches per second
- Images processed per second
- Output checksum

### Step 2: Run the optimized implementation

```bash
python cifar_overlap_fixed.py --mode optimized --batches 100 --batch-size 128
```

The optimized version uses pinned memory, asynchronous transfers, separate CUDA streams, CUDA events, and two reusable buffers.

Record the same performance measurements as the baseline.

### Step 3: Run the baseline with PyTorch profiling

```bash
python cifar_overlap_fixed.py --mode baseline --batches 100 --batch-size 128 --profile --profile-batches 10
```

This performs a separate profiling pass and saves a Chrome trace named:

```text
trace_baseline.json
```
<img width="414" height="353" alt="03_baseline_smi csv" src="https://github.com/user-attachments/assets/01d16c35-1181-4273-9652-1f5f2659879e" />


### Step 4: Run the optimized version with PyTorch profiling

```bash
python cifar_overlap_fixed.py --mode optimized --batches 100 --batch-size 128 --profile --profile-batches 10
```
<img width="1742" height="582" alt="04_optimised_console" src="https://github.com/user-attachments/assets/b265f48c-27d8-4105-87ac-57e59e39c079" />

This saves:

```text
trace_optimized.json
```

The profiling pass is separate from the main timing measurement so profiler instrumentation does not affect the reported main execution time.


### Step 5: Open the optimized trace in Perfetto

1. Open https://ui.perfetto.dev/.
2. Select **Open Trace File**.
3. Load `trace_optimized.json`.
4. Inspect the recorded execution timeline.
5. Examine the relationship between data-transfer operations and computation operations.

The optimized trace should be compared with the baseline trace to identify whether asynchronous operations are scheduled concurrently.

### Step 6: Analyze and compare execution traces

Compare `trace_baseline.json` and `trace_optimized.json` using Perfetto.

Observe the following:

- CPU operation execution and scheduling.
- Memory transfer operations recorded in the trace.
- GPU kernel execution events, if captured.
- Whether transfer and computation events overlap in time.
- Differences in the execution timeline between baseline and optimized implementations.

Record the observations and capture screenshots of both traces.

Baseline - 
<img width="1920" height="1032" alt="05_trace_baseline_perfetto" src="https://github.com/user-attachments/assets/ce73658d-3ce3-40b4-a83b-fdadc8ed1b1b" />

Optimized - 
<img width="1920" height="1032" alt="06_trace_optimized_perfetto" src="https://github.com/user-attachments/assets/04c99ea9-1b14-47c1-8a31-27a2fce7d0a9" />



### Step 7: Capture GPU utilization (optional)

In a separate terminal, start GPU monitoring before running the experiment.

Baseline:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 1 -f results/smi_baseline.csv
```

Run the baseline workload in another terminal, then stop monitoring with `Ctrl+C`.

Repeat for the optimized workload:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 1 -f results/smi_optimized.csv
```

Run the optimized workload in another terminal, then stop monitoring with `Ctrl+C`.

The sample count and capture duration should be kept similar when collecting new comparisons.

## 7. Results and Observations

The following values are calculated from the supplied Perfetto Systems SQLite reports.

| Metric | Baseline | Optimized |
|---|---:|---:|
| H2D upload operations | 41 | 41 |
| Total H2D upload duration | 52.193 ms | 36.255 ms |
| Uploads overlapping kernels | 0 / 41 | 27 / 41 |
| H2D time overlapping kernels | 0.000 ms | 14.622 ms |
| Percentage of H2D time overlapped | 0.0% | 40.3% |
| Sum of recorded kernel durations | 177.854 ms | 178.792 ms |

### Graph 1: H2D transfer and overlap comparison

![H2D transfer and overlap comparison](results/graphs/h2d_overlap_comparison.png)

### Graph 2: Percentage of H2D time overlapping kernel execution

![Copy-compute overlap percentage](results/graphs/overlap_percentage.png)

### Graph 3: GPU utilization samples

![GPU utilization samples](results/graphs/gpu_utilization_samples.png)

The supplied GPU monitoring files contain 30 baseline samples and 10 optimized samples. Their capture lengths differ, so the utilization graph is descriptive and should not be treated as a controlled performance comparison.

### Key observations

1. The baseline report records **0 of 41 H2D uploads overlapping kernels**, while the optimized report records **27 of 41**.
2. The optimized trace shows **40.3% of H2D upload duration overlapping kernel execution**, compared with **0.0%** in the baseline trace.
3. The total H2D upload duration in the optimized trace is lower by approximately **30.5%**.
4. The sum of kernel durations is approximately 177.854 ms for the baseline and 178.792 ms for the optimized trace. This is accumulated kernel activity time, not end-to-end application runtime.
5. The traces provide evidence that the optimized pipeline achieves copy–compute overlap. However, the supplied files do not contain the corresponding main-run wall-clock output, so an overall end-to-end speedup cannot be calculated from these profiler exports alone.

## 8. Result

The experiment demonstrates that asynchronous H2D transfers using pinned host memory, CUDA streams, CUDA events, and double buffering can overlap data movement with GPU kernel execution.

In the supplied Perfetto Systems results, the baseline has no observed H2D/kernel overlap, whereas the optimized implementation has **40.3% overlap** across the recorded H2D upload duration. This supports the use of pipelined data transfer and computation to reduce serialization in GPU workloads.

For a complete performance conclusion, compare the main-run wall-clock time, throughput, and images per second using repeated runs under the same conditions.

## 9. Project Folder Structure

The following is a suggested project layout. Keep the script names and result filenames consistent with the commands in this README.

```text
project/
│
├── README.md
|
├── src/
|    ├── cifar_overlap_fixed.py
|     ├── check_overlap.py
│
├── data/
│   └── CIFAR-10 dataset (downloaded automatically)
│
├── results/
│   ├── h2d_overlap_comparison.png
│   ├── overlap_percentage.png
│   └── gpu_utilization_samples.png
|
├──trace/
│   ├── baseline_nsys.nsys-rep
│   ├── optimized_nsys.nsys-rep
│   ├── baseline_nsys.sqlite
│   ├── optimized_nsys.sqlite
│   ├── smi_baseline.csv
│   ├── smi_optimized.csv
│   ├── trace_baseline.json
│   └── trace_optimized.json
│
└── .venv/
    └── Python virtual environment
```

