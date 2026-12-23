# Experiment 8: Mixed Precision Model Training

Training a small CNN on the GPU in standard FP32 and with Automatic Mixed Precision (AMP), then comparing time, accuracy and GPU memory across batch sizes.

**Platform:** NVIDIA GeForce RTX 5060 Ti · **Dataset:** MNIST · **Epochs per run:** 5

---

## 1. Aim

Train a small neural network on the GPU, then reduce training time using mixed precision and batch size tuning.

## 2. Objectives

- Train a small neural network on the GPU and measure time per epoch, accuracy and GPU memory.
- Turn on automatic mixed precision in PyTorch and explain what it changes.
- Compare FP32 and mixed precision using time, memory and accuracy.
- Study the effect of batch size (32, 64, 128, 256) on time, memory and accuracy.
- Explain why these techniques are used in industry to cut training time and cloud GPU cost.

## 3. Concepts

| Concept | Summary |
|---|---|
| **FP32 vs FP16** | FP32 uses 32 bits per number, FP16 uses 16 bits. FP16 takes half the memory and moves through the GPU faster, but has a smaller range and less precision, so it cannot be used blindly everywhere. |
| **Tensor Cores** | Special NVIDIA GPU units that multiply FP16 matrices much faster than normal FP32 units. |
| **Automatic Mixed Precision (`torch.autocast`)** | Inside `torch.autocast`, heavy operations (convolutions, matrix multiplications) run in FP16 while sensitive operations (e.g. loss calculation) stay in FP32. Model weights are still stored in FP32. |
| **Loss scaling (`torch.amp.GradScaler`)** | Very small gradients can become zero in FP16 (underflow). `GradScaler` multiplies the loss by a large number before the backward pass and divides it back before the weight update. |
| **Batch size vs GPU memory / throughput** | A bigger batch gives the GPU more work at once, so epochs are usually faster, but it needs more GPU memory. AMP stores many tensors in FP16, so it can allow a bigger batch on the same GPU. |
| **Peak allocated GPU memory** | The maximum memory PyTorch actually allocated during a run (`torch.cuda.max_memory_allocated`), minus the memory already used by the dataset on the GPU. This is more exact than `nvidia-smi`, which shows memory *reserved* by PyTorch. |

## 4. Execution Steps

Run every command from inside the `Experiment8_Mixed_Precision` folder.

### Step 0: Set up and check the GPU

```bash
nvidia-smi
pip install torch torchvision matplotlib
python step0_check.py
```

![Step 0 - GPU check](screenshots/Step0_GPU_Check.png)

### Step 1: Load the dataset and define the network

`lab_common.py` holds the shared code (data loading, CNN, training function). Running it once downloads MNIST.

```bash
python lab_common.py
```

![Step 1 - MNIST dataset and CNN](screenshots/Step1_MNIST_Dataset_and_CNN.png)

### Step 2: Train in FP32 (baseline, batch size 128)

```bash
python step2_fp32.py
```

![Step 2 - FP32 training](screenshots/Step2_FP32_Training.png)

### Step 3: Train with Automatic Mixed Precision (batch size 128)

```bash
python step3_amp.py
```

![Step 3 - AMP training](screenshots/Step3_AMP_Training.png)

### Step 4: Batch size comparison (32, 64, 128, 256; FP32 and AMP)

```bash
python step4_batch_comparison.py
```

![Step 4 - Batch size comparison](screenshots/Step4_Batch_Size_Comparison.png)

### Step 5: Compare all results and generate the chart

```bash
python step5_compare.py
```

This reads `results.csv` and produces `comparison.png`.

## 5. Results

All values come from `results.csv` and the run screenshots. Speed-up and savings are calculated from those values.

### Table 1: System details

| Item | Value |
|---|---|
| GPU name | NVIDIA GeForce RTX 5060 Ti |
| GPU memory (GB) | 15.9 |
| Compute capability | 12.0 |
| Tensor Cores available? | Probably yes (as reported by `step0_check.py`) |
| PyTorch version | 2.15.0+cu134 |
| Dataset used | MNIST |

### Table 2: FP32 vs mixed precision (batch size 128)

Values are from the Step 2 and Step 3 runs (first `FP32,128` and `AMP,128` rows in `results.csv`).

| Metric | FP32 | AMP | Change (AMP vs FP32) |
|---|---|---|---|
| Average time per epoch (s) | 13.89 | 10.97 | −2.92 s |
| Total training time (s) | 71.92 | 56.25 | −15.67 s (21.8% less) |
| Final test accuracy (%) | 94.5 | 95.74 | +1.24 points |
| Peak GPU memory (MB) | 2609 | 688 | −1921 MB (73.6% less) |
| Speed-up (FP32 time / AMP time) | 1.00x | 1.27x | 1.27x faster |

### Table 3: Batch size sweep

Values are from the Step 4 sweep run (the latest rows in `results.csv`, which are the ones used by `step5_compare.py` and `comparison.png`). No run reported out of memory.

| Batch size | FP32 time (s) | FP32 mem (MB) | FP32 acc (%) | AMP time (s) | AMP mem (MB) | AMP acc (%) |
|---|---|---|---|---|---|---|
| 32 | 12.83 | 2609 | 98.41 | 14.03 | 688 | 97.24 |
| 64 | 12.25 | 784 | 96.4 | 11.01 | 449 | 98.73 |
| 128 | 13.95 | 832 | 94.78 | 10.92 | 449 | 90.8 |
| 256 | 21.87 | 1381 | 97.25 | 16.0 | 539 | 95.16 |

**AMP vs FP32 per batch size (calculated from Table 3):**

| Batch size | Speed-up | Memory saved | Accuracy difference |
|---|---|---|---|
| 32 | 0.91x (AMP slower) | 74% | −1.17 points |
| 64 | 1.11x | 43% | +2.33 points |
| 128 | 1.28x | 46% | −3.98 points |
| 256 | 1.37x | 61% | −2.09 points |

### Table 4: Largest batch size that fits in GPU memory

Only batch sizes 32, 64, 128 and 256 were run, and none ran out of memory. Larger sizes (512 and above) were not tested.

| Mode | Largest batch size that fits | Peak memory at that size (MB) |
|---|---|---|
| FP32 | 256 (largest tested; no OOM) | 1381 |
| AMP | 256 (largest tested; no OOM) | 539 |

### Comparison chart

![FP32 vs AMP comparison](Experiment8_Mixed_Precision/comparison.png)

### Notes on the recorded data

- `results.csv` contains two rows each for `FP32,128` and `AMP,128`: one from Step 2/3 (Table 2) and one from the Step 4 sweep (Table 3).
- Peak memory for FP32 at batch 32 (2609 MB) and for the standalone FP32 batch-128 run (2609 MB) is higher than the other FP32 runs. Values are reported exactly as recorded.
- Test accuracy is the final-epoch value and varies noticeably between epochs (see the epoch logs in the screenshots), so small accuracy differences between FP32 and AMP should be read with care.
- Not recorded: the `nvidia-smi` screenshot taken during training, and answers to the discussion questions.

## 6. Conclusion

At batch size 128, AMP cut the average epoch time from 13.89 s to 10.97 s (1.27x faster) and peak GPU memory from 2609 MB to 688 MB (73.6% less), with final accuracy of 95.74% against 94.5% for FP32. Across the sweep, AMP was faster at batch sizes 64, 128 and 256 (up to 1.37x at 256) and used less memory at every batch size, but was slower at batch size 32 (14.03 s vs 12.83 s). Accuracy stayed in a similar range for both modes (90.8% to 98.73%), though final-epoch values fluctuated between runs. Batch size 256 had the longest epoch time in both modes (21.87 s FP32, 16.0 s AMP) on this setup. In practice, shorter epochs and lower memory use mean less GPU rental time and room for larger models or batches on the same GPU.

## 7. Repository Structure

```
.
├── README.md
├── Experiment8_Mixed_Precision/
│   ├── lab_common.py              # Shared code: data, CNN, training function
│   ├── step0_check.py             # GPU / PyTorch check
│   ├── step2_fp32.py              # FP32 baseline (batch 128)
│   ├── step3_amp.py               # AMP run (batch 128)
│   ├── step4_batch_comparison.py  # Batch size sweep (32, 64, 128, 256)
│   ├── step5_compare.py           # Builds comparison table and chart
│   ├── results.csv                # Recorded metrics for all runs
│   └── comparison.png             # FP32 vs AMP comparison chart
└── screenshots/
    ├── Step0_GPU_Check.png
    ├── Step1_MNIST_Dataset_and_CNN.png
    ├── Step2_FP32_Training.png
    ├── Step3_AMP_Training.png
    └── Step4_Batch_Size_Comparison.png
```
