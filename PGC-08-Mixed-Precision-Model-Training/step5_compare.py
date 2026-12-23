
import csv
import matplotlib.pyplot as plt

# Read recorded experiment results
results = {}

with open("results.csv", "r", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        key = (row["mode"], int(row["batch_size"]))

        # Keep the latest result for each mode and batch size
        results[key] = {
            "time": float(row["avg_epoch_s"]),
            "accuracy": float(row["final_acc"]),
            "memory": float(row["peak_mem_mb"])
        }

batch_sizes = [32, 64, 128, 256]
modes = ["FP32", "AMP"]

# Prepare values for plotting
fp32_time = [results[("FP32", b)]["time"] for b in batch_sizes]
amp_time = [results[("AMP", b)]["time"] for b in batch_sizes]

fp32_acc = [results[("FP32", b)]["accuracy"] for b in batch_sizes]
amp_acc = [results[("AMP", b)]["accuracy"] for b in batch_sizes]

fp32_mem = [results[("FP32", b)]["memory"] for b in batch_sizes]
amp_mem = [results[("AMP", b)]["memory"] for b in batch_sizes]

# Print comparison table
print("\nBATCH SIZE COMPARISON")
print("-" * 85)
print(f"{'Batch':<8}{'Mode':<8}{'Avg Time(s)':<15}"
      f"{'Accuracy(%)':<15}{'Memory(MB)':<15}{'Speedup':<10}")

for b in batch_sizes:
    for mode in modes:
        r = results[(mode, b)]
        other = results[("AMP" if mode == "FP32" else "FP32", b)]
        speedup = (
            results[("FP32", b)]["time"] /
            results[("AMP", b)]["time"]
        )

        print(f"{b:<8}{mode:<8}{r['time']:<15.2f}"
              f"{r['accuracy']:<15.2f}{r['memory']:<15.0f}"
              f"{speedup if mode == 'AMP' else '-':<10}")

# Create three comparison graphs
x = range(len(batch_sizes))
width = 0.35

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Training time
axes[0].bar([i - width/2 for i in x], fp32_time,
            width, label="FP32")
axes[0].bar([i + width/2 for i in x], amp_time,
            width, label="AMP")
axes[0].set_title("Average Training Time")
axes[0].set_ylabel("Time (seconds)")
axes[0].set_xticks(list(x))
axes[0].set_xticklabels(batch_sizes)
axes[0].set_xlabel("Batch Size")
axes[0].legend()

# Accuracy
axes[1].bar([i - width/2 for i in x], fp32_acc,
            width, label="FP32")
axes[1].bar([i + width/2 for i in x], amp_acc,
            width, label="AMP")
axes[1].set_title("Final Test Accuracy")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_xticks(list(x))
axes[1].set_xticklabels(batch_sizes)
axes[1].set_xlabel("Batch Size")
axes[1].legend()

# GPU memory
axes[2].bar([i - width/2 for i in x], fp32_mem,
            width, label="FP32")
axes[2].bar([i + width/2 for i in x], amp_mem,
            width, label="AMP")
axes[2].set_title("Peak GPU Memory")
axes[2].set_ylabel("Memory (MB)")
axes[2].set_xticks(list(x))
axes[2].set_xticklabels(batch_sizes)
axes[2].set_xlabel("Batch Size")
axes[2].legend()

fig.suptitle("FP32 vs AMP - MNIST Training Comparison")
plt.tight_layout()

plt.savefig("comparison.png", dpi=300)
print("\nGraph saved as comparison.png")

plt.show()
