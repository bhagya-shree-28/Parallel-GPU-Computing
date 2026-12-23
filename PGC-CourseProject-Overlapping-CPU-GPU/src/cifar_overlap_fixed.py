import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
from torch.profiler import profile, ProfilerActivity
 
DATA_DIR = "./data"
 
class SmallCIFARNet(nn.Module):
    """Small CNN used for a repeatable inference workload."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 10)
 
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)        # 32x32 -> 16x16
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)        # 16x16 -> 8x8
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)             # 10 CIFAR-10 class logits
 
def make_cpu_batch(dataset, batch_index, batch_size, pinned):
    """CPU-side CIFAR selection, HWC->CHW conversion and normalization."""
    total = len(dataset.data)  # CIFAR-10 test split: 10,000 images
    start = (batch_index * batch_size) % total
    ids = (np.arange(start, start + batch_size) % total)
    # Copy selected uint8 images into a writable CPU array.
    images = np.ascontiguousarray(dataset.data[ids])
    x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    x = x.to(dtype=torch.float32).div_(255.0)
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    x.sub_(mean).div_(std)            # CPU preprocessing
    if pinned:
        x = x.pin_memory()             # page-lock batch for async DMA
    return x
 
def run_baseline(dataset, model, batches, batch_size):
    """Serialized pageable H2D -> CNN -> blocking D2H."""
    outputs = []
    for i in range(batches):
        x_host = make_cpu_batch(dataset, i, batch_size, pinned=False)
        x_gpu = x_host.to("cuda")      # blocking/default-stream copy
        logits = model(x_gpu)
        outputs.append(logits.cpu())   # waits for result; baseline is serial
    torch.cuda.synchronize()
    return torch.cat(outputs, dim=0)
 
def run_optimized(dataset, model, batches, batch_size):
    """Upload batch i+1 while batch i computes (one-batch lookahead)."""
    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.Stream()
    shape = (batch_size, 3, 32, 32)
    # Pinned buffers are allocated once and reused.
    host = [torch.empty(shape, pin_memory=True) for _ in range(2)]
    device = [torch.empty(shape, device="cuda") for _ in range(2)]
    copied = [torch.cuda.Event() for _ in range(2)]
    freed = [torch.cuda.Event() for _ in range(2)]
    result = torch.empty((batches, batch_size, 10), pin_memory=True)
    torch.cuda.synchronize()

    def upload(i):
        k = i % 2
        copied[k].synchronize()  # previous upload from this host buffer is done
        host[k].copy_(make_cpu_batch(dataset, i, batch_size, pinned=False))
        copy_stream.wait_event(freed[k])  # device buffer no longer in use
        with torch.cuda.stream(copy_stream):
            device[k].copy_(host[k], non_blocking=True)
            copied[k].record(copy_stream)
        copy_stream.query()  # push queued work to the GPU now

    upload(0)
    for i in range(batches):
        k = i % 2
        if i + 1 < batches:
            upload(i + 1)  # queued BEFORE compute i, so the two can run together
        compute_stream.wait_event(copied[k])
        with torch.cuda.stream(compute_stream):
            result[i].copy_(model(device[k]), non_blocking=True)
            freed[k].record(compute_stream)
        compute_stream.query()

    torch.cuda.synchronize()
    return result.reshape(-1, 10)

def checksum(logits):
    # Stable, high-precision aggregate to compare the two modes.
    return logits.to(torch.float64).sum().item()
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "optimized"], required=True)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-batches", type=int, default=10)
    args = parser.parse_args()
 
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable. Check NVIDIA driver and CUDA PyTorch.")
 
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    torch.backends.cudnn.benchmark = False
 
    dataset = CIFAR10(root=DATA_DIR, train=False, download=True)
    model = SmallCIFARNet().to("cuda").eval()
 
    runner = run_baseline if args.mode == "baseline" else run_optimized
    print(f"GPU       : {torch.cuda.get_device_name(0)}")
    print(f"Mode      : {args.mode}")
    print(f"Dataset   : CIFAR-10 test split ({len(dataset)} images)")
    print(f"Batch size: {args.batch_size}; batches: {args.batches}")
 
    # Warm-up: CUDA context, cuDNN algorithm selection and allocator.
    with torch.inference_mode():
        runner(dataset, model, min(3, args.batches), args.batch_size)
    torch.cuda.synchronize()
 
    # Main timing excludes profiler instrumentation.
    t0 = time.perf_counter()
    with torch.inference_mode():
        result = runner(dataset, model, args.batches, args.batch_size)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
 
    print(f"Total time : {elapsed:.4f} s")
    print(f"Per batch : {elapsed / args.batches * 1000:.3f} ms")
    print(f"Throughput: {args.batches / elapsed:.2f} batches/s")
    print(f"Images/s  : {args.batches * args.batch_size / elapsed:.2f}")
    print(f"Checksum  : {checksum(result):.10e}")
 
    if args.profile:
        # Separate profiling pass: profiler overhead is not main timing.
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True
        ) as prof:
            with torch.inference_mode():
                runner(dataset, model, args.profile_batches, args.batch_size)
            torch.cuda.synchronize()
        trace_name = f"trace_{args.mode}.json"
        prof.export_chrome_trace(trace_name)
        print(f"Trace saved: {trace_name}")
        try:
            print(prof.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=15))
        except Exception:
            print(prof.key_averages().table(row_limit=15))
 
if __name__ == "__main__":
    main()