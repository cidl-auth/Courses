"""01 - CPU vs GPU: timing a matrix multiplication (correctly!)

Shows: how much faster a GPU is for C = A @ B, and how to time GPU code correctly:
  1. warm-up first (the first CUDA call pays one-time setup costs)
  2. torch.cuda.synchronize() before stopping the timer, because CUDA calls are
     ASYNCHRONOUS: Python only puts the work in a queue and returns immediately.

Run:
    python 01_cpu_vs_gpu.py                    # correct timing, float32
    python 01_cpu_vs_gpu.py --no-sync          # WRONG timing: absurdly fast GPU numbers
    python 01_cpu_vs_gpu.py --dtype bfloat16   # GPU in bfloat16 -> tensor cores
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")  # no screen on a server: draw straight into a file
import matplotlib.pyplot as plt
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="GPU dtype")
parser.add_argument("--no-sync", action="store_true", help="time the GPU WITHOUT synchronize (wrong!)")
args = parser.parse_args()

sizes = [256, 1024, 2048, 4096, 8192]
gpu = torch.device("cuda")
# gpu2_ = torch.device("cuda:1")
gpu_dtype = getattr(torch, args.dtype)
CPU_BUDGET_S = 10  # skip a CPU size if it would take longer than this


def time_ms(a, b, reps, sync):
    """Average time of one a @ b in milliseconds."""
    for _ in range(3):  # warm-up: the first calls pay one-time costs (CUDA/cuBLAS start-up)
        a @ b
    if sync:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        a @ b
    if sync:
        torch.cuda.synchronize()  # wait until the GPU has really finished
    return (time.perf_counter() - start) / reps * 1000


print(f"Matrix multiply  (n x n) @ (n x n)   CPU: float32, {torch.get_num_threads()} threads"
      f"   GPU: {args.dtype}, {torch.cuda.get_device_name(gpu)}")
if args.no_sync:
    print("!!! --no-sync: GPU timed WITHOUT torch.cuda.synchronize() -> numbers are WRONG !!!")
print()
print(f"{'n':>6} {'CPU ms':>10} {'GPU ms':>10} {'speed-up':>10} {'GPU TFLOP/s':>12}")

cpu_times, gpu_times, last_cpu = [], [], None
for n in sizes:
    # CPU (always float32). Cost grows like n^3: predict the 4 matmuls (3 warm-up + 1) before running.
    if last_cpu and last_cpu[1] * (n / last_cpu[0]) ** 3 * 4 / 1000 > CPU_BUDGET_S:
        cpu_ms = None
    else:
        a, b = torch.randn(n, n), torch.randn(n, n)
        cpu_ms = time_ms(a, b, reps=1 if n >= 4096 else 5, sync=False)
        last_cpu = (n, cpu_ms)

    # GPU
    a = torch.randn(n, n, device=gpu, dtype=gpu_dtype)
    b = torch.randn(n, n, device=gpu, dtype=gpu_dtype)
    gpu_ms = time_ms(a, b, reps=50, sync=not args.no_sync)
    tflops = 2 * n**3 / (gpu_ms / 1000) / 1e12  # one matmul = 2*n^3 floating-point operations

    cpu_times.append(cpu_ms)
    gpu_times.append(gpu_ms)
    cpu_str = f"{cpu_ms:10.2f}" if cpu_ms else f"{'skipped':>10}"
    speed_str = f"{cpu_ms / gpu_ms:9.0f}x" if cpu_ms else f"{'-':>10}"
    print(f"{n:>6} {cpu_str} {gpu_ms:10.3f} {speed_str} {tflops:12.1f}")

best = max(i for i, t in enumerate(cpu_times) if t)
print(f"\n=> At n={sizes[best]} the GPU is {cpu_times[best] / gpu_times[best]:.0f}x faster than the CPU.")
if args.no_sync:
    print("=> The RTX 4090 peaks at ~83 TFLOP/s (fp32) / ~165 (bf16). Anything above that is impossible:"
          "\n   we only measured how fast Python can put work in the GPU queue.")

plt.figure(figsize=(6, 4))
plt.loglog([n for n, t in zip(sizes, cpu_times) if t], [t for t in cpu_times if t], "o-", label="CPU float32")
plt.loglog(sizes, gpu_times, "o-", label=f"GPU {args.dtype}" + (" (no sync: WRONG)" if args.no_sync else ""))
plt.xticks(sizes, sizes)
plt.minorticks_off()
plt.title("Time for one (n x n) @ (n x n)  -  lower is better")
plt.xlabel("matrix size n")
plt.ylabel("time per matmul [ms]")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("cpu_vs_gpu.png", dpi=150)
print("Saved plot: cpu_vs_gpu.png")
