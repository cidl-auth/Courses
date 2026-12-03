"""05 - Model parallelism: a model that is too big for one GPU.

Shows: a model whose training memory (weights + gradients + Adam state) does not fit on one
24 GB GPU. Splitting its layers over 2 GPUs makes it fit. The simplest ("naive") way:
first half of the layers on cuda:0, second half on cuda:1, activations copied in between.

Run (and in a second terminal:  watch -n 0.5 nvidia-smi):
    python 05_model_parallel.py --gpus 1    # does not fit -> OutOfMemoryError
    python 05_model_parallel.py --gpus 2    # half of the layers on each GPU -> trains
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument("--gpus", type=int, default=2, choices=[1, 2])
args = parser.parse_args()

LAYERS, WIDTH = 28, 8192  # 28 x 8192 x 8192 = 1.88 billion weights: ~28 GB to train with Adam
BATCH_SIZE, STEPS = 2048, 40
GB = 1024**3
dev0 = torch.device("cuda:0")
dev1 = torch.device("cuda:1" if args.gpus == 2 else "cuda:0")


def make_layers(n, device):
    """n x (Linear + ReLU), created directly on the GPU (creating it on the CPU first is slow)."""
    layers = []
    for _ in range(n):
        layers += [nn.Linear(WIDTH, WIDTH, device=device), nn.ReLU()]
    return nn.Sequential(*layers)


part1 = make_layers(LAYERS // 2, dev0)  # first half of the layers  -> GPU 0
part2 = make_layers(LAYERS // 2, dev1)  # second half of the layers -> GPU 1


# Naive model parallelism: GPUs take turns, one is idle while the other works.
# (Pipeline parallelism fixes this by splitting each batch into micro-batches.)
def forward(x):
    x = part1(x.to(dev0))
    x = x.to(dev1)  # the activations travel from GPU 0 to GPU 1. GPU 0 now sits idle!
    return part2(x)


params = list(part1.parameters()) + list(part2.parameters())
n_params = sum(p.numel() for p in params)
estimate = n_params * 4 * 4 / GB  # 4 bytes (float32) x (weights + gradients + 2 Adam states)
gpu_memory = torch.cuda.get_device_properties(0).total_memory / GB
print(f"Model: {LAYERS} x Linear({WIDTH}, {WIDTH}) = {n_params / 1e9:.2f} billion parameters")
print(f"Memory estimate: {n_params / 1e9:.2f} B params x 4 bytes x (weights + grads + 2 Adam states)"
      f" = {estimate:.1f} GB")
print(f"One GPU has {gpu_memory:.1f} GB. Using {args.gpus} GPU(s): ~{estimate / args.gpus:.1f} GB per GPU"
      f" (+ activations)\n")

optimizer = torch.optim.Adam(params, lr=1e-4)
print(f"{'step':>6}{'loss':>10}{'time/step':>12}")
try:
    for step in range(1, STEPS + 1):
        start = time.perf_counter()
        x = torch.randn(BATCH_SIZE, WIDTH, device=dev0)  # random data: we only care about memory
        y = torch.randn(BATCH_SIZE, WIDTH, device=dev1)
        loss = F.mse_loss(forward(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()   # gradients flow back from GPU 1 to GPU 0
        optimizer.step()  # first step: Adam creates its 2 states per weight -> memory jumps
        torch.cuda.synchronize(dev0)
        torch.cuda.synchronize(dev1)
        if step == 1 or step % 5 == 0:
            print(f"{step:>6}{loss.item():>10.4f}{(time.perf_counter() - start) * 1000:>10.0f}ms")

    print()
    for i in range(args.gpus):
        print(f"GPU {i}: peak memory {torch.cuda.max_memory_allocated(i) / GB:5.1f} GB of {gpu_memory:.1f} GB")
    print(f"\n=> The model trains on {args.gpus} GPU(s): total peak"
          f" {sum(torch.cuda.max_memory_allocated(i) for i in range(args.gpus)) / GB:.1f} GB.")
    if args.gpus == 2:
        print("=> Naive model parallelism: GPUs take turns, one is idle while the other works"
              "\n   (see nvidia-smi: the two GPUs alternate between 0% and 100%).")
except torch.cuda.OutOfMemoryError:
    print(f"\n=> OUT OF MEMORY on 1 GPU: training needs ~{estimate:.1f} GB, the GPU has {gpu_memory:.1f} GB.")
    print("=> Try:  python 05_model_parallel.py --gpus 2")
