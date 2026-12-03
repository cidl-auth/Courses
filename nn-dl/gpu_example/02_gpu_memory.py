"""02 - What fills the GPU memory? And what happens when it is full?

Part A: one training step of ResNet-50, printing GPU memory after each stage:
        weights -> activations (forward) -> gradients (backward) -> Adam state (step).
Part B: double the batch size until the GPU runs out of memory, catch the error, recover.

Run (and in a second terminal:  watch -n 0.5 nvidia-smi):
    python 02_gpu_memory.py
"""
import time

import torch
import torch.nn.functional as F
import torchvision

device = torch.device("cuda")
BATCH_SIZE = 64  # for part A
MB = 1024**2
PAUSE = 1.0  # seconds between steps, so you can follow along in nvidia-smi

free, total = torch.cuda.mem_get_info()
print(f"GPU: {torch.cuda.get_device_name()}, {free / 1024**3:.1f} of {total / 1024**3:.1f} GB free")
if free < 0.9 * total:
    print("WARNING: someone else is using this GPU - part B will fill it up!")


def allocated():
    return torch.cuda.memory_allocated() / MB  # memory held by PyTorch tensors


def show(stage, before):
    now = allocated()
    print(f"{stage:<40}{now:>10.0f}{now - before:>+10.0f}")
    time.sleep(PAUSE)
    return now


# ---------------- Part A: what fills the GPU? ----------------
print(f"\nPart A: ResNet-50, one training step, batch {BATCH_SIZE} x 3 x 224 x 224")
print(f"{'stage':<40}{'total MB':>10}{'change':>10}")
m0 = allocated()
model = torchvision.models.resnet50().to(device)
m1 = show("model.to(gpu)    -> weights", m0)
x = torch.randn(BATCH_SIZE, 3, 224, 224, device=device)
y = torch.randint(0, 1000, (BATCH_SIZE,), device=device)
m2 = show("input batch", m1)
loss = F.cross_entropy(model(x), y)
m3 = show("forward          -> + activations", m2)
loss.backward()
m4 = show("backward         -> + grads - activations", m3)  # activations freed!
optimizer = torch.optim.Adam(model.parameters())
optimizer.step()
m5 = show("optimizer.step() -> + Adam state", m4)
print(f"{'peak during the step':<40}{torch.cuda.max_memory_allocated() / MB:>10.0f}")

grads = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters()) / MB
print(f"\n=> memory = weights ({m1 - m0:.0f}) + gradients ({grads:.0f}) + optimizer state ({m5 - m4:.0f})"
      f" + activations ({m3 - m2:.0f}) MB")
print("=> Activations dominate, and they grow with the batch size.")
print(f"   (nvidia-smi shows more: + CUDA context ~0.5 GB + PyTorch's cache:"
      f" reserved {torch.cuda.memory_reserved() / MB:.0f} MB)")
del x, y, loss  # free part A's batch and gradients before part B
optimizer.zero_grad(set_to_none=True)


# ---------------- Part B: overkill the GPU ----------------
def train_step(batch_size):
    x = torch.randn(batch_size, 3, 224, 224, device=device)
    y = torch.randint(0, 1000, (batch_size,), device=device)
    F.cross_entropy(model(x), y).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


print("\nPart B: doubling the batch size until the GPU is full")
print(f"{'batch':>6}{'peak GB':>10}{'% of GPU':>10}{'ms/sample':>11}")
batch_size = 8
while True:
    torch.cuda.reset_peak_memory_stats()
    try:
        train_step(batch_size)  # warm-up
        torch.cuda.synchronize()
        start = time.perf_counter()
        train_step(batch_size)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        break
    ms = (time.perf_counter() - start) * 1000 / batch_size
    peak = torch.cuda.max_memory_allocated()
    print(f"{batch_size:>6}{peak / 1024**3:>10.1f}{peak / total * 100:>9.0f}%{ms:>11.2f}")
    time.sleep(PAUSE)
    batch_size *= 2

# Recover: drop half-finished gradients and give cached memory back to the GPU
optimizer.zero_grad(set_to_none=True)
torch.cuda.empty_cache()
print(f"\n=> OUT OF MEMORY at batch size {batch_size}. Largest batch that fits: {batch_size // 2}.")
print(f"=> Error caught and cleaned up: {allocated():.0f} MB in use, we could keep training"
      f" with batch {batch_size // 2}.")
