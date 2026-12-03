# Concepts behind the scripts

What is going on inside the GPU while the scripts run. The numbers were measured on the machine
the examples were written for (2x RTX 4090, Intel i9-14900K).

---

## 1. CPU vs GPU architecture

```
CPU (i9-14900K)                          GPU (RTX 4090)
+--------+--------+--------+             +------------------------------------------+
| core   | core   | core   |  24 cores   | SM | SM | SM | SM | SM | SM | SM | SM |  128 SMs
| big    | big    | big    |  (8 fast +  |----+----+----+----+----+----+----+----|  x 128 CUDA cores
| caches | caches | caches |   16 small) | SM | SM | SM | SM | SM | SM | SM | SM |  = 16,384 cores
| branch | branch | branch |  32 threads | ... (+ 512 tensor cores for matrices)    |
+--------+--------+--------+             +------------------------------------------+
  RAM: 125 GB, ~90 GB/s                    VRAM: 24 GB, ~1,000 GB/s
```
- **CPU**: a few very capable cores. Each is fast on its own, has big caches, predicts branches and
  runs instructions out of order. Good for complex, sequential, branchy code (the OS, Python, data
  loading). Matrix multiply measured here: ~1.1 TFLOP/s fp32.
- **GPU**: thousands of simple cores, grouped into Streaming Multiprocessors (SMs). Groups of 32
  threads ("warps") execute the same instruction on different data. Bad at branchy code,
  excellent at doing the same arithmetic on millions of numbers. Plus tensor cores: units
  that do small matrix multiplications in one step, in reduced precision (bf16/fp16/tf32).
  Measured: ~54 TFLOP/s fp32, ~163 TFLOP/s bf16.
- The GPU has its own memory (VRAM, 24 GB here). It is much faster than system RAM, but
  smaller. Data must be copied to it over PCIe: here PCIe 4.0 x8 per GPU, ~12 GB/s measured.
  That is ~80x slower than the GPU's own memory, so you copy the data once and keep the work on the GPU.

## 2. Why deep learning fits GPUs
Almost all the compute in a neural network is matrix multiplication:
- A Linear layer is `Y = X @ W.T` (batch x in) @ (in x out).
- A convolution is turned into a matrix multiplication internally (by cuDNN).
- Backward = two more matrix multiplications per layer (gradient w.r.t. input and w.r.t. weights).
  So training costs about 3x the forward pass.

Every output element is an independent dot product, so there are millions of parallel,
identical, branch-free operations. That is exactly what a GPU is built for. One ResNet-9
training step on 512 CIFAR images is ~1.2 TFLOP.
**Bigger batches = bigger matrices = better GPU use.** That's why the n=256 matmul gave only ~14x
(too little work; the ~5 µs kernel launch dominates), while n >= 1024 gave 45x+.

## 3. Asynchronous CUDA execution
When Python runs `c = a @ b` on the GPU, PyTorch does not wait for the result. It puts a
"kernel" (a GPU function) into a queue (a CUDA *stream*) and returns immediately. The GPU works
through the queue while Python continues.
```
Python (CPU):  [launch matmul][launch relu][launch matmul] ... free to continue ...    [.item(): WAIT]
GPU queue:          [====== matmul ======][relu][====== matmul ======]                 -> result
```
- This is good: the CPU can prepare the next operations (and the next batch) while the GPU computes.
- But a timer that stops without waiting measures only the launch time. That is the `--no-sync`
  demo: ~0.006 ms "for" a matmul that takes 20 ms.
- Operations that wait for the GPU (synchronization points): `torch.cuda.synchronize()`,
  `.item()`, `.cpu()`, `.numpy()`, `print(gpu_tensor)`, `if gpu_tensor > 0:` (Python needs the
  value), and a copy to the CPU without `non_blocking`.
- In a training loop, calling `loss.item()` every step forces a wait every step, and the CPU can
  no longer run ahead. That's why 03 adds up `loss.detach()` on the GPU and calls `.item()` only
  every 20 steps / once per epoch.
- **Errors also arrive late**: a CUDA error (e.g. an index out of range in a kernel) is reported
  at a *later* line. `CUDA_LAUNCH_BLOCKING=1 python ...` makes every launch synchronous for debugging.

## 4. Host <-> device copies and pin_memory
"Host" = CPU + RAM, "device" = GPU. `x.to("cuda")` copies over PCIe.
- Normal RAM is pageable: the operating system may move it around or swap it to disk. The
  GPU's copy engine (DMA) needs memory that stays put. With pageable memory, the driver first
  copies into an internal pinned (page-locked) buffer, and only then to the GPU.
- `DataLoader(pin_memory=True)` puts each batch directly into pinned memory (in a background
  thread). Together with `x.to(device, non_blocking=True)`, the copy runs asynchronously and
  overlaps with the GPU computing the previous step.
- On this machine, the raw bandwidth is the same for large copies (~12 GB/s pageable and pinned).
  The real gain is the overlap. A CIFAR batch (512 x 3 x 32 x 32 x 4 bytes = 6 MB) takes ~0.5 ms.
- Pinned memory cannot be swapped out, so don't pin huge amounts. And it is useless (even
  harmful) when training on the CPU: we measured 6x slower CPU training with `pin_memory=True`.

## 5. What fills GPU memory
```
GPU memory during training
+--------------------------------------------------------------+
| CUDA context (~0.5 GB per process, not counted by PyTorch)   |
| weights            P x 4 bytes (fp32)                        |
| gradients          P x 4 bytes                               |
| optimizer state    Adam: 2 x P x 4 bytes, SGD+momentum: 1x   |
| activations        grows with batch size x model depth/width |  <- usually the biggest
| temporary buffers, cuDNN workspaces                          |
| PyTorch cache (freed but kept for reuse)                     |
+--------------------------------------------------------------+
```
- **Weights, gradients, optimizer state** depend only on the model. With Adam in fp32:
  16 bytes per parameter. ResNet-50: 25.6 M params -> 98 + 97 + 198 MB. The 1.88 B-param model
  in 05: 28 GB.
- **Activations**: every layer's output is kept from the forward pass, because backward needs it.
  This grows linearly with batch size. ResNet-50, batch 64: 5.2 GB (53x the weights);
  ~82 MB per image.
- Peak memory is reached during backward (activations not yet freed + gradients being created) or
  in the first `optimizer.step()` (Adam creates its state lazily). That's why 05 fails at the step.
- Inference (no training) needs only weights + one layer's activations at a time
  (`torch.no_grad()`): far less.

## 6. Why nvidia-smi shows more than `torch.cuda.memory_allocated()`
- `memory_allocated()` = bytes in live PyTorch tensors.
- `memory_reserved()` = what PyTorch's caching allocator has taken from the GPU.
  `cudaMalloc`/`cudaFree` are slow and synchronize the GPU. So when a tensor is freed, PyTorch
  keeps the memory block in its own cache and reuses it for the next tensor. It is not returned
  to the GPU.
- nvidia-smi ~= CUDA context (~0.5 GB) + `memory_reserved()` (+ other libraries like NCCL).
- In 02: after backward, allocated drops to 253 MB, but nvidia-smi stays at ~6.9 GB (the cache).
  While batches 8-64 train, nvidia-smi doesn't move: they fit in the cache.
  `torch.cuda.empty_cache()` gives cached blocks back (nvidia-smi 22.9 GB -> 0.9 GB).
- Consequence: other processes cannot use memory in your cache. If you keep a Jupyter kernel
  open after a big run, it keeps the memory "used" for everyone.
- Fragmentation: sometimes OOM happens with lots of reserved-but-free memory in small pieces.
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` helps.
- Useful: `torch.cuda.max_memory_allocated()` (peak), `torch.cuda.reset_peak_memory_stats()`,
  `torch.cuda.memory_summary()`.

## 7. Mixed precision: fp32, tf32, bf16, fp16
```
              sign  exponent  mantissa   range        precision    bytes
fp32           1       8        23       ~1e38        ~7 digits      4
tf32           1       8        10       ~1e38        ~3 digits     (4, compute format only)
bf16           1       8         7       ~1e38        ~2-3 digits    2
fp16           1       5        10       ~65504       ~3 digits      2
```
- The exponent sets the range (how big/small a number can be). The mantissa sets the
  precision (how many digits).
- **bf16** (brain float) has the same range as fp32, with less precision. Training rarely needs
  more than 2-3 digits per operation, so it works well. Because the range is the same, gradients
  don't underflow -> no GradScaler needed. Needs Ampere (RTX 30xx/A100) or newer.
- **fp16** has more precision but a small range: small gradients underflow to 0. It needs
  loss scaling (`torch.amp.GradScaler`: multiply the loss by e.g. 65536 before backward,
  divide the gradients afterwards). Use it only on older GPUs (V100, T4, RTX 20xx).
- **tf32** is not a storage type: tensor cores read fp32 inputs, multiply with a 10-bit mantissa,
  and accumulate in fp32. You get ~2x faster "fp32" matmuls with almost no code change:
  `torch.backends.cuda.matmul.fp32_precision = "tf32"` (older API:
  `torch.set_float32_matmul_precision("high")`). It is off by default for matmuls in PyTorch.
- **autocast** (`with torch.autocast("cuda", dtype=torch.bfloat16):`) runs matmuls and convolutions
  in bf16, while numerically sensitive operations (softmax, losses, reductions, norms) stay in fp32.
  The weights, the gradients and the optimizer state stay fp32 ("master weights"). So bf16
  saves activation memory and compute time, not weight memory.
- Measured: matmul 3x faster; ResNet-9 training 1.7x faster (not everything is a matmul);
  ResNet-50 activations about half (batch 256: 21.0 -> 11.0 GB); same accuracy (90.3% vs 90.1%).

## 8. Gradient accumulation
Simulate a big batch with several small ones: gradients add up in `.grad` until you zero them.
```python
accum = 4                                    # effective batch = 4 x batch_size
for i, (x, y) in enumerate(loader):
    loss = loss_fn(model(x), y) / accum      # divide, so the sum = the average over the big batch
    loss.backward()                          # gradients are added to .grad
    if (i + 1) % accum == 0:
        optimizer.step()
        optimizer.zero_grad()
```
- Memory = one small batch's activations. Time = the same number of images, but in smaller,
  slightly less efficient pieces, and with fewer optimizer steps.
- Measured: effective batch 512 as 8 x 64 in 5.6 GB (vs out of memory for a real batch of 512).
- Not identical to a big batch if the model has BatchNorm: BN statistics are computed per
  small batch.
- With DDP, use `with model.no_sync():` for the non-final micro-batches, so the gradients are only
  all-reduced once per optimizer step.

## 9. Data parallelism vs model parallelism vs FSDP

**Data parallelism (DDP)**: every GPU has the full model, each GPU gets different data.
```
           batch 1024
        /              \
   512 images        512 images
  +-----------+     +-----------+
  | GPU 0     |     | GPU 1     |
  | full model|     | full model|
  +-----+-----+     +-----+-----+
        |   all-reduce    |
        +---(average )----+       after backward: identical gradients -> identical models
            gradients
```
Speeds up training. Does not make room for a bigger model (each GPU still holds everything).

**Model parallelism (naive, as in 05)**: the model is split, the data passes through the GPUs in turn.
```
  input -> [ GPU 0: layers 1-14 ] --activations--> [ GPU 1: layers 15-28 ] -> loss
           <------------------- gradients flow back -------------------
  time ->  GPU 0: ####........####        (# = busy, . = idle)
           GPU 1: ....########....
```
Makes a too-big model fit, but only one GPU works at a time.

**Pipeline parallelism**: model parallelism + split the batch into micro-batches, so the GPUs
work at the same time (GPipe, PyTorch `torch.distributed.pipelining`).
```
  GPU 0: [m1][m2][m3][m4]         [b4][b3][b2][b1]
  GPU 1:     [m1][m2][m3][m4][b4][b3][b2][b1]        (m = forward of micro-batch, b = backward)
```
Some idle time remains (the "bubble") at the start and end.

**FSDP / DeepSpeed ZeRO (sharded data parallelism)**: data parallel, but each GPU stores only a
**slice (shard)** of the weights, gradients and optimizer state. Just before a layer is needed,
its full weights are gathered from all GPUs, used, and then freed again.
```
  GPU 0: weights/grads/Adam for 1/2 of every layer  +  data batch A
  GPU 1: weights/grads/Adam for 1/2 of every layer  +  data batch B
  forward of layer k:  all-gather layer k's full weights -> compute -> free them
  backward:            reduce-scatter: each GPU keeps only the gradient slice it owns
```
Memory per GPU ~ (16 bytes x P) / N + activations, and all GPUs work all the time. It costs more
communication. This is how large language models are trained (with tensor parallelism on top).
PyTorch: `torch.distributed.fsdp.fully_shard` (FSDP2). DeepSpeed: ZeRO stages 1/2/3 shard optimizer
state / + gradients / + weights.

## 10. What DDP does under the hood
1. `torchrun` starts one process per GPU. Separate processes, so there's no Python GIL
   contention (that is DataParallel's problem).
2. `init_process_group("nccl")`: the processes connect. NCCL (NVIDIA Collective Communications
   Library) implements the collective operations (all-reduce, broadcast, all-gather) between GPUs,
   using the fastest path: NVLink > PCIe P2P > shared CPU memory (here: SHM) > network.
3. `DDP(model)`: broadcasts rank 0's weights to all ranks, so all copies start identical. It
   registers a hook on every parameter's gradient.
4. Forward: runs locally, no communication (except BatchNorm buffers, which are broadcast from rank 0).
5. Backward: gradients are grouped into buckets (~25 MB). As soon as all gradients of a
   bucket are ready, an all-reduce (average over GPUs) starts in the background, while
   backward continues with earlier layers. Communication overlaps with computation.
6. After backward, every GPU has the same averaged gradients. Every GPU runs the same
   `optimizer.step()` -> the same new weights. Weights are never sent again.
7. **All-reduce** (ring algorithm): every GPU sends and receives about 2 x (N-1)/N x the gradient
   size. For ResNet-9, that's 26 MB per step, whatever the batch size.

## 11. rank, local_rank, world_size
```
  2 machines x 4 GPUs = world_size 8
  machine 0: GPU0 GPU1 GPU2 GPU3      machine 1: GPU0 GPU1 GPU2 GPU3
  rank:       0    1    2    3                    4    5    6    7
  local_rank: 0    1    2    3                    0    1    2    3
```
- **world_size**: total number of processes (= GPUs) in the job.
- **rank**: global id of the process, 0..world_size-1. Rank 0 is by convention the "main"
  process: it prints, logs and saves checkpoints.
- **local_rank**: id on this machine -> which GPU to use: `torch.cuda.set_device(local_rank)`.
- On one machine (our case), rank == local_rank.

## 12. Global batch size and the learning-rate scaling rule
- With DDP, global batch = per-GPU batch x world_size (x accumulation steps). With
  `--batch-size 512` on 2 GPUs, every optimizer step sees 1024 images -> half as many steps per epoch.
- Same number of epochs, fewer steps -> often lower accuracy (measured: 85-89% vs 90%).
- **Linear scaling rule** (Goyal et al. 2017, "ImageNet in 1 hour"): if the batch is k times
  bigger, multiply the learning rate by k, with a warm-up at the start. Works well for SGD in a
  range of batch sizes. For Adam, sqrt(k) is often used.
- Here it did *not* help (lr 0.2: 86.5%): 0.2 is already unstable for this model and schedule.
  Rules of thumb are starting points: re-tune when the global batch changes.
- The simplest fair comparison: keep the global batch constant (256 per GPU x 2 = 512) -> same
  optimization as one GPU, same accuracy (90.5-90.6%), still 1.7x faster.

## 13. Why 2 GPUs are not exactly 2x faster
Measured on this machine: 1.73x (fp32), 1.58x (bf16) for training throughput; 1.54x wall time.
1. **Communication**: the all-reduce of 26 MB per step. No NVLink, no P2P, PCIe 4.0 x8 -> NCCL goes
   GPU -> CPU memory -> GPU, ~3 ms per 35 ms step, not fully hidden behind backward.
   Synthetic ceiling: 1.84x (fp32), 1.74x (bf16).
2. **Faster compute = relatively more communication**: bf16 halves the compute, but the
   communication stays the same (gradients are fp32) -> worse scaling. Bigger per-GPU batches help.
3. **Amdahl's law**: parts that don't run in parallel. Here: evaluation on rank 0 (0.37 s/epoch),
   startup, DataLoader worker restarts (each epoch is only 2.1 s now). If 10% of the time is
   serial, even infinitely many GPUs give at most 10x.
4. **Input pipeline**: 2 processes x 8 workers share the CPU cores. Here it is not a bottleneck
   (58,000 images/s possible), but with heavier augmentation it often is.
5. **The slowest GPU sets the pace**: every step waits for all GPUs (stragglers, thermal throttling,
   another user's job on one of the GPUs!).
With NVLink (datacenter GPUs) and bigger models, scaling is typically 90-95% per GPU.
