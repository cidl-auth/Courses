# Using two GPUs

Two ways to use a second GPU: run two experiments at once (level 1), or make one experiment
faster with DistributedDataParallel (level 2). The numbers were measured on 2x RTX 4090.

---

## Level 1: two independent experiments, one per GPU (no new code)

The most common and most useful way to use 2 GPUs: run two different experiments at the
same time, e.g. two learning rates. No communication is needed and the speed-up is a perfect 2x.

Two terminals:
```bash
# terminal 1
CUDA_VISIBLE_DEVICES=0 python 03_train.py --lr 0.05 --run-name lr0.05
# terminal 2
CUDA_VISIBLE_DEVICES=1 python 03_train.py --lr 0.2 --run-name lr0.2
```
Or in one terminal, in the background, with the output written to log files:
```bash
CUDA_VISIBLE_DEVICES=0 python 03_train.py --lr 0.05 --run-name lr0.05 > lr0.05.log &
CUDA_VISIBLE_DEVICES=1 python 03_train.py --lr 0.2  --run-name lr0.2  > lr0.2.log &
```
Then `tensorboard --logdir runs --port 6106`. Tick only `lr0.05` and `lr0.2` in the run
selector and compare test/accuracy. The HParams tab shows them as two rows.

**What to notice**
- `nvidia-smi` shows one python process on each GPU (bus 01:00.0 and 02:00.0), both at 100%.
- Both runs print `device cuda:0`, even the one running on physical GPU 1.
  `CUDA_VISIBLE_DEVICES=1` hides all other GPUs from the process. Inside the process, the GPUs
  that are left are renumbered from 0. The scripts have no `--gpu` flag: they always use `cuda:0`,
  which is whichever GPU we made visible. `CUDA_VISIBLE_DEVICES` is the standard way to choose a GPU
  on a shared server, and it also protects other people's GPUs from your mistakes.
  (`python 00_check_gpu.py` with `CUDA_VISIBLE_DEVICES=1` shows it: 1 GPU, called id 0.)
- Each run is exactly as fast as when it runs alone (13,800 images/s). The two runs only share
  the CPU (2 x 8 DataLoader workers on 32 threads, no problem).
- LR 0.2 vs 0.05: LR 0.2 always starts badly (loss ~4 in epoch 1, visible in train/loss). After
  5 epochs it is far behind: 53% vs 76%. After 15 epochs it partly catches up and
  the final gap varies from run to run (86.7% / 89.6% vs 90.0-90.1%), because there is no fixed seed.

---

## Level 2: DistributedDataParallel (`04_train_ddp.py`)

One experiment, made faster with 2 GPUs.

```bash
torchrun --standalone --nproc_per_node=2 04_train_ddp.py
torchrun --standalone --nproc_per_node=1 04_train_ddp.py   # same code, 1 GPU
```

### How DDP works
1. `torchrun` starts N copies of the same script (one process per GPU). It gives each one
   the environment variables `RANK`, `LOCAL_RANK` and `WORLD_SIZE` (plus `MASTER_ADDR`/`MASTER_PORT`).
2. Every process builds the same model. DDP copies rank 0's weights to all the others at the
   start, so they are identical.
3. `DistributedSampler` gives each process a different 1/N of the training set every epoch.
4. Each process does forward + backward on its own batch. During `backward()`, DDP
   all-reduces (averages) the gradients between the GPUs, in buckets, while backward is
   still running.
5. All processes then do the same `optimizer.step()` with the same averaged gradients, so the
   models stay identical without ever sending weights.

### The changes from 03 to 04 (`diff 03_train.py 04_train_ddp.py`, or Compare Files in your IDE)
Every changed line has a `# DDP:` comment. In order:
| change | why |
|---|---|
| `import os, torch.distributed, DDP, DistributedSampler` | |
| `local_rank = int(os.environ["LOCAL_RANK"])`, `cuda:{local_rank}` | torchrun says which GPU is mine (03 always uses `cuda:0`) |
| `torch.cuda.set_device(device)` | so that "cuda" and NCCL use MY GPU, not all on GPU 0 |
| `dist.init_process_group("nccl", device_id=device)` | join the group. NCCL = NVIDIA's GPU communication library (gloo for CPU) |
| `rank, world_size = ...` | rank 0 is the "main" process that prints and logs |
| `--batch-size` help text, startup line `batch 512 per GPU x 2 = 1024` | the batch size is per GPU |
| `if rank == 0: get_cifar10()` + `dist.barrier()` | only one process downloads. The others wait at the barrier |
| `DistributedSampler(train_set)`, `sampler=` instead of `shuffle=True` | each GPU sees different data. The sampler does the shuffling |
| `model = DDP(model)` | this is what averages the gradients |
| `writer = ... if rank == 0`, `if rank == 0: print` | otherwise every line appears twice and two processes write the same log files |
| `train_sampler.set_epoch(epoch)` | easy to forget: without it every epoch has the same order |
| `images_per_s = n_images * world_size / ...` | throughput of all GPUs, comparable with 03 |
| `dist.all_reduce(loss_sum, op=dist.ReduceOp.AVG)` | average a metric over all processes (each only saw its half of the data). Every rank must call it, or it hangs |
| `if rank != 0: continue` | only rank 0 evaluates (the test set is small) |
| `evaluate(model.module, ...)` | the plain model inside the DDP wrapper. Calling the DDP model on one rank only could hang |
| final summary / hparams: `world_size`, global batch | the HParams tab shows the global batch (1024), which is what matters for accuracy |
| `dist.destroy_process_group()` | clean shutdown |

The diff is 53 lines in 04 vs 28 in 03, including the docstring. The DDP runs get the same default
run name format as 03 (`cuda-fp32-bs512-<time>`), so give them a `--run-name` for TensorBoard.

`--batch-size` is per GPU. With 2 GPUs and `--batch-size 512` the global batch is 1024, which
the startup line prints.

### What to notice
- **Same code for 1 GPU**: `--nproc_per_node=1` gives the same speed and accuracy as `03_train.py`.
  So you can write all your training scripts like this from the start.
- **The speed-up is not 2x** (1.73x for fp32 training, 1.54x wall time), and that is normal:
  - The gradients (6.6 M params x 4 bytes = 26 MB per step) must travel between the GPUs.
    The RTX 4090 has no NVLink and no GPU-to-GPU (P2P) PCIe, so NCCL goes through CPU memory
    (`SHM`). That costs ~3 ms per 35 ms step and is not fully hidden behind backward.
    Measured with random data: the ceiling is 1.84x (fp32) and 1.74x (bf16).
  - bf16 scales worse (1.58x): the compute gets 1.7x faster, but the communication stays the same.
    The gradients are fp32 in both cases.
  - Amdahl's law: evaluation (rank 0 only, 0.37 s/epoch), startup and the DataLoader restart
    each epoch do not get faster with more GPUs.
- **The accuracy drops to 85.8%** with `--batch-size 512` on 2 GPUs. The global batch is 1024,
  so there are half as many optimizer steps in 15 epochs. More GPUs change the optimization!
  - Doubling the LR (the "linear scaling rule") did not help here: 86.5% with `--lr 0.2`.
  - Keeping the global batch the same (`--batch-size 256` per GPU = 512 total) gives the same
    result as 03 (90.6%) and is still 1.69x faster. This is the fair comparison.
- `nvidia-smi` during DDP shows GPU 1 at "100%" even while GPU 0 evaluates alone. NCCL's
  waiting kernel counts as utilization, so 100% does not always mean useful work.

### What was (not) needed on this machine
- **No NCCL hang, no `NCCL_P2P_DISABLE=1` needed** (driver 595.99, NCCL 2.29.7). NCCL detects
  that P2P is not available and uses shared memory by itself: `NCCL_DEBUG=INFO` prints
  `Channel 00 : 0[0] -> 1[1] via SHM/direct/direct`. If a hang ever appears at the first
  all-reduce (older drivers wrongly reported P2P support on 4090s), run
  `NCCL_P2P_DISABLE=1 torchrun ...`.
- torchrun prints a 4-line warning `Setting OMP_NUM_THREADS ... to be 1` at startup. It is harmless
  here: it only limits CPU threads in the main process, and the GPU does the work. To silence it:
  `OMP_NUM_THREADS=4 torchrun ...`.
- Without `device_id=` in `init_process_group`, PyTorch 2.12 prints two "guessing device ID"
  warnings at the first barrier. Hence `device_id=device`.
- `--standalone` picks a free port for the processes to find each other. Good on a shared
  server: two people's torchrun jobs don't collide.
- Ctrl+C on torchrun stops all its processes. If a run crashed, check `nvidia-smi` for leftover
  python processes of your own before starting the next one.

### Possible small speed-up not used (to keep the code simple)
`persistent_workers=True` in the train DataLoader avoids restarting the 8 workers every epoch:
+7% for 2-GPU DDP (25,800 vs 24,000 images/s), +3% for 03. But in torch 2.12, combined with
`pin_memory=True`, it makes the process hang for 5 s per worker at exit, unless you
`del train_loader` at the end of the script. Left out to keep the script simple.
