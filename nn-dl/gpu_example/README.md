# Running deep-learning experiments on GPUs

Small PyTorch scripts that show how to work on a GPU server: checking that PyTorch sees the GPU,
timing GPU code correctly, understanding GPU memory, a standard training script with bfloat16 and
TensorBoard, and training on two GPUs. Each script takes under 2 minutes with the default flags.

## Requirements
- Linux with an NVIDIA GPU and driver (`nvidia-smi` should work). Python 3.10 or newer.
- `04_train_ddp.py` and `05_model_parallel.py` need 2 GPUs to show anything interesting.
  Everything else runs on one.
- The scripts were written and timed on 2x RTX 4090 (24 GB each). Smaller GPUs work, but they
  are slower and `02`/`05` run out of memory sooner. That is part of the point.

## Setup
From this folder:
```bash
python3 -m venv .venv
source .venv/bin/activate          # do this in every new terminal
pip install -r requirements.txt
python 00_check_gpu.py             # should list your GPU(s) and end with "OK"
```
`requirements.txt` installs the PyTorch build for CUDA 13.0, which needs a recent NVIDIA driver.
If `00_check_gpu.py` says CUDA is not available, edit the `cu130` lines as described at the top of
the file. CIFAR-10 (~170 MB) is downloaded to `data/` the first time you run `03` or `04`.

## The scripts
Run them in order. Each one starts with a docstring that explains what it shows and how to run it.

| script | what it shows | command |
|---|---|---|
| `00_check_gpu.py` | can PyTorch see the GPUs? | `python 00_check_gpu.py` |
| `01_cpu_vs_gpu.py` | matrix multiply on CPU vs GPU, why you need `torch.cuda.synchronize()` to time GPU code, bf16 tensor cores | `python 01_cpu_vs_gpu.py`<br>`python 01_cpu_vs_gpu.py --no-sync`<br>`python 01_cpu_vs_gpu.py --dtype bfloat16` |
| `02_gpu_memory.py` | what fills GPU memory during training; increasing the batch until out of memory | `python 02_gpu_memory.py` |
| `03_train.py` | a standard training script: DataLoader, bf16 autocast, TensorBoard. The same script on the CPU for comparison | `python 03_train.py`<br>`python 03_train.py --amp`<br>`python 03_train.py --device cpu --max-steps 30` |
| `04_train_ddp.py` | the same training on several GPUs with DistributedDataParallel. Every change from `03` is marked `# DDP:` | `torchrun --standalone --nproc_per_node=2 04_train_ddp.py` |
| `05_model_parallel.py` | a model that does not fit on one GPU, split over two | `python 05_model_parallel.py --gpus 1`<br>`python 05_model_parallel.py --gpus 2` |

`common.py` holds the dataset, model and evaluation code shared by `03` and `04`.

## What to expect
Measured on 2x RTX 4090 (ResNet-9 on CIFAR-10, 15 epochs, batch 512):

| run | images/s | time | test accuracy |
|---|---:|---:|---:|
| `03_train.py --device cpu` (i9-14900K) | 295 | ~42 min (estimated) | - |
| `03_train.py` (1 GPU, float32) | 13,880 | 63 s | 90.1% |
| `03_train.py --amp` (1 GPU, bfloat16) | 23,250 | 42 s | 90.3% |
| `04_train_ddp.py` on 2 GPUs (batch 512 per GPU) | 24,000 | 41 s | 85.8% |
| `04_train_ddp.py` on 2 GPUs, `--batch-size 256` | 23,500 | 41 s | 90.6% |

Two GPUs are 1.7x faster, not 2x. With 512 images per GPU the effective batch doubles and the
accuracy drops. Both effects are explained in `docs/MULTI_GPU.md`. Your numbers will differ on
other hardware, and accuracy varies by about 1% between runs (no fixed seed).

## TensorBoard
`03` and `04` log to `runs/<run-name>/`. Start TensorBoard on the server:
```bash
tensorboard --logdir runs --port 6106
```
Then open it from your laptop through an SSH tunnel: run
`ssh -N -L 6106:localhost:6106 <user>@<server>` on the laptop and open http://localhost:6106.
Use any free port; 6006 is the default but is often taken on a shared server.

What to look at:
- **Scalars:** `train/loss`, `train/lr` (the one-cycle schedule), `test/accuracy`, and
  `perf/images_per_s`, which lets you compare the CPU, fp32 and bf16 runs.
- **Images:** a grid of training images after augmentation (random shifts and flips).
- **HParams:** one row per finished run, with learning rate, batch size and precision next to
  the final accuracy and speed.

Give runs a name to find them again, e.g. `python 03_train.py --amp --run-name bf16`.

## Using a shared GPU server
- Run `nvidia-smi` before you start anything heavy, and use a GPU nobody else is using:
  `CUDA_VISIBLE_DEVICES=1 python 03_train.py`.
- Only stop your own processes. Use `tmux` or `nohup` for runs that should survive a disconnect.
- Close notebooks and scripts you no longer need. PyTorch keeps freed GPU memory cached, so an
  idle Python process can still block memory that others need.

## Further reading
| file | contents |
|---|---|
| `docs/COMMANDS.md` | every command used here, explained flag by flag: `nvidia-smi`, `CUDA_VISIBLE_DEVICES`, `torchrun`, TensorBoard and SSH tunnels, `tmux`, finding your own GPU processes |
| `docs/CONCEPTS.md` | CPU vs GPU, asynchronous execution, pinned memory, what fills GPU memory, mixed precision, gradient accumulation, data/model/pipeline parallelism and FSDP |
| `docs/MULTI_GPU.md` | two experiments on two GPUs, and how DDP works, line by line |
