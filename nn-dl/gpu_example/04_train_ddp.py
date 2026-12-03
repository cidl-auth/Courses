"""04 - The same training on several GPUs with DistributedDataParallel (DDP).

Shows: the MINIMAL changes to turn 03_train.py into multi-GPU training. Every change is
marked with "# DDP:". Compare the two files side by side (e.g. Compare Files in PyCharm/VS Code).
torchrun starts one process per GPU; each gets a different slice of every epoch's data,
and after backward() the gradients are averaged over all GPUs, so all models stay identical.

Run:
    torchrun --standalone --nproc_per_node=2 04_train_ddp.py          # 2 GPUs
    torchrun --standalone --nproc_per_node=2 04_train_ddp.py --amp    # 2 GPUs, bfloat16
    torchrun --standalone --nproc_per_node=1 04_train_ddp.py          # same code, 1 GPU
"""
import argparse
import os  # DDP: torchrun passes LOCAL_RANK etc. as environment variables
import time

import torch
import torch.distributed as dist  # DDP
import torch.nn.functional as F
import torchvision
from torch.nn.parallel import DistributedDataParallel as DDP  # DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler  # DDP
from torch.utils.tensorboard import SummaryWriter

from common import denormalize, evaluate, get_cifar10, make_model

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--batch-size", type=int, default=512, help="DDP: batch size PER GPU")
parser.add_argument("--lr", type=float, default=0.1, help="peak learning rate")
parser.add_argument("--amp", action="store_true", help="bfloat16 autocast")
parser.add_argument("--max-steps", type=int, default=0, help="stop after N steps (0 = full run)")
parser.add_argument("--run-name", default=None, help="TensorBoard folder name in runs/")
args = parser.parse_args()

local_rank = int(os.environ["LOCAL_RANK"])  # DDP: which GPU of this machine is mine (0, 1, ...)
device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else "cpu")  # DDP: my GPU
if device.type == "cuda":  # DDP: make "cuda" mean MY GPU, then join the other processes
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)  # NCCL: fast GPU-to-GPU communication
else:
    dist.init_process_group("gloo")  # gloo: the CPU version
rank, world_size = dist.get_rank(), dist.get_world_size()  # DDP: my id (0 = "main"), number of processes
run_name = args.run_name or f"{args.device}-{'bf16' if args.amp else 'fp32'}-bs{args.batch_size}-{time.strftime('%H%M%S')}"
torch.backends.cudnn.benchmark = True  # let cuDNN pick the fastest conv algorithm for our sizes

if rank == 0:
    get_cifar10()  # DDP: only rank 0 downloads (if needed) ...
dist.barrier()  # DDP: ... while the other processes wait here
train_set, test_set = get_cifar10()
# num_workers: load + augment batches in parallel CPU processes, so the GPU never waits
# pin_memory: page-locked CPU memory -> faster (and asynchronous) copies to the GPU
pin = device.type == "cuda"  # only useful when copying to a GPU (it slows down CPU training!)
train_sampler = DistributedSampler(train_set)  # DDP: each process gets a different 1/world_size of the data
train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=train_sampler,  # DDP: sampler shuffles
                          num_workers=8, pin_memory=pin)
test_loader = DataLoader(test_set, batch_size=1024, num_workers=8, pin_memory=pin)

model = DDP(make_model().to(device))  # DDP: averages the gradients over all GPUs during backward()
optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
# One-cycle schedule: LR warms up, then decays to ~0. Needs far fewer epochs than a fixed LR.
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_loader))
writer = SummaryWriter(f"runs/{run_name}") if rank == 0 else None  # DDP: only rank 0 logs

if rank == 0:  # DDP: only rank 0 prints
    print(f"Training ResNet-9 on CIFAR-10 | {world_size} x {device.type} | {'bfloat16' if args.amp else 'float32'}"
          f" | batch {args.batch_size} per GPU x {world_size} = {args.batch_size * world_size} | {args.epochs} epochs"
          f" | TensorBoard: runs/{run_name}\n")
    print(f"{'epoch':>7}{'loss':>8}{'test acc':>10}{'images/s':>10}{'time':>8}")
step, run_start = 0, time.perf_counter()
for epoch in range(1, args.epochs + 1):
    train_sampler.set_epoch(epoch)  # DDP: a new shuffle every epoch (the same on all GPUs)
    epoch_start, loss_sum, n_images = time.perf_counter(), 0.0, 0
    for x, y in train_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if step == 0 and rank == 0:  # DDP: rank 0
            writer.add_image("train images", torchvision.utils.make_grid(denormalize(x[:32])), 0)

        # bfloat16 autocast: matmuls/convs run in bf16 on tensor cores (no GradScaler needed)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
            loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # DDP: gradients are all-reduced (averaged) between the GPUs here
        optimizer.step()
        scheduler.step()

        loss_sum += loss.detach()  # no .item() here: it would make the CPU wait for the GPU
        n_images += len(x)
        step += 1
        if step % 20 == 0 and rank == 0:  # DDP: rank 0
            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)
        if step == args.max_steps:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()  # wait for the GPU before stopping the clock (see 01)
    epoch_time = time.perf_counter() - epoch_start
    images_per_s = n_images * world_size / epoch_time  # DDP: images/s of ALL GPUs together
    dist.all_reduce(loss_sum, op=dist.ReduceOp.AVG)  # DDP: average over all processes (all must call this)

    if step == args.max_steps:  # short benchmark run: estimate instead of evaluating
        minutes = len(train_set) / images_per_s / 60
        if rank == 0:  # DDP: rank 0
            print(f"\n=> {world_size} x {device.type}: {images_per_s:.0f} images/s after {step} steps"
                  f" -> one epoch ({len(train_set)} images) would take ~{minutes:.1f} min.")
        break
    if rank != 0:  # DDP: the other ranks skip evaluation and logging
        continue

    test_acc = evaluate(model.module, test_loader, device)  # DDP: model.module = the plain model inside DDP
    avg_loss = (loss_sum / len(train_loader)).item()
    print(f"{epoch:>3}/{args.epochs:<3}{avg_loss:>8.3f}{test_acc:>9.1f}%{images_per_s:>10.0f}{epoch_time:>7.1f}s")
    writer.add_scalar("test/accuracy", test_acc, epoch)
    writer.add_scalar("perf/images_per_s", images_per_s, epoch)
    if device.type == "cuda":
        writer.add_scalar("perf/peak_gpu_memory_GB", torch.cuda.max_memory_allocated(device) / 1024**3, epoch)

if args.max_steps == 0 and rank == 0:  # DDP: rank 0. Full run: summary + hyper-parameters for TensorBoard
    total = time.perf_counter() - run_start
    print(f"\n=> Test accuracy {test_acc:.1f}% after {args.epochs} epochs in {total:.0f} s on {world_size} x {device.type}"
          f" ({'bfloat16' if args.amp else 'float32'}).")  # DDP: world_size
    hparams = {"lr": args.lr, "batch_size": args.batch_size * world_size, "epochs": args.epochs,  # DDP: global batch
               "amp": args.amp, "device": f"{world_size}x{args.device}"}  # DDP
    writer.add_hparams(hparams, {"hparam/test_accuracy": test_acc, "hparam/images_per_s": images_per_s},
                       run_name=".")
if rank == 0:  # DDP: only rank 0 has a writer
    writer.close()
dist.destroy_process_group()  # DDP: leave the process group cleanly
