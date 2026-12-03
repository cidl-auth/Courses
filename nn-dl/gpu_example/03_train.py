"""03 - Train a CNN on CIFAR-10: the standard single-GPU training script.

Shows: a normal training loop on the GPU, fast data loading, bfloat16 autocast (--amp),
and TensorBoard logging. The SAME script runs on the CPU for comparison.

Run:
    python 03_train.py --device cpu --max-steps 30    # CPU: how slow is it?
    python 03_train.py                                 # GPU, float32
    python 03_train.py --amp                           # GPU, bfloat16 autocast
    tensorboard --logdir runs --port 6106              # look at the curves
"""
import argparse
import time

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from common import denormalize, evaluate, get_cifar10, make_model

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda", choices=["cuda","cpu"])
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--batch-size", type=int, default=512)
parser.add_argument("--lr", type=float, default=0.1, help="peak learning rate")
parser.add_argument("--amp", action="store_true", help="bfloat16 autocast")
parser.add_argument("--max-steps", type=int, default=0, help="stop after N steps (0 = full run)")
parser.add_argument("--run-name", default=None, help="TensorBoard folder name in runs/")
args = parser.parse_args()

device = torch.device("cuda:0" if args.device == "cuda" else "cpu")  # pick the GPU with CUDA_VISIBLE_DEVICES
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # pick the GPU with CUDA_VISIBLE_DEVICES

run_name = args.run_name or f"{args.device}-{'bf16' if args.amp else 'fp32'}-bs{args.batch_size}-{time.strftime('%H%M%S')}"
torch.backends.cudnn.benchmark = True  # let cuDNN pick the fastest conv algorithm for our sizes / this is optimal for static input sizes if the input size vary will be slower

train_set, test_set = get_cifar10()
# num_workers: load + augment batches in parallel CPU processes, so the GPU never waits
# pin_memory: page-locked CPU memory -> faster (and asynchronous) copies to the GPU
pin = device.type == "cuda"  # only useful when copying to a GPU (it slows down CPU training!)
train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                          num_workers=8, pin_memory=pin)
test_loader = DataLoader(test_set, batch_size=1024, num_workers=8, pin_memory=pin)

model = make_model().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
# One-cycle schedule: LR warms up, then decays to ~0. Needs far fewer epochs than a fixed LR.
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_loader))
writer = SummaryWriter(f"runs/{run_name}")

print(f"Training ResNet-9 on CIFAR-10 | device {device} | {'bfloat16' if args.amp else 'float32'}"
      f" | batch {args.batch_size} | {args.epochs} epochs | TensorBoard: runs/{run_name}\n")
print(f"{'epoch':>7}{'loss':>8}{'test acc':>10}{'images/s':>10}{'time':>8}")
step, run_start = 0, time.perf_counter()
for epoch in range(1, args.epochs + 1):
    epoch_start, loss_sum, n_images = time.perf_counter(), 0.0, 0
    for x, y in train_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if step == 0:
            writer.add_image("train images", torchvision.utils.make_grid(denormalize(x[:32])), 0)

        # bfloat16 autocast: matmuls/convs run in bf16 on tensor cores (no GradScaler needed)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
            loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        loss_sum += loss.detach()  # no .item() here: it would make the CPU wait for the GPU
        n_images += len(x)
        step += 1
        if step % 20 == 0:
            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)
        if step == args.max_steps:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()  # wait for the GPU before stopping the clock (see 01)
    epoch_time = time.perf_counter() - epoch_start
    images_per_s = n_images / epoch_time

    if step == args.max_steps:  # short benchmark run: estimate instead of evaluating
        minutes = len(train_set) / images_per_s / 60
        print(f"\n=> {device}: {images_per_s:.0f} images/s after {step} steps"
              f" -> one epoch ({len(train_set)} images) would take ~{minutes:.1f} min.")
        break

    test_acc = evaluate(model, test_loader, device)
    avg_loss = (loss_sum / len(train_loader)).item()
    print(f"{epoch:>3}/{args.epochs:<3}{avg_loss:>8.3f}{test_acc:>9.1f}%{images_per_s:>10.0f}{epoch_time:>7.1f}s")
    writer.add_scalar("test/accuracy", test_acc, epoch)
    writer.add_scalar("perf/images_per_s", images_per_s, epoch)
    if device.type == "cuda":
        writer.add_scalar("perf/peak_gpu_memory_GB", torch.cuda.max_memory_allocated(device) / 1024**3, epoch)

if args.max_steps == 0:  # full run: final summary + hyper-parameters for TensorBoard's HPARAMS tab
    total = time.perf_counter() - run_start
    print(f"\n=> Test accuracy {test_acc:.1f}% after {args.epochs} epochs in {total:.0f} s on {device}"
          f" ({'bfloat16' if args.amp else 'float32'}).")
    hparams = {"lr": args.lr, "batch_size": args.batch_size, "epochs": args.epochs,
               "amp": args.amp, "device": args.device}
    writer.add_hparams(hparams, {"hparam/test_accuracy": test_acc, "hparam/images_per_s": images_per_s},
                       run_name=".")
writer.close()
