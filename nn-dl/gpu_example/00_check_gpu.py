"""00 - Can PyTorch see the GPU?

Shows: the torch build, CUDA version and every GPU PyTorch can use.
Always run this first on a new machine or a new environment.

Run:
    python 00_check_gpu.py
    CUDA_VISIBLE_DEVICES=1 python 00_check_gpu.py    # hide GPU 0 from this process
"""
import torch

print(f"{'torch version':<20} {torch.__version__}")
print(f"{'CUDA available':<20} {torch.cuda.is_available()}")
print(f"{'CUDA (torch build)':<20} {torch.version.cuda}")  # CUDA that torch was compiled with
print(f"{'number of GPUs':<20} {torch.cuda.device_count()}")
print()

if torch.cuda.is_available():
    print(f"{'id':<4}{'name':<28}{'memory':>10}{'compute cap.':>15}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"{i:<4}{p.name:<28}{p.total_memory / 1024**3:>7.1f} GB{p.major:>12}.{p.minor}")
    print(f"\n=> OK: PyTorch can use {torch.cuda.device_count()} GPU(s).")
else:
    print("=> NO GPU: check the driver (nvidia-smi) and that torch is a CUDA build (+cuXXX).")
