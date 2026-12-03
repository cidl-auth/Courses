# Commands for working on a GPU server

The commands used with the scripts in this folder, plus the ones you need for real work on a GPU
server, each explained with its flags. All examples assume you are in `gpu_example/` with the
virtual environment active:
```bash
cd gpu_example                            # cd = change directory
source .venv/bin/activate                 # now "python", "torchrun", "tensorboard" are the project's versions
```
`source .venv/bin/activate` changes the `PATH` of this terminal, so `python` means
`.venv/bin/python` (the Python that has PyTorch with CUDA). Your prompt shows `(.venv)`.
Undo it with `deactivate`. You need to do this in every new terminal.

---

## nvidia-smi: what are the GPUs doing?

`nvidia-smi` (NVIDIA System Management Interface) comes with the driver. It needs no Python and
no root. Run it before every heavy run on a shared server.

```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 595.99.02              Driver Version: 595.99.02      CUDA Version: 13.2     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 4090        Off |   00000000:01:00.0 Off |                  Off |
|  0%   57C    P8             24W /  450W |      34MiB /  24564MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
...
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            2370      G   /usr/lib/xorg/Xorg                        9MiB |
```

**Header line**
| field | meaning |
|---|---|
| NVIDIA-SMI 595.99.02 | version of the nvidia-smi tool |
| Driver Version 595.99.02 | the NVIDIA kernel driver installed on the machine (by the admin, system-wide) |
| CUDA Version 13.2 | the newest CUDA version this driver can run. It is not "the CUDA that is installed". PyTorch ships its own CUDA runtime (here 13.0, `torch.version.cuda`), which must be <= this number |

**One block per GPU** (3 lines that match the 3 header lines)
| column | meaning | example |
|---|---|---|
| GPU | index of the GPU (in PCI bus order) | 0 |
| Name | model | NVIDIA GeForce RTX 4090 |
| Persistence-M | persistence mode: whether the driver stays loaded when no program uses the GPU. On = faster start, mostly used on servers. Set by the admin | Off |
| Bus-Id | PCI address of the card (domain:bus:device.function). Identifies the physical card, e.g. in the process list of `--query-compute-apps` | 00000000:01:00.0 |
| Disp.A | display active: is a monitor driven by this GPU? | Off |
| Volatile Uncorr. ECC | count of uncorrectable memory errors since boot. Only datacenter GPUs (A100, H100) have ECC memory. "Off"/"N/A" on GeForce cards | Off |
| Fan | fan speed in % of max (N/A on passively cooled server cards) | 0% |
| Temp | GPU temperature. 80-85 C under load is normal, ~90 C+ means it throttles (slows down) | 57C |
| Perf | performance state: P0 = maximum performance ... P8 = idle. Under CUDA load usually P2 | P8 |
| Pwr:Usage/Cap | current power draw / power limit. A busy 4090 draws 200-450 W. Good quick check "is it really working?" | 24W / 450W |
| Memory-Usage | GPU memory used / total (MiB, 1 MiB = 1,048,576 bytes). Includes everyone's processes, the CUDA context (~0.5 GB per process) and PyTorch's cache | 34MiB / 24564MiB |
| GPU-Util | % of time in the last sample period (1/6 s to 1 s) during which at least one kernel was running. It does not tell you how many of the 16,384 cores are busy: one tiny kernel running all the time shows 100%. A waiting NCCL kernel in DDP also shows as 100% | 0% |
| Compute M. | compute mode: Default = several processes may share the GPU; *Exclusive_Process* = only one process at a time (some clusters set this); *Prohibited* = no compute | Default |
| MIG M. | Multi-Instance GPU mode: on A100/H100 a GPU can be split into isolated "mini GPUs". Not supported on GeForce | N/A |

**Processes table**
| column | meaning |
|---|---|
| GPU | which GPU the process uses |
| GI ID / CI ID | GPU instance / compute instance, only relevant with MIG. N/A otherwise |
| PID | process ID. Use it with `ps` to see who runs it (see "Find your GPU processes") |
| Type | C = compute (CUDA, e.g. PyTorch), G = graphics (desktop, e.g. Xorg), C+G = both |
| Process name | the program. Python training shows as `.../python` |
| GPU Memory Usage | memory used by this process |

Note: on some servers (containers, other users) you can see that memory is used but not the
process or its name. Memory-Usage at the top is always the truth.

### Useful variants
```bash
nvidia-smi -l 1                 # -l / --loop: print again every 1 second (Ctrl+C to stop). Scrolls the screen
nvidia-smi -i 1                 # -i / --id: only GPU 1
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv
                                # --query-gpu: choose the fields; --format=csv: one line per GPU (easy to log or parse)
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1
                                # noheader: no title line; nounits: numbers only; -l 1: every second -> a simple log
nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_bus_id --format=csv
                                # only the compute processes, with their memory and which GPU (bus id)
nvidia-smi --help-query-gpu     # list all fields you can query
nvidia-smi topo -m              # topology matrix: how the GPUs (and CPUs) are connected
```

### `nvidia-smi topo -m` (topology)
```
        GPU0    GPU1    CPU Affinity    NUMA Affinity   GPU NUMA ID
GPU0     X      PHB     0-31            0               N/A
GPU1    PHB      X      0-31            0               N/A
```
The cell GPU0/GPU1 says how data travels between the two GPUs, from best to worst:
**NV#** = # bonded NVLinks (a direct fast cable between GPUs, 100s of GB/s) > PIX (at most one
PCIe switch) > PXB (several PCIe switches) > PHB (through the PCIe host bridge, i.e. the
CPU) > NODE (between host bridges of one CPU socket) > SYS (across CPU sockets).
Here it is PHB: no NVLink, so data between the GPUs goes through the CPU. In addition, GeForce
cards don't allow direct GPU-to-GPU (P2P) copies, so NCCL copies via CPU memory (see MULTI_GPU.md).
*CPU Affinity* = which CPU cores are "close" to the GPU (all 32 here; there is one CPU socket).
*NUMA Affinity* = which memory node is close (only one here).

---

## watch: repeat a command every N seconds
```bash
watch -n 0.5 nvidia-smi         # -n 0.5: rerun every 0.5 s, full screen, no scrolling. Ctrl+C to quit
watch -n 1 -d nvidia-smi        # -d: highlight what changed since the last refresh
```
Best used in a second terminal while a script runs in the first.

## nvitop / gpustat: nicer GPU monitors
```bash
nvitop                          # interactive, colored, with per-process user, CPU and memory (q to quit)
nvitop --once                   # print once and exit (like nvidia-smi)
```
`nvitop` is installed in the project's venv (`pip install nvitop`). It shows the user name of
every GPU process, which is handy on a shared server.
`gpustat` is a one-line-per-GPU alternative (`pip install gpustat`, then `gpustat -i 1` refreshes
every second). It is not installed here.

---

## CUDA_VISIBLE_DEVICES: choose which GPUs a program can see
```bash
CUDA_VISIBLE_DEVICES=1 python 03_train.py          # only GPU 1 is visible
CUDA_VISIBLE_DEVICES=0,1 python ...                 # both (the default if not set)
CUDA_VISIBLE_DEVICES= python ...                    # empty: no GPU at all (torch.cuda.is_available() = False)
export CUDA_VISIBLE_DEVICES=1                       # for every following command in this terminal
```
- `NAME=value command` sets an environment variable only for that one command. `export` sets
  it for the rest of the terminal session.
- The CUDA driver hides all GPUs that are not listed. Inside the program, the visible GPUs are
  renumbered from 0. With `CUDA_VISIBLE_DEVICES=1`, PyTorch calls the physical GPU 1 `cuda:0`.
  `torch.cuda.device_count()` returns 1.
- This is the standard way to pick a GPU on a shared machine, and it protects the other GPUs from
  your program.
- Detail: CUDA numbers GPUs "fastest first" by default, while nvidia-smi uses PCI bus order. With
  different GPU models in one machine, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so the numbers match
  nvidia-smi. Here both GPUs are identical, so it doesn't matter.

---

## torchrun: start a multi-GPU (DDP) training
```bash
torchrun --standalone --nproc_per_node=2 04_train_ddp.py --amp
```
| flag | meaning |
|---|---|
| `--standalone` | single machine: torchrun sets up the "rendezvous" (how the processes find each other) on a free local port by itself |
| `--nproc_per_node=2` | how many processes to start on this machine. One per GPU, so usually = number of GPUs |
| `--nnodes=2 --node_rank=0 --master_addr=10.0.0.1 --master_port=29500` | multi-machine training (not used here): number of machines, the id of this machine, and the address/port of machine 0. Run the same command on every machine with its own `--node_rank` |
| everything after the script name | passed to your script (`--amp`, `--batch-size 256`, ...) |

torchrun starts N copies of the script and gives each one environment variables:
`RANK` (global process id, 0..N-1), `LOCAL_RANK` (id on this machine = which GPU to use),
`WORLD_SIZE` (total number of processes), `LOCAL_WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`.
If one process crashes, torchrun stops the others. Ctrl+C stops all of them.
`python -m torch.distributed.run ...` is the same as `torchrun ...`.
The 4-line warning `Setting OMP_NUM_THREADS environment variable for each process to be 1` is
normal. To choose the value yourself: `OMP_NUM_THREADS=4 torchrun ...`.
Debugging communication: `NCCL_DEBUG=INFO torchrun ...` prints how NCCL connects the GPUs.
If it hangs at the first all-reduce on GeForce cards: `NCCL_P2P_DISABLE=1 torchrun ...`
(not needed on this machine).

---

## TensorBoard and SSH port forwarding
```bash
tensorboard --logdir runs --port 6106
```
| flag | meaning |
|---|---|
| `--logdir runs` | folder with the logs. Every sub-folder (`runs/1gpu-fp32`, ...) is one "run" in the UI |
| `--port 6106` | the port of the web server. The default is 6006, which on a shared server is often taken by someone else. Any free port works; check with `ss -ltn \| grep 6106` (no output = free) |
| `--bind_all` | listen on all network interfaces instead of only localhost. Don't on a shared server: everyone on the network could see it. Use a tunnel instead |
| `--reload_interval 5` | how often (s) to check for new data (default 5) |

TensorBoard keeps running until Ctrl+C. It reloads new logs by itself, so you can leave it running
while you train.

**From the laptop: SSH tunnel** (run on the laptop, not on the server):
```bash
ssh -N -L 6106:localhost:6106 <user>@<server-address>
```
| flag | meaning |
|---|---|
| `-L 6106:localhost:6106` | local port forwarding: `laptop_port:destination_host:destination_port`. Connections to port 6106 on the laptop are sent through SSH and opened to `localhost:6106` as seen from the server, i.e. TensorBoard |
| `-N` | no remote command / no shell, only the tunnel. The terminal seems to "hang"; that is normal. Ctrl+C closes the tunnel |
| `-f` | (optional) go to the background after logging in |

Then open http://localhost:6106 on the laptop. A permanent version goes in the laptop's
`~/.ssh/config`:
```
Host gpuserver
    HostName <server-address>
    User <user>
    LocalForward 6106 localhost:6106
```
**PyCharm** (remote development): it usually detects `http://localhost:6106/` printed in its
terminal and offers to forward the port, or you add 6106 in the forwarded-ports panel of the
remote-development client.

---

## Keep a run alive after you disconnect: tmux / nohup
If the SSH connection drops (laptop sleeps, Wi-Fi), every program started in that terminal is
killed. Two solutions:

**tmux** (terminal multiplexer: terminals that live on the server):
```bash
tmux new -s train           # new session called "train"; run your training inside it
# Ctrl+b, then d            # detach: the session keeps running, you can log out
tmux ls                     # list your sessions
tmux attach -t train        # reattach later (also from another computer)
tmux kill-session -t train  # end it
# inside tmux: Ctrl+b c = new window, Ctrl+b n = next window, Ctrl+b % = split vertically
```
**nohup** (no hang-up: ignore the logout signal):
```bash
nohup python 03_train.py --amp > train.log 2>&1 &
tail -f train.log           # follow the output; Ctrl+C stops tail, not the training
```
- `nohup` keeps the process running after logout.
- `> train.log` sends the normal output to a file. `2>&1` sends errors (stream 2) to the same place
  as the output (stream 1).
- `&` runs it in the background, so you get the prompt back.
- `tail -f` (follow) keeps printing new lines as they appear.

Use tmux for interactive work, and nohup for "start and forget".

---

## Find and stop YOUR GPU processes (never other people's)
```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv   # which PIDs use the GPUs
ps -o user,pid,etime,cmd -p 12345                 # who owns PID 12345, how long it has run (etime), the command
pgrep -u $USER -af python                         # all MY python processes, with full command lines
kill 12345                                        # ask process 12345 to stop (SIGTERM; it can clean up)
kill -9 12345                                     # force-kill if it doesn't stop after a few seconds (SIGKILL)
pkill -u $USER -f 03_train.py                     # kill all MY processes whose command line contains "03_train.py"
```
- You can only kill your own processes without `sudo`. Never use sudo to kill someone else's job.
  Write to them instead (`ps` shows the user name).
- A crashed training can leave DataLoader worker processes or a forgotten Jupyter kernel still
  holding GPU memory. They show up in `pgrep -u $USER -af python`.
- `-u $USER` = only my processes. `-a` = show the command line. `-f` = match against the full
  command line.

---

## htop: CPU and RAM
```bash
htop                        # interactive process viewer: CPU bar per core, RAM, swap, processes
```
Keys: F4 or `\` = filter (type `python`), u = choose a user (yourself), t or F5 =
tree view (shows the DataLoader workers under the main process), F6 = sort (e.g. by CPU%),
**q** = quit. If all cores are at 100% and the GPU is not, the input pipeline is the bottleneck.

---

## Disk space: df / du
```bash
df -h                       # disk free for every file system; -h = human readable (G, T)
df -h .                     # only the disk the current folder is on
du -sh data runs .venv      # disk usage per folder; -s = one total per folder, -h = human readable
du -sh ~/.cache/*           # caches: pip, torch hub, Hugging Face models can get very large
```
Shared servers often run low on disk space. Check before downloading datasets or saving many
checkpoints. For these examples: `data/` = 340 MB (CIFAR-10 archive + unpacked), `.venv/` ~ 5 GB
(mostly the CUDA libraries that come with PyTorch).
