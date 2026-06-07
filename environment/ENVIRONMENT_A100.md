# ENVIRONMENT

Software/hardware environment under which the A100 reproduction artifacts were produced.

## Host

| Item | Value |
|------|-------|
| Hostname | `daintlabH` |
| OS | Linux (Ubuntu 20.04 base, kernel 5.15) |
| Shell | bash |
| Package manager | `uv` (single-binary Python package manager) |

## GPU

| Item | Value |
|------|-------|
| Model | NVIDIA A100-SXM4-80GB (×8 on host) |
| Compute capability | SM80 |
| Memory per GPU | 80 GB HBM |
| GPU used for measurements | physical GPU 7 (clean), via `CUDA_VISIBLE_DEVICES=7` |
| GPU clock locking | not available (no host permission) |

Output of `nvidia-smi -L`:
```
GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-99216f8a-…)
GPU 1: NVIDIA A100-SXM4-80GB (UUID: GPU-15ed7973-…)
GPU 2: NVIDIA A100-SXM4-80GB (UUID: GPU-a64ae5ed-…)
GPU 3: NVIDIA A100-SXM4-80GB (UUID: GPU-b2ba5492-…)
GPU 4: NVIDIA A100-SXM4-80GB (UUID: GPU-ce9a2b66-…)
GPU 5: NVIDIA A100-SXM4-80GB (UUID: GPU-f1028823-…)
GPU 6: NVIDIA A100-SXM4-80GB (UUID: GPU-219efbb6-…)
GPU 7: NVIDIA A100-SXM4-80GB (UUID: GPU-1d98a5e9-…)
```

## Driver / CUDA

| Item | Value |
|------|-------|
| NVIDIA driver | 575.57.08 |
| CUDA runtime (reported by `nvidia-smi`) | 12.9 |
| CUDA toolkit used for build | 12.4 (user-space at `~/cuda-12.4/`, V12.4.131) |
| nvcc | `Cuda compilation tools, release 12.4, V12.4.131` (built 2024-03-28) |
| gcc | `gcc (Ubuntu 9.4.0-1ubuntu1~20.04.2) 9.4.0` |

## Python (main FA2 venv)

| Item | Value |
|------|-------|
| Python | 3.11.15 |
| PyTorch | 2.1.2+cu121 |
| PyTorch CUDA | 12.1 |
| cuDNN | 8902 |
| Triton | 2.1.0 |
| xFormers | 0.0.23 (installed `--no-deps` to keep PyTorch 2.1.2 pinned) |
| FlashAttention-2 | 2.0.0.post1 (built from source, paper release v2.0.0) |
| numpy | < 2 (forced 1.x for PyTorch 2.1.2 ABI) |
| setuptools | < 70 |

## Python (separate FA1 venv)

A separate environment was used because FA1 and FA2 share the `flash_attn` package namespace.

| Item | Value |
|------|-------|
| venv location | `~/flash-attention-fa1/.venv` |
| Python | 3.11.15 |
| PyTorch | 2.1.2+cu121 |
| FlashAttention-1 | 1.0.9 (built from source) |

## Build environment variables (FA2 v2.0.0 SM80)

The FA2 build silently includes Blackwell (compute_120) in newer master branches, which fails on a CUDA 12.4 toolchain. To pin to A100 (SM80) and avoid `nvcc fatal: Unsupported gpu architecture 'compute_120'`, the following env was used:

```bash
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export FLASH_ATTN_CUDA_ARCHS="80"
export TORCH_CUDA_ARCH_LIST="8.0"
```

For FA1 v1.0.9 the same `TORCH_CUDA_ARCH_LIST="8.0"` (A100) or `"8.6"` (A6000) was used depending on the target.

## Reproducibility caveats

The following could **not** be matched 1:1 to the paper because the paper does not pin them:

| Item | Reason |
|------|--------|
| Exact PyTorch / Triton version | Paper text does not pin a version; we used PyTorch 2.1.2 + Triton 2.1.0 (era-appropriate compatible set). |
| GPU clock locking | Server did not allow host-level clock locking. |
| Timing protocol (outer runs, warmup, aggregation) | Paper §4.1 does not specify. We verified from code that inner repeats = 30 (`Timer.timeit(30).mean`). Main reproduction used 1 outer run; the repeated-runs check used 3 outer runs. |

## Pre-run / post-run nvidia-smi snapshots

Each result subfolder (`results/repeated_runs/`, `results/dtype_bf16_check/`, `results/fa1_extension/`) contains an `env_info.txt` with the actual `nvidia-smi` output at the time of measurement, including driver version, GPU 7 idle state confirmation, and memory occupancy on other GPUs (used to verify there was no contention on GPU 7).
