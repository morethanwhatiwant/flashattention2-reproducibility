# Environment

Exact environment under which the A6000 portability artifacts in this package were produced.

## Hardware

| field | value |
|---|---|
| GPU model | **NVIDIA RTX A6000** |
| VRAM | 48 GB |
| CUDA architecture | **SM86** (Ampere consumer/workstation) |
| Driver | 575.57.08 |
| GPU used for measurements | `CUDA_VISIBLE_DEVICES=7` (physical GPU 7 in an 8-GPU host); inside Python this is visible as `cuda:0` (expected) |

`nvidia-smi -i 7` (pre-sweep snapshot, FA1 Phase 4):

```
index, name, memory.used [MiB], memory.free [MiB], utilization.gpu [%], temperature.gpu, driver_version
7, NVIDIA RTX A6000, 1 MiB, 48539 MiB, 0 %, 33, 575.57.08
```

## Build target

| field | value |
|---|---|
| `TORCH_CUDA_ARCH_LIST` | **`8.6`** (single SM86 target; A100 reproduction used `8.0`) |
| `CUDA_HOME` | `/nas/home/ohsohs/cuda-12.4` |
| nvcc | `Cuda compilation tools, release 12.4, V12.4.131` |
| `MAX_JOBS` | 4 |

## Python / package versions (A6000 FA1 venv, the one used for Phase 4)

Snapshot via `uv pip list` (note: `which pip` may resolve to the system conda pip — see caveat below):

```
Package           Version
----------------- -----------
einops            0.8.2
filelock          3.29.0
flash-attn        1.0.9       (editable install: /nas/home/ohsohs/flash-attention-fa1)
fsspec            2026.4.0
jinja2            3.1.6
markupsafe        3.0.3
mpmath            1.3.0
networkx          3.6.1
ninja             1.13.0
numpy             1.26.4
packaging         26.2
psutil            7.2.2
setuptools        69.5.1
sympy             1.14.0
torch             2.1.2+cu121
triton            2.1.0
typing-extensions 4.15.0
wheel             0.47.0
```

Verified by direct `import` inside the venv:

```
torch:      2.1.2+cu121 (CUDA: 12.1)
flash_attn: 1.0.9
einops:     0.8.2
```

### Caveat: `pip list` vs `uv pip list`

`uv venv` (uv 0.11.5) does not install `pip` inside the created venv. After `source .venv/bin/activate`, `which pip` falls through to the system conda pip (`/opt/conda/bin/pip`), which reports unrelated system packages. **`uv pip list` is the only correct way to list venv packages** — values above use `uv pip list`.

## Python versions across the A6000 work

Same Python 3.11 was used for both FA2 and FA1 venvs to keep ABI consistent:

| venv | path | python | torch | flash_attn |
|---|---|---|---|---|
| A6000 FA2 (Phase 3) | `/nas/home/ohsohs/flash-attention/.venv` | 3.11.x | 2.1.2+cu121 | 2.0.0 |
| A6000 FA1 (Phase 4) | `/nas/home/ohsohs/flash-attention-fa1/.venv` | 3.11.15 | 2.1.2+cu121 | 1.0.9 |

`/opt/conda/bin/python` (system default) was `Python 3.10.14` — **deliberately NOT used**; both venvs were forced to 3.11 via `uv venv --python 3.11`.

## Package manager

- **uv 0.11.5** (`/home/ohsohs/.local/bin/uv`)
- `uv venv --python 3.11` for venv creation
- `uv pip install` for package install
- `uv pip install -e . --no-build-isolation` for FA1 SM86 build (4 min 4 s wall-clock)

## What is intentionally NOT documented here

- System-wide CUDA driver install path (managed at the system level)
- User-specific paths beyond the venv prefix
- Secrets / API tokens / hostnames beyond `daintlabI` (lab-internal hostname only)
