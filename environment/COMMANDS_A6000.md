# Commands used in the A6000 portability check

All commands listed here are taken verbatim from the project logs (`logs/`) and JOURNEY notes (`notes/`). Anything that could not be directly verified from logs is marked **[reconstructed from notes]**.

Working directory throughout: `/nas/home/ohsohs/flash-attention/` (A6000 FA2 workspace).

For all sweep commands below, the GPU is fixed to **physical GPU 7** via `CUDA_VISIBLE_DEVICES=7`. Inside Python the GPU is then visible as `cuda:0`.

---

## 0. Common environment setup

```bash
# Activate the FA2 venv (used for A6000 main sweep + plotting):
cd /nas/home/ohsohs/flash-attention
source .venv/bin/activate

# CUDA toolkit + libxml2:
export LD_LIBRARY_PATH=/nas/home/ohsohs/cuda-12.4/lib64:/opt/conda/lib:$LD_LIBRARY_PATH
```

For FA1-specific commands a separate venv was used — see §2 below.

---

## 1. A6000 main sweep (Phase 3) — FA2 / Triton / PyTorch / xFormers

Produced `flash2_attn_time_a6000.plk` (now at `results/backend_status/flash2_attn_time_a6000.plk`) and `fa2_a6000_sweep.log`.

### 1.1 Smoke test (single config, ~30 s)

```bash
CUDA_VISIBLE_DEVICES=7 timeout 120 python /nas/home/ohsohs/flash-attention/benchmarks/smoke_a6000.py
```

Expected output (verified): `[smoke] Flash OK / Pytorch OK / xformers OK` in ≤ 60 s.

### 1.2 Full 24-config sweep (~15 min)

```bash
mkdir -p /nas/home/ohsohs/flash-attention/results/causal_runs_a6000
cd /nas/home/ohsohs/flash-attention/results/causal_runs_a6000

CUDA_VISIBLE_DEVICES=7 python /nas/home/ohsohs/flash-attention/benchmarks/benchmark_causal_a6000.py \
    2>&1 | tee sweep.log
```

This is the command that produced **every Triton SHMEM_OOM line** preserved in `logs/fa2_a6000_sweep.log` — see `results/triton_failure/triton_shmem_oom_error_excerpt.txt` for the extracted Triton error.

Output: `flash2_attn_time_a6000.plk` (4-tuple `(time_f, time_b, status, err_msg)`) and `sweep.log`.

---

## 2. A6000 FA1 extension (Phase 4)

Requires a SEPARATE venv because FA1 v1.0.9 and FA2 v2.0.0 share the `flash_attn` package namespace and cannot coexist.

### 2.1 FA1 environment build (~4 min wall-clock)

```bash
# Clone FA1 v1.0.9 + cutlass submodule:
git clone --branch v1.0.9 --recursive \
    https://github.com/Dao-AILab/flash-attention.git \
    /nas/home/ohsohs/flash-attention-fa1

cd /nas/home/ohsohs/flash-attention-fa1

# Force Python 3.11 (NOT system conda 3.10):
uv venv --python 3.11
source .venv/bin/activate
python --version   # must print: Python 3.11.15

# Dependencies (~2-3 min):
uv pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
uv pip install "setuptools<70" wheel packaging psutil ninja einops "numpy<2"

# Build for SM86 only (~4 min):
export CUDA_HOME=/nas/home/ohsohs/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/opt/conda/lib:$LD_LIBRARY_PATH
export TORCH_CUDA_ARCH_LIST="8.6"     # critical — SM86 only
MAX_JOBS=4 uv pip install -e . --no-build-isolation 2>&1 | tee build.log

# Verify:
python -c "import flash_attn; print(flash_attn.__version__)"   # must print: 1.0.9
```

Verified build wall-clock: 4 min 4 s (start `[13:29:36]` → end `[13:33:40]`). See `logs/fa1_a6000_build.log`.

### 2.2 Generate 24 derivative config scripts

```bash
# Original FA1 benchmark stays read-only — gen_fa1_a6000_configs.py reads
# /nas/home/ohsohs/flash-attention-fa1/benchmarks/benchmark_flash_attention.py
# and writes 24 substituted copies into configs/. SHA256 verified pre/post:
# 70bec0ea46a9d2b6cff6077cb5004b681812649cd5f967ce6e3717b216defcb4

source /nas/home/ohsohs/flash-attention-fa1/.venv/bin/activate
python /nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/gen_fa1_a6000_configs.py
```

Output: 24 files in `results/fa1_a6000_phase4_official/configs/` (now packaged at `results/fa1_metric_availability/configs/`).

### 2.3 Smoke test (`config_01`, ~ 30 s)

```bash
mkdir -p /nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/raw

CUDA_VISIBLE_DEVICES=7 timeout 120 python \
    /nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/configs/config_01_seq512_h32_d64_noncausal.py \
    >  /nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/raw/SMOKE_config_01.stdout.txt \
    2> /nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/raw/SMOKE_config_01.stderr.txt
echo $? > /nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/raw/SMOKE_config_01.exitcode
```

Verified exit code: 0. stdout contains all three `FlashAttention - {Forward, Backward, Forward + Backward} pass` sections.

### 2.4 Full FA1 24-config sweep (~ 15 min)

```bash
bash /nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/run_sweep.sh
```

`run_sweep.sh` uses `set -u` (NOT `set -e`) so a single config failure does not stop the sweep. Per-config: `timeout 600 python configs/${name}.py > raw/${name}.stdout.txt 2> raw/${name}.stderr.txt; echo $? > raw/${name}.exitcode`.

Verified wall-clock: 15 min 34 s (start `2026-06-04T14:09:41Z` → end `2026-06-04T14:25:15Z`). See `logs/fa1_a6000_sweep.log`.

### 2.5 Status classification (~ 5 s)

```bash
python /nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/parse_status.py
```

Reads all `raw/config_*.stdout.txt`, `raw/config_*.stderr.txt`, `raw/config_*.exitcode` triples. Produces `status_summary.csv` and `status_summary.md` (now at `results/backend_status/fa1_a6000_status_summary.{csv,md}`).

Verified classification result: **ok 8 / flash_ok_pytorch_failed 4 / hardware_required 12 / total 24**.

---

## 3. A6000 Figure 4 / 5 / 6 plot generation (~ 5 s)

Run from the **FA2 venv** (matplotlib available there). Reads the FA2 pickle + FA1 stdouts:

```bash
cd /nas/home/ohsohs/flash-attention
source .venv/bin/activate

python /nas/home/ohsohs/flash-attention/results/a6000_figures/plot_a6000_figures.py
```

Output (now packaged in `plots/` + `results/backend_status/`):

- `fig4_a6000_reproduction.png` (forward + backward throughput)
- `fig5_a6000_reproduction.png` (forward only)
- `fig6_a6000_reproduction.png` (backward only)
- `a6000_metric_availability.csv` (360 rows)
- `a6000_metric_availability.md` (summary)

The plot script supports per-metric availability detection — for FA1 hdim=128, the forward bar is rendered as a normal coloured bar (the section exists in stdout), while the backward and fwd+bwd bars are rendered as grey hatched `HW guard` markers (the section is missing).

---

## 4. Triton shared-memory error — how it was captured

The Triton SHMEM_OOM messages were not produced by a dedicated test. They were captured automatically by the FA2 sweep (§1.2) because `benchmark_causal_a6000.py` wraps each baseline call in `try/except`:

```python
except Exception as e:
    classification = classify_exception(e)   # -> 'shmem_oom' if Triton OutOfResources
    status[(cfg_key, backend_name)] = classification
    print(f"    {backend_name:9s} SHMEM_OOM: {repr(e)[:120]}")
```

The verbatim console line for every Triton hdim=128 config:

```
    Triton    SHMEM_OOM: OutOfResources: out of resource: shared memory,
              Required: 163842, Hardware limit: 101376.
```

Preserved in:

- `logs/fa2_a6000_sweep.log` (full sweep stdout)
- `results/triton_failure/triton_shmem_oom_error_excerpt.txt` (extracted excerpt)

No separate command was needed to reproduce this error — running §1.2 alone is sufficient.

---

## Notes on reconstruction status

- All commands in §1, §2, §3 are **verified** against `logs/fa2_a6000_sweep.log`, `logs/fa1_a6000_sweep.log`, `logs/fa1_a6000_build.log`, and the JOURNEY narratives in `notes/`.
- No commands in this file are `[reconstructed from notes]` — every command above corresponds to a logged invocation.
