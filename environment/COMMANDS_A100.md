# COMMANDS — Exact run commands

All commands assume:
- working directory: a clone of FA2 v2.0.0 with our scripts placed under `benchmarks/` and our backport at `flash_attn/utils/benchmark_backport_v203.py` (see README "Apply our files")
- venv: `~/flash-attention/.venv` (FA2 venv) or `~/flash-attention-fa1/.venv` (FA1 venv)
- the build env vars from `ENVIRONMENT.md` are exported

## Common preamble

```bash
cd ~/flash-attention
source .venv/bin/activate
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

For the FA1 venv, replace `~/flash-attention/.venv` with `~/flash-attention-fa1/.venv` and `cd ~/flash-attention-fa1`.

---

## Figures 4, 5, 6 (main reproduction)

The same sweep produces the time dictionary that all three figures consume. The plot script then computes forward / backward / forward+backward TFLOPs/s separately.

### Run the FA2-venv sweep (PT, FA2, Triton, xFormers — 24 configs, inner repeats=30)

```bash
cd ~/flash-attention
source .venv/bin/activate
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

CUDA_VISIBLE_DEVICES=7 python benchmarks/benchmark_causal_runnable.py
```

Output: `results/causal_runs/phase_4baseline_30reps_v2/flash2_attn_time_a100.plk`

### Run the FA1-venv sweep (24 per-config scripts)

The FA1 release does not provide a sweep; we generated one Python script per configuration.

```bash
cd ~/flash-attention-fa1
source .venv/bin/activate
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

mkdir -p results/fa1_runs_v2_gpu0
for f in benchmarks/fig5_configs/config_*.py; do
    name=$(basename "$f" .py)
    CUDA_VISIBLE_DEVICES=7 python "$f" > results/fa1_runs_v2_gpu0/"$name".txt 2>&1
done
```

Output: one `.txt` per config in `results/fa1_runs_v2_gpu0/`.

### Regenerate the paper-style PNGs

```bash
cd ~/flash-attention
source .venv/bin/activate
python results/plot_fig4_5.py
```

Output: `results/fig{4,5,6}_reproduction_v2.png`.

### Regenerate the Paper-vs-Ours overlay PNGs

```bash
python results/figure_overlay/plot_overlay.py
```

Output: `results/figure_overlay/fig{4,5,6}{a,b,c,d}_overlay.png` + `fig{4,5,6}_overlay_2x2.png`.

---

## Repeated runs (variability check, 4 configs × 3 outer × 30 inner)

```bash
cd ~/flash-attention
source .venv/bin/activate
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Pre-check (must show GPU 7 idle)
nvidia-smi -i 7 --query-gpu=memory.used,utilization.gpu --format=csv

# Run (3 outer runs by default)
bash results/variability_check_gpu7_v2/run_variability_check_gpu7.sh

# Aggregate
python results/variability_check_gpu7_v2/analyze_variability.py
```

To change the number of outer runs:
```bash
NUM_RUNS=5 bash results/variability_check_gpu7_v2/run_variability_check_gpu7.sh
```

---

## BF16 sanity check (4 configs × FP16 + BF16)

```bash
cd ~/flash-attention
source .venv/bin/activate
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

bash results/dtype_generalisation_bf16_v1/run_dtype_check.sh
python results/dtype_generalisation_bf16_v1/analyze_dtype_generalisation.py
```

Single-dtype only:
```bash
CUDA_VISIBLE_DEVICES=7 python benchmarks/benchmark_dtype_selected.py \
    --dtype bf16 --out results/dtype_generalisation_bf16_v1/raw/bf16.json
```

---

## FA1 extension (FA1 venv, FP16 ×3 mean±std + BF16 ×1)

```bash
# FA1-venv invocation (BF16 only, single run)
cd ~/flash-attention-fa1
source .venv/bin/activate
export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

CUDA_VISIBLE_DEVICES=7 python ~/flash-attention/benchmarks/benchmark_fa1_selected.py \
    --dtype bf16 --out ~/flash-attention/results/fa1_extension_v1/raw/fa1_bf16.json
```

Full launcher (FP16 ×3 + BF16 ×1):
```bash
bash results/fa1_extension_v1/run_fa1_extension.sh
```

Aggregate (back in the FA2 venv, because the analysis uses matplotlib/numpy from the larger env):
```bash
cd ~/flash-attention
source .venv/bin/activate
python results/fa1_extension_v1/analyze_fa1_extension.py
```

---

## Plot regeneration only (no rerun)

If you have the raw pickle and FA1 stdout files (provided in this package):

```bash
cd ~/flash-attention
source .venv/bin/activate

# Paper-style figures
python results/plot_fig4_5.py

# Paper-vs-Ours overlay
python results/figure_overlay/plot_overlay.py

# Variability / dtype / FA1 plots
python results/variability_check_gpu7_v2/analyze_variability.py
python results/dtype_generalisation_bf16_v1/analyze_dtype_generalisation.py
python results/fa1_extension_v1/analyze_fa1_extension.py
```

You may need to edit the `HOME` / `FA1_RUNS_DIR` paths in `plot_fig4_5.py` and `plot_overlay.py` to match where you placed the raw data on your machine.

---

## Notes on command provenance

- `benchmark_causal_runnable.py`, `benchmark_variability_selected.py`, `benchmark_dtype_selected.py`, `benchmark_fa1_selected.py`, `plot_overlay.py` — written for this project, directly verified.
- `plot_fig4_5.py` — written for this project, directly verified.
- `benchmark_backport_v203.py` — verbatim copy of helpers from FA2 v2.0.3 source (paper-author code).
- The launcher shell scripts (`run_*.sh`) are exactly the ones used to produce the results in this package; each contains the pre-/post-`nvidia-smi` snapshots.
- The single-config FA1 BF16 command at the end of the FA1 section is **reconstructed from notes** (file layout) and matches the in-tree `run_fa1_extension.sh` logic but has not been re-executed for this package.
