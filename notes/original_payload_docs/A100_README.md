# FlashAttention-2 A100 Reproduction Artifact

## Purpose

This package contains the A100 reproduction artifacts for FlashAttention-2 Figures 4–6.

It documents:
- A reproduction of the paper's attention-kernel benchmarks (Figures 4, 5, 6)
- The fixes required to make the released benchmark code runnable
- Additional reliability and generalisation checks not in the paper

## Scope

- **Reproduced**: kernel-level benchmarks for Figures 4–6 (forward+backward, forward-only, backward-only).
- **Not reproduced**: Table 1 end-to-end GPT training. End-to-end measurements require a different compute budget and a complete training stack, both of which are outside the kernel-level scope of this study.

## Hardware

- **GPU**: NVIDIA A100 SXM4 80GB
- **Driver**: 575.57.08, CUDA Runtime 12.9 (toolchain compiled with CUDA 12.4)

## Main setup

| Item | Value |
|------|-------|
| FlashAttention-2 version | v2.0.0 (paper release) |
| FlashAttention-1 version | v1.0.9 (separate venv) |
| dtype (main) | FP16 |
| Hidden size | 2048 (fixed) |
| Total tokens | 16384 (paper §4.1) |
| Sequence length | 512, 1k, 2k, 4k, 8k, 16k |
| Head dimension | 64, 128 |
| Mask mode | causal, non-causal |
| Total configurations | 24 (2 hdim × 6 seqlen × 2 mask) |
| Baselines | PyTorch, FlashAttention-1, xFormers, Triton, FlashAttention-2 |
| Inner repeats | 30 (paper default, `Timer.timeit(30).mean`) |
| Outer runs (main reproduction) | 1 |

## Important notes

1. **Released benchmark required fixes**.
   `benchmarks/benchmark_causal.py` (paper release v2.0.0) had:
   - Broken `from src.utils import ...` (local import path that does not exist on a fresh clone)
   - References to `benchmark_fwd_bwd` (helper introduced only in v2.0.3)
   - Hardcoded `fav2` private path
   
   Solution: original code was preserved, and a runnable copy (`scripts/benchmark_causal_runnable.py`) was used together with a backport of the v2.0.3 helper (`patches_or_modified_files/benchmark_backport_v203.py`).

2. **FA1 sweep was reconstructed**.
   FlashAttention-1 v1.0.9 does not ship the same sweep script as v2.0.0. The 24-config grid for FA1 was reconstructed by generating per-configuration scripts under `scripts/fa1_per_config/` and running each in a dedicated FA1 venv. Raw FA1 stdout files are in `results/raw_measurements/fa1_stdout/`.

3. **Exact TFLOPs/s should be interpreted cautiously**.
   The central performance trend (FA2 > other baselines, long-sequence advantage, backward-side advantage) reproduced. However exact numerical values were sensitive to:
   - Artifact details (which helpers are present, how the sweep is wired)
   - Measurement protocol (warmup, outer runs, aggregation rule — paper text does not fully specify)
   - Toolchain (especially Triton and xFormers — autotuner choice and version)
   
   See `notes/JOURNEY.md` and `notes/JOURNEY2.md` for a detailed account.

4. **Additional checks present**:
   - Repeated runs on 4 representative configs × 3 outer runs (`results/repeated_runs/`)
   - FP16 vs BF16 dtype check on the same 4 configs (`results/dtype_bf16_check/`)
   - FA1 baseline extension — FP16 ×3 mean±std + BF16 ×1 (`results/fa1_extension/`)

## How to reproduce

### Prerequisites
- Clone FlashAttention-2 v2.0.0 upstream (`git clone --branch v2.0.0 https://github.com/Dao-AILab/flash-attention.git`)
- Clone FlashAttention-1 v1.0.9 upstream into a separate directory for the FA1 baseline
- Build both with `TORCH_CUDA_ARCH_LIST="8.0"` for SM80 (A100). See `ENVIRONMENT.md` for the exact PyTorch / Triton / xFormers / CUDA versions.

### Apply our files
- Place `scripts/benchmark_causal_runnable.py` into `<fa2_repo>/benchmarks/`.
- Place `patches_or_modified_files/benchmark_backport_v203.py` into `<fa2_repo>/flash_attn/utils/`.
- Place `scripts/benchmark_variability_selected.py`, `scripts/benchmark_dtype_selected.py`, `scripts/benchmark_fa1_selected.py` into `<fa2_repo>/benchmarks/`.

### Run
- See `COMMANDS.md` for the exact run commands.

### Plot regeneration (no rerun needed)
- Raw pickle (`results/raw_measurements/flash2_attn_time_a100.plk`) and FA1 stdout files are included.
- Run `python scripts/plot_fig4_5.py` to regenerate the paper-style Figure 4, 5, 6 PNGs (paths inside the script need to be adjusted to your local layout).
- Run `python scripts/plot_overlay.py` to regenerate the Paper-vs-Ours overlay PNGs.

## Files at a glance

- `scripts/` — sweep scripts and plot generators
- `patches_or_modified_files/` — v2.0.3 helper backport that the paper release was missing
- `results/raw_measurements/` — raw pickle and FA1 stdout
- `results/figure4_fwd_bwd/`, `results/figure5_forward/`, `results/figure6_backward/` — per-figure PNGs (paper-style + Paper-vs-Ours overlay 2×2 + per-panel overlay)
- `results/repeated_runs/` — 3-outer-run variability summary on 4 representative configs
- `results/dtype_bf16_check/` — FP16 vs BF16 sanity check on the same 4 configs
- `results/fa1_extension/` — FA1 baseline variability + BF16 (separate venv)
- `plots/` — curated presentation-ready PNGs (Figure 4/5/6 overlay overviews + variability + dtype + FA1)
- `logs/` — run shell scripts + per-experiment `env_info.txt`
- `notes/` — JOURNEY records, FA1 setup notes, original proposal
- `MANIFEST.md` — annotated file inventory
- `ENVIRONMENT.md` — software/hardware environment
- `COMMANDS.md` — exact run commands per experiment
