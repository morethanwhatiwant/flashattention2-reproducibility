# Package MANIFEST

Per-file inventory.

Symbols:
- **type**: `source` (code), `data` (result), `plot` (image), `log` (raw output), `note` (narrative/markdown)
- **status**: `verified` (file exists and originated from a real measurement) or `derived` (computed from verified inputs)

## Top-level documentation

| relative path | type | purpose | status |
|---|---|---|---|
| `README.md` | note | Package overview, main findings, structure | derived |
| `MANIFEST.md` | note | This file | derived |
| `ENVIRONMENT.md` | note | Environment snapshot (versions, GPU, build target) | derived from verified env_info |
| `COMMANDS.md` | note | Commands used in the A6000 portability check | derived from verified logs |

## scripts/

A6000-specific measurement and plotting scripts. All authored as part of this project (the original FA2 and FA1 paper sources are NOT modified).

| relative path | type | purpose | status |
|---|---|---|---|
| `scripts/benchmark_causal_a6000.py` | source | Fault-isolated copy of paper `benchmark_causal.py` for A6000 main sweep (FA2 / Triton / PT / xFormers). Adds per-baseline `try/except` + `status` dict + `(time_f, time_b, status, err_msg)` 4-tuple pickle output | verified |
| `scripts/smoke_a6000.py` | source | Single-config sanity check (Flash / PT / xFormers, seq=512, hdim=64, causal=False) run before the full sweep | verified |
| `scripts/plot_a6000_figures.py` | source | Generates `fig4`, `fig5`, `fig6` PNGs + `a6000_metric_availability.csv` and `.md`. Implements per-metric availability (forward / backward / fwd_bwd) parsing the FA1 stdout files | verified |
| `scripts/gen_fa1_a6000_configs.py` | source | Reads original FA1 `benchmark_flash_attention.py` (read-only, SHA256 verified pre/post) and writes 24 derivative `config_NN_seqSSS_hHH_dDD_(non)causal.py` files. Substitutes only `batch_size`, `nheads`, `seqlen`, `n=2048`, `causal` | verified |
| `scripts/run_sweep.sh` | source | Sequential runner for the 24 FA1 configs (`set -u` only — NO `set -e` so a single config failure does not stop the sweep) | verified |
| `scripts/parse_status.py` | source | Reads FA1 raw stdout/stderr/exitcode triples and classifies each as `ok` / `flash_ok_pytorch_failed` / `hardware_required` / `shmem_oom` / `oom` / `timeout` / `error` / `unknown`; emits `status_summary.csv` and `.md` | verified |

## patches_or_modified_files/

Backports applied for FA2 v2.0.0 release issues. NOT a `.patch` (the FA2 source itself is not modified in this package — see notes).

| relative path | type | purpose | status |
|---|---|---|---|
| `patches_or_modified_files/benchmark_backport_v203.py` | source | Backport of `benchmark_fwd_bwd` from FA2 v2.0.3 (commit 50ca234) — needed because v2.0.0 release `benchmarks/benchmark_causal.py` imports it but the function is missing in v2.0.0 `flash_attn/utils/benchmark.py`. Placed at `flash_attn/utils/benchmark_backport_v203.py` in the project working copy. Author copy is verbatim (Tri Dao) | verified |

## results/figure4_fwd_bwd/, results/figure5_forward/, results/figure6_backward/

Per-figure summary notes. The actual PNGs live in `plots/`.

| relative path | type | purpose | status |
|---|---|---|---|
| `results/figure4_fwd_bwd/figure_summary.md` | note | Backend success counts for the fwd+bwd throughput figure (FA1 12/24, Triton 12/24, etc.) | derived |
| `results/figure5_forward/figure_summary.md` | note | Backend success counts for the forward-only figure (FA1 **24/24** because forward sections survive even when backward fails) | derived |
| `results/figure6_backward/figure_summary.md` | note | Backend success counts for the backward-only figure | derived |

## results/backend_status/

| relative path | type | purpose | status |
|---|---|---|---|
| `results/backend_status/a6000_metric_availability.csv` | data | 360 rows = 3 figures × 5 backends × 24 configs. Columns: `figure / metric / config_idx / seqlen / headdim / causal / backend / available / status / reason / time_seconds` | verified |
| `results/backend_status/a6000_metric_availability.md` | data | Markdown summary of the CSV: per-backend available/unavailable counts, per-reason counts, FA1 hdim=128 metric breakdown | derived |
| `results/backend_status/fa1_a6000_status_summary.csv` | data | Per-config status table for the FA1 24-config sweep (`config_idx / filename / batch / nheads / headdim / seqlen / causal / exit_code / status / sections_present / stderr_head`) | verified |
| `results/backend_status/fa1_a6000_status_summary.md` | data | Markdown summary of the FA1 sweep: 8 ok / 4 flash_ok_pytorch_failed / 12 hardware_required | derived |
| `results/backend_status/flash2_attn_time_a6000.plk` | data | Raw pickle from the FA2 A6000 sweep (Phase 3). Format: `(time_f, time_b, status, err_msg)` — 4-tuple, status set: `{ok, shmem_oom, skipped}` | verified |

## results/fa1_metric_availability/

| relative path | type | purpose | status |
|---|---|---|---|
| `results/fa1_metric_availability/FA1_A6000_METRIC_AVAILABILITY.md` | note | Required project artifact: declares FA1 metric-level availability + why hdim=128 forward is usable but backward is not | derived |
| `results/fa1_metric_availability/fa1_hardware_guard_error_excerpt.txt` | log excerpt | First 20 lines of `config_07` stderr — shows the exact FA1 RuntimeError text | verified |
| `results/fa1_metric_availability/configs/config_NN_*.py` × 24 | source | The 24 derivative config scripts generated by `gen_fa1_a6000_configs.py` | verified |
| `results/fa1_metric_availability/raw/config_NN_*.stdout.txt` × 24 | log | Per-config FA1 stdout (forward / backward / fwd+bwd timing lines OR partial output when guard fires) | verified |
| `results/fa1_metric_availability/raw/config_NN_*.stderr.txt` × 24 | log | Per-config FA1 stderr (empty for ok configs; full traceback for hardware_required / OOM configs) | verified |
| `results/fa1_metric_availability/raw/config_NN_*.exitcode` × 24 | log | Shell exit code captured by the runner | verified |
| `results/fa1_metric_availability/raw/SMOKE_config_01.*` × 3 | log | Smoke-test run that confirmed FA1 environment worked before the full sweep | verified |

## results/triton_failure/

| relative path | type | purpose | status |
|---|---|---|---|
| `results/triton_failure/TRITON_SHARED_MEMORY_FAILURE.md` | note | Required project artifact: numerical evidence for the SM86 shared-memory finding | derived |
| `results/triton_failure/triton_shmem_oom_error_excerpt.txt` | log excerpt | Excerpt of `fa2_a6000_sweep.log` showing every Triton hdim=128 config printing the same `Required: 163842, Hardware limit: 101376` autotuner error | verified |

## plots/

| relative path | type | purpose | status |
|---|---|---|---|
| `plots/fig4_a6000_reproduction.png` | plot | Paper Fig 4 layout (fwd+bwd throughput) on A6000. 2×2 panels, 5 baselines, failure bars shown as grey hatched markers (`SHMEM`, `HW guard`, `OOM`, `skip`). 1789 × 1189 px | verified |
| `plots/fig5_a6000_reproduction.png` | plot | Paper Fig 5 layout (forward-only). Same 2×2 layout. FA1 hdim=128 **forward bars are visible** here (not hatched) — metric-level availability | verified |
| `plots/fig6_a6000_reproduction.png` | plot | Paper Fig 6 layout (backward-only). FA1 hdim=128 backward shown as HW-guard hatched markers | verified |

## logs/

| relative path | type | purpose | status |
|---|---|---|---|
| `logs/fa2_a6000_sweep.log` | log | Full stdout of the FA2 24-config sweep (Phase 3). Contains every Triton SHMEM_OOM line | verified |
| `logs/fa1_a6000_sweep.log` | log | Full stdout of the FA1 24-config sweep (Phase 4). Per-config exit codes and timing | verified |
| `logs/fa1_a6000_build.log` | log | FA1 v1.0.9 build log on A6000 (SM86 target, `MAX_JOBS=4`, ≈ 4 min) | verified |
| `logs/fa1_a6000_env_info.txt` | log | FA1 venv snapshot: `uv pip list` (NOT system `pip list` — uv venv has no pip installed), torch / triton / flash_attn versions, GPU snapshot, build env vars | verified |
| `logs/fa1_a6000_gpu_pre.txt` | log | `nvidia-smi -i 7` snapshot just before the FA1 sweep started | verified |
| `logs/fa1_a6000_gpu_post.txt` | log | `nvidia-smi -i 7` snapshot just after the FA1 sweep ended | verified |
| `logs/fa1_a6000_phase4_MANIFEST.txt` | note | Original Phase 4 internal MANIFEST written at packaging time of the FA1 raw zip (kept here as project provenance) | verified |

## notes/

| relative path | type | purpose | status |
|---|---|---|---|
| `notes/JOURNEY3_a6000_main_sweep.md` | note | Full A6000 Phase 3 narrative: first-attempt failure (Triton shmem_oom kills sweep), smoke test, fault isolation, full sweep, status analysis, M1–M6 reproducibility lessons | verified |
| `notes/JOURNEY4_a6000_fa1_extension.md` | note | Full A6000 Phase 4 narrative: Step 0 read-only check → Step 1 plan → Step 2 build → Step 3 24-config gen → Step 4 smoke → Step 5 sweep → Step 6 packaging → Step 7 plot plan → Step 8 plot generation → Step 9 figure packaging | verified |
