# Manifest

## Final folder structure

```text
flashattention2-reproducibility/
  README.md
  RESULTS.md
  REPRODUCE.md
  LIMITATIONS.md
  MANIFEST.md
  LICENSE
  .gitignore
  .gitattributes
  figures/
    a100/
    a6000/
  tables/
    a100/
    a6000/
  scripts/
    a100/
    a6000/
    plotting/
  results_raw/
    a100/
    a6000/
  logs/
    a100/
    a6000/
  environment/
  notes/
```

## Important top-level documents

- `README.md`: project landing page and reviewer path
- `RESULTS.md`: main result summary
- `REPRODUCE.md`: environment/command and plot-regeneration guide
- `LIMITATIONS.md`: explicit limitations
- `MANIFEST.md`: this inventory

## Curated figures

| Hardware | File | Description | Source |
|---|---|---|---|
| `a100` | `figures/a100/fig4_forward_backward_overlay_a100.png` | Paper-vs-ours overlay for Figure 4 forward+backward throughput | source: `results/figure4_fwd_bwd/fig4_overlay_2x2.png` |
| `a100` | `figures/a100/fig5_forward_overlay_a100.png` | Paper-vs-ours overlay for Figure 5 forward throughput | source: `results/figure5_forward/fig5_overlay_2x2.png` |
| `a100` | `figures/a100/fig6_backward_overlay_a100.png` | Paper-vs-ours overlay for Figure 6 backward throughput | source: `results/figure6_backward/fig6_overlay_2x2.png` |
| `a100` | `figures/a100/fig4_forward_backward_reproduction_a100.png` | A100 reproduced Figure 4 plot | source: `results/figure4_fwd_bwd/fig4_reproduction_v2.png` |
| `a100` | `figures/a100/fig5_forward_reproduction_a100.png` | A100 reproduced Figure 5 plot | source: `results/figure5_forward/fig5_reproduction_v2.png` |
| `a100` | `figures/a100/fig6_backward_reproduction_a100.png` | A100 reproduced Figure 6 plot | source: `results/figure6_backward/fig6_reproduction_v2.png` |
| `a100` | `figures/a100/fig4a_overlay_a100.png` | A100 FIG4 panel a overlay | source: `results/figure4_fwd_bwd/fig4a_overlay.png` |
| `a100` | `figures/a100/fig4b_overlay_a100.png` | A100 FIG4 panel b overlay | source: `results/figure4_fwd_bwd/fig4b_overlay.png` |
| `a100` | `figures/a100/fig4c_overlay_a100.png` | A100 FIG4 panel c overlay | source: `results/figure4_fwd_bwd/fig4c_overlay.png` |
| `a100` | `figures/a100/fig4d_overlay_a100.png` | A100 FIG4 panel d overlay | source: `results/figure4_fwd_bwd/fig4d_overlay.png` |
| `a100` | `figures/a100/fig5a_overlay_a100.png` | A100 FIG5 panel a overlay | source: `results/figure5_forward/fig5a_overlay.png` |
| `a100` | `figures/a100/fig5b_overlay_a100.png` | A100 FIG5 panel b overlay | source: `results/figure5_forward/fig5b_overlay.png` |
| `a100` | `figures/a100/fig5c_overlay_a100.png` | A100 FIG5 panel c overlay | source: `results/figure5_forward/fig5c_overlay.png` |
| `a100` | `figures/a100/fig5d_overlay_a100.png` | A100 FIG5 panel d overlay | source: `results/figure5_forward/fig5d_overlay.png` |
| `a100` | `figures/a100/fig6a_overlay_a100.png` | A100 FIG6 panel a overlay | source: `results/figure6_backward/fig6a_overlay.png` |
| `a100` | `figures/a100/fig6b_overlay_a100.png` | A100 FIG6 panel b overlay | source: `results/figure6_backward/fig6b_overlay.png` |
| `a100` | `figures/a100/fig6c_overlay_a100.png` | A100 FIG6 panel c overlay | source: `results/figure6_backward/fig6c_overlay.png` |
| `a100` | `figures/a100/fig6d_overlay_a100.png` | A100 FIG6 panel d overlay | source: `results/figure6_backward/fig6d_overlay.png` |
| `a100` | `figures/a100/repeated_run_fwd_bwd_mean_std_a100.png` | Repeated-run mean±std check on four representative configs | source: `results/repeated_runs/variability_fwd_bwd_mean_std.png` |
| `a100` | `figures/a100/bf16_fp16_fwd_bwd_comparison_a100.png` | FP16 vs BF16 sanity-check comparison | source: `results/dtype_bf16_check/dtype_fwd_bwd_comparison.png` |
| `a100` | `figures/a100/fa1_fp16_bf16_comparison_a100.png` | FA1 FP16/BF16 extension comparison | source: `results/fa1_extension/fa1_fp16_bf16_comparison.png` |
| `a6000` | `figures/a6000/fig4_forward_backward_a6000.png` | A6000 portability Figure 4-style plot | source: `plots/fig4_a6000_reproduction.png` |
| `a6000` | `figures/a6000/fig5_forward_a6000.png` | A6000 portability Figure 5-style plot | source: `plots/fig5_a6000_reproduction.png` |
| `a6000` | `figures/a6000/fig6_backward_a6000.png` | A6000 portability Figure 6-style plot | source: `plots/fig6_a6000_reproduction.png` |

## Curated tables

| Hardware | File | Description | Source |
|---|---|---|---|
| `a100` | `tables/a100/repeated_run_variability_summary.csv` | Repeated-run mean/std/CV summary | source: `results/repeated_runs/variability_summary.csv` |
| `a100` | `tables/a100/repeated_run_variability_summary.md` | Markdown repeated-run summary | source: `results/repeated_runs/variability_summary.md` |
| `a100` | `tables/a100/repeated_run_ranking_stability.md` | Backend ranking stability table | source: `results/repeated_runs/ranking_stability.md` |
| `a100` | `tables/a100/bf16_dtype_summary.csv` | FP16/BF16 dtype summary | source: `results/dtype_bf16_check/dtype_summary.csv` |
| `a100` | `tables/a100/bf16_dtype_summary.md` | Markdown dtype summary | source: `results/dtype_bf16_check/dtype_summary.md` |
| `a100` | `tables/a100/bf16_fp16_ratio.csv` | BF16/FP16 ratio table | source: `results/dtype_bf16_check/bf16_fp16_ratio.csv` |
| `a100` | `tables/a100/bf16_fp16_ratio.md` | Markdown BF16/FP16 ratio table | source: `results/dtype_bf16_check/bf16_fp16_ratio.md` |
| `a100` | `tables/a100/bf16_dtype_ranking.md` | Dtype ranking summary | source: `results/dtype_bf16_check/dtype_ranking.md` |
| `a100` | `tables/a100/fa1_extension_summary.csv` | FA1 FP16/BF16 extension summary | source: `results/fa1_extension/fa1_summary.csv` |
| `a100` | `tables/a100/fa1_extension_summary.md` | Markdown FA1 extension summary | source: `results/fa1_extension/fa1_summary.md` |
| `a6000` | `tables/a6000/a6000_metric_availability.csv` | A6000 backend/metric availability table | source: `results/backend_status/a6000_metric_availability.csv` |
| `a6000` | `tables/a6000/a6000_metric_availability.md` | Markdown A6000 availability summary | source: `results/backend_status/a6000_metric_availability.md` |
| `a6000` | `tables/a6000/fa1_a6000_status_summary.csv` | FA1 A6000 status classification | source: `results/backend_status/fa1_a6000_status_summary.csv` |
| `a6000` | `tables/a6000/fa1_a6000_status_summary.md` | Markdown FA1 A6000 status classification | source: `results/backend_status/fa1_a6000_status_summary.md` |
| `a6000` | `tables/a6000/fig4_a6000_summary.md` | A6000 Figure 4-style summary | source: `results/figure4_fwd_bwd/figure_summary.md` |
| `a6000` | `tables/a6000/fig5_a6000_summary.md` | A6000 Figure 5-style summary | source: `results/figure5_forward/figure_summary.md` |
| `a6000` | `tables/a6000/fig6_a6000_summary.md` | A6000 Figure 6-style summary | source: `results/figure6_backward/figure_summary.md` |
| `a6000` | `tables/a6000/triton_shmem_oom_error_excerpt.txt` | Verbatim Triton shared-memory failure excerpt | source: `results/triton_failure/triton_shmem_oom_error_excerpt.txt` |
| `a6000` | `tables/a6000/fa1_hardware_guard_error_excerpt.txt` | Verbatim FA1 hardware guard excerpt | source: `results/fa1_metric_availability/fa1_hardware_guard_error_excerpt.txt` |

## Raw result locations

- A100 raw measurements: `results_raw/a100/raw_measurements/`
- A100 repeated-run raw JSON: `results_raw/a100/repeated_runs/raw/`
- A100 dtype-check raw JSON: `results_raw/a100/dtype_bf16_check/raw/`
- A100 FA1-extension raw JSON: `results_raw/a100/fa1_extension/raw/`
- A6000 main pickle: `results_raw/a6000/backend_status/flash2_attn_time_a6000.plk`
- A6000 FA1 raw stdout/stderr/exit codes: `results_raw/a6000/fa1_metric_availability/raw/`
- A6000 FA1 generated configs: `results_raw/a6000/configs/`

## Script locations

- A100 scripts: `scripts/a100/`
- A6000 scripts: `scripts/a6000/`
- Plotting/analysis scripts: `scripts/plotting/`

## Log locations

- A100 logs: `logs/a100/`
- A6000 logs: `logs/a6000/`

## Environment / command files

- `environment/ENVIRONMENT_A100.md`
- `environment/ENVIRONMENT_A6000.md`
- `environment/COMMANDS_A100.md`
- `environment/COMMANDS_A6000.md`
- `environment/requirements_observed_A100_FA2.txt`
- `environment/requirements_observed_A100_FA1.txt`
- `environment/requirements_observed_A6000_FA2.txt`
- `environment/requirements_observed_A6000_FA1.txt`

## Notes files

- `notes/reproduction_scope.md`
- `notes/known_limitations.md`
- `notes/triton_shared_memory_failure.md`
- `notes/fa1_a6000_metric_availability.md`
- `notes/original_payload_checksums.md`
- `notes/LARGE_FILES_REVIEW.md`
- `notes/a100_original_notes/`
- `notes/a6000_original_notes/`
- `notes/original_payload_docs/`

## Excluded file types

The following are excluded if present: `.git/`, `.venv/`, `venv/`, Python cache folders, build folders,
wheel/build artifacts, temporary files, checkpoints, downloaded datasets, credentials, private keys, and `presentation/`.

## Duplicate removal / non-copy log

- A100 root `plots/dtype_fwd_bwd_comparison.png` was not copied separately; canonical reviewer copy is under `figures/a100/` and/or source result subfolder.
- A100 root `plots/fa1_fp16_bf16_comparison.png` was not copied separately; canonical reviewer copy is under `figures/a100/` and/or source result subfolder.
- A100 root `plots/fig4_overlay_2x2.png` was not copied separately; canonical reviewer copy is under `figures/a100/` and/or source result subfolder.
- A100 root `plots/fig5_overlay_2x2.png` was not copied separately; canonical reviewer copy is under `figures/a100/` and/or source result subfolder.
- A100 root `plots/fig6_overlay_2x2.png` was not copied separately; canonical reviewer copy is under `figures/a100/` and/or source result subfolder.
- A100 root `plots/variability_fwd_bwd_mean_std.png` was not copied separately; canonical reviewer copy is under `figures/a100/` and/or source result subfolder.

## Large file review

See `notes/LARGE_FILES_REVIEW.md`.

## Missing or uncertain artifacts

- No required artifact was missing from the available payloads. No presentation files were included by design.
