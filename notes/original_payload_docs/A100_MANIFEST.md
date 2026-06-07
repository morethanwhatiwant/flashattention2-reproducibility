# MANIFEST — File Inventory

Every file in this package, with what it is, why it matters, and its category.

Legend for category: **src** = source code, **data** = result data, **plot** = generated figure, **log** = run log or env_info, **note** = written documentation.

---

## scripts/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `scripts/benchmark_causal_runnable.py` | Runnable copy of v2.0.0 `benchmark_causal.py` with the local-import + missing-helper fixes (sweeps 24-config grid for PT/FA2/Triton/xformers) | Without this, the v2.0.0 release sweep does not execute | src |
| `scripts/benchmark_variability_selected.py` | Sweep on 4 representative configs × 4 baselines, repeated 3 outer runs | Drives `results/repeated_runs/` | src |
| `scripts/benchmark_dtype_selected.py` | Sweep on 4 representative configs × 4 baselines, FP16 + BF16 | Drives `results/dtype_bf16_check/` | src |
| `scripts/benchmark_fa1_selected.py` | FA1-venv equivalent sweep (uses `flash_attn_unpadded_qkvpacked_func`) | Drives `results/fa1_extension/` | src |
| `scripts/plot_fig4_5.py` | Generates the paper-style Figures 4/5/6 from raw pickle + FA1 stdout | Reproduces `fig{4,5,6}_reproduction_v2.png` | src |
| `scripts/plot_overlay.py` | Generates the Paper-vs-Ours overlay PNGs (4 panels × 3 figures + 2×2 overviews) | Reproduces `fig{4,5,6}{a,b,c,d}_overlay.png` + `fig{4,5,6}_overlay_2x2.png` | src |
| `scripts/fa1_per_config/config_NN_seq*_d*_*.py` (24 files) | Per-configuration FA1 launch scripts (the FA1 release does not provide a sweep) | Reconstructs the FA1 baseline sweep | src |

## patches_or_modified_files/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `patches_or_modified_files/benchmark_backport_v203.py` | Verbatim backport of the `benchmark_forward`, `benchmark_backward`, `benchmark_combined`, `benchmark_fwd_bwd` helpers from FA2 v2.0.3 | The v2.0.0 release references these helpers but does not include them; without the backport the sweep cannot collect fwd+bwd time | src |

## results/raw_measurements/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `results/raw_measurements/flash2_attn_time_a100.plk` | Pickle of `(fwd_time_dict, bwd_time_dict)` for PT / FA2 / Triton / xformers, all 24 configs, inner repeats=30 | Single source of truth for the main reproduction; consumed by `plot_fig4_5.py` and `plot_overlay.py` | data |
| `results/raw_measurements/fa1_stdout/config_NN_seq*_d*_*.txt` (≈24 files) | FA1 v1.0.9 stdout (PyTorch `Timer.timeit(30).mean` lines for Forward / Backward / Forward + Backward) | Parsed by both plot scripts to fill the FA1 column | data |

## results/figure4_fwd_bwd/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `fig4_reproduction_v2.png` | Paper-style Figure 4 — 2×2 panel, 5 baselines, side-by-side bars | Direct reproduction of paper Fig 4 | plot |
| `fig4_overlay_2x2.png` | Paper-vs-Ours overlay (4 panels in one image) | Used in presentation overview slide | plot |
| `fig4{a,b,c,d}_overlay.png` | Paper-vs-Ours overlay, single panel each | Used in presentation per-panel slides | plot |

## results/figure5_forward/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `fig5_reproduction_v2.png` | Paper-style Figure 5 (forward only) | Direct reproduction of paper Fig 5 | plot |
| `fig5_overlay_2x2.png` | Paper-vs-Ours overlay (4 panels) | Evidence for "FA2–Triton forward gap smaller than paper" | plot |
| `fig5{a,b,c,d}_overlay.png` | Single-panel overlays | Per-panel detail | plot |

## results/figure6_backward/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `fig6_reproduction_v2.png` | Paper-style Figure 6 (backward only) | Direct reproduction of paper Fig 6 | plot |
| `fig6_overlay_2x2.png` | Paper-vs-Ours overlay (4 panels) | Strongest claim — backward advantage cleanly reproduced | plot |
| `fig6{a,b,c,d}_overlay.png` | Single-panel overlays | Per-panel detail | plot |

## results/repeated_runs/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `README.md` | Experiment design, why GPU 7 was chosen, v1 vs v2 audit | Provides context that paper text omits | note |
| `variability_summary.md` / `.csv` | mean ± std + CV % over 3 outer runs, per config × baseline × metric | Quantifies single-run vs multi-run uncertainty | data |
| `ranking_stability.md` | Ranking of baselines per run, per config | Shows that ranking was stable in all 4 configs | data |
| `variability_fwd_bwd_mean_std.png` | Error-bar bar chart, 2×2 panel, 4 baselines | Visualisation of the variability findings | plot |
| `env_info.txt` | Software versions + nvidia-smi at run time | Reproducibility evidence | log |
| `analyze_variability.py` | Aggregates `raw/run_NN/result.json` → summary + plot | Re-runnable analysis | src |
| `raw/run_{01,02,03}/result.json` | Per-run raw measurements | Source of `variability_summary.*` | data |

## results/dtype_bf16_check/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `README.md` | Experiment design | Context | note |
| `dtype_summary.md` / `.csv` | TFLOPs/s for fwd / bwd / fwdbwd, per config × baseline × dtype | Direct FP16 vs BF16 comparison | data |
| `dtype_ranking.md` | Ranking of baselines per dtype | Shows ranking unchanged across dtypes | data |
| `bf16_fp16_ratio.md` / `.csv` | BF16/FP16 throughput ratio | Quantifies dtype sensitivity per backend | data |
| `dtype_fwd_bwd_comparison.png` | Side-by-side FP16/BF16 bars, 2×2 panel, 4 baselines | Visualisation | plot |
| `env_info.txt` | Versions + nvidia-smi | Reproducibility | log |
| `analyze_dtype_generalisation.py` | Aggregator | Re-runnable analysis | src |
| `raw/*.json` | Raw measurements | Source of summaries | data |

## results/fa1_extension/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `README.md` | Experiment design + self-correction (FA1 BF16 support confirmation) | Documents an earlier wrong claim about FA1 BF16 and the correction | note |
| `fa1_summary.md` / `.csv` | FA1 FP16 mean±std (3 outer runs) + BF16 single run + ratio | FA1 variability + dtype evidence | data |
| `fa1_fp16_bf16_comparison.png` | FP16 mean±std + BF16 overlay bars, 4 configs | Visualisation | plot |
| `env_info.txt` | Versions + nvidia-smi | Reproducibility | log |
| `analyze_fa1_extension.py` | Aggregator | Re-runnable analysis | src |
| `raw/*.json` | Raw measurements | Source of summary | data |

## plots/

Curated subset of plots used in the final presentation:

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `plots/fig4_overlay_2x2.png` | Paper-vs-Ours overlay overview, Figure 4 | Presentation main slide | plot |
| `plots/fig5_overlay_2x2.png` | Paper-vs-Ours overlay overview, Figure 5 | Presentation main slide | plot |
| `plots/fig6_overlay_2x2.png` | Paper-vs-Ours overlay overview, Figure 6 | Presentation main slide | plot |
| `plots/variability_fwd_bwd_mean_std.png` | Variability error-bar chart | Presentation appendix | plot |
| `plots/dtype_fwd_bwd_comparison.png` | FP16 vs BF16 chart | Presentation appendix | plot |
| `plots/fa1_fp16_bf16_comparison.png` | FA1 variability + dtype chart | Presentation appendix | plot |

## logs/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `run_variability_check_gpu7.sh` | Shell launcher for the repeated-runs experiment | Documents exact wrap-around (env vars, GPU pinning, pre/post nvidia-smi) | log |
| `run_dtype_check.sh` | Shell launcher for the BF16 sanity check | Same | log |
| `run_fa1_extension.sh` | Shell launcher for the FA1 extension | Same | log |
| `env_info_variability.txt` | Versions + nvidia-smi snapshot at variability run | Reproducibility | log |
| `env_info_dtype.txt` | Same, at dtype run | Reproducibility | log |
| `env_info_fa1.txt` | Same, at FA1 extension run | Reproducibility | log |

## notes/

| Path | What it is | Why it matters | Category |
|---|---|---|---|
| `JOURNEY.md` | Full trial-and-error log for Phase 0–1 (setup + Figure 4/5/6 generation) | Critical-analysis evidence: documents the 6 build failures, the broken benchmark, the timing-protocol audit | note |
| `JOURNEY2.md` | Phase 2 log (variability + dtype + FA1 extension) + meta-lessons | Documents the additional checks and how earlier wrong claims were corrected | note |
| `a100_fa1.md` | FA1-specific setup on A100 (separate venv, package collision, function rename) | Explains why FA1 needed a separate environment and how the sweep was reconstructed | note |
| `REPRODUCTION_LOG.md` | (if present) summary log | High-level run history | note |
| `PROPOSAL.md` | (if present) original project proposal | Scope statement | note |
