# Results

This page is the main reviewer-facing result summary. It distinguishes between:

- **paper-level trend reproduction**: whether the central ranking/behavior in Figures 4–6 was reproduced;
- **exact numerical matching**: whether the same TFLOPs/s as the paper was obtained;
- **portability extension**: what happened on A6000, which is not an H100 reproduction.

## A100 Figure 4–6 summary

The A100 reproduction preserves the central performance trend of FlashAttention-2:

- FA2 remains the strongest backend in the reproduced A100 benchmark grid.
- Long-sequence behavior remains strong.
- The backward-side advantage is the most stable part of the reproduction.
- Exact TFLOPs/s values and FA2–Triton gaps are not paper-identical and are sensitive to benchmark/protocol/toolchain details.

Curated plots:

- [`figures/a100/fig4_forward_backward_overlay_a100.png`](figures/a100/fig4_forward_backward_overlay_a100.png)
- [`figures/a100/fig5_forward_overlay_a100.png`](figures/a100/fig5_forward_overlay_a100.png)
- [`figures/a100/fig6_backward_overlay_a100.png`](figures/a100/fig6_backward_overlay_a100.png)
- [`figures/a100/fig4_forward_backward_reproduction_a100.png`](figures/a100/fig4_forward_backward_reproduction_a100.png)
- [`figures/a100/fig5_forward_reproduction_a100.png`](figures/a100/fig5_forward_reproduction_a100.png)
- [`figures/a100/fig6_backward_reproduction_a100.png`](figures/a100/fig6_backward_reproduction_a100.png)

Raw A100 measurement evidence is preserved under [`results_raw/a100/`](results_raw/a100/).

## Repeated-run check

The repeated-run check used 4 representative configurations, not the full 24-config grid.
Across 3 outer runs, the backend ranking remained stable and FA2 stayed first in the checked
configurations. Short-sequence Triton showed the largest variability; long-sequence measurements
were more stable.

Evidence:

- Plot: [`figures/a100/repeated_run_fwd_bwd_mean_std_a100.png`](figures/a100/repeated_run_fwd_bwd_mean_std_a100.png)
- Table: [`tables/a100/repeated_run_variability_summary.csv`](tables/a100/repeated_run_variability_summary.csv)
- Ranking note: [`tables/a100/repeated_run_ranking_stability.md`](tables/a100/repeated_run_ranking_stability.md)

## BF16 sanity check

The BF16 check was a representative-configuration sanity check. It was not a full-grid BF16 reproduction.
The checked configurations preserve the FA2 ranking pattern, but this should be interpreted as dtype
sanity evidence rather than a full dtype ablation.

Evidence:

- Plot: [`figures/a100/bf16_fp16_fwd_bwd_comparison_a100.png`](figures/a100/bf16_fp16_fwd_bwd_comparison_a100.png)
- Tables: [`tables/a100/bf16_dtype_summary.csv`](tables/a100/bf16_dtype_summary.csv), [`tables/a100/bf16_fp16_ratio.csv`](tables/a100/bf16_fp16_ratio.csv)

## FA1 A100 extension

FA1 was reconstructed in a separate environment because FA1 and FA2 share the `flash_attn` package namespace.
The A100 FA1 extension provides FP16 repeated measurements and a BF16 sanity check.

Evidence:

- Plot: [`figures/a100/fa1_fp16_bf16_comparison_a100.png`](figures/a100/fa1_fp16_bf16_comparison_a100.png)
- Table: [`tables/a100/fa1_extension_summary.csv`](tables/a100/fa1_extension_summary.csv)

## A6000 portability summary

A6000 was used as a portability check, not as paper-exact reproduction. The key point is backend
availability and behavior on a realistic lab GPU.

Summary:

- FA2 completed the A6000 grid: 24/24.
- xFormers completed: 24/24.
- PyTorch was partial.
- Triton failed on hdim=128 due to SM86 shared-memory capacity.
- FA1 was measured separately with metric-level availability.

Curated plots:

- [`figures/a6000/fig4_forward_backward_a6000.png`](figures/a6000/fig4_forward_backward_a6000.png)
- [`figures/a6000/fig5_forward_a6000.png`](figures/a6000/fig5_forward_a6000.png)
- [`figures/a6000/fig6_backward_a6000.png`](figures/a6000/fig6_backward_a6000.png)

Tables:

- [`tables/a6000/a6000_metric_availability.csv`](tables/a6000/a6000_metric_availability.csv)
- [`tables/a6000/fa1_a6000_status_summary.csv`](tables/a6000/fa1_a6000_status_summary.csv)

## Triton shared-memory failure on A6000

Triton hdim=128 failures on A6000 were shared-memory capacity failures, not total VRAM OOM.
This is a baseline portability limitation and not an FA2 correctness failure.

See [`notes/triton_shared_memory_failure.md`](notes/triton_shared_memory_failure.md).

## FA1 A6000 metric availability

FA1 A6000 results should be treated as metric-level availability, not as a single all-or-nothing backend.
Forward hdim128 can be available while backward and forward+backward hdim128 are unavailable due to the
hardware guard.

See [`notes/fa1_a6000_metric_availability.md`](notes/fa1_a6000_metric_availability.md).
