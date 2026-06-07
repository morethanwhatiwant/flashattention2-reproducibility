# Figure 4 — forward + backward throughput (A6000)

Plot file: `../../plots/fig4_a6000_reproduction.png`
Layout: 2 × 2 panels, paper Fig 4 style. Subplots (a)–(d) correspond to `{causal, hdim}` ∈ `{False, True} × {64, 128}`.

## Per-backend success count (24 configs)

| Backend | Available | Unavailable | Failure mode |
|---|---|---|---|
| FlashAttention-2 | **24 / 24** | 0 | — |
| xFormers | **24 / 24** | 0 | — |
| FlashAttention-1 | 12 / 24 | 12 | hdim=128 backward `RuntimeError: requires A100 or H100` (forward succeeded; the fwd+bwd combined section requires backward, so it is also unavailable) |
| FlashAttention Triton | 12 / 24 | 12 | hdim=128 shared-memory `OutOfResources` |
| PyTorch (reference) | 20 / 24 | 4 | seq = 16k skipped per paper protocol (4 configs total) |

## Notes on FA1 12/24 in this figure

Forward and backward are measured separately by FA1's `benchmark_all` runner. The forward-only Fig 5 reports FA1 24/24 — see `../figure5_forward/figure_summary.md` for the reason. The Fig 4 metric is the combined fwd+bwd section, which requires backward to complete, so FA1 hdim=128 entries appear here as `HW guard` hatched markers.

## Failure marker legend (visible on the figure)

- grey hatch `///` + `SHMEM` → Triton SM86 shared-memory limit
- grey hatch `\\\\\\` + `HW guard` → FA1 hdim > 64 backward hardware guard
- grey hatch `...` + `skip` → PyTorch seq > 8k paper protocol skip
- grey hatch `xxx` + `OOM` → CUDA VRAM OOM (not observed in A6000 sweep)
