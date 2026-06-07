# Figure 6 — backward-only throughput (A6000)

Plot file: `../../plots/fig6_a6000_reproduction.png`
Layout: 2 × 2 panels, paper Fig 6 style. Subplots (a)–(d) correspond to `{causal, hdim}` ∈ `{False, True} × {64, 128}`.

## Per-backend success count (24 configs)

| Backend | Available | Unavailable | Failure mode |
|---|---|---|---|
| FlashAttention-2 | **24 / 24** | 0 | — |
| xFormers | **24 / 24** | 0 | — |
| FlashAttention-1 | 12 / 24 | 12 | hdim=128 backward `RuntimeError: requires A100 or H100` |
| FlashAttention Triton | 12 / 24 | 12 | hdim=128 shared-memory `OutOfResources` |
| PyTorch (reference) | 20 / 24 | 4 | seq = 16k skipped per paper protocol (4 configs total) |

## Notes

This is the figure where the FA1 hdim>64 backward guard manifests most cleanly — the entire hdim=128 row (12 configs) shows `HW guard` hatched markers. Combined with the Triton `SHMEM` markers in the same panels, the (b) / (d) subplots visualise two distinct portability walls in one place:

- Triton: per-block shared memory exceeds SM86 capacity (`163,842 B > 101,376 B`).
- FA1: source-code guard that explicitly refuses hdim>64 backward on non-A100/non-H100 GPUs.

Both are baseline portability limits, not FA2 issues. See `../triton_failure/TRITON_SHARED_MEMORY_FAILURE.md` and `../fa1_metric_availability/FA1_A6000_METRIC_AVAILABILITY.md` for the per-failure root-cause notes.

## Failure marker legend (visible on the figure)

- grey hatch `///` + `SHMEM` → Triton SM86 shared-memory limit
- grey hatch `\\\\\\` + `HW guard` → FA1 hdim > 64 backward hardware guard
- grey hatch `...` + `skip` → PyTorch seq > 8k paper protocol skip
