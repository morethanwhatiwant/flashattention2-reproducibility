# Figure 5 — forward-only throughput (A6000)

Plot file: `../../plots/fig5_a6000_reproduction.png`
Layout: 2 × 2 panels, paper Fig 5 style. Subplots (a)–(d) correspond to `{causal, hdim}` ∈ `{False, True} × {64, 128}`.

## Per-backend success count (24 configs)

| Backend | Available | Unavailable | Failure mode |
|---|---|---|---|
| FlashAttention-2 | **24 / 24** | 0 | — |
| xFormers | **24 / 24** | 0 | — |
| FlashAttention-1 | **24 / 24** | 0 | — (forward sections succeed for hdim=128 too; only backward triggers the guard) |
| FlashAttention Triton | 12 / 24 | 12 | hdim=128 shared-memory `OutOfResources` (the same kernel handles forward and backward, so forward also fails) |
| PyTorch (reference) | 20 / 24 | 4 | seq = 16k skipped per paper protocol (4 configs total) |

## Why FA1 is 24/24 here but 12/24 in Fig 4 / Fig 6

The FA1 v1.0.9 `benchmark_all` runner calls forward → backward → combined in that fixed order. For hdim=128 configs, the forward call completes and emits `FlashAttention - Forward pass\n... ms` in stdout. The backward call then raises `RuntimeError: requires A100 or H100` before any backward timing is printed. As a result:

- The forward TFLOPs/s value for hdim=128 is captured.
- The backward and fwd+bwd values are missing.

`plot_a6000_figures.py` parses each stdout section independently, so the forward-only Fig 5 correctly shows FA1 hdim=128 bars while Fig 6 and Fig 4 mark them as `HW guard`.

See `../fa1_metric_availability/FA1_A6000_METRIC_AVAILABILITY.md` for the underlying rule.

## Failure marker legend (visible on the figure)

- grey hatch `///` + `SHMEM` → Triton SM86 shared-memory limit
- grey hatch `...` + `skip` → PyTorch seq > 8k paper protocol skip
- (`HW guard` and `OOM` markers do not appear in Fig 5; FA1 hdim=128 forward succeeds and no CUDA VRAM OOM was observed.)
