# Reproduce / Regenerate Guide

**Important: this repository is environment-sensitive. If the documented CUDA, PyTorch, Triton,
xFormers, FlashAttention, GPU architecture, and timing protocol are not matched, exact TFLOPs/s should
not be expected.**

This repository provides artifacts, scripts, environment notes, and command provenance. It does not
provide a one-command container that guarantees paper-exact throughput across toolchains.

## Environment documents

- A100 environment: [`environment/ENVIRONMENT_A100.md`](environment/ENVIRONMENT_A100.md)
- A6000 environment: [`environment/ENVIRONMENT_A6000.md`](environment/ENVIRONMENT_A6000.md)
- A100 commands: [`environment/COMMANDS_A100.md`](environment/COMMANDS_A100.md)
- A6000 commands: [`environment/COMMANDS_A6000.md`](environment/COMMANDS_A6000.md)

Observed requirement notes are available under [`environment/`](environment/). They are documentation,
not strict lockfiles.

## A100 reproduction commands

The A100 payload used:

- physical GPU 7 via `CUDA_VISIBLE_DEVICES=7`
- A100 SXM4 80GB, SM80
- FlashAttention-2 v2.0.0 / packaged `2.0.0.post1`
- PyTorch 2.1.2 + CUDA 12.1 runtime
- CUDA toolkit 12.4 for build
- Triton 2.1.0
- xFormers 0.0.23

The exact commands are preserved in [`environment/COMMANDS_A100.md`](environment/COMMANDS_A100.md).
The packaged scripts are under [`scripts/a100/`](scripts/a100/) and [`scripts/plotting/`](scripts/plotting/).

## A6000 portability commands

The A6000 payload used:

- physical GPU 7 via `CUDA_VISIBLE_DEVICES=7`
- RTX A6000 48GB, SM86
- separate FA2 and FA1 environments
- FA1 v1.0.9 built separately with `TORCH_CUDA_ARCH_LIST="8.6"`

The exact commands are preserved in [`environment/COMMANDS_A6000.md`](environment/COMMANDS_A6000.md).
The packaged scripts are under [`scripts/a6000/`](scripts/a6000/) and [`scripts/plotting/`](scripts/plotting/).

## Plot regeneration only

Plot regeneration is possible only if the raw result paths expected by the plotting scripts are available
or manually adjusted. The relevant scripts are:

- [`scripts/plotting/a100_plot_fig4_5.py`](scripts/plotting/a100_plot_fig4_5.py)
- [`scripts/plotting/a100_plot_overlay.py`](scripts/plotting/a100_plot_overlay.py)
- [`scripts/plotting/a100_analyze_variability.py`](scripts/plotting/a100_analyze_variability.py)
- [`scripts/plotting/a100_analyze_dtype_generalisation.py`](scripts/plotting/a100_analyze_dtype_generalisation.py)
- [`scripts/plotting/a100_analyze_fa1_extension.py`](scripts/plotting/a100_analyze_fa1_extension.py)
- [`scripts/plotting/a6000_plot_figures.py`](scripts/plotting/a6000_plot_figures.py)

No script was executed during this packaging step.

## Raw evidence

- A100 raw evidence: [`results_raw/a100/`](results_raw/a100/)
- A6000 raw evidence: [`results_raw/a6000/`](results_raw/a6000/)
- Logs: [`logs/`](logs/)
