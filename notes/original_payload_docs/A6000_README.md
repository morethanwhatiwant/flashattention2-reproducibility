# FlashAttention-2 A6000 Portability Artifact

## Purpose

This package contains the A6000 portability-check artifacts for the FlashAttention-2 reproducibility project.

## Important clarification

**This is not H100 reproduction.** H100 was unavailable. A6000 was used as a realistic lab-GPU portability check.

## Scope

- Same benchmark grid/protocol as the paper Figure 4/5/6 (24 configs: 6 seqlens × 2 head_dim × 2 causal) where possible.
- Focus: backend availability, portability, and hardware-specific failure modes.
- Not a paper-exact reproduction. Absolute TFLOPs/s on A6000 are not directly comparable to A100.

## Hardware

- **GPU**: NVIDIA RTX A6000 48GB
- **CUDA architecture**: SM86

## Main results

| Backend | Configs completed | Status | Failure mode |
|---|---|---|---|
| FlashAttention-2 | **24 / 24** | PASSED | — |
| xFormers | **24 / 24** | PASSED | — |
| FlashAttention-1 | 12 / 24 (config-level); forward 24/24 metric-level | PARTIAL | Hardware guard on hdim=128 backward |
| Triton (`triton.ops.flash_attention`) | 12 / 24 | FAILED | Shared-memory limit on hdim=128 |
| PyTorch (reference) | 20 / 24 | SKIPPED | Paper protocol skip for seq > 8k |

FA1 was measured separately (FA1 v1.0.9 has its own runtime guard at hdim > 64 for backward). On A6000 forward kernels still execute for hdim=128, but the backward kernel raises `RuntimeError: requires A100 or H100`.

## Critical finding

Triton hdim=128 failure was caused by **per-block shared-memory requirement exceeding SM86 capacity**:

| Quantity | Value |
|---|---|
| Required shared memory (Triton hdim=128) | **163,842 B (≈160 KB)** |
| A6000 SM86 per-SM shared-memory limit | **101,376 B (≈99 KB)** |
| A100 SM80 per-SM shared-memory limit | **~164 KB** |

This is **not VRAM OOM** and **cannot be fixed by reducing batch size** — the failure is in the per-block kernel configuration. See `results/triton_failure/TRITON_SHARED_MEMORY_FAILURE.md` for details.

## Directory layout

```
fa2_a6000_portability_github_package/
├── README.md                     # this file
├── MANIFEST.md                   # per-file inventory
├── ENVIRONMENT.md                # exact environment snapshot
├── COMMANDS.md                   # commands used to reproduce
├── scripts/                      # measurement + plot scripts
├── patches_or_modified_files/    # backports applied for v2.0.0 release fixes
├── results/
│   ├── figure4_fwd_bwd/          # Figure 4 (forward + backward throughput) metadata
│   ├── figure5_forward/          # Figure 5 (forward-only throughput) metadata
│   ├── figure6_backward/         # Figure 6 (backward-only throughput) metadata
│   ├── backend_status/           # per-(figure, backend, config) availability tables
│   ├── fa1_metric_availability/  # FA1 separate measurement (configs, raw, summary)
│   └── triton_failure/           # Triton shared-memory failure evidence
├── plots/                        # final figure PNGs used in presentation
├── logs/                         # sweep logs, env_info, build log, GPU snapshots
└── notes/                        # JOURNEY notes (project narrative)
```

## Quick-start (read order)

1. `README.md` (you are here)
2. `ENVIRONMENT.md` — what software/hardware was used
3. `results/backend_status/a6000_metric_availability.md` — the central availability table
4. `results/triton_failure/TRITON_SHARED_MEMORY_FAILURE.md` — root-cause of the largest failure mode
5. `plots/fig4_a6000_reproduction.png`, `plots/fig5_a6000_reproduction.png`, `plots/fig6_a6000_reproduction.png` — the actual figures used in the presentation
6. `notes/JOURNEY3_a6000_main_sweep.md`, `notes/JOURNEY4_a6000_fa1_extension.md` — full project narrative including reproducibility lessons
