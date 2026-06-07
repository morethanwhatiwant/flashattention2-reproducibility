# FlashAttention-2 Reproducibility Study

This repository contains the artifacts for a course reproducibility project on:

**FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning**

## For reviewers

Recommended reading order:

1. [`RESULTS.md`](RESULTS.md) — main reproduced results and portability findings
2. [`figures/`](figures/) — curated plots
3. [`tables/`](tables/) — summary tables and CSV evidence
4. [`REPRODUCE.md`](REPRODUCE.md) — environments and commands
5. [`LIMITATIONS.md`](LIMITATIONS.md) — what was not reproduced and why
6. [`results_raw/`](results_raw/) and [`logs/`](logs/) — raw evidence

## Scope

Main reproduction:

- A100 SXM4 80GB
- FlashAttention-2 v2.0.0 / packaged version `2.0.0.post1`
- FP16
- sequence length 512–16k
- head dimension 64/128
- causal and non-causal settings
- baselines: PyTorch, FlashAttention-1, xFormers, Triton, FlashAttention-2

Out of scope:

- Table 1 end-to-end GPT training
- H100 reproduction

## Main conclusion

The central A100 performance trend of FlashAttention-2 was reproduced:

- FA2 ranked above PyTorch / FA1 / xFormers in the main reproduced grid.
- Long-sequence behavior remained strong.
- Backward-side advantage was the most stable.

However, exact TFLOPs/s and the FA2–Triton margin were sensitive to:

- benchmark artifact details,
- timing protocol,
- toolchain and backend paths,
- hardware execution path.

Therefore, this repository treats the reproduction as **claim-level trend reproduction**, not
paper-exact numerical matching.

## A6000 portability check

H100 was unavailable. A6000 was used as a realistic lab-GPU portability check, not as H100 reproduction.

Key findings:

- FA2 completed the A6000 grid: 24/24.
- xFormers completed: 24/24.
- PyTorch was partial.
- Triton failed on hdim=128 due to SM86 shared-memory capacity.
- FA1 was measured separately and had metric-dependent availability.

## Repository layout

```text
flashattention2-reproducibility/
  README.md
  RESULTS.md
  REPRODUCE.md
  LIMITATIONS.md
  MANIFEST.md

  figures/       # reviewer-facing plots
  tables/        # reviewer-facing CSV/Markdown summaries
  scripts/       # benchmark, analysis, and plotting scripts split by hardware target
  results_raw/   # raw evidence from A100/A6000 payloads
  logs/          # run logs and environment snapshots
  environment/   # hardware/software environment and command documentation
  notes/         # scope, limitations, failure explanations, provenance
```

## Quick navigation

- A100 main figures: [`figures/a100/`](figures/a100/)
- A6000 portability figures: [`figures/a6000/`](figures/a6000/)
- A100 summary tables: [`tables/a100/`](tables/a100/)
- A6000 summary tables: [`tables/a6000/`](tables/a6000/)
- Exact command notes: [`environment/COMMANDS_A100.md`](environment/COMMANDS_A100.md), [`environment/COMMANDS_A6000.md`](environment/COMMANDS_A6000.md)
- Known limitations: [`LIMITATIONS.md`](LIMITATIONS.md)
