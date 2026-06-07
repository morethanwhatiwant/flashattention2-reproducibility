# Limitations

This repository is intentionally explicit about what was not reproduced.

## Not reproduced

- Table 1 end-to-end GPT training was not reproduced.
- H100 result was not reproduced.
- The A6000 run is not an H100 substitute; it is a portability check on a realistic lab GPU.

## Partial / representative checks

- The repeated-run check used 4 representative configurations, not the full 24-config grid.
- The BF16 check was a representative-configuration sanity check, not a full-grid dtype reproduction.
- FA1 on A6000 has metric-level availability. Missing hdim128 backward and forward+backward bars should be
  reported as unavailable, not silently dropped.

## Numerical fragility

Artifact/protocol/toolchain factors were identified as numerical fragility sources, but not fully isolated
as causal ablations. Sensitive factors include:

- timing protocol and repeat aggregation,
- PyTorch/Triton/xFormers version and backend path,
- kernel selection/autotuning,
- GPU execution path and server-level clock/thermal behavior,
- released-code backports required for the benchmark to run.

## A6000 Triton limitation

A6000 Triton hdim=128 failure is a baseline portability limitation caused by per-block shared-memory capacity,
not an FA2 correctness issue and not total VRAM OOM.

See [`notes/triton_shared_memory_failure.md`](notes/triton_shared_memory_failure.md).
