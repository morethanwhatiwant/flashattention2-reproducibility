# Patches / modified files — notes

This folder collects files that are **not part of the upstream FA2 v2.0.0 release** but were added or modified during the A6000 portability work.

The FA2 paper source itself (`flash_attn/` package contents from the v2.0.0 release) is NOT modified in this package — only the auxiliary `benchmark_backport_v203.py` is added at `flash_attn/utils/benchmark_backport_v203.py` in the working copy.

## benchmark_backport_v203.py

### Why it exists

The FA2 v2.0.0 release file `benchmarks/benchmark_causal.py` (line 9) imports:

```python
from flash_attn.utils.benchmark import benchmark_forward, benchmark_backward, \
                                       benchmark_combined, benchmark_all, \
                                       benchmark_fwd_bwd, pytorch_profiler
```

…but `benchmark_fwd_bwd` is **missing** from v2.0.0 `flash_attn/utils/benchmark.py`. It was added in a later release (v2.0.3, commit `50ca234` by Tri Dao). Running v2.0.0 `benchmark_causal.py` as-is therefore raises `ImportError`.

### What was done

The function was **copied verbatim from v2.0.3** into a separate file `benchmark_backport_v203.py` placed alongside the v2.0.0 `benchmark.py`. The original v2.0.0 `benchmark.py` is NOT modified. Our A6000 benchmark scripts (`scripts/benchmark_causal_a6000.py` and `scripts/smoke_a6000.py`) import from the backport file directly:

```python
from flash_attn.utils.benchmark_backport_v203 import benchmark_fwd_bwd
```

### Provenance

- Source: FA2 v2.0.3 release, `flash_attn/utils/benchmark.py`, commit `50ca234`, author Tri Dao
- Copied unchanged — line-for-line verbatim
- Added to: `flash_attn/utils/benchmark_backport_v203.py` (working copy)

This is a strict additive change; no FA2 v2.0.0 file was edited.
