# patches_or_modified_files/

## What's in here

Only files that **differ from** or **are added to** the FlashAttention-2 v2.0.0 paper release upstream.

## Files

### `benchmark_backport_v203.py`

Verbatim backport of the four benchmarking helpers from FA2 v2.0.3 source:

- `benchmark_forward(fn, *inputs, repeats=10, ...)` — wraps a forward pass in `torch.utils.benchmark.Timer.timeit(repeats)`.
- `benchmark_backward(fn, *inputs, grad=None, repeats=10, ...)` — same, for the backward pass.
- `benchmark_combined(fn, ...)` — forward + backward in one timed callable.
- `benchmark_fwd_bwd(fn, ...)` — returns `(timer_forward, timer_combined)`.

### Why this file is here

FA2 v2.0.0 (`benchmarks/benchmark_causal.py`) imports `benchmark_fwd_bwd`:

```python
from src.utils.benchmark import benchmark_forward, benchmark_backward, benchmark_combined, benchmark_all, benchmark_fwd_bwd, pytorch_profiler
```

But:

1. The `src.utils` import path does not exist on a fresh clone of the v2.0.0 repo (it appears to refer to an in-development monorepo path that was not shipped with the release).
2. `benchmark_fwd_bwd` is **not present** in the v2.0.0 `flash_attn/utils/benchmark.py`. It was introduced later, in v2.0.3.

Without this helper the sweep cannot collect the forward+backward combined time, which is required for Figure 4 (and useful as a sanity check for Figures 5/6).

### Where this file goes

Drop it under the v2.0.0 repo at:

```
<fa2_v2.0.0_repo>/flash_attn/utils/benchmark_backport_v203.py
```

Then import as:

```python
from flash_attn.utils.benchmark_backport_v203 import benchmark_fwd_bwd
```

Our runnable copy (`scripts/benchmark_causal_runnable.py`) already does this.

## What is NOT here

The original `flash_attn/` Python source, `csrc/` C++/CUDA source, and compiled `.so` are **not** included — they are part of the upstream v2.0.0 release. To rebuild:

```bash
git clone --branch v2.0.0 https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
export TORCH_CUDA_ARCH_LIST="8.0"
export FLASH_ATTN_CUDA_ARCHS="80"
pip install -e . --no-build-isolation
```

See `../ENVIRONMENT.md` for the exact toolchain versions used here.
