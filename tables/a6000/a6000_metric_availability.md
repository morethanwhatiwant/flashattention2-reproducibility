# A6000 metric availability summary

- total entries: **360** (3 figures × 5 backends × 24 configs)
- available: **288**
- unavailable: **72**

## available / unavailable by backend

| backend | available | unavailable | total |
|---|---|---|---|
| PyTorch | 60 | 12 | 72 |
| FlashAttention-1 | 48 | 24 | 72 |
| xFormers | 72 | 0 | 72 |
| FlashAttention Triton | 36 | 36 | 72 |
| FlashAttention-2 | 72 | 0 | 72 |

## unavailable reason counts (by backend × status)

| backend | status | count |
|---|---|---|
| FlashAttention Triton | `shmem_oom` | 36 |
| FlashAttention-1 | `hardware_required` | 24 |
| PyTorch | `skipped` | 12 |

## FA1 hdim=128 metric availability (12 configs × 3 metrics = 36 entries)

| metric | available | unavailable |
|---|---|---|
| fwd | 12 | 0 |
| bwd | 0 | 12 |
| fwd_bwd | 0 | 12 |

## FA1 hdim=64 metric availability (reference, 12 configs × 3 metrics = 36 entries)

| metric | available | unavailable |
|---|---|---|
| fwd | 12 | 0 |
| bwd | 12 | 0 |
| fwd_bwd | 12 | 0 |
