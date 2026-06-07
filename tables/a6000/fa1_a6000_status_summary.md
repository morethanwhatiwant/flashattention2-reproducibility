# FA1 A6000 Phase 4 — status summary

- raw folder: `/nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/raw`
- total config measured: 24
- sweep start: 2026-06-04T14:09:41Z
- sweep end:   2026-06-04T14:25:15Z

## status count

| status | count |
|---|---|
| ok | 8 |
| flash_ok_pytorch_failed | 4 |
| hardware_required | 12 |
| shmem_oom | 0 |
| oom | 0 |
| timeout | 0 |
| error | 0 |
| unknown | 0 |
| **total** | **24** |

## ok config 목록

| idx | filename | batch | nheads | hdim | seqlen | causal |
|---|---|---|---|---|---|---|
| 01 | `config_01_seq512_h32_d64_noncausal.py` | 32 | 32 | 64 | 512 | False |
| 02 | `config_02_seq1024_h32_d64_noncausal.py` | 16 | 32 | 64 | 1024 | False |
| 03 | `config_03_seq2048_h32_d64_noncausal.py` | 8 | 32 | 64 | 2048 | False |
| 04 | `config_04_seq4096_h32_d64_noncausal.py` | 4 | 32 | 64 | 4096 | False |
| 13 | `config_13_seq512_h32_d64_causal.py` | 32 | 32 | 64 | 512 | True |
| 14 | `config_14_seq1024_h32_d64_causal.py` | 16 | 32 | 64 | 1024 | True |
| 15 | `config_15_seq2048_h32_d64_causal.py` | 8 | 32 | 64 | 2048 | True |
| 16 | `config_16_seq4096_h32_d64_causal.py` | 4 | 32 | 64 | 4096 | True |

## non-ok config 목록

| idx | filename | batch | nheads | hdim | seqlen | causal | exit_code | status | error |
|---|---|---|---|---|---|---|---|---|---|
| 05 | `config_05_seq8192_h32_d64_noncausal.py` | 2 | 32 | 64 | 8192 | False | 1 | `flash_ok_pytorch_failed` | `torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 8.00 GiB. GPU 0 has a total capacty of 47.40 GiB of w` |
| 06 | `config_06_seq16384_h32_d64_noncausal.py` | 1 | 32 | 64 | 16384 | False | 1 | `flash_ok_pytorch_failed` | `torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 GiB. GPU 0 has a total capacty of 47.40 GiB of ` |
| 07 | `config_07_seq512_h16_d128_noncausal.py` | 32 | 16 | 128 | 512 | False | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 08 | `config_08_seq1024_h16_d128_noncausal.py` | 16 | 16 | 128 | 1024 | False | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 09 | `config_09_seq2048_h16_d128_noncausal.py` | 8 | 16 | 128 | 2048 | False | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 10 | `config_10_seq4096_h16_d128_noncausal.py` | 4 | 16 | 128 | 4096 | False | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 11 | `config_11_seq8192_h16_d128_noncausal.py` | 2 | 16 | 128 | 8192 | False | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 12 | `config_12_seq16384_h16_d128_noncausal.py` | 1 | 16 | 128 | 16384 | False | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 17 | `config_17_seq8192_h32_d64_causal.py` | 2 | 32 | 64 | 8192 | True | 1 | `flash_ok_pytorch_failed` | `torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 8.00 GiB. GPU 0 has a total capacty of 47.40 GiB of w` |
| 18 | `config_18_seq16384_h32_d64_causal.py` | 1 | 32 | 64 | 16384 | True | 1 | `flash_ok_pytorch_failed` | `torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 GiB. GPU 0 has a total capacty of 47.40 GiB of ` |
| 19 | `config_19_seq512_h16_d128_causal.py` | 32 | 16 | 128 | 512 | True | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 20 | `config_20_seq1024_h16_d128_causal.py` | 16 | 16 | 128 | 1024 | True | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 21 | `config_21_seq2048_h16_d128_causal.py` | 8 | 16 | 128 | 2048 | True | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 22 | `config_22_seq4096_h16_d128_causal.py` | 4 | 16 | 128 | 4096 | True | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 23 | `config_23_seq8192_h16_d128_causal.py` | 2 | 16 | 128 | 8192 | True | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
| 24 | `config_24_seq16384_h16_d128_causal.py` | 1 | 16 | 128 | 16384 | True | 1 | `hardware_required` | `RuntimeError: FlashAttention backward for head dim > 64 requires A100 or H100 GPUs as the implementation needs a large a` |
