# FA1 Extension Summary (FP16 ×3 mean±std + BF16 ×1)

- FP16 outer runs: 3
- BF16 outer runs: 1
- Inner repeats: 30 (paper default)
- GPU: physical GPU 7
- FA1 venv: ~/flash-attention-fa1/.venv (flash_attn==1.0.9)

## Configs

| config_name | causal | hdim | batch | seqlen |
|---|---|---|---|---|
| `noncausal_d64_seq512` | False | 64 | 32 | 512 |
| `noncausal_d64_seq2048` | False | 64 | 8 | 2048 |
| `causal_d64_seq16384` | True | 64 | 1 | 16384 |
| `causal_d128_seq16384` | True | 128 | 1 | 16384 |

## FA1 FP16 — mean ± std (3 outer runs)

| config_name | fwd (TFLOPs) | bwd | fwdbwd | CV% (fwdbwd) |
|---|---|---|---|---|
| `noncausal_d64_seq512` | 78.23 ± 0.012 | 71.02 ± 4.709 | 72.90 ± 3.516 | 4.82% |
| `noncausal_d64_seq2048` | 95.04 ± 0.831 | 100.44 ± 0.132 | 98.84 ± 0.225 | 0.23% |
| `causal_d64_seq16384` | 91.42 ± 0.133 | 97.73 ± 0.018 | 95.84 ± 0.033 | 0.03% |
| `causal_d128_seq16384` | 70.85 ± 0.232 | 87.31 ± 0.231 | 81.88 ± 0.221 | 0.27% |

## FA1 BF16 (1 run) + FP16 vs BF16 ratio

| config_name | FP16 fwdbwd (mean) | BF16 fwdbwd | BF16/FP16 | BF16 status |
|---|---|---|---|---|
| `noncausal_d64_seq512` | 72.90 | 71.08 | 0.975 | ok |
| `noncausal_d64_seq2048` | 98.84 | 97.19 | 0.983 | ok |
| `causal_d64_seq16384` | 95.84 | 96.06 | 1.002 | ok |
| `causal_d128_seq16384` | 81.88 | 82.42 | 1.007 | ok |
