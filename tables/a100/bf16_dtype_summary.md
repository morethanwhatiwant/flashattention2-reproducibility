# Dtype Generalisation Summary (FP16 vs BF16)

- FP16 outer runs: **1**
- BF16 outer runs: **1**
- Inner repeats: 30 (paper default)
- Physical GPU 7

## Configs

| config_name | causal | hdim | batch | seqlen | note |
|---|---|---|---|---|---|
| `noncausal_d64_seq512` | False | 64 | 32 | 512 | Short seq — variability hotspot |
| `noncausal_d64_seq2048` | False | 64 | 8 | 2048 | Middle anchor — paper Fig 5 reference point |
| `causal_d64_seq16384` | True | 64 | 1 | 16384 | Long seq + causal — PT OOM expected |
| `causal_d128_seq16384` | True | 128 | 1 | 16384 | Long seq + hdim=128 — PT OOM expected |

## TFLOPs/s — fwd

| config_name | backend | FP16 | BF16 | FP16 status | BF16 status |
|---|---|---|---|---|---|
| `noncausal_d64_seq512` | Pytorch | 27.47 | 29.05 | ok | ok |
| `noncausal_d64_seq512` | Flash | 168.68 | 168.23 | ok | ok |
| `noncausal_d64_seq512` | Triton | 163.43 | 140.91 | ok | ok |
| `noncausal_d64_seq512` | xformers | 87.52 | 87.96 | ok | ok |
| `noncausal_d64_seq2048` | Pytorch | 34.57 | 33.99 | ok | ok |
| `noncausal_d64_seq2048` | Flash | 184.24 | 185.71 | ok | ok |
| `noncausal_d64_seq2048` | Triton | 175.78 | 157.56 | ok | ok |
| `noncausal_d64_seq2048` | xformers | 92.35 | 92.36 | ok | ok |
| `causal_d64_seq16384` | Pytorch | nan | nan | skipped | skipped |
| `causal_d64_seq16384` | Flash | 184.74 | 187.08 | ok | ok |
| `causal_d64_seq16384` | Triton | 165.75 | 148.80 | ok | ok |
| `causal_d64_seq16384` | xformers | 91.26 | 91.73 | ok | ok |
| `causal_d128_seq16384` | Pytorch | nan | nan | skipped | skipped |
| `causal_d128_seq16384` | Flash | 190.23 | 191.46 | ok | ok |
| `causal_d128_seq16384` | Triton | 166.58 | 161.95 | ok | ok |
| `causal_d128_seq16384` | xformers | 114.29 | 115.31 | ok | ok |

## TFLOPs/s — bwd

| config_name | backend | FP16 | BF16 | FP16 status | BF16 status |
|---|---|---|---|---|---|
| `noncausal_d64_seq512` | Pytorch | 35.84 | 35.55 | ok | ok |
| `noncausal_d64_seq512` | Flash | 97.11 | 97.25 | ok | ok |
| `noncausal_d64_seq512` | Triton | 69.92 | 65.17 | ok | ok |
| `noncausal_d64_seq512` | xformers | 55.07 | 54.70 | ok | ok |
| `noncausal_d64_seq2048` | Pytorch | 46.11 | 46.18 | ok | ok |
| `noncausal_d64_seq2048` | Flash | 147.04 | 148.47 | ok | ok |
| `noncausal_d64_seq2048` | Triton | 83.25 | 80.65 | ok | ok |
| `noncausal_d64_seq2048` | xformers | 68.43 | 68.15 | ok | ok |
| `causal_d64_seq16384` | Pytorch | nan | nan | skipped | skipped |
| `causal_d64_seq16384` | Flash | 164.07 | 165.73 | ok | ok |
| `causal_d64_seq16384` | Triton | 68.17 | 68.04 | ok | ok |
| `causal_d64_seq16384` | xformers | 59.85 | 59.61 | ok | ok |
| `causal_d128_seq16384` | Pytorch | nan | nan | skipped | skipped |
| `causal_d128_seq16384` | Flash | 183.04 | 184.92 | ok | ok |
| `causal_d128_seq16384` | Triton | 66.42 | 63.86 | ok | ok |
| `causal_d128_seq16384` | xformers | 73.28 | 81.45 | ok | ok |

## TFLOPs/s — fwdbwd

| config_name | backend | FP16 | BF16 | FP16 status | BF16 status |
|---|---|---|---|---|---|
| `noncausal_d64_seq512` | Pytorch | 32.97 | 33.42 | ok | ok |
| `noncausal_d64_seq512` | Flash | 110.50 | 110.58 | ok | ok |
| `noncausal_d64_seq512` | Triton | 83.58 | 76.99 | ok | ok |
| `noncausal_d64_seq512` | xformers | 61.59 | 61.33 | ok | ok |
| `noncausal_d64_seq2048` | Pytorch | 42.10 | 41.89 | ok | ok |
| `noncausal_d64_seq2048` | Flash | 156.04 | 157.49 | ok | ok |
| `noncausal_d64_seq2048` | Triton | 97.98 | 93.72 | ok | ok |
| `noncausal_d64_seq2048` | xformers | 73.90 | 73.67 | ok | ok |
| `causal_d64_seq16384` | Pytorch | nan | nan | skipped | skipped |
| `causal_d64_seq16384` | Flash | 169.49 | 171.32 | ok | ok |
| `causal_d64_seq16384` | Triton | 81.96 | 80.53 | ok | ok |
| `causal_d64_seq16384` | xformers | 66.38 | 66.23 | ok | ok |
| `causal_d128_seq16384` | Pytorch | nan | nan | skipped | skipped |
| `causal_d128_seq16384` | Flash | 185.04 | 186.74 | ok | ok |
| `causal_d128_seq16384` | Triton | 80.20 | 77.23 | ok | ok |
| `causal_d128_seq16384` | xformers | 81.65 | 88.91 | ok | ok |
