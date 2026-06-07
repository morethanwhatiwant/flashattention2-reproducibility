# Variability Check (GPU 7) Summary

- Number of outer runs: **3**
- Inner repeats: **30** (paper default, Timer.timeit(30).mean)
- dtype: fp16, hidden_dim=2048, total_tokens=16k (paper protocol)
- Physical GPU: **7** (CUDA_VISIBLE_DEVICES=7)

## Configs

| config_name | causal | hdim | batch | seqlen | note |
|---|---|---|---|---|---|
| `causal_d128_seq16384` | True | 128 | 1 | 16384 | Long sequence + larger hdim — PT OOM expected |
| `causal_d64_seq16384` | True | 64 | 1 | 16384 | Long sequence + causal — PT OOM expected (paper Fig 5(c) OOM cell) |
| `noncausal_d64_seq2048` | False | 64 | 8 | 2048 | Middle point — good paper comparison anchor |
| `noncausal_d64_seq512` | False | 64 | 32 | 512 | Short sequence — Triton/FA2 gap was unusual at this point in Fig 5(a) |

## Mean ± Std (TFLOPs/s)

### fwd

| config_name | backend | mean_TFLOPs | std_TFLOPs | CV % | n |
|---|---|---|---|---|---|
| `causal_d128_seq16384` | Flash | 189.76 | 1.145 | 0.60% | 3 |
| `causal_d128_seq16384` | Pytorch | nan | nan | nan | 0 |
| `causal_d128_seq16384` | Triton | 164.94 | 0.508 | 0.31% | 3 |
| `causal_d128_seq16384` | xformers | 113.66 | 0.485 | 0.43% | 3 |
| `causal_d64_seq16384` | Flash | 182.70 | 2.381 | 1.30% | 3 |
| `causal_d64_seq16384` | Pytorch | nan | nan | nan | 0 |
| `causal_d64_seq16384` | Triton | 164.65 | 0.667 | 0.40% | 3 |
| `causal_d64_seq16384` | xformers | 90.71 | 0.547 | 0.60% | 3 |
| `noncausal_d64_seq2048` | Flash | 184.40 | 0.394 | 0.21% | 3 |
| `noncausal_d64_seq2048` | Pytorch | 34.23 | 0.143 | 0.42% | 3 |
| `noncausal_d64_seq2048` | Triton | 175.33 | 0.792 | 0.45% | 3 |
| `noncausal_d64_seq2048` | xformers | 90.42 | 1.839 | 2.03% | 3 |
| `noncausal_d64_seq512` | Flash | 140.01 | 0.084 | 0.06% | 3 |
| `noncausal_d64_seq512` | Pytorch | 28.76 | 1.101 | 3.83% | 3 |
| `noncausal_d64_seq512` | Triton | 125.68 | 65.133 | 51.82% | 3 |
| `noncausal_d64_seq512` | xformers | 74.70 | 23.165 | 31.01% | 3 |

### bwd

| config_name | backend | mean_TFLOPs | std_TFLOPs | CV % | n |
|---|---|---|---|---|---|
| `causal_d128_seq16384` | Flash | 182.45 | 0.464 | 0.25% | 3 |
| `causal_d128_seq16384` | Pytorch | nan | nan | nan | 0 |
| `causal_d128_seq16384` | Triton | 66.59 | 0.223 | 0.33% | 3 |
| `causal_d128_seq16384` | xformers | 77.50 | 5.116 | 6.60% | 3 |
| `causal_d64_seq16384` | Flash | 163.14 | 0.854 | 0.52% | 3 |
| `causal_d64_seq16384` | Pytorch | nan | nan | nan | 0 |
| `causal_d64_seq16384` | Triton | 68.06 | 0.032 | 0.05% | 3 |
| `causal_d64_seq16384` | xformers | 59.81 | 0.040 | 0.07% | 3 |
| `noncausal_d64_seq2048` | Flash | 146.27 | 0.119 | 0.08% | 3 |
| `noncausal_d64_seq2048` | Pytorch | 46.08 | 0.038 | 0.08% | 3 |
| `noncausal_d64_seq2048` | Triton | 83.01 | 0.341 | 0.41% | 3 |
| `noncausal_d64_seq2048` | xformers | 68.16 | 0.256 | 0.38% | 3 |
| `noncausal_d64_seq512` | Flash | 88.02 | 2.914 | 3.31% | 3 |
| `noncausal_d64_seq512` | Pytorch | 35.79 | 0.068 | 0.19% | 3 |
| `noncausal_d64_seq512` | Triton | 68.15 | 2.243 | 3.29% | 3 |
| `noncausal_d64_seq512` | xformers | 55.06 | 0.304 | 0.55% | 3 |

### fwdbwd

| config_name | backend | mean_TFLOPs | std_TFLOPs | CV % | n |
|---|---|---|---|---|---|
| `causal_d128_seq16384` | Flash | 184.48 | 0.300 | 0.16% | 3 |
| `causal_d128_seq16384` | Pytorch | nan | nan | nan | 0 |
| `causal_d128_seq16384` | Triton | 80.27 | 0.198 | 0.25% | 3 |
| `causal_d128_seq16384` | xformers | 85.20 | 4.385 | 5.15% | 3 |
| `causal_d64_seq16384` | Flash | 168.28 | 1.008 | 0.60% | 3 |
| `causal_d64_seq16384` | Pytorch | nan | nan | nan | 0 |
| `causal_d64_seq16384` | Triton | 81.76 | 0.075 | 0.09% | 3 |
| `causal_d64_seq16384` | xformers | 66.26 | 0.113 | 0.17% | 3 |
| `noncausal_d64_seq2048` | Flash | 155.46 | 0.167 | 0.11% | 3 |
| `noncausal_d64_seq2048` | Pytorch | 41.93 | 0.072 | 0.17% | 3 |
| `noncausal_d64_seq2048` | Triton | 97.71 | 0.404 | 0.41% | 3 |
| `noncausal_d64_seq2048` | xformers | 73.32 | 0.553 | 0.75% | 3 |
| `noncausal_d64_seq512` | Flash | 98.45 | 2.603 | 2.64% | 3 |
| `noncausal_d64_seq512` | Pytorch | 33.45 | 0.473 | 1.41% | 3 |
| `noncausal_d64_seq512` | Triton | 75.07 | 11.290 | 15.04% | 3 |
| `noncausal_d64_seq512` | xformers | 58.74 | 5.329 | 9.07% | 3 |
