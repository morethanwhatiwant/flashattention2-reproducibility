# BF16 / FP16 Throughput Ratio

Same config & backend & metric. ratio > 1 → BF16 faster than FP16. ratio < 1 → BF16 slower.


## fwd

| config_name | backend | FP16_TFLOPs | BF16_TFLOPs | BF16/FP16 |
|---|---|---|---|---|
| `noncausal_d64_seq512` | Pytorch | 27.47 | 29.05 | 1.058 |
| `noncausal_d64_seq512` | Flash | 168.68 | 168.23 | 0.997 |
| `noncausal_d64_seq512` | Triton | 163.43 | 140.91 | 0.862 |
| `noncausal_d64_seq512` | xformers | 87.52 | 87.96 | 1.005 |
| `noncausal_d64_seq2048` | Pytorch | 34.57 | 33.99 | 0.983 |
| `noncausal_d64_seq2048` | Flash | 184.24 | 185.71 | 1.008 |
| `noncausal_d64_seq2048` | Triton | 175.78 | 157.56 | 0.896 |
| `noncausal_d64_seq2048` | xformers | 92.35 | 92.36 | 1.000 |
| `causal_d64_seq16384` | Pytorch | nan | nan | nan |
| `causal_d64_seq16384` | Flash | 184.74 | 187.08 | 1.013 |
| `causal_d64_seq16384` | Triton | 165.75 | 148.80 | 0.898 |
| `causal_d64_seq16384` | xformers | 91.26 | 91.73 | 1.005 |
| `causal_d128_seq16384` | Pytorch | nan | nan | nan |
| `causal_d128_seq16384` | Flash | 190.23 | 191.46 | 1.006 |
| `causal_d128_seq16384` | Triton | 166.58 | 161.95 | 0.972 |
| `causal_d128_seq16384` | xformers | 114.29 | 115.31 | 1.009 |

## bwd

| config_name | backend | FP16_TFLOPs | BF16_TFLOPs | BF16/FP16 |
|---|---|---|---|---|
| `noncausal_d64_seq512` | Pytorch | 35.84 | 35.55 | 0.992 |
| `noncausal_d64_seq512` | Flash | 97.11 | 97.25 | 1.001 |
| `noncausal_d64_seq512` | Triton | 69.92 | 65.17 | 0.932 |
| `noncausal_d64_seq512` | xformers | 55.07 | 54.70 | 0.993 |
| `noncausal_d64_seq2048` | Pytorch | 46.11 | 46.18 | 1.001 |
| `noncausal_d64_seq2048` | Flash | 147.04 | 148.47 | 1.010 |
| `noncausal_d64_seq2048` | Triton | 83.25 | 80.65 | 0.969 |
| `noncausal_d64_seq2048` | xformers | 68.43 | 68.15 | 0.996 |
| `causal_d64_seq16384` | Pytorch | nan | nan | nan |
| `causal_d64_seq16384` | Flash | 164.07 | 165.73 | 1.010 |
| `causal_d64_seq16384` | Triton | 68.17 | 68.04 | 0.998 |
| `causal_d64_seq16384` | xformers | 59.85 | 59.61 | 0.996 |
| `causal_d128_seq16384` | Pytorch | nan | nan | nan |
| `causal_d128_seq16384` | Flash | 183.04 | 184.92 | 1.010 |
| `causal_d128_seq16384` | Triton | 66.42 | 63.86 | 0.961 |
| `causal_d128_seq16384` | xformers | 73.28 | 81.45 | 1.112 |

## fwdbwd

| config_name | backend | FP16_TFLOPs | BF16_TFLOPs | BF16/FP16 |
|---|---|---|---|---|
| `noncausal_d64_seq512` | Pytorch | 32.97 | 33.42 | 1.014 |
| `noncausal_d64_seq512` | Flash | 110.50 | 110.58 | 1.001 |
| `noncausal_d64_seq512` | Triton | 83.58 | 76.99 | 0.921 |
| `noncausal_d64_seq512` | xformers | 61.59 | 61.33 | 0.996 |
| `noncausal_d64_seq2048` | Pytorch | 42.10 | 41.89 | 0.995 |
| `noncausal_d64_seq2048` | Flash | 156.04 | 157.49 | 1.009 |
| `noncausal_d64_seq2048` | Triton | 97.98 | 93.72 | 0.956 |
| `noncausal_d64_seq2048` | xformers | 73.90 | 73.67 | 0.997 |
| `causal_d64_seq16384` | Pytorch | nan | nan | nan |
| `causal_d64_seq16384` | Flash | 169.49 | 171.32 | 1.011 |
| `causal_d64_seq16384` | Triton | 81.96 | 80.53 | 0.983 |
| `causal_d64_seq16384` | xformers | 66.38 | 66.23 | 0.998 |
| `causal_d128_seq16384` | Pytorch | nan | nan | nan |
| `causal_d128_seq16384` | Flash | 185.04 | 186.74 | 1.009 |
| `causal_d128_seq16384` | Triton | 80.20 | 77.23 | 0.963 |
| `causal_d128_seq16384` | xformers | 81.65 | 88.91 | 1.089 |
