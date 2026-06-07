# Ranking Stability — GPU 7 (fwd+bwd TFLOPs/s)

Each config across **3 runs** on **physical GPU 7**. Backend listed in descending TFLOPs/s order.


## `noncausal_d64_seq512`

| run | ranking (fastest → slowest) |
|---|---|
| 1 | Flash(97.0) > Triton(83.7) > xformers(61.8) > Pytorch(33.7) |
| 2 | Flash(101.5) > Triton(79.2) > xformers(61.8) > Pytorch(33.7) |
| 3 | Flash(96.9) > Triton(62.3) > xformers(52.6) > Pytorch(32.9) |

→ **ranking stable** across all 3 runs: `Flash > Triton > xformers > Pytorch`

## `noncausal_d64_seq2048`

| run | ranking (fastest → slowest) |
|---|---|
| 1 | Flash(155.6) > Triton(97.9) > xformers(73.8) > Pytorch(42.0) |
| 2 | Flash(155.5) > Triton(98.0) > xformers(72.7) > Pytorch(41.9) |
| 3 | Flash(155.3) > Triton(97.2) > xformers(73.5) > Pytorch(41.9) |

→ **ranking stable** across all 3 runs: `Flash > Triton > xformers > Pytorch`

## `causal_d64_seq16384`

| run | ranking (fastest → slowest) |
|---|---|
| 1 | Flash(169.4) > Triton(81.8) > xformers(66.4) |
| 2 | Flash(168.1) > Triton(81.7) > xformers(66.2) |
| 3 | Flash(167.4) > Triton(81.8) > xformers(66.2) |

→ **ranking stable** across all 3 runs: `Flash > Triton > xformers`

## `causal_d128_seq16384`

| run | ranking (fastest → slowest) |
|---|---|
| 1 | Flash(184.8) > xformers(80.1) > Triton(80.0) |
| 2 | Flash(184.5) > xformers(87.7) > Triton(80.4) |
| 3 | Flash(184.2) > xformers(87.8) > Triton(80.4) |

→ **ranking stable** across all 3 runs: `Flash > xformers > Triton`
