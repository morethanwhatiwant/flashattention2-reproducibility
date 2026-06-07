# Ranking Stability — FP16 vs BF16 (fwd+bwd TFLOPs/s)

Question: does FA2 stay #1 under BF16? Does the ranking change?


## `noncausal_d64_seq512`

| dtype | ranking (fastest → slowest) |
|---|---|
| FP16 | Flash(110.5) > Triton(83.6) > xformers(61.6) > Pytorch(33.0) |
| BF16 | Flash(110.6) > Triton(77.0) > xformers(61.3) > Pytorch(33.4) |

→ **ranking unchanged**: `Flash > Triton > xformers > Pytorch`

→ **FA2 (Flash) remains #1 in both dtypes** ✅

## `noncausal_d64_seq2048`

| dtype | ranking (fastest → slowest) |
|---|---|
| FP16 | Flash(156.0) > Triton(98.0) > xformers(73.9) > Pytorch(42.1) |
| BF16 | Flash(157.5) > Triton(93.7) > xformers(73.7) > Pytorch(41.9) |

→ **ranking unchanged**: `Flash > Triton > xformers > Pytorch`

→ **FA2 (Flash) remains #1 in both dtypes** ✅

## `causal_d64_seq16384`

| dtype | ranking (fastest → slowest) |
|---|---|
| FP16 | Flash(169.5) > Triton(82.0) > xformers(66.4) |
| BF16 | Flash(171.3) > Triton(80.5) > xformers(66.2) |

→ **ranking unchanged**: `Flash > Triton > xformers`

→ **FA2 (Flash) remains #1 in both dtypes** ✅

## `causal_d128_seq16384`

| dtype | ranking (fastest → slowest) |
|---|---|
| FP16 | Flash(185.0) > xformers(81.7) > Triton(80.2) |
| BF16 | Flash(186.7) > xformers(88.9) > Triton(77.2) |

→ **ranking unchanged**: `Flash > xformers > Triton`

→ **FA2 (Flash) remains #1 in both dtypes** ✅

## Overall conclusion

→ **All 4 configs: ranking unchanged between FP16 and BF16**. dtype generalisation success.
