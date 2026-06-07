# Reproduction Scope

## What was reproduced

This project reproduced the kernel-level benchmark claims corresponding to FlashAttention-2 Figures 4–6
on A100 SXM4 80GB using FP16, sequence lengths 512–16k, head dimensions 64/128, and causal/non-causal settings.

The reproduced claim is interpreted at the trend level: FA2 should remain the strongest or most robust backend
in the main reproduced setting, especially for long sequences and backward-side behavior.

## What was not reproduced

- Table 1 end-to-end GPT training was not reproduced.
- H100 reproduction was not performed.
- Exact paper TFLOPs/s matching was not claimed.

## Extension / portability check

A6000 was used as a portability check because H100 was unavailable. A6000 evidence is useful for showing
backend availability and failure modes on a realistic lab GPU, but it is not paper-exact reproduction.

## What “reproduced” means here

“Reproduced” means the central performance trend was recovered under a documented environment and timing protocol.
It does not mean exact numerical identity with the paper.
