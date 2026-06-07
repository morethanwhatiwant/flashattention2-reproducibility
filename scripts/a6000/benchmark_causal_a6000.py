"""A6000 measurement copy of benchmark_causal_runnable.py.

Differences from original (= benchmark_causal_runnable.py):
- Each baseline measurement wrapped in try/except.
- Failures recorded in `status` dict with one of: 'ok', 'shmem_oom', 'oom', 'error'.
- Output filename: flash2_attn_time_a6000.plk (no A100 overwrite).
- Pickle contains (time_f, time_b, status) instead of (time_f, time_b).

Measurement protocol identical to A100 run (paper-faithful):
- inner repeats=30, dtype=fp16, bs_seqlen_vals, causal/headdim grid all unchanged.
- NO block size / num_stages tuning. If Triton fails on SM86, it fails on SM86.
"""
from functools import partial
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import traceback

from einops import rearrange, repeat

from flash_attn.utils.benchmark_backport_v203 import benchmark_forward, benchmark_backward, benchmark_combined, benchmark_all, benchmark_fwd_bwd, pytorch_profiler
from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func

from triton.ops.flash_attention import attention as attention_triton

try:
    from fav2 import flash_attn_qkvpacked_func as fav2_qkvpacked_func
    from fav2 import flash_attn_kvpacked_func as fav2_kvpacked_func
except ImportError:
    fav2_qkvpacked_func = None
    fav2_kvpacked_func = None

try:
    from flash_attn.fused_softmax import scaled_upper_triang_masked_softmax
except ImportError:
    scaled_upper_triang_masked_softmax = None


def attention_pytorch(qkv, dropout_p=0.0, causal=True):
    batch_size, seqlen, _, nheads, d = qkv.shape
    q, k, v = qkv.unbind(dim=2)
    q = rearrange(q, 'b t h d -> (b h) t d')
    k = rearrange(k, 'b s h d -> (b h) d s')
    softmax_scale = 1.0 / math.sqrt(d)
    scores = torch.empty(batch_size * nheads, seqlen, seqlen, dtype=qkv.dtype, device=qkv.device)
    scores = rearrange(torch.baddbmm(scores, q, k, beta=0, alpha=softmax_scale),
                       '(b h) t s -> b h t s', h=nheads)
    if causal:
        causal_mask = torch.triu(torch.full((seqlen, seqlen), -10000.0, device=scores.device), 1)
        scores = scores + causal_mask.to(dtype=scores.dtype)
    attention = torch.softmax(scores, dim=-1)
    attention_drop = F.dropout(attention, dropout_p)
    output = torch.einsum('bhts,bshd->bthd', attention_drop, v)
    return output.to(dtype=qkv.dtype)


def classify_exception(e):
    """Return one of 'shmem_oom', 'oom', 'error' based on exception type/message."""
    msg = str(e).lower()
    cls = type(e).__name__
    # Triton's OutOfResources with "shared memory" -> shmem_oom
    if 'outofresources' in cls.lower() or ('out of resource' in msg and 'shared memory' in msg):
        return 'shmem_oom'
    # CUDA VRAM OOM -> oom
    if 'outofmemoryerror' in cls.lower() or 'cuda out of memory' in msg or 'cuda error: out of memory' in msg:
        return 'oom'
    return 'error'


torch.manual_seed(0)
repeats = 30
batch_size = 2
seqlen = 8192
nheads = 12
headdim = 128
dropout_p = 0.1
causal = False
dtype = torch.float16
device = 'cuda'

print(f"[a6000] device={torch.cuda.get_device_name(0)}")
print(f"[a6000] torch={torch.__version__}, dtype={dtype}, repeats={repeats}")

flops = 4 * batch_size * seqlen ** 2 * nheads * headdim
ideal_a100_time = flops / 312 / 1e9
print(f"Ideal A100 fwd time: {ideal_a100_time:.3f}ms, bwd time: {ideal_a100_time * 2.5:.3f}ms")


def time_fwd_bwd(func, *args, **kwargs):
    time_f, time_b = benchmark_fwd_bwd(func, *args, **kwargs)
    return time_f[1].mean, time_b[1].mean


def safe_measure(label, key, func, *args, **kwargs):
    """Run a measurement; record (f, b, status) into time_f/time_b/status."""
    try:
        f, b = time_fwd_bwd(func, *args, **kwargs)
        time_f[key] = f
        time_b[key] = b
        status[key] = 'ok'
        print(f"    {label:9s} OK   fwd={f*1e3:.3f}ms bwd={b*1e3:.3f}ms")
        return f, b, 'ok'
    except Exception as e:
        st = classify_exception(e)
        time_f[key] = float('nan')
        time_b[key] = float('nan')
        status[key] = st
        err_msg[key] = f"{type(e).__name__}: {e}"
        print(f"    {label:9s} {st.upper()}: {type(e).__name__}: {str(e)[:100]}")
        # free up any leaked allocations before next baseline
        torch.cuda.empty_cache()
        return float('nan'), float('nan'), st


bs_seqlen_vals = [(32, 512), (16, 1024), (8, 2048), (4, 4096), (2, 8192), (1, 16384)]
causal_vals = [False, True]
headdim_vals = [64, 128]
dim = 2048
dropout_p = 0.0

time_f = {}
time_b = {}
status = {}
err_msg = {}

for causal in causal_vals:
    for headdim in headdim_vals:
        for batch_size, seqlen in bs_seqlen_vals:
            nheads = dim // headdim
            cfg = (causal, headdim, batch_size, seqlen)
            print(f"\n[a6000] config: causal={causal}, hdim={headdim}, bs={batch_size}, seq={seqlen}, heads={nheads}")

            # --- Flash ---
            try:
                qkv = torch.randn(batch_size, seqlen, 3, nheads, headdim, device=device, dtype=dtype, requires_grad=True)
                cu_seqlens = torch.arange(0, (batch_size + 1) * seqlen, step=seqlen, dtype=torch.int32, device=qkv.device)
                qkv_unpad = rearrange(qkv, 'b s ... -> (b s) ...').detach().requires_grad_(True)
                safe_measure("Flash", (cfg, "Flash"),
                             flash_attn_varlen_qkvpacked_func, qkv_unpad, cu_seqlens, seqlen, dropout_p,
                             causal=causal, repeats=repeats, verbose=False)
            except Exception as e:
                st = classify_exception(e)
                time_f[(cfg, "Flash")] = float('nan')
                time_b[(cfg, "Flash")] = float('nan')
                status[(cfg, "Flash")] = st
                err_msg[(cfg, "Flash")] = f"{type(e).__name__}: {e}"
                print(f"    Flash     {st.upper()} (setup): {type(e).__name__}: {str(e)[:100]}")
                torch.cuda.empty_cache()

            # --- Triton (two seq_parallel variants, take min bwd) ---
            try:
                q, k, v = [torch.randn(batch_size, nheads, seqlen, headdim, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
                f, b, st_a = safe_measure("Triton", (cfg, "Triton"),
                                          attention_triton, q, k, v, causal, headdim**(-0.5),
                                          False, repeats=repeats, verbose=False)
                # second variant (sequence_parallel=True) for bwd
                if st_a == 'ok':
                    try:
                        _, b0 = time_fwd_bwd(attention_triton, q, k, v, causal, headdim**(-0.5), True,
                                             repeats=repeats, verbose=False)
                        time_b[(cfg, "Triton")] = min(b, b0)
                    except Exception as e:
                        # fwd was OK with parallel=False, bwd parallel=True failed; keep b
                        print(f"    Triton    parallel=True variant failed: {type(e).__name__} (keeping parallel=False)")
                        torch.cuda.empty_cache()
            except Exception as e:
                st = classify_exception(e)
                time_f[(cfg, "Triton")] = float('nan')
                time_b[(cfg, "Triton")] = float('nan')
                status[(cfg, "Triton")] = st
                err_msg[(cfg, "Triton")] = f"{type(e).__name__}: {e}"
                print(f"    Triton    {st.upper()} (setup): {type(e).__name__}: {str(e)[:100]}")
                torch.cuda.empty_cache()

            # --- Pytorch (paper protocol: skip when seqlen > 8k) ---
            if seqlen <= 8 * 1024:
                try:
                    qkv = torch.randn(batch_size, seqlen, 3, nheads, headdim, device=device, dtype=dtype, requires_grad=True)
                    safe_measure("Pytorch", (cfg, "Pytorch"),
                                 attention_pytorch, qkv, dropout_p, causal=causal, repeats=repeats, verbose=False)
                except Exception as e:
                    st = classify_exception(e)
                    time_f[(cfg, "Pytorch")] = float('nan')
                    time_b[(cfg, "Pytorch")] = float('nan')
                    status[(cfg, "Pytorch")] = st
                    err_msg[(cfg, "Pytorch")] = f"{type(e).__name__}: {e}"
                    print(f"    Pytorch   {st.upper()} (setup): {type(e).__name__}: {str(e)[:100]}")
                    torch.cuda.empty_cache()
            else:
                time_f[(cfg, "Pytorch")] = float('nan')
                time_b[(cfg, "Pytorch")] = float('nan')
                status[(cfg, "Pytorch")] = 'skipped'
                print(f"    Pytorch   SKIPPED (seqlen > 8k, paper protocol)")

            # --- xformers ---
            try:
                q, k, v = [torch.randn(batch_size, seqlen, nheads, headdim, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
                import xformers.ops as xops
                safe_measure("xformers", (cfg, "xformers"),
                             xops.memory_efficient_attention, q, k, v,
                             attn_bias=xops.LowerTriangularMask() if causal else None,
                             op=(xops.fmha.cutlass.FwOp, xops.fmha.cutlass.BwOp),
                             repeats=repeats, verbose=False)
            except Exception as e:
                st = classify_exception(e)
                time_f[(cfg, "xformers")] = float('nan')
                time_b[(cfg, "xformers")] = float('nan')
                status[(cfg, "xformers")] = st
                err_msg[(cfg, "xformers")] = f"{type(e).__name__}: {e}"
                print(f"    xformers  {st.upper()} (setup): {type(e).__name__}: {str(e)[:100]}")
                torch.cuda.empty_cache()


import pickle
out_path = 'flash2_attn_time_a6000.plk'
with open(out_path, 'wb') as fp:
    pickle.dump((time_f, time_b, status, err_msg), fp, protocol=pickle.HIGHEST_PROTOCOL)
print(f"\n[a6000] saved to {out_path}")

# Summary
from collections import Counter
counts = Counter(status.values())
print("\n[a6000] status summary:")
for s, n in sorted(counts.items()):
    print(f"  {s:12s} {n}")
print(f"  total      {sum(counts.values())}")
