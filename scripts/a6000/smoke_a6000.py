"""A6000 smoke test: 1 config × 3 baselines (Flash / PT / xformers).
Triton excluded (already known to fail with shmem_oom on SM86).
Should complete in ~30s. Stop and report if any baseline fails.
"""
import math
import sys
import traceback

import torch
import torch.nn.functional as F
from einops import rearrange

from flash_attn.utils.benchmark_backport_v203 import benchmark_fwd_bwd
from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func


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


torch.manual_seed(0)
batch_size, seqlen, nheads, headdim = 32, 512, 32, 64
causal, dropout_p = False, 0.0
dtype, device, repeats = torch.float16, 'cuda', 5  # 5 reps for smoke

print(f"[smoke] device={torch.cuda.get_device_name(0)}")
print(f"[smoke] config: bs={batch_size}, seq={seqlen}, heads={nheads}, hdim={headdim}, causal={causal}")

results = {}

# --- Flash ---
try:
    qkv = torch.randn(batch_size, seqlen, 3, nheads, headdim, device=device, dtype=dtype, requires_grad=True)
    cu_seqlens = torch.arange(0, (batch_size + 1) * seqlen, step=seqlen, dtype=torch.int32, device=qkv.device)
    qkv_unpad = rearrange(qkv, 'b s ... -> (b s) ...').detach().requires_grad_(True)
    tf, tb = benchmark_fwd_bwd(flash_attn_varlen_qkvpacked_func, qkv_unpad, cu_seqlens, seqlen, dropout_p,
                                causal=causal, repeats=repeats, verbose=False)
    results['Flash'] = ('ok', tf[1].mean * 1e3, tb[1].mean * 1e3)
    print(f"[smoke] Flash    OK   fwd={tf[1].mean*1e3:.3f}ms bwd={tb[1].mean*1e3:.3f}ms")
except Exception as e:
    results['Flash'] = ('fail', str(e), traceback.format_exc())
    print(f"[smoke] Flash    FAIL: {type(e).__name__}: {e}")

# --- PyTorch ---
try:
    qkv = torch.randn(batch_size, seqlen, 3, nheads, headdim, device=device, dtype=dtype, requires_grad=True)
    tf, tb = benchmark_fwd_bwd(attention_pytorch, qkv, dropout_p, causal=causal, repeats=repeats, verbose=False)
    results['Pytorch'] = ('ok', tf[1].mean * 1e3, tb[1].mean * 1e3)
    print(f"[smoke] Pytorch  OK   fwd={tf[1].mean*1e3:.3f}ms bwd={tb[1].mean*1e3:.3f}ms")
except Exception as e:
    results['Pytorch'] = ('fail', str(e), traceback.format_exc())
    print(f"[smoke] Pytorch  FAIL: {type(e).__name__}: {e}")

# --- xformers ---
try:
    import xformers.ops as xops
    q, k, v = [torch.randn(batch_size, seqlen, nheads, headdim, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
    tf, tb = benchmark_fwd_bwd(xops.memory_efficient_attention, q, k, v,
                                attn_bias=xops.LowerTriangularMask() if causal else None,
                                op=(xops.fmha.cutlass.FwOp, xops.fmha.cutlass.BwOp),
                                repeats=repeats, verbose=False)
    results['xformers'] = ('ok', tf[1].mean * 1e3, tb[1].mean * 1e3)
    print(f"[smoke] xformers OK   fwd={tf[1].mean*1e3:.3f}ms bwd={tb[1].mean*1e3:.3f}ms")
except Exception as e:
    results['xformers'] = ('fail', str(e), traceback.format_exc())
    print(f"[smoke] xformers FAIL: {type(e).__name__}: {e}")

print("\n[smoke] summary:")
all_ok = all(s[0] == 'ok' for s in results.values())
for k, v in results.items():
    print(f"  {k}: {v[0]}")
sys.exit(0 if all_ok else 1)
