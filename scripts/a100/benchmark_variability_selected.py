"""
Variability check — 4 representative configs × 4 baselines (PT / FA2 / Triton / xformers).

Purpose: verify A100 v2 ranking is not single-run accident by re-running same protocol.
Protocol: identical to benchmark_causal_runnable.py (inner repeats=30, Timer.timeit(30).mean,
warmup=30 inside benchmark_forward/backward) — paper-faithful.

This script is self-contained (no module-level sweep loop import problems).
Re-uses paper-author code:
- attention_pytorch: copied VERBATIM from benchmark_causal_runnable.py (paper author Tri Dao).
- benchmark_fwd_bwd: imported from our v2.0.3 backport module (paper author Tri Dao).
- flash_attn_varlen_qkvpacked_func: paper repo's FA2 function.
- triton.ops.flash_attention.attention: paper repo's Triton FA.
- xops.memory_efficient_attention: xformers (paper baseline).

Usage:
  python benchmarks/benchmark_variability_selected.py --run-idx 1 --out results/variability_check_v1/raw/run_01.json
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange

# paper-author code: imported from our v2.0.3 backport (benchmark_fwd_bwd 함수는 v2.0.0 에 없음)
from flash_attn.utils.benchmark_backport_v203 import benchmark_fwd_bwd
from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func

# paper-author Triton FA
from triton.ops.flash_attention import attention as attention_triton

# xformers
import xformers
import xformers.ops as xops


# ─── attention_pytorch: copied VERBATIM from benchmark_causal_runnable.py (paper author code) ───
def attention_pytorch(qkv, dropout_p=0.0, causal=True):
    """ Paper author's PyTorch reference (baddbmm-based, no padding mask). """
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


# ─── time_fwd_bwd wrapper: copied VERBATIM from benchmark_causal_runnable.py ───
def time_fwd_bwd(func, *args, **kwargs):
    time_f, time_b = benchmark_fwd_bwd(func, *args, **kwargs)
    return time_f[1].mean, time_b[1].mean


# ─── 4 representative configs ───
SELECTED_CONFIGS = [
    {
        'name': 'noncausal_d64_seq512',
        'batch_size': 32, 'nheads': 32, 'headdim': 64, 'seqlen': 512, 'causal': False,
        'note': 'Short sequence — Triton/FA2 gap was unusual at this point in Fig 5(a)',
    },
    {
        'name': 'noncausal_d64_seq2048',
        'batch_size': 8, 'nheads': 32, 'headdim': 64, 'seqlen': 2048, 'causal': False,
        'note': 'Middle point — good paper comparison anchor',
    },
    {
        'name': 'causal_d64_seq16384',
        'batch_size': 1, 'nheads': 32, 'headdim': 64, 'seqlen': 16384, 'causal': True,
        'note': 'Long sequence + causal — PT OOM expected (paper Fig 5(c) OOM cell)',
    },
    {
        'name': 'causal_d128_seq16384',
        'batch_size': 1, 'nheads': 16, 'headdim': 128, 'seqlen': 16384, 'causal': True,
        'note': 'Long sequence + larger hdim — PT OOM expected',
    },
]


# ─── paper §4.1 FLOPs ───
def forward_flops(batch, seqlen, hdim, nheads, causal):
    f = 4 * batch * seqlen * seqlen * nheads * hdim
    return f * 0.5 if causal else f


def tflops_per_s(flops, time_s):
    if time_s != time_s or time_s == 0:   # NaN or zero
        return float('nan')
    return flops / time_s / 1e12


# ─── Measure one config ───
def measure_config(cfg, repeats, dtype, dropout_p, device):
    """Returns dict of {impl: {'fwd_s': float, 'bwd_s': float}} for the 4 baselines."""
    batch_size = cfg['batch_size']
    nheads     = cfg['nheads']
    headdim    = cfg['headdim']
    seqlen     = cfg['seqlen']
    causal     = cfg['causal']

    out = {}

    # ── Shared qkv (packed format, used by FA2 + PT) ──
    qkv = torch.randn(batch_size, seqlen, 3, nheads, headdim, device=device, dtype=dtype,
                      requires_grad=True)
    cu_seqlens = torch.arange(0, (batch_size + 1) * seqlen, step=seqlen, dtype=torch.int32,
                              device=qkv.device)

    # ── FA2 ──
    qkv_unpad = rearrange(qkv, 'b s ... -> (b s) ...').detach().requires_grad_(True)
    try:
        f, b = time_fwd_bwd(
            flash_attn_varlen_qkvpacked_func, qkv_unpad, cu_seqlens, seqlen, dropout_p,
            causal=causal, repeats=repeats, verbose=False
        )
        out['Flash'] = {'fwd_s': float(f), 'bwd_s': float(b)}
    except Exception as e:
        out['Flash'] = {'fwd_s': float('nan'), 'bwd_s': float('nan'), 'error': str(e)}

    # ── Triton FA (try both sequence_parallel, pick faster backward) ──
    q, k, v = [torch.randn(batch_size, nheads, seqlen, headdim, device=device, dtype=dtype,
                           requires_grad=True) for _ in range(3)]
    try:
        f, b = time_fwd_bwd(
            attention_triton, q, k, v, causal, headdim**(-0.5),
            False, repeats=repeats, verbose=False
        )
        _, b0 = time_fwd_bwd(
            attention_triton, q, k, v, causal, headdim**(-0.5),
            True, repeats=repeats, verbose=False
        )
        out['Triton'] = {'fwd_s': float(f), 'bwd_s': float(min(b, b0))}
    except Exception as e:
        out['Triton'] = {'fwd_s': float('nan'), 'bwd_s': float('nan'), 'error': str(e)}

    # ── PyTorch reference (attention_pytorch) ──
    # Script default: skip PT for seqlen > 8k (paper Fig 5 OOM behavior)
    if seqlen <= 8 * 1024:
        try:
            qkv = qkv.detach().requires_grad_(True)
            f, b = time_fwd_bwd(
                attention_pytorch, qkv, dropout_p, causal=causal, repeats=repeats, verbose=False
            )
            out['Pytorch'] = {'fwd_s': float(f), 'bwd_s': float(b)}
        except Exception as e:
            out['Pytorch'] = {'fwd_s': float('nan'), 'bwd_s': float('nan'), 'error': str(e)}
    else:
        out['Pytorch'] = {'fwd_s': float('nan'), 'bwd_s': float('nan'),
                          'error': 'skipped: seqlen > 8k (paper OOM behavior)'}

    # ── xformers cutlass ──
    q, k, v = [torch.randn(batch_size, seqlen, nheads, headdim, device=device, dtype=dtype,
                           requires_grad=True) for _ in range(3)]
    try:
        f, b = time_fwd_bwd(
            xops.memory_efficient_attention, q, k, v,
            attn_bias=xops.LowerTriangularMask() if causal else None,
            op=(xops.fmha.cutlass.FwOp, xops.fmha.cutlass.BwOp),
            repeats=repeats, verbose=False
        )
        out['xformers'] = {'fwd_s': float(f), 'bwd_s': float(b)}
    except Exception as e:
        out['xformers'] = {'fwd_s': float('nan'), 'bwd_s': float('nan'), 'error': str(e)}

    return out


# ─── env info ───
def env_info():
    try:
        flash_attn_version = __import__('flash_attn').__version__
    except Exception:
        flash_attn_version = 'unknown'
    try:
        triton_version = __import__('triton').__version__
    except Exception:
        triton_version = 'unknown'
    try:
        xformers_version = xformers.__version__
    except Exception:
        xformers_version = 'unknown'
    return {
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'flash_attn': flash_attn_version,
        'triton': triton_version,
        'xformers': xformers_version,
        'cuda_runtime': torch.version.cuda,
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-idx', type=int, required=True, help='Outer run index (1, 2, ...).')
    ap.add_argument('--out', type=str, required=True, help='Output JSON path.')
    ap.add_argument('--repeats', type=int, default=30, help='Inner repeats (paper default: 30).')
    args = ap.parse_args()

    torch.manual_seed(0)
    device = 'cuda'
    dtype = torch.float16
    dropout_p = 0.0

    print(f'=== Variability Check Run {args.run_idx} ===')
    print(f'repeats (inner): {args.repeats}')
    print(f'dtype: {dtype}, device: {device}, dropout_p: {dropout_p}')

    all_results = []
    for cfg in SELECTED_CONFIGS:
        print(f'\n--- {cfg["name"]} ---')
        print(f'    {cfg}')
        t0 = time.time()
        measurements = measure_config(cfg, args.repeats, dtype, dropout_p, device)
        t1 = time.time()

        # tflops 도 같이 저장
        flops_f = forward_flops(cfg['batch_size'], cfg['seqlen'], cfg['headdim'],
                                cfg['nheads'], cfg['causal'])
        per_impl = {}
        for impl, ms in measurements.items():
            entry = dict(ms)
            entry['fwd_tflops'] = tflops_per_s(flops_f, ms['fwd_s'])
            entry['bwd_tflops'] = tflops_per_s(flops_f * 2.5, ms['bwd_s'])
            # fwd+bwd: total FLOPs / total time (sum of fwd and bwd time, paper §4.1)
            if ms['fwd_s'] == ms['fwd_s'] and ms['bwd_s'] == ms['bwd_s']:
                entry['fwdbwd_tflops'] = tflops_per_s(flops_f * 3.5, ms['fwd_s'] + ms['bwd_s'])
            else:
                entry['fwdbwd_tflops'] = float('nan')
            per_impl[impl] = entry
            print(f'    {impl:10s}: fwd={ms["fwd_s"]*1000:.3f} ms bwd={ms["bwd_s"]*1000:.3f} ms  '
                  f'(TFLOPs fwd={entry["fwd_tflops"]:.1f} bwd={entry["bwd_tflops"]:.1f})')

        all_results.append({
            'config_name': cfg['name'],
            'config': {k: v for k, v in cfg.items() if k != 'note'},
            'note': cfg['note'],
            'measurements': per_impl,
            'elapsed_s': t1 - t0,
        })

    out_obj = {
        'run_idx': args.run_idx,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'protocol': {
            'repeats_inner': args.repeats,
            'warmup_inner': args.repeats,   # benchmark_forward warmup count = same as repeats
            'statistic': 'mean (Timer.timeit(N).mean = total/N)',
            'dtype': str(dtype),
            'dropout_p': dropout_p,
            'hidden_dim': 2048,
            'total_tokens_target': 16384,
        },
        'env': env_info(),
        'results': all_results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(out_obj, f, indent=2)
    print(f'\nSaved {out_path}')


if __name__ == '__main__':
    main()
