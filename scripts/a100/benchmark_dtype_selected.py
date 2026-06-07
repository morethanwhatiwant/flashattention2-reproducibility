"""
FP16 vs BF16 dtype generalisation check — 4 representative configs × 4 baselines.

Question: paper's main trend (FA2 > others) hold for BF16 as well as FP16?

This is NOT a paper-exact reproduction. Goal = check relative ranking and trend
stability across dtype change. Absolute TFLOPs/s may differ between dtypes,
depends on backend's kernel selection / TF32 acceleration / etc.

Protocol mirrors `benchmark_causal_runnable.py` v2:
- inner repeats = 30 (paper default)
- 4 baselines: PyTorch / FA2 / Triton / xformers (FA1 excluded — needs separate venv)
- 4 selected configs (same as variability_check)
- physical GPU 7 enforced via CUDA_VISIBLE_DEVICES=7

Usage:
  python benchmarks/benchmark_dtype_selected.py --dtype fp16 --out-dir results/dtype_generalisation_bf16_v1/raw
  python benchmarks/benchmark_dtype_selected.py --dtype bf16 --out-dir results/dtype_generalisation_bf16_v1/raw
  python benchmarks/benchmark_dtype_selected.py --dtype both --out-dir results/dtype_generalisation_bf16_v1/raw
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange

# paper-author code: imported from our v2.0.3 backport
from flash_attn.utils.benchmark_backport_v203 import benchmark_fwd_bwd
from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func

# Triton FA (paper author code in triton.ops)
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
        # paper comment: "triu_tril_cuda_template not implemented for 'BFloat16'" → construct in float
        causal_mask = torch.triu(torch.full((seqlen, seqlen), -10000.0, device=scores.device), 1)
        scores = scores + causal_mask.to(dtype=scores.dtype)
    attention = torch.softmax(scores, dim=-1)
    attention_drop = F.dropout(attention, dropout_p)
    output = torch.einsum('bhts,bshd->bthd', attention_drop, v)
    return output.to(dtype=qkv.dtype)


def time_fwd_bwd(func, *args, **kwargs):
    time_f, time_b = benchmark_fwd_bwd(func, *args, **kwargs)
    return time_f[1].mean, time_b[1].mean


# ─── 4 representative configs (same as variability_check) ───
SELECTED_CONFIGS = [
    {'name': 'noncausal_d64_seq512',   'batch_size': 32, 'nheads': 32, 'headdim': 64,
     'seqlen': 512,   'causal': False, 'note': 'Short seq — variability hotspot'},
    {'name': 'noncausal_d64_seq2048',  'batch_size': 8,  'nheads': 32, 'headdim': 64,
     'seqlen': 2048,  'causal': False, 'note': 'Middle anchor — paper Fig 5 reference point'},
    {'name': 'causal_d64_seq16384',    'batch_size': 1,  'nheads': 32, 'headdim': 64,
     'seqlen': 16384, 'causal': True,  'note': 'Long seq + causal — PT OOM expected'},
    {'name': 'causal_d128_seq16384',   'batch_size': 1,  'nheads': 16, 'headdim': 128,
     'seqlen': 16384, 'causal': True,  'note': 'Long seq + hdim=128 — PT OOM expected'},
]


# ─── paper §4.1 FLOPs ───
def forward_flops(batch, seqlen, hdim, nheads, causal):
    f = 4 * batch * seqlen * seqlen * nheads * hdim
    return f * 0.5 if causal else f


def tflops_per_s(flops, time_s):
    if time_s != time_s or time_s == 0:
        return float('nan')
    return flops / time_s / 1e12


# ─── Measure one (config × baseline) ───
def measure_one(impl, cfg, repeats, dtype, dropout_p, device):
    """Returns {'fwd_s', 'bwd_s', 'status', optional 'error'}."""
    batch_size = cfg['batch_size']; nheads = cfg['nheads']
    headdim    = cfg['headdim'];    seqlen = cfg['seqlen']
    causal     = cfg['causal']

    try:
        if impl == 'Flash':
            qkv = torch.randn(batch_size, seqlen, 3, nheads, headdim, device=device, dtype=dtype,
                              requires_grad=True)
            cu_seqlens = torch.arange(0, (batch_size + 1) * seqlen, step=seqlen, dtype=torch.int32,
                                      device=qkv.device)
            qkv_unpad = rearrange(qkv, 'b s ... -> (b s) ...').detach().requires_grad_(True)
            f, b = time_fwd_bwd(
                flash_attn_varlen_qkvpacked_func, qkv_unpad, cu_seqlens, seqlen, dropout_p,
                causal=causal, repeats=repeats, verbose=False
            )

        elif impl == 'Triton':
            q, k, v = [torch.randn(batch_size, nheads, seqlen, headdim, device=device, dtype=dtype,
                                   requires_grad=True) for _ in range(3)]
            f, b = time_fwd_bwd(
                attention_triton, q, k, v, causal, headdim**(-0.5),
                False, repeats=repeats, verbose=False
            )
            _, b0 = time_fwd_bwd(
                attention_triton, q, k, v, causal, headdim**(-0.5),
                True, repeats=repeats, verbose=False
            )
            b = min(b, b0)

        elif impl == 'Pytorch':
            # paper protocol: skip PT for seqlen > 8k (OOM behavior)
            if seqlen > 8 * 1024:
                return {'fwd_s': float('nan'), 'bwd_s': float('nan'),
                        'status': 'skipped', 'error': 'seqlen > 8k (paper OOM behavior)'}
            qkv = torch.randn(batch_size, seqlen, 3, nheads, headdim, device=device, dtype=dtype,
                              requires_grad=True)
            f, b = time_fwd_bwd(
                attention_pytorch, qkv, dropout_p, causal=causal, repeats=repeats, verbose=False
            )

        elif impl == 'xformers':
            q, k, v = [torch.randn(batch_size, seqlen, nheads, headdim, device=device, dtype=dtype,
                                   requires_grad=True) for _ in range(3)]
            f, b = time_fwd_bwd(
                xops.memory_efficient_attention, q, k, v,
                attn_bias=xops.LowerTriangularMask() if causal else None,
                op=(xops.fmha.cutlass.FwOp, xops.fmha.cutlass.BwOp),
                repeats=repeats, verbose=False
            )
        else:
            return {'fwd_s': float('nan'), 'bwd_s': float('nan'),
                    'status': 'error', 'error': f'unknown impl: {impl}'}

        return {'fwd_s': float(f), 'bwd_s': float(b), 'status': 'ok'}

    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return {'fwd_s': float('nan'), 'bwd_s': float('nan'),
                'status': 'oom', 'error': str(e)[:200]}
    except RuntimeError as e:
        emsg = str(e)
        # 일부 backend 는 BF16 미지원시 RuntimeError 던질 수 있음
        status = 'unsupported' if 'bfloat' in emsg.lower() or 'dtype' in emsg.lower() else 'error'
        return {'fwd_s': float('nan'), 'bwd_s': float('nan'),
                'status': status, 'error': emsg[:200]}
    except Exception as e:
        return {'fwd_s': float('nan'), 'bwd_s': float('nan'),
                'status': 'error', 'error': f'{type(e).__name__}: {str(e)[:200]}'}


# ─── env info ───
def env_info():
    try:    flash_attn_version = __import__('flash_attn').__version__
    except: flash_attn_version = 'unknown'
    try:    triton_version = __import__('triton').__version__
    except: triton_version = 'unknown'
    try:    xformers_version = xformers.__version__
    except: xformers_version = 'unknown'
    return {
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'flash_attn': flash_attn_version,
        'triton': triton_version,
        'xformers': xformers_version,
        'cuda_runtime': torch.version.cuda,
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'cuda_visible_devices': __import__('os').environ.get('CUDA_VISIBLE_DEVICES', '<unset>'),
    }


def run_single_dtype(dtype_name, dtype_torch, repeats, run_idx, device, dropout_p):
    print(f'\n========== dtype = {dtype_name} ({dtype_torch}) ==========')
    all_results = []
    for cfg in SELECTED_CONFIGS:
        print(f'\n--- {cfg["name"]} ---')
        t0 = time.time()
        per_impl = {}
        flops_f = forward_flops(cfg['batch_size'], cfg['seqlen'], cfg['headdim'],
                                cfg['nheads'], cfg['causal'])
        for impl in ['Pytorch', 'Flash', 'Triton', 'xformers']:
            res = measure_one(impl, cfg, repeats, dtype_torch, dropout_p, device)
            res['fwd_tflops'] = tflops_per_s(flops_f, res['fwd_s'])
            res['bwd_tflops'] = tflops_per_s(flops_f * 2.5, res['bwd_s'])
            if res['fwd_s'] == res['fwd_s'] and res['bwd_s'] == res['bwd_s']:
                res['fwdbwd_tflops'] = tflops_per_s(flops_f * 3.5, res['fwd_s'] + res['bwd_s'])
            else:
                res['fwdbwd_tflops'] = float('nan')
            per_impl[impl] = res
            ftext = (f'fwd={res["fwd_s"]*1000:.3f} ms bwd={res["bwd_s"]*1000:.3f} ms'
                     if res['status'] == 'ok' else f'STATUS={res["status"]}')
            print(f'  {impl:10s}: {ftext}')

        all_results.append({
            'config_name': cfg['name'],
            'config': {k: v for k, v in cfg.items() if k != 'note'},
            'note': cfg['note'],
            'measurements': per_impl,
            'elapsed_s': time.time() - t0,
        })
    return all_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dtype', choices=['fp16', 'bf16', 'both'], required=True)
    ap.add_argument('--out-dir', type=str, required=True)
    ap.add_argument('--repeats', type=int, default=30)
    ap.add_argument('--run-idx', type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(0)
    device = 'cuda'
    dropout_p = 0.0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dtype == 'fp16':   dtype_list = [('fp16', torch.float16)]
    elif args.dtype == 'bf16': dtype_list = [('bf16', torch.bfloat16)]
    else:                      dtype_list = [('fp16', torch.float16), ('bf16', torch.bfloat16)]

    env = env_info()
    print(f'env: {env}')

    for dtype_name, dtype_torch in dtype_list:
        all_results = run_single_dtype(dtype_name, dtype_torch, args.repeats,
                                        args.run_idx, device, dropout_p)
        out_obj = {
            'run_idx': args.run_idx,
            'dtype': dtype_name,
            'dtype_torch': str(dtype_torch),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'protocol': {
                'repeats_inner': args.repeats,
                'warmup_inner': args.repeats,
                'statistic': 'mean (Timer.timeit(N).mean = total/N)',
                'dropout_p': dropout_p,
                'hidden_dim': 2048,
                'total_tokens_target': 16384,
            },
            'env': env,
            'results': all_results,
        }
        # If outer run > 1, suffix file with run idx; else just dtype name
        if args.run_idx > 1:
            out_path = out_dir / f'{dtype_name}_results_run{args.run_idx:02d}.json'
        else:
            out_path = out_dir / f'{dtype_name}_results.json'
        with open(out_path, 'w') as f:
            json.dump(out_obj, f, indent=2)
        print(f'\nSaved {out_path}')


if __name__ == '__main__':
    main()
