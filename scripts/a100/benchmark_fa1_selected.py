"""
FA1 v1.0.9 extension — measure FA1 on 4 selected configs.

Purpose:
- Add FA1 baseline to variability check (FP16 × 3 outer) → mean±std
- Attempt FA1 BF16 (expected: unsupported, kernel is fp16-only) → capture failure mode

This script must be run in FA1 venv (~/flash-attention-fa1/.venv), where flash_attn==1.0.9.
Uses FA1's flash_attn_unpadded_qkvpacked_func (paper-author code, FA1 era).

Usage:
  CUDA_VISIBLE_DEVICES=7 python benchmarks/benchmark_fa1_selected.py \
      --dtype fp16 --run-idx 1 --out raw/fa1_fp16_run01.json
  CUDA_VISIBLE_DEVICES=7 python benchmarks/benchmark_fa1_selected.py \
      --dtype bf16 --run-idx 1 --out raw/fa1_bf16.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from einops import rearrange

# FA1 paper-author functions
from flash_attn.flash_attn_interface import flash_attn_unpadded_qkvpacked_func
from flash_attn.utils.benchmark import benchmark_forward, benchmark_backward


# ─── Local benchmark_fwd_bwd (v2.0.3 backport pattern, Tri Dao code) ───
# FA1 venv 의 flash_attn/utils/benchmark.py 에는 benchmark_fwd_bwd 가 없음 (v2.0.3 부터 추가).
# 같은 정의를 인라인 — FA1 release 파일 무수정.
def benchmark_fwd_bwd(fn, *inputs, grad=None, repeats=10, desc='', verbose=True,
                      amp=False, amp_dtype=torch.float16, **kwinputs):
    return (
        benchmark_forward(fn, *inputs, repeats=repeats, desc=desc, verbose=verbose,
                          amp=amp, amp_dtype=amp_dtype, **kwinputs),
        benchmark_backward(fn, *inputs, grad=grad, repeats=repeats, desc=desc, verbose=verbose,
                           amp=amp, amp_dtype=amp_dtype, **kwinputs),
    )


def time_fwd_bwd(func, *args, **kwargs):
    time_f, time_b = benchmark_fwd_bwd(func, *args, **kwargs)
    return time_f[1].mean, time_b[1].mean


SELECTED_CONFIGS = [
    {'name': 'noncausal_d64_seq512',   'batch_size': 32, 'nheads': 32, 'headdim': 64,
     'seqlen': 512,   'causal': False},
    {'name': 'noncausal_d64_seq2048',  'batch_size': 8,  'nheads': 32, 'headdim': 64,
     'seqlen': 2048,  'causal': False},
    {'name': 'causal_d64_seq16384',    'batch_size': 1,  'nheads': 32, 'headdim': 64,
     'seqlen': 16384, 'causal': True},
    {'name': 'causal_d128_seq16384',   'batch_size': 1,  'nheads': 16, 'headdim': 128,
     'seqlen': 16384, 'causal': True},
]


def forward_flops(batch, seqlen, hdim, nheads, causal):
    f = 4 * batch * seqlen * seqlen * nheads * hdim
    return f * 0.5 if causal else f


def tflops_per_s(flops, time_s):
    if time_s != time_s or time_s == 0:
        return float('nan')
    return flops / time_s / 1e12


def measure_fa1(cfg, repeats, dtype, dropout_p, device):
    """Measure FA1 (flash_attn_unpadded_qkvpacked_func) for one config."""
    try:
        qkv = torch.randn(cfg['batch_size'], cfg['seqlen'], 3, cfg['nheads'], cfg['headdim'],
                          device=device, dtype=dtype, requires_grad=True)
        cu_seqlens = torch.arange(0, (cfg['batch_size'] + 1) * cfg['seqlen'],
                                   step=cfg['seqlen'], dtype=torch.int32, device=qkv.device)
        qkv_unpad = rearrange(qkv, 'b s ... -> (b s) ...').detach().requires_grad_(True)

        f, b = time_fwd_bwd(
            flash_attn_unpadded_qkvpacked_func,
            qkv_unpad, cu_seqlens, cfg['seqlen'], dropout_p,
            causal=cfg['causal'], repeats=repeats, verbose=False
        )
        return {'fwd_s': float(f), 'bwd_s': float(b), 'status': 'ok'}

    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return {'fwd_s': float('nan'), 'bwd_s': float('nan'),
                'status': 'oom', 'error': str(e)[:300]}
    except (RuntimeError, AssertionError) as e:
        emsg = str(e)
        # FA1 v1.0.9 의 .cu 파일은 fp16 only — bf16 시 assert/runtime error 예상
        status = 'unsupported' if ('bfloat' in emsg.lower() or 'fp16' in emsg.lower()
                                    or 'half' in emsg.lower() or 'dtype' in emsg.lower()
                                    or 'asserttion' in emsg.lower()) else 'error'
        return {'fwd_s': float('nan'), 'bwd_s': float('nan'),
                'status': status, 'error': emsg[:300]}
    except Exception as e:
        return {'fwd_s': float('nan'), 'bwd_s': float('nan'),
                'status': 'error', 'error': f'{type(e).__name__}: {str(e)[:300]}'}


def env_info():
    try:    flash_attn_version = __import__('flash_attn').__version__
    except: flash_attn_version = 'unknown'
    return {
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'flash_attn': flash_attn_version,
        'cuda_runtime': torch.version.cuda,
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'cuda_visible_devices': __import__('os').environ.get('CUDA_VISIBLE_DEVICES', '<unset>'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dtype', choices=['fp16', 'bf16'], required=True)
    ap.add_argument('--out', type=str, required=True)
    ap.add_argument('--repeats', type=int, default=30)
    ap.add_argument('--run-idx', type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(0)
    device = 'cuda'
    dropout_p = 0.0
    dtype_torch = torch.float16 if args.dtype == 'fp16' else torch.bfloat16

    print(f'=== FA1 measurement | dtype={args.dtype} | run_idx={args.run_idx} ===')

    all_results = []
    for cfg in SELECTED_CONFIGS:
        print(f'\n--- {cfg["name"]} ---')
        t0 = time.time()
        res = measure_fa1(cfg, args.repeats, dtype_torch, dropout_p, device)

        flops_f = forward_flops(cfg['batch_size'], cfg['seqlen'], cfg['headdim'],
                                cfg['nheads'], cfg['causal'])
        res['fwd_tflops'] = tflops_per_s(flops_f, res['fwd_s'])
        res['bwd_tflops'] = tflops_per_s(flops_f * 2.5, res['bwd_s'])
        if res['fwd_s'] == res['fwd_s'] and res['bwd_s'] == res['bwd_s']:
            res['fwdbwd_tflops'] = tflops_per_s(flops_f * 3.5, res['fwd_s'] + res['bwd_s'])
        else:
            res['fwdbwd_tflops'] = float('nan')

        elapsed = time.time() - t0
        if res['status'] == 'ok':
            print(f'  FA1: fwd={res["fwd_s"]*1000:.3f} ms ({res["fwd_tflops"]:.1f} TFLOPs/s)')
            print(f'       bwd={res["bwd_s"]*1000:.3f} ms ({res["bwd_tflops"]:.1f} TFLOPs/s)')
        else:
            print(f'  FA1: STATUS={res["status"]}')
            print(f'       error: {res.get("error", "")[:200]}')

        all_results.append({
            'config_name': cfg['name'],
            'config': dict(cfg),
            'fa1_measurement': res,
            'elapsed_s': elapsed,
        })

    out_obj = {
        'run_idx': args.run_idx,
        'dtype': args.dtype,
        'dtype_torch': str(dtype_torch),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'baseline': 'FA1 (flash_attn_unpadded_qkvpacked_func, v1.0.9)',
        'protocol': {
            'repeats_inner': args.repeats,
            'warmup_inner': args.repeats,
            'statistic': 'mean (Timer.timeit(N).mean = total/N)',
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
