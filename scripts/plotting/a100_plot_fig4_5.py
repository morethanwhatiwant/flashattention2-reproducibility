"""
Reproduce paper FlashAttention-2 Figures 4 (fwd+bwd) and 5 (forward) from our measurements.

Data sources (paper-faithful 30 reps for all baselines):
1. FA2 pickle:                PT (30) + FA2 (30) + Triton (30) + xformers (10, will be REPLACED)
2. xformers30 pickle:         xformers (30) — corrected paper-bug version
3. FA1 stdout files:          FA1 (30) measured separately in FA1 venv

Output:
- fig5_reproduction.png  — forward speed, 4 subplots × 5 baselines (paper Fig 5)
- fig4_reproduction.png  — fwd+bwd speed, 4 subplots × 5 baselines (paper Fig 4)
"""
import pickle
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# ─── Paths ───
HOME = Path.home()
FA2_PICKLE = HOME / 'flash-attention/results/causal_runs/phase_4baseline_30reps_v2/flash2_attn_time_a100.plk'
# 이전 별도 측정한 xformers 30 reps pickle 은 더 이상 사용 안 함 — 새 pickle 에 4 baseline 모두 같은 시점 30 reps 측정값 있음.
FA1_RUNS_DIR = HOME / 'flash-attention-fa1/results/fa1_runs_v2_gpu0'

# ─── Paper Fig 5 grid (paper §4.1) ───
SEQLENS = [512, 1024, 2048, 4096, 8192, 16384]
HEADDIMS = [64, 128]
CAUSALS = [False, True]
DIM = 2048  # paper fixed hidden dim
BS_SEQLEN = {sl: 16384 // sl for sl in SEQLENS}  # batch chosen to keep total tokens = 16k

# ─── Load FA2 pickle (PT + FA2 + Triton; xformers 10rep also there but will be replaced) ───
with open(FA2_PICKLE, 'rb') as f:
    fa2_time_f, fa2_time_b = pickle.load(f)

# xformers 측정도 같은 FA2_PICKLE 에 들어있음 (4 baseline 동시 30 reps 측정)
xf_time_f = fa2_time_f
xf_time_b = fa2_time_b

# ─── Parse FA1 stdout files ───
def parse_fa1_txt(filepath):
    """Extract FA1 forward and backward times (in seconds) from stdout text."""
    with open(filepath) as f:
        text = f.read()
    results = {}
    for section in ['Forward pass', 'Backward pass', 'Forward + Backward pass']:
        # 'FlashAttention - {section}' 헤더 뒤 처음 등장하는 '  N.NN (ms|us)' 라인 매칭
        # re.DOTALL: '.' 이 newline 도 매칭 (헤더와 시간 줄 사이에 여러 줄 있어서 필요)
        pat = rf'FlashAttention - {re.escape(section)}\n.*?\n\s+(\d+\.\d+)\s+(ms|us)'
        m = re.search(pat, text, re.DOTALL)
        if m:
            t = float(m.group(1))
            if m.group(2) == 'us':
                t *= 1e-3      # us → ms
            results[section] = t * 1e-3  # ms → s
        else:
            results[section] = float('nan')
    return results

fa1_data = {}
config_re = re.compile(r'config_\d+_seq(\d+)_d(\d+)_(causal|noncausal)\.txt$')
for txt in sorted(FA1_RUNS_DIR.glob('*.txt')):
    m = config_re.match(txt.name)
    if not m:
        continue
    seqlen = int(m.group(1)); hdim = int(m.group(2)); causal = m.group(3) == 'causal'
    batch = BS_SEQLEN[seqlen]
    fa1_data[(causal, hdim, batch, seqlen)] = parse_fa1_txt(txt)

# ─── FLOPs (paper §4.1) ───
def forward_flops(batch, seqlen, hdim, nheads, causal):
    f = 4 * batch * seqlen * seqlen * nheads * hdim
    return f * 0.5 if causal else f

def tflops_per_s(flops, time_s):
    if time_s != time_s or time_s == 0:   # NaN or zero
        return float('nan')
    return flops / time_s / 1e12

# ─── Resolve (impl, config, mode) → TFLOPs/s ───
def get_tflops(impl, causal, hdim, seqlen, mode):
    """mode in {'fwd', 'bwd', 'fwdbwd'}"""
    batch = BS_SEQLEN[seqlen]
    nheads = DIM // hdim
    key = (causal, hdim, batch, seqlen)

    # 측정값 (시간, 초 단위) 가져오기
    if impl in ('Pytorch', 'Flash', 'Triton'):
        t_f = fa2_time_f.get((key, impl), float('nan'))
        t_b = fa2_time_b.get((key, impl), float('nan'))
    elif impl == 'xformers':
        t_f = xf_time_f.get((key, 'xformers'), float('nan'))
        t_b = xf_time_b.get((key, 'xformers'), float('nan'))
    elif impl == 'FA1':
        d = fa1_data.get(key, {})
        t_f = d.get('Forward pass', float('nan'))
        t_b = d.get('Backward pass', float('nan'))
    else:
        raise ValueError(f'Unknown impl: {impl}')

    f_flops = forward_flops(batch, seqlen, hdim, nheads, causal)
    if mode == 'fwd':
        return tflops_per_s(f_flops, t_f)
    elif mode == 'bwd':
        # paper §4.1: backward FLOPs = forward × 2.5
        return tflops_per_s(f_flops * 2.5, t_b)
    elif mode == 'fwdbwd':
        # paper §4.1: backward FLOPs = forward × 2.5, total fwd+bwd = forward × 3.5
        total_flops = f_flops * 3.5
        total_time = t_f + t_b   # NaN propagates
        return tflops_per_s(total_flops, total_time)
    else:
        raise ValueError(f'Unknown mode: {mode}')

# ─── Plot (paper Fig 4 / 5 와 동일 layout) ───
IMPLS  = ['Pytorch', 'FA1', 'xformers', 'Triton', 'Flash']
LABELS = ['Pytorch', 'FlashAttention', 'xformers', 'FlashAttention Triton', 'FlashAttention-2']
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

def plot_figure(mode, title_prefix, savefile):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    panels = [
        (False, 64,  axes[0, 0], '(a) Without causal mask, head dimension 64'),
        (False, 128, axes[0, 1], '(b) Without causal mask, head dimension 128'),
        (True,  64,  axes[1, 0], '(c) With causal mask, head dimension 64'),
        (True,  128, axes[1, 1], '(d) With causal mask, head dimension 128'),
    ]
    for causal, hdim, ax, subtitle in panels:
        x = np.arange(len(SEQLENS))
        width = 0.16
        for i, (impl, label, color) in enumerate(zip(IMPLS, LABELS, COLORS)):
            vals = [get_tflops(impl, causal, hdim, sl, mode) for sl in SEQLENS]
            bars = ax.bar(x + (i - 2) * width, vals, width, label=label, color=color)
            for bar, v in zip(bars, vals):
                if v == v:   # not NaN
                    ax.text(bar.get_x() + bar.get_width()/2, v + 2, f'{v:.0f}',
                            ha='center', va='bottom', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(['512', '1k', '2k', '4k', '8k', '16k'])
        ax.set_xlabel('Sequence length')
        ax.set_ylabel('Speed (TFLOPs/s)')
        ax.set_title(f'{title_prefix} (A100 80GB SXM4)\n{subtitle}', fontsize=10)
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(savefile, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'Saved {savefile}')

# ─── Run ───
out_dir = HOME / 'flash-attention/results'
plot_figure('fwd',    'Attention forward speed',           out_dir / 'fig5_reproduction_v2.png')
plot_figure('bwd',    'Attention backward speed',          out_dir / 'fig6_reproduction_v2.png')
plot_figure('fwdbwd', 'Attention forward + backward speed', out_dir / 'fig4_reproduction_v2.png')

# ─── 측정값 표도 출력 ───
print()
print('=' * 80)
print('Forward TFLOPs/s table (paper Fig 5):')
print('=' * 80)
header = f'{"config":40s} ' + ' '.join(f'{l[:8]:>8s}' for l in IMPLS)
print(header)
for causal in CAUSALS:
    for hdim in HEADDIMS:
        for sl in SEQLENS:
            cfg_str = f'causal={causal!s:5s} hdim={hdim:3d} seq={sl:5d}'
            vals = [get_tflops(impl, causal, hdim, sl, 'fwd') for impl in IMPLS]
            vals_str = ' '.join(f'{v:8.1f}' if v == v else f'{"nan":>8s}' for v in vals)
            print(f'{cfg_str:40s} {vals_str}')
