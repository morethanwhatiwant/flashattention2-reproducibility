"""A6000 Figure 4 / 5 / 6 reproduction (Phase 4 Step 8).

A100 plot_fig4_5.py 의 subplot layout, FLOPs 공식, baseline order 를 그대로 따르되
A6000 환경에서 발생한 metric-level failure 를 silent drop 하지 않고 명시적으로 표시.

Inputs (read-only):
- FA2 pickle (4-tuple: time_f, time_b, status, err_msg)
- FA1 24 stdout/stderr files
- A100 plot scripts (참고만, 수정 안 함)

Outputs (in results/a6000_figures/):
- fig4_a6000_reproduction.png   (forward + backward throughput)
- fig5_a6000_reproduction.png   (forward-only throughput)
- fig6_a6000_reproduction.png   (backward-only throughput)
- a6000_metric_availability.csv (per-entry availability + reason)
- a6000_metric_availability.md  (summary)

No interpretation / no ranking judgement / no A100 vs A6000 comparison.
"""
import csv
import math
import pickle
import re
from collections import Counter
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# --- paths ---
ROOT = Path('/nas/home/ohsohs/flash-attention/results')
FA2_PICKLE = ROOT / 'causal_runs_a6000' / 'flash2_attn_time_a6000.plk'
FA1_RAW_DIR = ROOT / 'fa1_a6000_phase4_official' / 'raw'
OUT_DIR = ROOT / 'a6000_figures'

# --- paper Fig 5 grid (same as plot_fig4_5.py) ---
SEQLENS = [512, 1024, 2048, 4096, 8192, 16384]
DIM = 2048
BS_SEQLEN = {sl: 16384 // sl for sl in SEQLENS}

# --- baseline order (internal -> display label) ---
IMPLS = ['Pytorch', 'FA1', 'xformers', 'Triton', 'Flash']
LABELS = ['PyTorch', 'FlashAttention-1', 'xFormers', 'FlashAttention Triton', 'FlashAttention-2']
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

# --- failure marker tags + hatches ---
STATUS_LABEL = {
    'shmem_oom':         'SHMEM',
    'hardware_required': 'HW guard',
    'oom':               'OOM',
    'skipped':           'skip',
    'error':             'error',
    'unknown':           'unkn',
}
STATUS_HATCH = {
    'shmem_oom':         '///',
    'hardware_required': '\\\\\\',
    'oom':               'xxx',
    'skipped':           '...',
    'error':             '+++',
    'unknown':           '|||',
}
STATUS_REASON = {
    'shmem_oom':         'Triton SRAM > A6000 SM86 limit (~100KB)',
    'hardware_required': 'FA1 hdim>64 backward requires A100/H100',
    'oom':               'CUDA out of memory (VRAM)',
    'skipped':           'PT skip (seq > 8k, paper protocol)',
    'error':             'other error',
    'unknown':           'no measurement / file missing',
}

# --- load FA2 pickle (4-tuple) ---
with open(FA2_PICKLE, 'rb') as f:
    fa2_time_f, fa2_time_b, fa2_status, _fa2_err = pickle.load(f)


# --- FA1 stdout parser (same regex as A100 plot_fig4_5.py) ---
def parse_fa1_stdout(text):
    """Per-section availability — returns dict {section_name: time_seconds | NaN}."""
    out = {}
    for section in ('Forward pass', 'Backward pass', 'Forward + Backward pass'):
        pat = rf'FlashAttention - {re.escape(section)}\n.*?\n\s+(\d+\.\d+)\s+(ms|us)'
        m = re.search(pat, text, re.DOTALL)
        if m:
            t = float(m.group(1))
            if m.group(2) == 'us':
                t *= 1e-3   # us -> ms
            out[section] = t * 1e-3   # ms -> s
        else:
            out[section] = float('nan')
    return out


def classify_fa1_stderr(text):
    """Returns status string for FA1 stderr (used as fallback when section missing)."""
    if not text or not text.strip():
        return 'ok'
    if 'requires A100 or H100' in text:
        return 'hardware_required'
    if 'CUDA out of memory' in text or 'cuda error: out of memory' in text.lower():
        return 'oom'
    if 'OutOfResources' in text and 'shared memory' in text:
        return 'shmem_oom'
    return 'error'


CONFIG_RE = re.compile(r'^config_(\d+)_seq(\d+)_h(\d+)_d(\d+)_(causal|noncausal)\.stdout\.txt$')

fa1_section_times = {}   # key=(causal, hdim, bs, sl) -> {section: time_sec}
fa1_stderr_status = {}   # key -> 'ok'/'hardware_required'/'oom'/...

for so_path in sorted(FA1_RAW_DIR.glob('config_*.stdout.txt')):
    m = CONFIG_RE.match(so_path.name)
    if not m:
        continue
    _, seqlen_s, nheads_s, hdim_s, causal_s = m.groups()
    seqlen = int(seqlen_s)
    hdim = int(hdim_s)
    causal = (causal_s == 'causal')
    bs = BS_SEQLEN[seqlen]
    key = (causal, hdim, bs, seqlen)

    fa1_section_times[key] = parse_fa1_stdout(so_path.read_text(errors='replace'))

    se_path = so_path.with_name(so_path.name.replace('.stdout.txt', '.stderr.txt'))
    se_text = se_path.read_text(errors='replace') if se_path.exists() else ''
    fa1_stderr_status[key] = classify_fa1_stderr(se_text)


# --- FLOPs / TFLOPs ---
def forward_flops(batch, seqlen, hdim, nheads, causal):
    f = 4 * batch * seqlen * seqlen * nheads * hdim
    return f * 0.5 if causal else f


MODE_MULT = {'fwd': 1.0, 'bwd': 2.5, 'fwd_bwd': 3.5}
SECTION_MAP = {'fwd': 'Forward pass', 'bwd': 'Backward pass', 'fwd_bwd': 'Forward + Backward pass'}


def get_metric(impl, causal, hdim, sl, mode):
    """Returns (tflops_value | NaN, status_str, reason_str, time_seconds | NaN).

    metric-level availability (section-wise), NOT config-level.
    """
    bs = BS_SEQLEN[sl]
    nheads = DIM // hdim
    key = (causal, hdim, bs, sl)
    fflops = forward_flops(bs, sl, hdim, nheads, causal)
    mult = MODE_MULT[mode]

    if impl == 'FA1':
        # FA1: stdout section-wise availability
        section = SECTION_MAP[mode]
        t = fa1_section_times.get(key, {}).get(section, float('nan'))
        if t == t:
            return fflops * mult / t / 1e12, 'ok', '', t
        # missing section: derive reason from stderr
        st = fa1_stderr_status.get(key, 'unknown')
        return float('nan'), st, STATUS_REASON.get(st, st), float('nan')

    # FA2 / Triton / PT / xformers: from pickle (4-tuple)
    pkey = (key, impl)
    st = fa2_status.get(pkey, 'unknown')
    if st != 'ok':
        return float('nan'), st, STATUS_REASON.get(st, st), float('nan')

    t_f = fa2_time_f.get(pkey, float('nan'))
    t_b = fa2_time_b.get(pkey, float('nan'))
    if mode == 'fwd':
        if not math.isfinite(t_f):
            return float('nan'), 'error', 'fwd time missing in pickle', float('nan')
        return fflops / t_f / 1e12, 'ok', '', t_f
    if mode == 'bwd':
        if not math.isfinite(t_b):
            return float('nan'), 'error', 'bwd time missing in pickle', float('nan')
        return fflops * 2.5 / t_b / 1e12, 'ok', '', t_b
    # fwd_bwd
    if not (math.isfinite(t_f) and math.isfinite(t_b)):
        return float('nan'), 'error', 'fwd+bwd time missing in pickle', float('nan')
    return fflops * 3.5 / (t_f + t_b) / 1e12, 'ok', '', t_f + t_b


# --- plotting ---
def plot_figure(mode, title_prefix, savefile):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    panels = [
        (False, 64,  axes[0, 0], '(a) Without causal mask, head dimension 64'),
        (False, 128, axes[0, 1], '(b) Without causal mask, head dimension 128'),
        (True,  64,  axes[1, 0], '(c) With causal mask, head dimension 64'),
        (True,  128, axes[1, 1], '(d) With causal mask, head dimension 128'),
    ]
    for causal, hdim, ax, subtitle in panels:
        # collect per-bar (value, status)
        grid = []   # 6 seqlens × 5 impls
        for sl in SEQLENS:
            row = []
            for impl in IMPLS:
                v, st, _reason, _t = get_metric(impl, causal, hdim, sl, mode)
                row.append((v, st))
            grid.append(row)

        finite_vals = [v for row in grid for (v, _) in row if v == v]
        y_max = max(finite_vals) if finite_vals else 100.0
        marker_h = y_max * 0.06

        x = np.arange(len(SEQLENS))
        width = 0.16
        for i_impl, color in enumerate(COLORS):
            xs = x + (i_impl - 2) * width
            for i_sl, _sl in enumerate(SEQLENS):
                v, st = grid[i_sl][i_impl]
                xpos = xs[i_sl]
                if v == v:
                    ax.bar(xpos, v, width, color=color, edgecolor='none')
                    ax.text(xpos, v + y_max * 0.005, f'{v:.0f}',
                            ha='center', va='bottom', fontsize=6)
                else:
                    hatch = STATUS_HATCH.get(st, '|||')
                    ax.bar(xpos, marker_h, width,
                           color='#cccccc', edgecolor='black',
                           hatch=hatch, linewidth=0.4)
                    tag = STATUS_LABEL.get(st, st[:5])
                    ax.text(xpos, marker_h + y_max * 0.005, tag,
                            ha='center', va='bottom', fontsize=6,
                            color='#444444', rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(['512', '1k', '2k', '4k', '8k', '16k'])
        ax.set_xlabel('Sequence length')
        ax.set_ylabel('Speed (TFLOPs/s)')
        ax.set_title(f'{title_prefix} (A6000 48GB, SM86)\n{subtitle}', fontsize=10)
        ax.set_ylim(0, y_max * 1.30)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)

    # figure-level legend (5 baselines + 4 failure markers)
    handles = [mpatches.Patch(facecolor=c, edgecolor='none', label=l)
               for c, l in zip(COLORS, LABELS)]
    handles.append(mpatches.Patch(facecolor='#cccccc', edgecolor='black', hatch='///',
                                  label='SHMEM (Triton SRAM > SM86 limit)'))
    handles.append(mpatches.Patch(facecolor='#cccccc', edgecolor='black', hatch='\\\\\\',
                                  label='HW guard (FA1 hdim>64 backward)'))
    handles.append(mpatches.Patch(facecolor='#cccccc', edgecolor='black', hatch='xxx',
                                  label='OOM (CUDA VRAM)'))
    handles.append(mpatches.Patch(facecolor='#cccccc', edgecolor='black', hatch='...',
                                  label='skip (PT seq > 8k, paper protocol)'))
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.01), frameon=True)

    plt.tight_layout(rect=(0, 0.03, 1, 0.98))
    plt.savefig(savefile, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'[saved] {savefile}')


# --- availability table ---
def config_idx(causal, hdim, sl):
    """Map (causal, hdim, sl) -> 1..24 (matches FA1 phase4 config numbering)."""
    base = 1 + (12 if causal else 0) + (6 if hdim == 128 else 0)
    return base + SEQLENS.index(sl)


def build_availability_rows():
    rows = []
    fig_to_mode = [(5, 'fwd'), (6, 'bwd'), (4, 'fwd_bwd')]
    backend_label = dict(zip(IMPLS, LABELS))
    for fig_num, mode in fig_to_mode:
        for causal in (False, True):
            for hdim in (64, 128):
                for sl in SEQLENS:
                    for impl in IMPLS:
                        v, st, reason, t = get_metric(impl, causal, hdim, sl, mode)
                        rows.append({
                            'figure': fig_num,
                            'metric': mode,
                            'config_idx': f'{config_idx(causal, hdim, sl):02d}',
                            'seqlen': sl,
                            'headdim': hdim,
                            'causal': causal,
                            'backend': backend_label[impl],
                            'available': 'True' if (v == v) else 'False',
                            'status': st,
                            'reason': reason,
                            'time_seconds': f'{t:.6e}' if (t == t) else '',
                        })
    return rows


def write_csv(rows, path):
    cols = ['figure', 'metric', 'config_idx', 'seqlen', 'headdim', 'causal',
            'backend', 'available', 'status', 'reason', 'time_seconds']
    with open(path, 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f'[saved] {path}')


def write_md(rows, path):
    total = len(rows)
    avail = sum(1 for r in rows if r['available'] == 'True')
    unavail = total - avail
    backend_avail = Counter()
    backend_unavail = Counter()
    for r in rows:
        if r['available'] == 'True':
            backend_avail[r['backend']] += 1
        else:
            backend_unavail[r['backend']] += 1
    reason_counts = Counter()
    for r in rows:
        if r['available'] == 'False':
            reason_counts[(r['backend'], r['status'])] += 1

    def fa1_hdim_avail(hdim_val):
        out = {'fwd': [0, 0], 'bwd': [0, 0], 'fwd_bwd': [0, 0]}
        for r in rows:
            if r['backend'] == 'FlashAttention-1' and int(r['headdim']) == hdim_val:
                idx = 0 if r['available'] == 'True' else 1
                out[r['metric']][idx] += 1
        return out

    fa1_d128 = fa1_hdim_avail(128)
    fa1_d64 = fa1_hdim_avail(64)

    lines = []
    lines.append('# A6000 metric availability summary')
    lines.append('')
    lines.append(f'- total entries: **{total}** (3 figures × 5 backends × 24 configs)')
    lines.append(f'- available: **{avail}**')
    lines.append(f'- unavailable: **{unavail}**')
    lines.append('')

    lines.append('## available / unavailable by backend')
    lines.append('')
    lines.append('| backend | available | unavailable | total |')
    lines.append('|---|---|---|---|')
    for label in LABELS:
        a = backend_avail.get(label, 0)
        u = backend_unavail.get(label, 0)
        lines.append(f'| {label} | {a} | {u} | {a+u} |')
    lines.append('')

    lines.append('## unavailable reason counts (by backend × status)')
    lines.append('')
    lines.append('| backend | status | count |')
    lines.append('|---|---|---|')
    for (bk, st), n in sorted(reason_counts.items()):
        lines.append(f'| {bk} | `{st}` | {n} |')
    lines.append('')

    lines.append('## FA1 hdim=128 metric availability (12 configs × 3 metrics = 36 entries)')
    lines.append('')
    lines.append('| metric | available | unavailable |')
    lines.append('|---|---|---|')
    for m in ('fwd', 'bwd', 'fwd_bwd'):
        lines.append(f'| {m} | {fa1_d128[m][0]} | {fa1_d128[m][1]} |')
    lines.append('')

    lines.append('## FA1 hdim=64 metric availability (reference, 12 configs × 3 metrics = 36 entries)')
    lines.append('')
    lines.append('| metric | available | unavailable |')
    lines.append('|---|---|---|')
    for m in ('fwd', 'bwd', 'fwd_bwd'):
        lines.append(f'| {m} | {fa1_d64[m][0]} | {fa1_d64[m][1]} |')
    lines.append('')

    path.write_text('\n'.join(lines))
    print(f'[saved] {path}')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # plots
    plot_figure('fwd',     'Attention forward speed',              OUT_DIR / 'fig5_a6000_reproduction.png')
    plot_figure('bwd',     'Attention backward speed',             OUT_DIR / 'fig6_a6000_reproduction.png')
    plot_figure('fwd_bwd', 'Attention forward + backward speed',   OUT_DIR / 'fig4_a6000_reproduction.png')

    # availability table
    rows = build_availability_rows()
    write_csv(rows, OUT_DIR / 'a6000_metric_availability.csv')
    write_md(rows, OUT_DIR / 'a6000_metric_availability.md')

    # console summary
    print()
    print('=== quick summary ===')
    total = len(rows)
    avail = sum(1 for r in rows if r['available'] == 'True')
    print(f'  entries: {total}  available: {avail}  unavailable: {total - avail}')
    bc = Counter()
    for r in rows:
        if r['available'] == 'False':
            bc[r['backend']] += 1
    for label in LABELS:
        print(f'  unavailable {label}: {bc.get(label, 0)}')


if __name__ == '__main__':
    main()
