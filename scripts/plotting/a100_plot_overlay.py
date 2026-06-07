"""
Paper vs Ours overlay comparison for FlashAttention-2 paper Figures 4, 5, 6.

Per implementation × per seqlen:
  - Paper bar: wider, lighter, behind   (alpha=0.32, width=0.16)
  - Ours  bar: narrower, solid, front   (alpha=1.0,  width=0.10)
Both share the same x position so the visual reads as "outer light = reference,
inner solid = our measurement."

Data sources:
  - Ours: re-implemented from plot_fig4_5.py (paper-faithful 30 reps)
    * PT/FA2/Triton/xformers — phase_4baseline_30reps_v2 pickle
    * FA1                    — fa1_runs_v2_gpu0 stdout files (FA1 venv)
  - Paper: hard-coded numeric labels from paper Figures 4, 5, 6
    (TFLOPs/s; OOM cells encoded as None)
"""
import pickle
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# ─── Paths ───
HOME = Path.home()
FA2_PICKLE   = HOME / 'flash-attention/results/causal_runs/phase_4baseline_30reps_v2/flash2_attn_time_a100.plk'
FA1_RUNS_DIR = HOME / 'flash-attention-fa1/results/fa1_runs_v2_gpu0'
OUT_DIR      = HOME / 'flash-attention/results/figure_overlay'
OUT_DIR.mkdir(exist_ok=True)

# ─── Grid (paper §4.1) ───
SEQLENS  = [512, 1024, 2048, 4096, 8192, 16384]
DIM      = 2048
BS_SEQLEN = {sl: 16384 // sl for sl in SEQLENS}

# ─── Load Ours measurements (mirror of plot_fig4_5.py) ───
with open(FA2_PICKLE, 'rb') as f:
    fa2_time_f, fa2_time_b = pickle.load(f)


def parse_fa1_txt(filepath):
    with open(filepath) as f:
        text = f.read()
    out = {}
    for section in ['Forward pass', 'Backward pass', 'Forward + Backward pass']:
        pat = rf'FlashAttention - {re.escape(section)}\n.*?\n\s+(\d+\.\d+)\s+(ms|us)'
        m = re.search(pat, text, re.DOTALL)
        if m:
            t = float(m.group(1))
            if m.group(2) == 'us':
                t *= 1e-3
            out[section] = t * 1e-3
        else:
            out[section] = float('nan')
    return out


fa1_data = {}
config_re = re.compile(r'config_\d+_seq(\d+)_d(\d+)_(causal|noncausal)\.txt$')
for txt in sorted(FA1_RUNS_DIR.glob('*.txt')):
    m = config_re.match(txt.name)
    if not m:
        continue
    seqlen = int(m.group(1)); hdim = int(m.group(2)); causal = m.group(3) == 'causal'
    batch = BS_SEQLEN[seqlen]
    fa1_data[(causal, hdim, batch, seqlen)] = parse_fa1_txt(txt)


def forward_flops(batch, seqlen, hdim, nheads, causal):
    f = 4 * batch * seqlen * seqlen * nheads * hdim
    return f * 0.5 if causal else f


def get_ours(impl, causal, hdim, seqlen, mode):
    """Returns TFLOPs/s for the given (impl, config, mode). NaN if missing.
    mode ∈ {'fwd', 'bwd', 'fwdbwd'}  — matches plot_fig4_5.py.
    """
    batch = BS_SEQLEN[seqlen]
    nheads = DIM // hdim
    key = (causal, hdim, batch, seqlen)
    if impl in ('Pytorch', 'Flash', 'Triton'):
        t_f = fa2_time_f.get((key, impl), float('nan'))
        t_b = fa2_time_b.get((key, impl), float('nan'))
    elif impl == 'xformers':
        t_f = fa2_time_f.get((key, 'xformers'), float('nan'))
        t_b = fa2_time_b.get((key, 'xformers'), float('nan'))
    elif impl == 'FA1':
        d = fa1_data.get(key, {})
        t_f = d.get('Forward pass', float('nan'))
        t_b = d.get('Backward pass', float('nan'))
    else:
        raise ValueError(impl)
    f_flops = forward_flops(batch, seqlen, hdim, nheads, causal)
    if mode == 'fwd':
        if t_f != t_f or t_f == 0:
            return float('nan')
        return f_flops / t_f / 1e12
    if mode == 'bwd':
        if t_b != t_b or t_b == 0:
            return float('nan')
        # paper §4.1: backward FLOPs = forward × 2.5
        return (f_flops * 2.5) / t_b / 1e12
    if mode == 'fwdbwd':
        total_time = t_f + t_b
        if total_time != total_time or total_time == 0:
            return float('nan')
        return (f_flops * 3.5) / total_time / 1e12
    raise ValueError(mode)


# ─── Paper Figure 4 (fwd+bwd, TFLOPs/s) ───
PAPER_FIG4 = {
    (False, 64): {
        'Pytorch':  [36, 40, 43, 45, 46, None],
        'FA1':      [91, 92, 104, 108, 110, 110],
        'xformers': [68, 73, 76, 77, 75, 75],
        'Triton':   [90, 102, 98, 98, 100, 100],
        'Flash':    [132, 153, 162, 171, 175, 176],
    },
    (False, 128): {
        'Pytorch':  [53, 67, 76, 79, 86, None],
        'FA1':      [76, 72, 76, 80, 82, 83],
        'xformers': [83, 91, 95, 96, 97, 98],
        'Triton':   [78, 85, 90, 93, 95, 95],
        'Flash':    [150, 172, 187, 196, 201, 203],
    },
    (True, 64): {
        'Pytorch':  [15, 16, 17, 18, 18, None],
        'FA1':      [58, 70, 77, 87, 92, 97],
        'xformers': [51, 60, 66, 68, 69, 67],
        'Triton':   [59, 75, 79, 76, 79, 80],
        'Flash':    [88, 119, 140, 156, 165, 171],
    },
    (True, 128): {
        'Pytorch':  [23, 28, 32, 32, 34, None],
        'FA1':      [55, 62, 69, 76, 80, 83],
        'xformers': [58, 72, 82, 87, 91, 92],
        'Triton':   [50, 61, 68, 74, 78, 80],
        'Flash':    [99, 133, 155, 173, 182, 189],
    },
}

# ─── Paper Figure 5 (forward only, TFLOPs/s) ───
PAPER_FIG5 = {
    (False, 64): {
        'Pytorch':  [29, 34, 35, 37, 37, None],
        'FA1':      [91, 96, 99, 104, 104, 104],
        'xformers': [89, 94, 97, 99, 98, 98],
        'Triton':   [128, 141, 149, 152, 152, 155],
        'Flash':    [178, 191, 193, 192, 192, 192],
    },
    (False, 128): {
        'Pytorch':  [42, 56, 60, 63, 67, None],
        'FA1':      [69, 66, 71, 71, 72, 73],
        'xformers': [107, 115, 120, 122, 122, 122],
        'Triton':   [127, 140, 152, 157, 160, 163],
        'Flash':    [209, 224, 227, 222, 224, 223],
    },
    (True, 64): {
        'Pytorch':  [10, 10, 10, 10, 10, None],
        'FA1':      [56, 70, 81, 89, 91, 94],
        'xformers': [71, 82, 89, 92, 94, 95],
        'Triton':   [78, 99, 112, 131, 137, 143],
        'Flash':    [115, 146, 167, 177, 181, 183],
    },
    (True, 128): {
        'Pytorch':  [15, 18, 19, 19, 19, None],
        'FA1':      [49, 59, 65, 68, 70, 71],
        'xformers': [79, 95, 107, 112, 115, 117],
        'Triton':   [89, 108, 126, 133, 141, 148],
        'Flash':    [132, 168, 187, 198, 200, 197],
    },
}

# ─── Paper Figure 6 (backward only, TFLOPs/s) ───
PAPER_FIG6 = {
    (False, 64): {
        'Pytorch':  [39, 43, 48, 49, 51, None],
        'FA1':      [91, 90, 106, 109, 112, 113],
        'xformers': [62, 67, 70, 70, 69, 68],
        'Triton':   [81, 92, 87, 86, 87, 88],
        'Flash':    [120, 142, 152, 163, 169, 170],
    },
    (False, 128): {
        'Pytorch':  [59, 73, 86, 88, 97, None],
        'FA1':      [78, 75, 79, 84, 86, 88],
        'xformers': [76, 84, 88, 89, 90, 91],
        'Triton':   [68, 74, 77, 80, 82, 81],
        'Flash':    [136, 152, 175, 187, 193, 196],
    },
    (True, 64): {
        'Pytorch':  [19, 21, 24, 25, 26, None],
        'FA1':      [58, 70, 76, 85, 93, 98],
        'xformers': [46, 54, 60, 62, 62, 60],
        'Triton':   [53, 68, 71, 65, 67, 68],
        'Flash':    [81, 111, 131, 149, 160, 166],
    },
    (True, 128): {
        'Pytorch':  [30, 37, 43, 45, 49, None],
        'FA1':      [59, 63, 71, 80, 86, 89],
        'xformers': [53, 65, 75, 80, 84, 84],
        'Triton':   [43, 52, 58, 63, 66, 67],
        'Flash':    [90, 122, 145, 165, 176, 186],
    },
}

# ─── Style ───
IMPLS  = ['Pytorch', 'FA1', 'xformers', 'Triton', 'Flash']
LABELS = ['PyTorch', 'FlashAttention', 'xFormers', 'FlashAttention Triton', 'FlashAttention-2']
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

PANELS = [
    (False, 64,  '(a) Without causal mask, head dimension 64'),
    (False, 128, '(b) Without causal mask, head dimension 128'),
    (True,  64,  '(c) With causal mask, head dimension 64'),
    (True,  128, '(d) With causal mask, head dimension 128'),
]

PAPER_WIDTH  = 0.16
OURS_WIDTH   = 0.10
PAPER_ALPHA  = 0.32
OURS_ALPHA   = 1.0
GROUP_OFFSET = np.arange(5) - 2   # -2, -1, 0, 1, 2  → centered

SEQ_LABELS = ['512', '1k', '2k', '4k', '8k', '16k']


def plot_overlay_panel(ax, paper_per_impl, ours_mode, causal, hdim,
                       subtitle, show_legend=True, font_scale=1.0):
    x = np.arange(len(SEQLENS))

    # Pre-compute all values for shared y-limit + nice annotation offset
    plot_data = {}
    all_vals = []
    for impl in IMPLS:
        paper_vals = paper_per_impl[impl]
        ours_vals = [get_ours(impl, causal, hdim, sl, ours_mode) for sl in SEQLENS]
        plot_data[impl] = (paper_vals, ours_vals)
        all_vals.extend([v for v in paper_vals if v is not None])
        all_vals.extend([v for v in ours_vals if v == v])

    ymax = (max(all_vals) * 1.18) if all_vals else 100.0
    annot_offset = ymax * 0.012
    oom_y = ymax * 0.02

    # Draw
    for i, (impl, color) in enumerate(zip(IMPLS, COLORS)):
        paper_vals, ours_vals = plot_data[impl]
        x_pos = x + GROUP_OFFSET[i] * PAPER_WIDTH

        for xp, pv, ov in zip(x_pos, paper_vals, ours_vals):
            # Paper bar (back / wider / faded)
            if pv is not None:
                ax.bar(xp, pv, PAPER_WIDTH, color=color, alpha=PAPER_ALPHA,
                       edgecolor='none', zorder=1)
            else:
                ax.text(xp, oom_y, 'OOM', ha='center', va='bottom',
                        fontsize=5.0 * font_scale, color=color,
                        rotation=90, alpha=0.75)
            # Ours bar (front / narrower / solid)
            if ov == ov:
                ax.bar(xp, ov, OURS_WIDTH, color=color, alpha=OURS_ALPHA,
                       edgecolor='black', linewidth=0.3, zorder=3)
                ax.text(xp, ov + annot_offset, f'{ov:.0f}',
                        ha='center', va='bottom',
                        fontsize=5.5 * font_scale, color='black', zorder=4)

    # 5-color legend (implementations only — NOT 10 entries)
    if show_legend:
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in COLORS]
        ax.legend(handles, LABELS,
                  fontsize=7 * font_scale, loc='upper left',
                  ncol=1, framealpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(SEQ_LABELS, fontsize=8 * font_scale)
    ax.set_xlabel('Sequence length', fontsize=9 * font_scale)
    ax.set_ylabel('Speed (TFLOPs/s)', fontsize=9 * font_scale)
    ax.set_title(subtitle, fontsize=10 * font_scale, fontweight='bold')
    ax.grid(True, alpha=0.25, axis='y', linewidth=0.5)
    ax.set_ylim(0, ymax)

    # Bar-coding explainer inside panel
    ax.text(0.99, 0.98,
            'Light wide bars = Paper · Solid narrow bars = Ours',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=6.5 * font_scale, style='italic',
            bbox=dict(facecolor='white', alpha=0.7,
                      edgecolor='lightgray', boxstyle='round,pad=0.3'))


def save_all_overlays(paper_dict, ours_mode, fig_label, sup_title):
    """Saves 4 single-panel PNGs + 1 combined 2×2 PNG for one figure (4 / 5 / 6)."""
    # Single panels
    for causal, hdim, subtitle in PANELS:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        plot_overlay_panel(ax, paper_dict[(causal, hdim)], ours_mode,
                           causal, hdim, subtitle,
                           show_legend=True, font_scale=1.2)
        plt.tight_layout()
        letter = subtitle[1]   # '(a)' → 'a'
        path = OUT_DIR / f'fig{fig_label}{letter}_overlay.png'
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'Saved {path}')

    # 2×2 combined
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    panel_axes = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]
    for (causal, hdim, subtitle), ax in zip(PANELS, panel_axes):
        plot_overlay_panel(ax, paper_dict[(causal, hdim)], ours_mode,
                           causal, hdim, subtitle,
                           show_legend=True, font_scale=1.0)
    fig.suptitle(sup_title, fontsize=13, fontweight='bold', y=1.00)
    plt.tight_layout()
    path = OUT_DIR / f'fig{fig_label}_overlay_2x2.png'
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved {path}')


def save_all_figure4_overlays():
    save_all_overlays(PAPER_FIG4, 'fwdbwd', '4',
                      'Figure 4 — Forward + Backward speed: Paper vs Ours overlay '
                      '(A100 80GB SXM4, FP16, paper §4.1)')


def save_all_figure5_overlays():
    save_all_overlays(PAPER_FIG5, 'fwd', '5',
                      'Figure 5 — Forward-only speed: Paper vs Ours overlay '
                      '(A100 80GB SXM4, FP16, paper §4.1)')


def save_all_figure6_overlays():
    save_all_overlays(PAPER_FIG6, 'bwd', '6',
                      'Figure 6 — Backward-only speed: Paper vs Ours overlay '
                      '(A100 80GB SXM4, FP16, paper §4.1)')


if __name__ == '__main__':
    save_all_figure4_overlays()
    save_all_figure5_overlays()
    save_all_figure6_overlays()
