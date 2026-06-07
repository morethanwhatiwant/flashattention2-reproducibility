"""
Aggregate FA1 extension results (FP16 × 3 + BF16 × 1) + write summary tables + plot.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / 'raw'

# Load FP16 runs (×3)
fp16_runs = []
for p in sorted(RAW_DIR.glob('fa1_fp16_run*.json')):
    with open(p) as f:
        fp16_runs.append(json.load(f))

# Load BF16 (×1)
with open(RAW_DIR / 'fa1_bf16.json') as f:
    bf16 = json.load(f)

CONFIG_ORDER = [r['config_name'] for r in fp16_runs[0]['results']]
config_meta = {r['config_name']: r['config'] for r in fp16_runs[0]['results']}

# Pivot FP16 data
fp16_t = {}
for run in fp16_runs:
    for r in run['results']:
        c = r['config_name']
        m = r['fa1_measurement']
        for metric in ('fwd_tflops', 'bwd_tflops', 'fwdbwd_tflops'):
            fp16_t.setdefault((c, metric), []).append(m.get(metric, float('nan')))

# BF16 single
bf16_v = {(r['config_name'], 'fwd_tflops'): r['fa1_measurement']['fwd_tflops']
          for r in bf16['results']}
bf16_v.update({(r['config_name'], 'bwd_tflops'): r['fa1_measurement']['bwd_tflops']
               for r in bf16['results']})
bf16_v.update({(r['config_name'], 'fwdbwd_tflops'): r['fa1_measurement']['fwdbwd_tflops']
               for r in bf16['results']})
bf16_status = {r['config_name']: r['fa1_measurement']['status'] for r in bf16['results']}

# ─── Markdown summary ───
md_path = HERE / 'fa1_summary.md'
with open(md_path, 'w') as f:
    f.write('# FA1 Extension Summary (FP16 ×3 mean±std + BF16 ×1)\n\n')
    f.write(f'- FP16 outer runs: {len(fp16_runs)}\n')
    f.write(f'- BF16 outer runs: 1\n')
    f.write(f'- Inner repeats: 30 (paper default)\n')
    f.write(f'- GPU: physical GPU 7\n')
    f.write(f'- FA1 venv: ~/flash-attention-fa1/.venv (flash_attn==1.0.9)\n\n')

    f.write('## Configs\n\n')
    f.write('| config_name | causal | hdim | batch | seqlen |\n')
    f.write('|---|---|---|---|---|\n')
    for c in CONFIG_ORDER:
        cfg = config_meta[c]
        f.write(f'| `{c}` | {cfg["causal"]} | {cfg["headdim"]} | {cfg["batch_size"]} | {cfg["seqlen"]} |\n')

    f.write('\n## FA1 FP16 — mean ± std (3 outer runs)\n\n')
    f.write('| config_name | fwd (TFLOPs) | bwd | fwdbwd | CV% (fwdbwd) |\n')
    f.write('|---|---|---|---|---|\n')
    for c in CONFIG_ORDER:
        fwd  = np.array(fp16_t[(c, 'fwd_tflops')])
        bwd  = np.array(fp16_t[(c, 'bwd_tflops')])
        fb   = np.array(fp16_t[(c, 'fwdbwd_tflops')])
        cv   = fb.std(ddof=1) / fb.mean() * 100 if fb.mean() != 0 else float('nan')
        f.write(f'| `{c}` | {fwd.mean():.2f} ± {fwd.std(ddof=1):.3f} | '
                f'{bwd.mean():.2f} ± {bwd.std(ddof=1):.3f} | '
                f'{fb.mean():.2f} ± {fb.std(ddof=1):.3f} | {cv:.2f}% |\n')

    f.write('\n## FA1 BF16 (1 run) + FP16 vs BF16 ratio\n\n')
    f.write('| config_name | FP16 fwdbwd (mean) | BF16 fwdbwd | BF16/FP16 | BF16 status |\n')
    f.write('|---|---|---|---|---|\n')
    for c in CONFIG_ORDER:
        fp = np.mean(fp16_t[(c, 'fwdbwd_tflops')])
        bf = bf16_v[(c, 'fwdbwd_tflops')]
        ratio = bf / fp if fp == fp and bf == bf and fp > 0 else float('nan')
        f.write(f'| `{c}` | {fp:.2f} | {bf:.2f} | {ratio:.3f} | {bf16_status[c]} |\n')

print(f'Saved {md_path}')

# ─── CSV ───
csv_path = HERE / 'fa1_summary.csv'
with open(csv_path, 'w') as f:
    f.write('config_name,dtype,metric,mean_TFLOPs,std_TFLOPs,n_valid\n')
    for c in CONFIG_ORDER:
        for metric in ('fwd_tflops', 'bwd_tflops', 'fwdbwd_tflops'):
            vals = np.array(fp16_t[(c, metric)])
            f.write(f'{c},fp16,{metric.replace("_tflops","")},'
                    f'{vals.mean():.3f},{vals.std(ddof=1):.3f},{len(vals)}\n')
            bf = bf16_v[(c, metric)]
            f.write(f'{c},bf16,{metric.replace("_tflops","")},{bf:.3f},nan,1\n')
print(f'Saved {csv_path}')

# ─── Plot: FA1 fwd+bwd mean±std (FP16) + BF16 overlay ───
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(CONFIG_ORDER))
width = 0.4

fp_means = [np.mean(fp16_t[(c, 'fwdbwd_tflops')]) for c in CONFIG_ORDER]
fp_stds  = [np.std(fp16_t[(c, 'fwdbwd_tflops')], ddof=1) for c in CONFIG_ORDER]
bf_vals  = [bf16_v[(c, 'fwdbwd_tflops')] for c in CONFIG_ORDER]

ax.bar(x - width/2, fp_means, width, yerr=fp_stds, capsize=4,
       label='FA1 FP16 (mean±std, 3 runs)', color='#1f77b4', alpha=0.85)
ax.bar(x + width/2, bf_vals, width, label='FA1 BF16 (1 run)',
       color='#ff7f0e', alpha=0.85)
for i, v in enumerate(fp_means):
    if v == v: ax.text(x[i] - width/2, v + 2, f'{v:.1f}', ha='center', fontsize=9)
for i, v in enumerate(bf_vals):
    if v == v: ax.text(x[i] + width/2, v + 2, f'{v:.1f}', ha='center', fontsize=9)

ax.set_xticks(x); ax.set_xticklabels([c.replace('_', '\n') for c in CONFIG_ORDER], fontsize=9)
ax.set_ylabel('TFLOPs/s (fwd+bwd)')
ax.set_title('FA1 v1.0.9 — FP16 (3 outer runs, mean±std) vs BF16 (1 run)\n'
             'A100 80GB SXM4 (physical GPU 7), inner repeats=30', fontsize=11)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plot_path = HERE / 'fa1_fp16_bf16_comparison.png'
plt.savefig(plot_path, dpi=120, bbox_inches='tight'); plt.close()
print(f'Saved {plot_path}')

print('\n=== Analysis complete ===')
