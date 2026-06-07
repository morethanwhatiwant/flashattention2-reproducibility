"""
Aggregate GPU 7 variability check raw JSON → CSV + Markdown + plot.

Reads:
  results/variability_check_gpu7_v2/raw/run_NN/result.json

Writes (in same dir):
  variability_summary.csv
  variability_summary.md
  ranking_stability.md
  variability_fwd_bwd_mean_std.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / 'raw'

# ─── Load run_NN/result.json ───
runs = []
for d in sorted(RAW_DIR.glob('run_*')):
    if d.is_dir():
        jpath = d / 'result.json'
        if jpath.exists():
            with open(jpath) as f:
                runs.append(json.load(f))
print(f'Loaded {len(runs)} runs')
if not runs:
    raise SystemExit('No raw runs found. Run the script first.')

# ─── Pivot data ───
data = {}   # (config_name, impl, metric) -> list
config_meta = {}
impl_order = ['Pytorch', 'Flash', 'Triton', 'xformers']

for run in runs:
    for cfg_res in run['results']:
        cname = cfg_res['config_name']
        config_meta[cname] = cfg_res['config']
        for impl, m in cfg_res['measurements'].items():
            for metric in ('fwd_tflops', 'bwd_tflops', 'fwdbwd_tflops'):
                data.setdefault((cname, impl, metric), []).append(m.get(metric, float('nan')))

def stats(vals):
    arr = np.array(vals, dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return float('nan'), float('nan'), float('nan'), 0
    m = valid.mean()
    s = valid.std(ddof=1) if len(valid) > 1 else 0.0
    cv = (s / m * 100) if m != 0 else float('nan')
    return m, s, cv, len(valid)

records = []
for (cname, impl, metric), vals in data.items():
    m, s, cv, n = stats(vals)
    records.append({
        'config_name': cname,
        'metric': metric.replace('_tflops', ''),
        'backend': impl,
        'n_valid': n,
        'mean_TFLOPs': m,
        'std_TFLOPs': s,
        'CV_percent': cv,
        'values': vals,
    })

# ─── CSV ───
csv_path = HERE / 'variability_summary.csv'
with open(csv_path, 'w') as f:
    f.write('config_name,metric,backend,n_valid,mean_TFLOPs,std_TFLOPs,CV_percent,raw_values\n')
    for r in sorted(records, key=lambda x: (x['config_name'], x['metric'], x['backend'])):
        raw_str = '|'.join(f'{v:.4f}' if v == v else 'nan' for v in r['values'])
        f.write(f'{r["config_name"]},{r["metric"]},{r["backend"]},{r["n_valid"]},'
                f'{r["mean_TFLOPs"]:.3f},{r["std_TFLOPs"]:.3f},{r["CV_percent"]:.2f},"{raw_str}"\n')
print(f'Saved {csv_path}')

# ─── Markdown summary ───
md_path = HERE / 'variability_summary.md'
with open(md_path, 'w') as f:
    f.write('# Variability Check (GPU 7) Summary\n\n')
    f.write(f'- Number of outer runs: **{len(runs)}**\n')
    f.write(f'- Inner repeats: **30** (paper default, Timer.timeit(30).mean)\n')
    f.write(f'- dtype: fp16, hidden_dim=2048, total_tokens=16k (paper protocol)\n')
    f.write(f'- Physical GPU: **7** (CUDA_VISIBLE_DEVICES=7)\n\n')
    f.write('## Configs\n\n')
    f.write('| config_name | causal | hdim | batch | seqlen | note |\n')
    f.write('|---|---|---|---|---|---|\n')
    cfg_notes = {r['config_name']: next(c['note'] for c in runs[0]['results']
                                         if c['config_name'] == r['config_name']) for r in records}
    seen = set()
    for r in sorted(records, key=lambda x: x['config_name']):
        if r['config_name'] in seen: continue
        seen.add(r['config_name'])
        cfg = config_meta[r['config_name']]
        f.write(f'| `{r["config_name"]}` | {cfg["causal"]} | {cfg["headdim"]} | '
                f'{cfg["batch_size"]} | {cfg["seqlen"]} | {cfg_notes[r["config_name"]]} |\n')
    f.write('\n## Mean ± Std (TFLOPs/s)\n')

    for metric in ('fwd', 'bwd', 'fwdbwd'):
        f.write(f'\n### {metric}\n\n')
        f.write('| config_name | backend | mean_TFLOPs | std_TFLOPs | CV % | n |\n')
        f.write('|---|---|---|---|---|---|\n')
        for r in sorted(records, key=lambda x: (x['config_name'], x['backend'])):
            if r['metric'] != metric: continue
            mean_str = f'{r["mean_TFLOPs"]:.2f}' if r["mean_TFLOPs"] == r["mean_TFLOPs"] else 'nan'
            std_str  = f'{r["std_TFLOPs"]:.3f}' if r["std_TFLOPs"] == r["std_TFLOPs"] else 'nan'
            cv_str   = f'{r["CV_percent"]:.2f}%' if r["CV_percent"] == r["CV_percent"] else 'nan'
            f.write(f'| `{r["config_name"]}` | {r["backend"]} | {mean_str} | {std_str} | {cv_str} | {r["n_valid"]} |\n')
print(f'Saved {md_path}')

# ─── Ranking stability (fwd+bwd) ───
def ranking_per_run(run, metric_key='fwdbwd_tflops'):
    out = {}
    for cfg_res in run['results']:
        items = []
        for impl, m in cfg_res['measurements'].items():
            v = m.get(metric_key, float('nan'))
            if v == v: items.append((impl, v))
        items.sort(key=lambda x: -x[1])
        out[cfg_res['config_name']] = items
    return out

rs_path = HERE / 'ranking_stability.md'
with open(rs_path, 'w') as f:
    f.write('# Ranking Stability — GPU 7 (fwd+bwd TFLOPs/s)\n\n')
    f.write(f'Each config across **{len(runs)} runs** on **physical GPU 7**. Backend listed in descending TFLOPs/s order.\n\n')
    for cfg_res in runs[0]['results']:
        cname = cfg_res['config_name']
        f.write(f'\n## `{cname}`\n\n')
        f.write('| run | ranking (fastest → slowest) |\n')
        f.write('|---|---|\n')
        rs = []
        for run in runs:
            ranking = ranking_per_run(run)[cname]
            rank_str = ' > '.join(f'{impl}({v:.1f})' for impl, v in ranking)
            f.write(f'| {run["run_idx"]} | {rank_str} |\n')
            rs.append(' > '.join(impl for impl, _ in ranking))
        if len(set(rs)) == 1:
            f.write(f'\n→ **ranking stable** across all {len(runs)} runs: `{rs[0]}`\n')
        else:
            f.write(f'\n→ **ranking changed** across runs:\n')
            for i, r_str in enumerate(rs, 1):
                f.write(f'  - Run {i}: `{r_str}`\n')
print(f'Saved {rs_path}')

# ─── Plot ───
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
configs_sorted = sorted(set(r['config_name'] for r in records))
for ax, cname in zip(axes.flat, configs_sorted):
    backends = impl_order
    x = np.arange(len(backends))
    width = 0.25
    for j, metric in enumerate(('fwd', 'bwd', 'fwdbwd')):
        means, stds = [], []
        for impl in backends:
            match = [r for r in records if r['config_name'] == cname
                     and r['backend'] == impl and r['metric'] == metric]
            if match:
                means.append(match[0]['mean_TFLOPs'])
                stds.append(match[0]['std_TFLOPs'] if match[0]['std_TFLOPs'] == match[0]['std_TFLOPs'] else 0)
            else:
                means.append(float('nan')); stds.append(0)
        ax.bar(x + (j - 1) * width, means, width, yerr=stds, capsize=3, label=metric, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(backends, rotation=15)
    ax.set_ylabel('TFLOPs/s')
    cfg = config_meta[cname]
    causal_str = 'causal' if cfg['causal'] else 'non-causal'
    ax.set_title(f'{cname}\n({causal_str}, hdim={cfg["headdim"]}, seq={cfg["seqlen"]}, batch={cfg["batch_size"]})',
                 fontsize=10)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')

plt.suptitle(f'A100 80GB SXM4 (physical GPU 7) — Variability check ({len(runs)} runs × inner repeats=30)', y=1.0)
plt.tight_layout()
plot_path = HERE / 'variability_fwd_bwd_mean_std.png'
plt.savefig(plot_path, dpi=120, bbox_inches='tight'); plt.close()
print(f'Saved {plot_path}')

print('\n=== Analysis complete ===')
