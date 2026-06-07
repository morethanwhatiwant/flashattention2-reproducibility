"""
Aggregate dtype generalisation results.

Reads:
  results/dtype_generalisation_bf16_v1/raw/fp16_results*.json
  results/dtype_generalisation_bf16_v1/raw/bf16_results*.json

Writes (in same dir):
  dtype_summary.csv / dtype_summary.md
  bf16_fp16_ratio.csv / bf16_fp16_ratio.md
  dtype_ranking.md
  dtype_fwd_bwd_comparison.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / 'raw'

# ─── Load runs per dtype ───
def load_dtype(dtype):
    runs = []
    for p in sorted(RAW_DIR.glob(f'{dtype}_results*.json')):
        with open(p) as f:
            runs.append(json.load(f))
    return runs

fp16_runs = load_dtype('fp16')
bf16_runs = load_dtype('bf16')
print(f'Loaded {len(fp16_runs)} fp16 runs, {len(bf16_runs)} bf16 runs')
if not fp16_runs or not bf16_runs:
    raise SystemExit('Missing fp16 or bf16 results. Run run_dtype_check.sh first.')

IMPLS  = ['Pytorch', 'Flash', 'Triton', 'xformers']
DTYPES = ['fp16', 'bf16']
METRICS = ['fwd', 'bwd', 'fwdbwd']
CONFIG_ORDER = [c['config_name'] for c in fp16_runs[0]['results']]
config_meta = {c['config_name']: c['config'] for c in fp16_runs[0]['results']}
config_note = {c['config_name']: c['note'] for c in fp16_runs[0]['results']}


def collect(runs, dtype_name):
    """{(config, impl, metric): [TFLOPs values], (config, impl): [{'status', 'error'}, ...]}"""
    tflops = {}
    status = {}
    for run in runs:
        for cfg_res in run['results']:
            cname = cfg_res['config_name']
            for impl, m in cfg_res['measurements'].items():
                key_st = (cname, impl)
                status.setdefault(key_st, []).append({'status': m.get('status', 'unknown'),
                                                      'error':  m.get('error', '')})
                for metric in METRICS:
                    mkey = f'{metric}_tflops'
                    tflops.setdefault((cname, impl, metric), []).append(m.get(mkey, float('nan')))
    return tflops, status

fp16_t, fp16_s = collect(fp16_runs, 'fp16')
bf16_t, bf16_s = collect(bf16_runs, 'bf16')


def mean_of(vals):
    arr = np.array(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    return arr.mean() if len(arr) else float('nan')


def first_status(status_list):
    # 우선 status priority: error > unsupported > oom > skipped > ok
    pri = {'error': 4, 'unsupported': 3, 'oom': 2, 'skipped': 1, 'ok': 0, 'unknown': -1}
    return max(status_list, key=lambda s: pri.get(s['status'], -1))

# ─── 1) dtype_summary CSV + MD ───
csv_path = HERE / 'dtype_summary.csv'
md_path = HERE / 'dtype_summary.md'

with open(csv_path, 'w') as cf, open(md_path, 'w') as mf:
    mf.write('# Dtype Generalisation Summary (FP16 vs BF16)\n\n')
    mf.write(f'- FP16 outer runs: **{len(fp16_runs)}**\n')
    mf.write(f'- BF16 outer runs: **{len(bf16_runs)}**\n')
    mf.write(f'- Inner repeats: 30 (paper default)\n')
    mf.write(f'- Physical GPU 7\n\n')

    mf.write('## Configs\n\n')
    mf.write('| config_name | causal | hdim | batch | seqlen | note |\n')
    mf.write('|---|---|---|---|---|---|\n')
    for cname in CONFIG_ORDER:
        cfg = config_meta[cname]
        mf.write(f'| `{cname}` | {cfg["causal"]} | {cfg["headdim"]} | '
                 f'{cfg["batch_size"]} | {cfg["seqlen"]} | {config_note[cname]} |\n')

    cf.write('config_name,dtype,metric,backend,TFLOPs_per_s,status,error\n')

    for metric in METRICS:
        mf.write(f'\n## TFLOPs/s — {metric}\n\n')
        mf.write('| config_name | backend | FP16 | BF16 | FP16 status | BF16 status |\n')
        mf.write('|---|---|---|---|---|---|\n')
        for cname in CONFIG_ORDER:
            for impl in IMPLS:
                fp_val = mean_of(fp16_t.get((cname, impl, metric), []))
                bf_val = mean_of(bf16_t.get((cname, impl, metric), []))
                fp_st = first_status(fp16_s.get((cname, impl), [{'status': 'unknown', 'error': ''}]))
                bf_st = first_status(bf16_s.get((cname, impl), [{'status': 'unknown', 'error': ''}]))
                fp_str = f'{fp_val:.2f}' if fp_val == fp_val else 'nan'
                bf_str = f'{bf_val:.2f}' if bf_val == bf_val else 'nan'
                mf.write(f'| `{cname}` | {impl} | {fp_str} | {bf_str} | {fp_st["status"]} | {bf_st["status"]} |\n')
                cf.write(f'{cname},fp16,{metric},{impl},{fp_str},{fp_st["status"]},"{fp_st["error"]}"\n')
                cf.write(f'{cname},bf16,{metric},{impl},{bf_str},{bf_st["status"]},"{bf_st["error"]}"\n')

print(f'Saved {csv_path}, {md_path}')


# ─── 2) BF16 / FP16 ratio ───
ratio_csv = HERE / 'bf16_fp16_ratio.csv'
ratio_md = HERE / 'bf16_fp16_ratio.md'

with open(ratio_csv, 'w') as cf, open(ratio_md, 'w') as mf:
    cf.write('config_name,metric,backend,FP16_TFLOPs,BF16_TFLOPs,ratio_BF16_over_FP16\n')
    mf.write('# BF16 / FP16 Throughput Ratio\n\n')
    mf.write('Same config & backend & metric. ratio > 1 → BF16 faster than FP16. ratio < 1 → BF16 slower.\n\n')
    for metric in METRICS:
        mf.write(f'\n## {metric}\n\n')
        mf.write('| config_name | backend | FP16_TFLOPs | BF16_TFLOPs | BF16/FP16 |\n')
        mf.write('|---|---|---|---|---|\n')
        for cname in CONFIG_ORDER:
            for impl in IMPLS:
                fp_val = mean_of(fp16_t.get((cname, impl, metric), []))
                bf_val = mean_of(bf16_t.get((cname, impl, metric), []))
                if fp_val == fp_val and bf_val == bf_val and fp_val > 0:
                    ratio = bf_val / fp_val
                    rstr = f'{ratio:.3f}'
                else:
                    ratio = float('nan'); rstr = 'nan'
                fp_str = f'{fp_val:.2f}' if fp_val == fp_val else 'nan'
                bf_str = f'{bf_val:.2f}' if bf_val == bf_val else 'nan'
                mf.write(f'| `{cname}` | {impl} | {fp_str} | {bf_str} | {rstr} |\n')
                cf.write(f'{cname},{metric},{impl},{fp_str},{bf_str},{rstr}\n')

print(f'Saved {ratio_csv}, {ratio_md}')


# ─── 3) dtype_ranking — fwd+bwd ranking comparison ───
def get_ranking(tflops_dict, cname, metric='fwdbwd'):
    """Return list of (impl, mean_tflops) sorted desc, valid only."""
    items = []
    for impl in IMPLS:
        v = mean_of(tflops_dict.get((cname, impl, metric), []))
        if v == v:
            items.append((impl, v))
    items.sort(key=lambda x: -x[1])
    return items

rank_md = HERE / 'dtype_ranking.md'
with open(rank_md, 'w') as f:
    f.write('# Ranking Stability — FP16 vs BF16 (fwd+bwd TFLOPs/s)\n\n')
    f.write('Question: does FA2 stay #1 under BF16? Does the ranking change?\n\n')

    all_same = True
    for cname in CONFIG_ORDER:
        fp_rank = get_ranking(fp16_t, cname)
        bf_rank = get_ranking(bf16_t, cname)
        f.write(f'\n## `{cname}`\n\n')
        f.write('| dtype | ranking (fastest → slowest) |\n')
        f.write('|---|---|\n')
        fp_str = ' > '.join(f'{impl}({v:.1f})' for impl, v in fp_rank)
        bf_str = ' > '.join(f'{impl}({v:.1f})' for impl, v in bf_rank)
        f.write(f'| FP16 | {fp_str} |\n')
        f.write(f'| BF16 | {bf_str} |\n')

        fp_names = [impl for impl, _ in fp_rank]
        bf_names = [impl for impl, _ in bf_rank]
        if fp_names == bf_names:
            f.write(f'\n→ **ranking unchanged**: `{" > ".join(fp_names)}`\n')
        else:
            all_same = False
            f.write(f'\n→ **ranking CHANGED**:\n')
            f.write(f'  - FP16: `{" > ".join(fp_names)}`\n')
            f.write(f'  - BF16: `{" > ".join(bf_names)}`\n')

        # FA2 #1 검증
        if fp_names and fp_names[0] == 'Flash':
            if bf_names and bf_names[0] == 'Flash':
                f.write(f'\n→ **FA2 (Flash) remains #1 in both dtypes** ✅\n')
            else:
                f.write(f'\n→ **FA2 was #1 in FP16 but {bf_names[0] if bf_names else "?"} in BF16** ⚠️\n')

    f.write('\n## Overall conclusion\n\n')
    if all_same:
        f.write('→ **All 4 configs: ranking unchanged between FP16 and BF16**. dtype generalisation success.\n')
    else:
        f.write('→ Some ranking changes detected. See per-config details above.\n')

print(f'Saved {rank_md}')


# ─── 4) Plot ───
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, cname in zip(axes.flat, CONFIG_ORDER):
    backends = IMPLS
    x = np.arange(len(backends))
    width = 0.4

    fp_vals = [mean_of(fp16_t.get((cname, impl, 'fwdbwd'), [])) for impl in backends]
    bf_vals = [mean_of(bf16_t.get((cname, impl, 'fwdbwd'), [])) for impl in backends]

    ax.bar(x - width/2, fp_vals, width, label='FP16', color='#1f77b4', alpha=0.85)
    ax.bar(x + width/2, bf_vals, width, label='BF16', color='#ff7f0e', alpha=0.85)
    for i, v in enumerate(fp_vals):
        if v == v: ax.text(x[i] - width/2, v + 2, f'{v:.0f}', ha='center', fontsize=8)
    for i, v in enumerate(bf_vals):
        if v == v: ax.text(x[i] + width/2, v + 2, f'{v:.0f}', ha='center', fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(backends, rotation=15)
    ax.set_ylabel('TFLOPs/s (fwd+bwd)')
    cfg = config_meta[cname]
    causal_str = 'causal' if cfg['causal'] else 'non-causal'
    ax.set_title(f'{cname}\n({causal_str}, hdim={cfg["headdim"]}, '
                 f'seq={cfg["seqlen"]}, batch={cfg["batch_size"]})', fontsize=10)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('A100 80GB SXM4 (GPU 7) — FP16 vs BF16 dtype generalisation (fwd+bwd, inner repeats=30)',
             y=1.0)
plt.tight_layout()
plot_path = HERE / 'dtype_fwd_bwd_comparison.png'
plt.savefig(plot_path, dpi=120, bbox_inches='tight'); plt.close()
print(f'Saved {plot_path}')

print('\n=== Analysis complete ===')
