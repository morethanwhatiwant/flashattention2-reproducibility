"""Parse FA1 A6000 sweep raw outputs into status_summary.csv + .md.

Inputs (per config N in 1..24):
  raw/config_NN_seqSSS_hHH_dDD_(non)causal.stdout.txt
  raw/config_NN_seqSSS_hHH_dDD_(non)causal.stderr.txt
  raw/config_NN_seqSSS_hHH_dDD_(non)causal.exitcode

Outputs (in result root):
  status_summary.csv
  status_summary.md

Status classification (priority order):
  1. unknown                     — any of stdout/stderr/exitcode missing
  2. ok                          — exit==0 AND all 3 FA sections in stdout
  3. hardware_required           — "requires A100 or H100" in stdout/stderr
  4. shmem_oom                   — "OutOfResources" AND "shared memory" in stderr
  5. timeout                     — exit==124
  6. flash_ok_pytorch_failed     — FA 3 sections present + OOM in stderr (FA OK, PT OOM)
  7. oom                         — OOM in stderr (FA itself failed)
  8. error                       — other nonzero exit
  9. unknown                     — fallthrough

NO interpretation: this script does classification only. No TFLOPs/s, no ranking,
no comparison with FA2 or A100 results.
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path('/nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official')
RAW = ROOT / 'raw'

# config_NN_seqSSS_hHH_dDD_(non)causal
FNAME_RE = re.compile(r'^config_(\d{2})_seq(\d+)_h(\d+)_d(\d+)_(noncausal|causal)$')

# Batch lookup by seqlen (paper Fig 5 convention, total tokens = 16384)
BS_MAP = {512: 32, 1024: 16, 2048: 8, 4096: 4, 8192: 2, 16384: 1}


def classify(stdout_text, stderr_text, exit_code):
    """Return (status, short_error_msg)."""
    if exit_code is None or stdout_text is None or stderr_text is None:
        return 'unknown', 'file missing'

    fa_fwd = 'FlashAttention - Forward pass' in stdout_text
    fa_bwd = 'FlashAttention - Backward pass' in stdout_text
    fa_fwdbwd = 'FlashAttention - Forward + Backward pass' in stdout_text
    fa_all = fa_fwd and fa_bwd and fa_fwdbwd

    combined = stdout_text + '\n' + stderr_text
    combined_lower = combined.lower()

    has_hw_req = 'requires A100 or H100' in combined
    has_shmem_oom = ('OutOfResources' in stderr_text) and ('shared memory' in stderr_text)
    has_oom = ('CUDA out of memory' in combined) or ('cuda error: out of memory' in combined_lower)

    if exit_code == 0 and fa_all:
        return 'ok', ''

    if has_hw_req:
        first = next((l for l in stderr_text.splitlines() if 'requires A100' in l),
                     'RuntimeError: requires A100 or H100')
        return 'hardware_required', first.strip()[:200]

    if has_shmem_oom:
        first = next((l for l in stderr_text.splitlines() if 'OutOfResources' in l),
                     next((l for l in stderr_text.splitlines() if 'shared memory' in l),
                          'OutOfResources / shared memory'))
        return 'shmem_oom', first.strip()[:200]

    if exit_code == 124:
        return 'timeout', '(timeout 600s)'

    if fa_all and has_oom:
        first = next((l for l in stderr_text.splitlines() if 'out of memory' in l.lower()),
                     'CUDA out of memory')
        return 'flash_ok_pytorch_failed', first.strip()[:200]

    if has_oom:
        first = next((l for l in stderr_text.splitlines() if 'out of memory' in l.lower()),
                     'CUDA out of memory')
        return 'oom', first.strip()[:200]

    if exit_code != 0:
        lines = [l.strip() for l in stderr_text.splitlines() if l.strip()]
        first = lines[-1] if lines else f'exit_code={exit_code}'
        return 'error', first[:200]

    return 'unknown', f'exit=0 but FA sections incomplete (fwd={fa_fwd}, bwd={fa_bwd}, fb={fa_fwdbwd})'


def load(stdout_path, stderr_path, exitcode_path):
    so = se = None
    ec = None
    if stdout_path.exists():
        so = stdout_path.read_text(errors='replace')
    if stderr_path.exists():
        se = stderr_path.read_text(errors='replace')
    if exitcode_path.exists():
        try:
            ec = int(exitcode_path.read_text().strip())
        except Exception:
            ec = None
    return so, se, ec


def main():
    if not RAW.exists():
        sys.exit(f'raw/ folder missing: {RAW}')

    rows = []
    stdouts = sorted(RAW.glob('config_*.stdout.txt'))
    for so_path in stdouts:
        name = so_path.name.rsplit('.stdout.txt', 1)[0]
        m = FNAME_RE.match(name)
        if not m:
            continue
        idx = int(m.group(1))
        seqlen = int(m.group(2))
        nheads = int(m.group(3))
        hdim = int(m.group(4))
        causal = (m.group(5) == 'causal')
        batch = BS_MAP[seqlen]

        stderr_path = RAW / f'{name}.stderr.txt'
        exitcode_path = RAW / f'{name}.exitcode'
        so_text, se_text, ec = load(so_path, stderr_path, exitcode_path)
        status, first_err = classify(so_text, se_text, ec)

        fa_fwd = 'FlashAttention - Forward pass' in (so_text or '')
        fa_bwd = 'FlashAttention - Backward pass' in (so_text or '')
        fa_fwdbwd = 'FlashAttention - Forward + Backward pass' in (so_text or '')
        pt_present = 'PyTorch Standard Attention' in (so_text or '')

        # Prefer the meaningful error line extracted by classify() (e.g. the actual
        # exception line). Fall back to the LAST non-empty stderr line only when
        # classify didn't supply one — the first line is usually just "Traceback".
        stderr_head = first_err
        if not stderr_head and se_text:
            lines = [l.strip() for l in se_text.splitlines() if l.strip()]
            if lines:
                stderr_head = lines[-1][:200]

        rows.append({
            'idx': idx,
            'filename': name + '.py',
            'batch': batch,
            'nheads': nheads,
            'headdim': hdim,
            'seqlen': seqlen,
            'causal': causal,
            'exit_code': ec if ec is not None else '',
            'status': status,
            'flash_forward_present': fa_fwd,
            'flash_backward_present': fa_bwd,
            'flash_fwd_bwd_present': fa_fwdbwd,
            'pytorch_present': pt_present,
            'stderr_head': stderr_head,
        })

    rows.sort(key=lambda r: r['idx'])

    # --- CSV ---
    csv_path = ROOT / 'status_summary.csv'
    cols = ['idx', 'filename', 'batch', 'nheads', 'headdim', 'seqlen', 'causal',
            'exit_code', 'status', 'flash_forward_present',
            'flash_backward_present', 'flash_fwd_bwd_present',
            'pytorch_present', 'stderr_head']
    with open(csv_path, 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f'[wrote] {csv_path}')

    # --- MD ---
    sweep_log = ROOT / 'sweep_stdout.log'
    sweep_start = sweep_end = '(not recorded)'
    if sweep_log.exists():
        log_text = sweep_log.read_text()
        m1 = re.search(r'\[([0-9T:Z\-]+)\] sweep start', log_text)
        m2 = re.search(r'\[([0-9T:Z\-]+)\] sweep end', log_text)
        if m1: sweep_start = m1.group(1)
        if m2: sweep_end = m2.group(1)

    counts = Counter(r['status'] for r in rows)
    status_order = ['ok', 'flash_ok_pytorch_failed', 'hardware_required',
                    'shmem_oom', 'oom', 'timeout', 'error', 'unknown']

    md = []
    md.append('# FA1 A6000 Phase 4 — status summary')
    md.append('')
    md.append(f'- raw folder: `{RAW}`')
    md.append(f'- total config measured: {len(rows)}')
    md.append(f'- sweep start: {sweep_start}')
    md.append(f'- sweep end:   {sweep_end}')
    md.append('')
    md.append('## status count')
    md.append('')
    md.append('| status | count |')
    md.append('|---|---|')
    for s in status_order:
        md.append(f'| {s} | {counts.get(s, 0)} |')
    md.append(f'| **total** | **{len(rows)}** |')
    md.append('')

    md.append('## ok config 목록')
    md.append('')
    oks = [r for r in rows if r['status'] == 'ok']
    if oks:
        md.append('| idx | filename | batch | nheads | hdim | seqlen | causal |')
        md.append('|---|---|---|---|---|---|---|')
        for r in oks:
            md.append(f"| {r['idx']:02d} | `{r['filename']}` | {r['batch']} | {r['nheads']} | {r['headdim']} | {r['seqlen']} | {r['causal']} |")
    else:
        md.append('(none)')
    md.append('')

    md.append('## non-ok config 목록')
    md.append('')
    non_oks = [r for r in rows if r['status'] != 'ok']
    if non_oks:
        md.append('| idx | filename | batch | nheads | hdim | seqlen | causal | exit_code | status | error |')
        md.append('|---|---|---|---|---|---|---|---|---|---|')
        for r in non_oks:
            err = r['stderr_head'][:120].replace('|', '\\|').replace('`', "'") if r['stderr_head'] else ''
            md.append(f"| {r['idx']:02d} | `{r['filename']}` | {r['batch']} | {r['nheads']} | {r['headdim']} | {r['seqlen']} | {r['causal']} | {r['exit_code']} | `{r['status']}` | `{err}` |")
    else:
        md.append('(none)')
    md.append('')

    md_path = ROOT / 'status_summary.md'
    md_path.write_text('\n'.join(md))
    print(f'[wrote] {md_path}')

    # --- console summary ---
    print()
    print('=== status counts ===')
    for s in status_order:
        c = counts.get(s, 0)
        if c > 0:
            print(f'  {s:30s} {c}')
    total = sum(counts.values())
    print(f'  {"total":30s} {total}')


if __name__ == '__main__':
    main()
