"""FA1 v1.0.9 24-config generator for A6000 (Phase 4 Step 3).

Reads the ORIGINAL FA1 benchmark_flash_attention.py (NEVER modified) and writes
24 copies into configs/, each with ONLY these 5 module-level variables changed:
    batch_size, nheads, seqlen, n (always 2048), causal

`d = n // nheads` is left intact in the source so headdim derives automatically:
    nheads=32 -> d=64
    nheads=16 -> d=128

Filename pattern: config_NN_seqSSS_hHH_dDD_(non)causal.py

Source preservation: this script READS but never WRITES the source file.
Any modification would change its SHA256 — caller verifies before/after.
"""
import os
import re
import sys

SOURCE = '/nas/home/ohsohs/flash-attention-fa1/benchmarks/benchmark_flash_attention.py'
OUT_DIR = '/nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official/configs'

# Required: user-specified n value (paper Fig 5 dim convention)
N_FIXED = 2048

# 24-config grid (user-provided, verbatim)
# Each tuple: (idx, batch_size, nheads, seqlen, causal)
GRID = [
    # noncausal, hdim=64 (nheads=32)
    ( 1, 32, 32,   512, False),
    ( 2, 16, 32,  1024, False),
    ( 3,  8, 32,  2048, False),
    ( 4,  4, 32,  4096, False),
    ( 5,  2, 32,  8192, False),
    ( 6,  1, 32, 16384, False),
    # noncausal, hdim=128 (nheads=16)
    ( 7, 32, 16,   512, False),
    ( 8, 16, 16,  1024, False),
    ( 9,  8, 16,  2048, False),
    (10,  4, 16,  4096, False),
    (11,  2, 16,  8192, False),
    (12,  1, 16, 16384, False),
    # causal, hdim=64
    (13, 32, 32,   512, True),
    (14, 16, 32,  1024, True),
    (15,  8, 32,  2048, True),
    (16,  4, 32,  4096, True),
    (17,  2, 32,  8192, True),
    (18,  1, 32, 16384, True),
    # causal, hdim=128
    (19, 32, 16,   512, True),
    (20, 16, 16,  1024, True),
    (21,  8, 16,  2048, True),
    (22,  4, 16,  4096, True),
    (23,  2, 16,  8192, True),
    (24,  1, 16, 16384, True),
]


def substitute(src, batch_size, nheads, seqlen, n, causal):
    """Replace 5 module-level variables. Each line anchored to be exactly the
    original pattern -> no risk of touching anything else."""
    replacements = [
        (r'^batch_size = \d+\s*$', f'batch_size = {batch_size}'),
        (r'^nheads = \d+\s*$',      f'nheads = {nheads}'),
        (r'^seqlen = \d+\s*$',      f'seqlen = {seqlen}'),
        (r'^n = \d+\s*$',           f'n = {n}'),
        (r'^causal = (True|False)\s*$', f'causal = {causal}'),
    ]
    out = src
    counts = {}
    for pat, repl in replacements:
        out_new, k = re.subn(pat, repl, out, count=1, flags=re.MULTILINE)
        if k != 1:
            raise RuntimeError(f'pattern {pat!r} matched {k} times (expected 1)')
        counts[pat] = k
        out = out_new
    return out, counts


def main():
    if not os.path.isfile(SOURCE):
        sys.exit(f'[ERROR] source missing: {SOURCE}')
    with open(SOURCE) as fp:
        src = fp.read()
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f'source: {SOURCE}')
    print(f'out_dir: {OUT_DIR}')
    print(f'configs to generate: {len(GRID)}')
    print('')

    for idx, batch_size, nheads, seqlen, causal in GRID:
        hdim = N_FIXED // nheads
        suffix = 'causal' if causal else 'noncausal'
        fname = f'config_{idx:02d}_seq{seqlen}_h{nheads}_d{hdim}_{suffix}.py'
        out_path = os.path.join(OUT_DIR, fname)
        new_src, _ = substitute(src, batch_size, nheads, seqlen, N_FIXED, causal)
        with open(out_path, 'w') as fp:
            fp.write(new_src)
        print(f'  [{idx:02d}] bs={batch_size:>2d} h={nheads:>2d} sl={seqlen:>5d} d={hdim:>3d} causal={str(causal):<5s} -> {fname}')

    print('')
    print(f'done: wrote {len(GRID)} configs')


if __name__ == '__main__':
    main()
