#!/bin/bash
# FP16 vs BF16 dtype generalisation check — 4 configs × 4 baselines on GPU 7.
#
# Default: 1 outer run (sufficient for trend check; combine with NUM_RUNS for repeats).
# Usage:
#   bash results/dtype_generalisation_bf16_v1/run_dtype_check.sh
#   NUM_RUNS=3 bash results/dtype_generalisation_bf16_v1/run_dtype_check.sh

set -e
cd "$(dirname "$0")/../.."   # project root: ~/flash-attention

NUM_RUNS=${NUM_RUNS:-1}
OUT_DIR="results/dtype_generalisation_bf16_v1"
RAW_DIR="$OUT_DIR/raw"
mkdir -p "$RAW_DIR"

# ─── Pre-run GPU 7 sanity ───
echo "=== Pre-run GPU 7 status ==="
nvidia-smi -i 7
GPU7_MEM=$(nvidia-smi -i 7 --query-gpu=memory.used --format=csv,noheader,nounits)
GPU7_PROCS=$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader | wc -l)
echo "GPU 7 used memory (MiB): $GPU7_MEM   processes: $GPU7_PROCS"
if [ "$GPU7_MEM" -gt 1024 ] || [ "$GPU7_PROCS" -gt 0 ]; then
  echo "❌ GPU 7 is busy. Aborting."
  exit 2
fi
echo "✅ GPU 7 clear. Proceeding."

# ─── env_info ───
ENV_FILE="$OUT_DIR/env_info.txt"
{
  echo "=== Dtype Generalisation env_info ==="
  echo "date: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "hostname: $(hostname)"
  echo "CUDA_VISIBLE_DEVICES (for benchmark): 7"
  echo "NUM_RUNS (outer): $NUM_RUNS"
  echo ""
  echo "--- python --version ---"
  python --version
  echo ""
  echo "--- library versions ---"
  python -c "import torch; print('torch:', torch.__version__)"
  python -c "import flash_attn; print('flash_attn:', flash_attn.__version__)"
  python -c "import triton; print('triton:', triton.__version__)"
  python -c "import xformers; print('xformers:', xformers.__version__)"
  echo ""
  echo "--- env vars ---"
  echo "CUDA_HOME=$CUDA_HOME"
  echo ""
  echo "--- nvidia-smi (full, pre-run) ---"
  nvidia-smi
  echo ""
  echo "--- nvidia-smi -i 7 (pre-run) ---"
  nvidia-smi -i 7
} > "$ENV_FILE" 2>&1
echo "Saved env info → $ENV_FILE"

# ─── Run N outer iterations × both dtypes ───
for i in $(seq 1 "$NUM_RUNS"); do
  echo ""
  echo "===== Outer Run $i / $NUM_RUNS  $(date '+%H:%M:%S')  (GPU 7) ====="
  STDOUT="$RAW_DIR/run_${i}_stdout.txt"
  CUDA_VISIBLE_DEVICES=7 python benchmarks/benchmark_dtype_selected.py \
      --dtype both \
      --out-dir "$RAW_DIR" \
      --run-idx "$i" \
      > "$STDOUT" 2>&1
  echo "  stdout → $STDOUT"
done

# ─── Post-run GPU 7 sanity ───
{
  echo ""
  echo "--- nvidia-smi -i 7 (post-run) ---"
  nvidia-smi -i 7
} >> "$ENV_FILE"

echo ""
echo "===== Done. Outputs in $RAW_DIR ====="
ls -la "$RAW_DIR"
