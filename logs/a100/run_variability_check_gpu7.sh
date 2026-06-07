#!/bin/bash
# Variability check on physical GPU 7 — re-run after v1 GPU 0 had lab contention.
#
# Same protocol as variability_check_v1:
#   - same 4 representative configs
#   - same 4 baselines (PT / FA2 / Triton / xformers)
#   - same inner repeats=30 (paper default)
#   - default outer runs = 3
#
# Difference vs v1: CUDA_VISIBLE_DEVICES=7 (physical GPU 7, lab-cleaned).
#
# Usage:
#   bash results/variability_check_gpu7_v2/run_variability_check_gpu7.sh
#   NUM_RUNS=5 bash results/variability_check_gpu7_v2/run_variability_check_gpu7.sh

set -e
cd "$(dirname "$0")/../.."   # project root: ~/flash-attention

NUM_RUNS=${NUM_RUNS:-3}
OUT_DIR="results/variability_check_gpu7_v2"
RAW_DIR="$OUT_DIR/raw"
mkdir -p "$RAW_DIR"

# ─── Pre-run GPU 7 sanity ───
echo "=== Pre-run GPU 7 status ==="
nvidia-smi -i 7
GPU7_MEM=$(nvidia-smi -i 7 --query-gpu=memory.used --format=csv,noheader,nounits)
GPU7_PROCS=$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader | wc -l)
echo "GPU 7 used memory (MiB): $GPU7_MEM   processes: $GPU7_PROCS"
if [ "$GPU7_MEM" -gt 1024 ] || [ "$GPU7_PROCS" -gt 0 ]; then
  echo "❌ GPU 7 is busy (>1GB memory or has processes). Aborting."
  exit 2
fi
echo "✅ GPU 7 clear. Proceeding."

# ─── env_info ───
ENV_FILE="$OUT_DIR/env_info.txt"
{
  echo "=== Variability Check GPU7 env_info ==="
  echo "date: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "hostname: $(hostname)"
  echo "CUDA_VISIBLE_DEVICES (for benchmark run): 7"
  echo ""
  echo "--- python --version ---"
  python --version
  echo ""
  echo "--- torch / flash_attn / triton / xformers versions ---"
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

# ─── Run N outer iterations on physical GPU 7 ───
for i in $(seq 1 "$NUM_RUNS"); do
  RUN_ID=$(printf '%02d' "$i")
  RUN_SUBDIR="$RAW_DIR/run_${RUN_ID}"
  mkdir -p "$RUN_SUBDIR"
  OUT_JSON="$RUN_SUBDIR/result.json"
  STDOUT="$RUN_SUBDIR/stdout.txt"
  echo ""
  echo "===== Run $i / $NUM_RUNS  $(date '+%H:%M:%S')  (GPU 7) ====="
  CUDA_VISIBLE_DEVICES=7 python benchmarks/benchmark_variability_selected.py \
      --run-idx "$i" \
      --out "$OUT_JSON" \
      > "$STDOUT" 2>&1
  echo "  saved $OUT_JSON + $STDOUT"
done

# ─── Post-run GPU 7 sanity ───
{
  echo ""
  echo "--- nvidia-smi -i 7 (post-run) ---"
  nvidia-smi -i 7
} >> "$ENV_FILE"

echo ""
echo "===== Done. $NUM_RUNS runs in $RAW_DIR ====="
ls -la "$RAW_DIR"
