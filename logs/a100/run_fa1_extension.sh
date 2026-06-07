#!/bin/bash
# FA1 extension — fill the missing FA1 baseline for variability check + dtype check.
#
# Plan:
#   - FP16 × 3 outer runs (mean±std on 4 selected configs)
#   - BF16 × 1 attempt (expected: unsupported, capture failure mode)
#
# Must be run in FA1 venv (~/flash-attention-fa1/.venv).
# GPU: physical GPU 7 only.

set -e

# FA1 repo root + venv
FA1_ROOT="$HOME/flash-attention-fa1"
SCRIPT="$HOME/flash-attention/benchmarks/benchmark_fa1_selected.py"
OUT_DIR="$HOME/flash-attention/results/fa1_extension_v1"
RAW_DIR="$OUT_DIR/raw"
mkdir -p "$RAW_DIR"

cd "$FA1_ROOT"
source .venv/bin/activate

export CUDA_HOME=$HOME/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# ─── Pre-run GPU 7 sanity ───
echo "=== Pre-run GPU 7 status ==="
nvidia-smi -i 7
GPU7_MEM=$(nvidia-smi -i 7 --query-gpu=memory.used --format=csv,noheader,nounits)
GPU7_PROCS=$(nvidia-smi -i 7 --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$GPU7_MEM" -gt 1024 ] || [ "$GPU7_PROCS" -gt 0 ]; then
  echo "❌ GPU 7 busy. Aborting."
  exit 2
fi
echo "✅ GPU 7 clear."

# ─── env_info ───
ENV_FILE="$OUT_DIR/env_info.txt"
{
  echo "=== FA1 Extension env_info ==="
  echo "date: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "hostname: $(hostname)"
  echo "CUDA_VISIBLE_DEVICES (for benchmark): 7"
  echo "venv: $FA1_ROOT/.venv"
  echo ""
  echo "--- python --version ---"
  python --version
  echo ""
  echo "--- library versions (FA1 venv) ---"
  python -c "import torch; print('torch:', torch.__version__)"
  python -c "import flash_attn; print('flash_attn:', flash_attn.__version__)"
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

# ─── FP16 × 3 outer runs ───
NUM_RUNS=${NUM_RUNS:-3}
for i in $(seq 1 "$NUM_RUNS"); do
  RUN_ID=$(printf '%02d' "$i")
  OUT_JSON="$RAW_DIR/fa1_fp16_run${RUN_ID}.json"
  STDOUT="$RAW_DIR/fa1_fp16_run${RUN_ID}_stdout.txt"
  echo ""
  echo "===== FA1 FP16 Run $i / $NUM_RUNS  $(date '+%H:%M:%S')  (GPU 7) ====="
  CUDA_VISIBLE_DEVICES=7 python "$SCRIPT" \
      --dtype fp16 --run-idx "$i" --out "$OUT_JSON" \
      > "$STDOUT" 2>&1
  echo "  saved $OUT_JSON"
done

# ─── BF16 attempt (1 run, expected failure) ───
echo ""
echo "===== FA1 BF16 attempt $(date '+%H:%M:%S')  (GPU 7) — expected to fail ====="
CUDA_VISIBLE_DEVICES=7 python "$SCRIPT" \
    --dtype bf16 --run-idx 1 \
    --out "$RAW_DIR/fa1_bf16.json" \
    > "$RAW_DIR/fa1_bf16_stdout.txt" 2>&1 || true
echo "  saved $RAW_DIR/fa1_bf16.json (status may be 'unsupported')"

# ─── Post-run GPU 7 sanity ───
{
  echo ""
  echo "--- nvidia-smi -i 7 (post-run) ---"
  nvidia-smi -i 7
} >> "$ENV_FILE"

echo ""
echo "===== Done ====="
ls -la "$RAW_DIR"
