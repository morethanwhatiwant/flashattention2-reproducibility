#!/usr/bin/env bash
# FA1 A6000 Phase 4 — 24-config sequential sweep.
# - GPU 7 only (CUDA_VISIBLE_DEVICES=7)
# - timeout 600s per config
# - per-config stdout/stderr/exitcode preserved in raw/
# - one config failure does NOT stop the sweep (no `set -e`)
set -u

ROOT=/nas/home/ohsohs/flash-attention/results/fa1_a6000_phase4_official
PYTHON=/nas/home/ohsohs/flash-attention-fa1/.venv/bin/python
LOG="$ROOT/sweep_stdout.log"

export LD_LIBRARY_PATH=/nas/home/ohsohs/cuda-12.4/lib64:/opt/conda/lib:${LD_LIBRARY_PATH:-}

cd "$ROOT"

# --- pre-run GPU 7 snapshot ---
{
  echo "=== sweep pre-run GPU 7 snapshot ==="
  date -u
  nvidia-smi -i 7 --query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version --format=csv
  nvidia-smi -i 7 --query-compute-apps=pid,process_name,used_memory --format=csv
} > sweep_gpu_pre.txt

START_TS=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
echo "[$START_TS] sweep start" | tee "$LOG"

for cfg in configs/config_*.py; do
  name=$(basename "$cfg" .py)
  t0=$(date -u '+%H:%M:%S')
  echo "[$t0] running $name ..." | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=7 timeout 600 "$PYTHON" "$cfg" \
      > "raw/${name}.stdout.txt" 2> "raw/${name}.stderr.txt"
  ec=$?
  echo "$ec" > "raw/${name}.exitcode"
  t1=$(date -u '+%H:%M:%S')
  echo "[$t1] $name exit=$ec" | tee -a "$LOG"
done

END_TS=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
echo "[$END_TS] sweep end" | tee -a "$LOG"

# --- post-run GPU 7 snapshot ---
{
  echo "=== sweep post-run GPU 7 snapshot ==="
  date -u
  nvidia-smi -i 7 --query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version --format=csv
  nvidia-smi -i 7 --query-compute-apps=pid,process_name,used_memory --format=csv
} > sweep_gpu_post.txt

echo "[done] log=$LOG  pre=sweep_gpu_pre.txt  post=sweep_gpu_post.txt"
