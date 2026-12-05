#!/bin/bash
# Runs INSIDE a Slurm allocation (no nested srun: it fails on the cluster compute nodes).
# Starts a private Ollama server on this job's GPUs, runs one step, stops the server.
# Usage: serve_and_run.sh explain <model> <num_ctx> | judge <judge_model> | smoke
set -euo pipefail
cd "$(dirname "$0")/../.."; source cluster/study2/env.sh
BUNDLE="${BUNDLE:-$S2_ROOT/bundle}"; RUNS="${RUNS:-$S2_ROOT/runs}"; mkdir -p "$RUNS"
export BUNDLE RUNS
if [[ "$1" == vllm-* ]]; then
  exec bash cluster/study2/frontier_run.sh "$2" "$3" "${1#vllm-}"
fi
export OLLAMA_HOST="127.0.0.1:$((20000 + RANDOM % 20000))"    # localhost only; unique per job
"$OLLAMA_BIN" serve > "logs/ollama-${SLURM_JOB_ID:-local}.log" 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for _ in $(seq 90); do curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null && break; sleep 2; done
echo "job ${SLURM_JOB_ID:-local} on $(hostname); CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv
export OLLAMA_HOST="http://$OLLAMA_HOST"
load_and_check() {   # load the model, then require it to sit 100% on the GPU(s)
  "$OLLAMA_BIN" run "$1" "Reply OK." >/dev/null
  "$OLLAMA_BIN" ps | tee -a "$RUNS/gpu_placement.txt"
  "$OLLAMA_BIN" ps | grep -q "100% GPU" || { echo "model $1 not fully on GPU: request more GPUs"; exit 3; }
}
case "$1" in
  explain)
    load_and_check "$2"
    "$PYTHON" -u -m src.study2.runner --prompts "$BUNDLE/prompts.jsonl" --out "$RUNS" --model "$2" --num-ctx "$3" ;;
  judge)
    load_and_check "$2"
    "$PYTHON" -u -m src.study2.judge --prompts "$BUNDLE/prompts.jsonl" --out "$RUNS" --judge "$2" ;;
  smoke)
    "$PYTHON" -m src.study2.synthetic_stdlib --out "$S2_ROOT/smoke" --n 10
    m=$("$PYTHON" -c "import json;print(json.load(open('plan/study2-config.json'))['explainers'][0]['tag'])")
    load_and_check "$m"
    "$PYTHON" -u -m src.study2.runner --prompts "$S2_ROOT/smoke/prompts.jsonl" --out "$S2_ROOT/smoke/runs" --model "$m"
    "$PYTHON" -m src.study2.synthetic_stdlib --check "$S2_ROOT/smoke/runs" ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
