#!/bin/bash
# Run inside the job.sbatch allocation with the pinned checkpoint staged on the cluster.
set -euo pipefail
model=$1
context=$2
mode=$3
stage="$S2_ROOT/frontier-122b"
port=$((20000 + SLURM_JOB_ID % 20000))
module load apptainer/1.5.0
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_HOST="http://127.0.0.1:$port"
apptainer exec --nv --bind "$stage:/study" "$stage/vllm-v0.17.1.sif"     vllm serve /study/model --host 127.0.0.1 --port "$port"     --served-model-name "$model" --tensor-parallel-size 4 --language-model-only     --max-model-len "$context" --max-num-seqs 2 --enforce-eager     --reasoning-parser qwen3 >"logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for attempt in $(seq 180); do
    if curl -fsS "$VLLM_HOST/health" >/dev/null 2>&1; then break; fi
    kill -0 "$server" || exit 1
    sleep 5
done
curl -fsS "$VLLM_HOST/health" >/dev/null
nvidia-smi --query-gpu=index,name,memory.used --format=csv
if [[ "$mode" == smoke ]]; then
    synthetic="$stage/runner-smoke-$SLURM_JOB_ID"
    "$PYTHON" -m src.study2.synthetic_stdlib --out "$synthetic" --n 2
    "$PYTHON" -u -m src.study2.runner --backend vllm --model "$model" --num-ctx "$context"         --prompts "$synthetic/prompts.jsonl" --out "$synthetic/runs"
    "$PYTHON" -m src.study2.synthetic_stdlib --check "$synthetic/runs"
    "$PYTHON" -m src.study2.matched_prompts --prompts "$synthetic/prompts.jsonl" --out "$synthetic/matched.jsonl"
    "$PYTHON" -u -m src.study2.runner --backend vllm --model "$model" --num-ctx "$context" \
        --prompts "$synthetic/matched.jsonl" --out "$synthetic/matched-runs"
    "$PYTHON" - "$model" "$synthetic" <<'PYTHON_CODE'
from pathlib import Path
import sys
from src.study2.runner import read_jsonl
from src.study2.validate import validate_matched_run

model, directory = sys.argv[1:]
root = Path(directory)
prompts = root / "matched.jsonl"
quality = validate_matched_run(model, prompts, root / "matched-runs",
                               {row["case_id"] for row in read_jsonl(prompts)})
print("Matched condition:", quality)
if any(quality.values()):
    raise SystemExit(1)
PYTHON_CODE
else
    "$PYTHON" -u -m src.study2.runner --backend vllm --model "$model" --num-ctx "$context"         --prompts "$BUNDLE/prompts.jsonl" --out "$RUNS"
    "$PYTHON" -u -m src.study2.runner --backend vllm --model "$model" --num-ctx "$context"         --prompts "$BUNDLE/matched_prompts.jsonl" --out "$S2_ROOT/matched-runs"
fi
