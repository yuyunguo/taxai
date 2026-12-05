#!/bin/bash
# Submit one job per explainer (GPU count from the config), then the judge after all succeed.
set -euo pipefail
cd "$(dirname "$0")/../.."; source cluster/study2/env.sh; mkdir -p logs
# Abort before submitting any jobs if a production input or model is still staging.
test -s "$S2_ROOT/bundle/prompts.jsonl"
test -s "$S2_ROOT/bundle/matched_prompts.jsonl"
test -s "$S2_ROOT/model_digests.txt"
test -s "$S2_ROOT/frontier-122b/vllm-v0.17.1.sif"
test -s "$S2_ROOT/frontier-122b/model/model.safetensors.index.json"
frontier_job="${FRONTIER_JOB_ID:-}"
if [[ -n "$frontier_job" && ! "$frontier_job" =~ ^[0-9]+$ ]]; then
  echo "FRONTIER_JOB_ID must be a numeric Slurm job ID" >&2
  exit 2
fi
ids=()
while IFS=$'\t' read -r tag ctx gpus name backend; do
  step=explain
  if [[ "$backend" == vllm ]]; then
    if [[ -n "$frontier_job" ]]; then
      ids+=("$frontier_job")
      echo "existing frontier job -> $frontier_job"
      continue
    fi
    step=vllm-production
  fi
  id=$(sbatch --parsable --job-name="s2-$name" --gres="gpu:h100:$gpus" cluster/study2/job.sbatch "$step" "$tag" "$ctx")
  ids+=("${id%%;*}"); echo "explain $tag ($gpus GPU) -> $id"
done < <("$PYTHON" -c "import json;c=json.load(open('plan/study2-config.json'))
for e in c['explainers']: print(e['tag'], e.get('num_ctx', 8192), e.get('gpus', 1), e['tag'].replace(':','-').replace('.','').replace('/','-'), e.get('backend', 'ollama'), sep='\t')")
read -r judge jg < <("$PYTHON" -c "import json;c=json.load(open('plan/study2-config.json'));print(c['judge_model'], c.get('judge_gpus', 1))")
dep=$(IFS=:; echo "${ids[*]}")
echo "judge $judge -> $(sbatch --parsable --job-name=s2-judge --gres="gpu:h100:$jg" --kill-on-invalid-dep=yes --dependency="afterok:$dep" cluster/study2/job.sbatch judge "$judge")"
