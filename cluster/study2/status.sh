#!/bin/bash
# Progress per explainer (responses / prompts) and the queue.
cd "$(dirname "$0")/../.."; source cluster/study2/env.sh
n=$(wc -l < "$S2_ROOT/bundle/prompts.jsonl")
for f in "$S2_ROOT"/runs/responses/*.jsonl; do [ -f "$f" ] && printf "%-40s %6d / %d\n" "$(basename "$f")" "$(wc -l < "$f")" "$n"; done
j="$S2_ROOT/runs/judge/argued_direction.jsonl"; [ -f "$j" ] && echo "judge: $(wc -l < "$j") / $(( n / 2 * $("$PYTHON" -c "import json;print(len(json.load(open('plan/study2-config.json'))['explainers']))") ))"
squeue -u "$USER" -o "%.10i %.20j %.8T %.10M %R"
