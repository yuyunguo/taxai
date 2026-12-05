#!/usr/bin/env bash
# Workstation: pull the run directory back, check completeness, analyse, and copy aggregate JSON for the Mac.
# Usage: CLUSTER=<host> S2_ROOT=<remote dir> bash scripts/study2/receive_and_analyze.sh
set -euo pipefail
PY="${PY:-$HOME/workspace/taxai/.venv/bin/python}"; OUT=data_v2/study2
if [[ "${SKIP_RSYNC:-0}" != 1 ]]; then
  rsync -a "$CLUSTER:$S2_ROOT/runs/" "$OUT/runs/"
  rsync -a "$CLUSTER:$S2_ROOT/matched-runs/" "$OUT/matched-runs/"
fi
"$PY" -m src.study2.analyze --config plan/study2-config.json --key "$OUT/cases_key.parquet" \
  --prompts "$OUT/prompts.jsonl" --runs "$OUT/runs" --matched-prompts "$OUT/matched_prompts.jsonl" --matched-runs "$OUT/matched-runs" \
  --out "$OUT/study2_results.json"
! grep -q hadm_id "$OUT/study2_results.json" && echo "aggregate-only check passed: $OUT/study2_results.json"
