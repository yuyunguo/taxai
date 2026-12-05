#!/usr/bin/env bash
# Workstation: draw the sample, render prompts, and pack the cluster bundle.
# Run from ~/workspace/taxai_v2 on the database host:
#   PGPASSWORD=$(awk -F: 'NR==1{print $5}' ~/.pgpass) bash scripts/study2/build_bundle.sh
set -euo pipefail
PY="${PY:-$HOME/workspace/taxai/.venv/bin/python}"; OUT=data_v2/study2
if "$PY" -c "import pytest" 2>/dev/null; then "$PY" -m pytest tests/study2 -q; else echo "pytest not installed here; tests run on the cluster in setup.sh"; fi
"$PY" -m src.study2.sample --config plan/study2-config.json --out-dir "$OUT"
"$PY" -m src.study2.prompts --config plan/study2-config.json --out-dir "$OUT"
rm -rf "$OUT/bundle_stage"; mkdir -p "$OUT/bundle_stage/bundle"
cp "$OUT/prompts.jsonl" "$OUT/prompts_manifest.json" "$OUT/sample_meta.json" "$OUT/bundle_stage/bundle/"
rsync -a --relative --exclude __pycache__ src/study2 tests/study2 cluster/study2 plan/study2-config.json "$OUT/bundle_stage/"
( cd "$OUT/bundle_stage" && find . -type f ! -name SHA256SUMS -exec sha256sum {} + | sort -k2 > SHA256SUMS )
tar -czf "$OUT/study2_bundle.tgz" -C "$OUT/bundle_stage" .
sha256sum "$OUT/study2_bundle.tgz" | tee "$OUT/study2_bundle.tgz.sha256"
echo "Ship: scp $OUT/study2_bundle.tgz{,.sha256} <cluster>:\$S2_ROOT/   (cases_key.parquet stays here)"
