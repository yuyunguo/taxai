#!/bin/bash
# One-time setup on <cluster-login-node> (login node). Needs outbound internet; see the runbook if there is none.
set -euo pipefail
cd "$(dirname "$0")/../.."; source cluster/study2/env.sh
mkdir -p "$S2_ROOT/ollama" "$OLLAMA_MODELS" "$S2_ROOT/code/logs"
if [ ! -x "$OLLAMA_BIN" ]; then
  curl -fL https://ollama.com/download/ollama-linux-amd64.tgz -o "$S2_ROOT/ollama.tgz"
  tar -xzf "$S2_ROOT/ollama.tgz" -C "$S2_ROOT/ollama" && rm "$S2_ROOT/ollama.tgz"
fi
"$OLLAMA_BIN" --version
# Pull models with a temporary CPU-only server on the login node (no inference here).
export OLLAMA_HOST="127.0.0.1:$((20000 + RANDOM % 20000))"
CUDA_VISIBLE_DEVICES="" "$OLLAMA_BIN" serve > "$S2_ROOT/ollama_pull.log" 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
sleep 5
for m in $("$PYTHON" -c "import json;c=json.load(open('plan/study2-config.json'));print(' '.join([e['tag'] for e in c['explainers'] if e.get('backend', 'ollama') == 'ollama']+[c['judge_model']]))"); do
  "$OLLAMA_BIN" pull "$m"
done
"$OLLAMA_BIN" list | tee "$S2_ROOT/model_digests.txt"
# Optional unit tests (need numpy/pandas/scipy/sklearn); the GPU jobs do not depend on this.
if module load python/3.14.8 2>/dev/null; then
  [ -x "$TEST_VENV/bin/python" ] || python3 -m venv "$TEST_VENV"
  "$TEST_VENV/bin/python" -m pip install -q numpy pandas pyarrow scipy scikit-learn pytest \
    && "$TEST_VENV/bin/python" -m pytest tests/study2 -q || echo "unit tests skipped/failed here; they already pass on the workstation"
fi
