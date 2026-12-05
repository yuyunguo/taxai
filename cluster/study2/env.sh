# Cluster settings. Source before any Study 2 step: `source cluster/study2/env.sh`.
export S2_ROOT=/path/to/study2   # code in $S2_ROOT/code, bundle in $S2_ROOT/bundle
export OLLAMA_MODELS="$S2_ROOT/ollama_models"        # ~280 GB, counts against the shared 5 TB lab quota
export OLLAMA_BIN="$S2_ROOT/ollama/bin/ollama"
export OLLAMA_NUM_PARALLEL=1                         # one request at a time, as in Study 1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_KEEP_ALIVE=30m
export OLLAMA_FLASH_ATTENTION=1
export PYTHON=/usr/bin/python3                       # GPU jobs need only the standard library (3.10 is enough)
export TEST_VENV="$S2_ROOT/.venv"                    # optional: module python/3.14.8 venv for the unit tests
