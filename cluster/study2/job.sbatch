#!/bin/bash -l
#SBATCH --job-name=s2
#SBATCH --partition=gen-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --chdir=/path/to/study2/code
# Generic Study 2 GPU job. Arguments are passed to serve_and_run.sh, e.g.
#   sbatch --job-name=s2-smoke --time=00:30:00 cluster/study2/job.sbatch smoke
#   sbatch --job-name=s2-qwen14 cluster/study2/job.sbatch explain qwen2.5:14b 8192
#   sbatch --gres=gpu:h100:2 cluster/study2/job.sbatch explain qwen2.5:72b-instruct-q8_0 8192
# Resubmitting the same command resumes; finished responses are skipped.
set -euo pipefail
bash cluster/study2/serve_and_run.sh "$@"
