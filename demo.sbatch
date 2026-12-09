#!/usr/bin/env bash
#SBATCH --job-name=star-residual-demo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
exec ./run.sh demo --check
