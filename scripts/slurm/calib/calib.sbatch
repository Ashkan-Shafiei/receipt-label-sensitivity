#!/usr/bin/env bash
#SBATCH --job-name=td-k-calib
#SBATCH --partition=A100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=400
#SBATCH --no-requeue
#SBATCH --gres=gpu:1g.20gb:1
# Arguments: SOURCE_DIR PYTHON PROJECT_DIR. Everything resumes from its own files.
. "$1/scripts/slurm/dicl/common.sh"
nvidia-smi -L
"$python" -u "$source_dir/scripts/calib/run.py" --project "$project" --budget $((400 * 60 - 300))
