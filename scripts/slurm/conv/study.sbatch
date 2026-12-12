#!/usr/bin/env bash
#SBATCH --job-name=td-c-study
#SBATCH --partition=A100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=780
#SBATCH --no-requeue
#SBATCH --gres=gpu:1g.20gb:1
# Arguments: SOURCE_DIR PYTHON PROJECT_DIR. Everything resumes from its own files.
. "$1/scripts/slurm/dicl/common.sh"
nvidia-smi -L
"$python" -u "$source_dir/scripts/conv/run.py" all --project "$project" --budget $((780 * 60 - 300))
