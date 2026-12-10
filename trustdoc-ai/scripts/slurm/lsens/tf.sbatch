#!/usr/bin/env bash
#SBATCH --job-name=td-l-tf
#SBATCH --partition=A100
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=210
#SBATCH --no-requeue
#SBATCH --gres=gpu:1g.20gb:1
# Arguments: SOURCE_DIR PYTHON PROJECT_DIR. Resumes from the files already written.
. "$1/scripts/slurm/dicl/common.sh"
nvidia-smi -L
nvidia-smi --query-gpu=memory.total --format=csv
"$python" -u "$source_dir/scripts/lsens/run.py" tf --project "$project" --budget $((210 * 60 - 120))
