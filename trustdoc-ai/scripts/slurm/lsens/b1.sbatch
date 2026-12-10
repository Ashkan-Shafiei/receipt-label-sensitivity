#!/usr/bin/env bash
#SBATCH --job-name=td-l-b1
#SBATCH --partition=A100
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=180
#SBATCH --no-requeue
#SBATCH --gres=gpu:1g.20gb:1
# Arguments: SOURCE_DIR PYTHON PROJECT_DIR. Resumes from the files already written.
. "$1/scripts/slurm/dicl/common.sh"
nvidia-smi -L
nvidia-smi --query-gpu=memory.total --format=csv
"$python" -u "$source_dir/scripts/lsens/run.py" b1 --project "$project" --budget $((180 * 60 - 120))
