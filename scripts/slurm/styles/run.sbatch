#!/usr/bin/env bash
#SBATCH --job-name=td-s-run
#SBATCH --partition=A100
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=300
#SBATCH --no-requeue
#SBATCH --gres=gpu:1g.20gb:1
# Arguments: SOURCE_DIR PYTHON PROJECT_DIR. Every model's answers resume from their own file.
. "$1/scripts/slurm/dicl/common.sh"
nvidia-smi -L
"$python" -u "$source_dir/scripts/styles/run.py" --project "$project" --budget $((300 * 60 - 300))
