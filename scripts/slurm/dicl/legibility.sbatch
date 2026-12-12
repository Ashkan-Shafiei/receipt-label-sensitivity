#!/usr/bin/env bash
#SBATCH --job-name=td-q-legibility
#SBATCH --partition=A100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=120
#SBATCH --no-requeue
#SBATCH --gres=gpu:1g.20gb:1
. "$1/scripts/slurm/dicl/common.sh"
"$python" -u "$source_dir/scripts/dicl/legibility.py" --project "$project" --budget 6600
