#!/usr/bin/env bash
#SBATCH --job-name=td-v-prepare
#SBATCH --partition=A100
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=120
#SBATCH --no-requeue
# CPU only: no GPU is requested. Arguments: SOURCE_DIR PYTHON PROJECT_DIR.
. "$1/scripts/slurm/dicl/common.sh"
"$python" -u "$source_dir/scripts/vex/prepare.py" --project "$project"
