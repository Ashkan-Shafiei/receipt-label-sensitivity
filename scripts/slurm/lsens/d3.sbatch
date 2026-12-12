#!/usr/bin/env bash
#SBATCH --job-name=td-l-d3
#SBATCH --partition=RTX
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=90
#SBATCH --no-requeue
#SBATCH --gres=gpu:2080_ti:1
# Arguments: SOURCE_DIR PYTHON PROJECT_DIR. Resumes from the files already written.
# RTX 2080 Ti (11 GB, no BF16 units): FP16 (protocol-lsens.md, amendment 2).
. "$1/scripts/slurm/dicl/common.sh"
export TD_DTYPE=float16
nvidia-smi
"$python" -u "$source_dir/scripts/lsens/run.py" d3 --project "$project" --budget $((90 * 60 - 120))
