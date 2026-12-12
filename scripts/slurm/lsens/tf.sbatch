#!/usr/bin/env bash
#SBATCH --job-name=td-l-tf
#SBATCH --partition=RTX
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=175
#SBATCH --no-requeue
#SBATCH --gres=gpu:2080_ti:1
# Arguments: SOURCE_DIR PYTHON PROJECT_DIR. Resumes from the files already written: models whose scores are complete
# (scored on the A100 in BF16 before 2026-12-11) are skipped. RTX 2080 Ti: FP16 (protocol-anomaly.md amendment 3).
. "$1/scripts/slurm/dicl/common.sh"
export TD_DTYPE=float16
nvidia-smi
"$python" -u "$source_dir/scripts/lsens/run.py" tf --project "$project" --budget $((175 * 60 - 120))
