#!/usr/bin/env bash
#SBATCH --job-name=td-q-smoke
#SBATCH --partition=A100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=90
#SBATCH --no-requeue
#SBATCH --gres=gpu:1g.20gb:1
. "$1/scripts/slurm/dicl/common.sh"
for s in prepare diagnose train evaluate report; do stage "$s" || exit $?; done
