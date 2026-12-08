#!/usr/bin/env bash
#SBATCH --job-name=td-q-evaluate
#SBATCH --partition=A100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=960
#SBATCH --no-requeue
#SBATCH --gres=gpu:1g.20gb:1
. "$1/scripts/slurm/dicl/common.sh"
stage evaluate 56700
