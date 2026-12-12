#!/usr/bin/env bash
#SBATCH --job-name=td-l-bench
#SBATCH --partition=RTX
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=45
#SBATCH --no-requeue
#SBATCH --gres=gpu:2080_ti:1
# Arguments: SOURCE_DIR PYTHON PROJECT_DIR. Uses the vLLM environment of the project (.venv-vllm), not PYTHON.
. "$1/scripts/slurm/dicl/common.sh"
nvidia-smi
vpy="$project/.venv-vllm/bin/python"
export PYTHONPATH="$source_dir/labellens"
export LABELLENS_DTYPE=float16   # RTX 2080 Ti: vLLM needs compute capability 8.0 for BF16 (protocol-lsens.md amendment 2)
for model in 2b 8b; do
  timeout 15m "$vpy" -u "$source_dir/labellens/service/benchmark.py" --project "$project" --model "$model"
  echo "== $model exit $?"
done
"$vpy" -u "$source_dir/labellens/service/benchmark.py" --project "$project" --merge
