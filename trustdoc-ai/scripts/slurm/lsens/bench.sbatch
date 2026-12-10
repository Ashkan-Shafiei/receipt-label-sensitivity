#!/usr/bin/env bash
#SBATCH --job-name=td-l-bench
#SBATCH --partition=A100
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=40
#SBATCH --no-requeue
#SBATCH --gres=gpu:1g.20gb:1
# Arguments: SOURCE_DIR PYTHON PROJECT_DIR. Uses the vLLM environment of the project (.venv-vllm), not PYTHON.
. "$1/scripts/slurm/dicl/common.sh"
nvidia-smi
vpy="$project/.venv-vllm/bin/python"
export PYTHONPATH="$source_dir/labellens"
for model in 2b 8b; do
  timeout 15m "$vpy" -u "$source_dir/labellens/service/benchmark.py" --project "$project" --model "$model"
  echo "== $model exit $?"
done
"$vpy" -u "$source_dir/labellens/service/benchmark.py" --project "$project" --merge
