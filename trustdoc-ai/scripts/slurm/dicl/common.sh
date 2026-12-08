# Shared by the study's batch scripts. Arguments: SOURCE_DIR PYTHON PROJECT_DIR [SMOKE]
: "${SLURM_JOB_ID:?Slurm job required}"
if [ "$#" -lt 3 ]; then echo "usage: sbatch SCRIPT SOURCE_DIR PYTHON PROJECT_DIR [SMOKE]" >&2; exit 2; fi
source_dir="$1"; python="$2"; project="$3"; smoke="${4:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$source_dir/src"
cd "$source_dir"
# stage NAME BUDGET_SECONDS: one retry for a technical failure, none for correctness or time budget.
stage() {
  local attempt code
  for attempt in 1 2; do
    echo "== $1 attempt $attempt $(date -Is)"
    "$python" -u "$source_dir/scripts/dicl/run.py" "$1" --project "$project" ${2:+--budget "$2"} ${smoke:+--smoke "$smoke"}
    code=$?
    echo "== $1 exit $code $(date -Is)"
    if [ "$code" -ne 1 ]; then return "$code"; fi
  done
  return "$code"
}
