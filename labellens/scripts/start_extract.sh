#!/usr/bin/env bash
# Extract mode on a Slurm cluster: run the GPU service as a job, run the app here, cancel the job on exit.
#
# Usage (from labellens/):  bash scripts/start_extract.sh [2b|8b]
# VLLM_PYTHON  Python with vLLM and requirements-extract.txt (default: python)
# APP_PYTHON   Python with requirements-audit.txt (default: python)
# PARTITION, GRES, MINUTES  job settings (default: RTX, gpu:2080_ti:1, 60)
# LABELLENS_DTYPE  float16 by default, for GPUs without BF16; HF_HUB_OFFLINE=0 allows the model download
set -euo pipefail

model="${1:-2b}"
case "$model" in 2b | 8b) ;; *) echo "usage: $0 [2b|8b]" >&2; exit 2 ;; esac
root="$(cd "$(dirname "$0")/.." && pwd)"
vllm_python="${VLLM_PYTHON:-python}"
app_python="${APP_PYTHON:-python}"
minutes="${MINUTES:-60}"
port=$((8100 + RANDOM % 800))
log_dir="$HOME/.cache/labellens"
mkdir -p "$log_dir"

# Allow the shop-name style switch in the service where the app offers it (models that passed the steering test).
steering=""
if (cd "$root" && PYTHONDONTWRITEBYTECODE=1 "$app_python" -c \
    'import sys; from app.main import steering_models as s; sys.exit("qwen3vl-" + sys.argv[1] not in s())' "$model"); then
    steering="$model"
fi

job=$(sbatch --parsable --job-name=td-l-serve --partition="${PARTITION:-RTX}" --gres="${GRES:-gpu:2080_ti:1}" \
    --cpus-per-task=6 --mem=40G --time="$minutes" --no-requeue --output="$log_dir/serve-%j.log" <<EOF
#!/usr/bin/env bash
cd "$root"
export PYTHONPATH="$root\${PYTHONPATH:+:\$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE="\${HF_HUB_OFFLINE:-1}" LABELLENS_DTYPE="\${LABELLENS_DTYPE:-float16}"
export LABELLENS_MODELS="$model" LABELLENS_GPU_SHARE=0.9 LABELLENS_STEERING="$steering"
exec "$vllm_python" -m uvicorn service.server:app --host 0.0.0.0 --port $port
EOF
)
job="${job%%;*}"
log="$log_dir/serve-$job.log"
blank="$log_dir/warmup-$job.png"
trap 'scancel "$job" >/dev/null 2>&1 || true; rm -f "$blank"; echo "GPU job $job cancelled."' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

fail() {
    echo "$1 Last lines of $log:" >&2
    tail -n 25 "$log" >&2 || true
    exit 1
}

echo "GPU job $job submitted (at most $minutes minutes). Waiting for it to start..."
url=""
while [ -z "$url" ]; do
    read -r state node <<<"$(squeue -j "$job" -h -o '%T %N' 2>/dev/null)" || true
    case "${state:-}" in
    RUNNING) url="http://$node:$port" ;;
    PENDING | CONFIGURING) sleep 5 ;;
    *) fail "The job stopped before the service started." ;;
    esac
done

echo "Running on $node. Loading the model (this can take a few minutes)..."
until curl -sf --max-time 5 "$url/health" >/dev/null; do
    [ -n "$(squeue -j "$job" -h 2>/dev/null)" ] || fail "The job stopped before the service answered."
    sleep 5
done
# The model loads on the first request: send a blank image now, so the first real receipt does not time out.
"$app_python" -c 'import sys; from PIL import Image; Image.new("RGB", (64, 64), "white").save(sys.argv[1])' "$blank"
curl -sf --max-time 900 -F "image=@$blank" -F "model=$model" "$url/extract" >/dev/null || fail "The model did not load."

echo "Model ready. Open the address below, then the Extract tab. Press Ctrl+C here to stop and free the GPU."
cd "$root"
LABELLENS_EXTRACT_URL="$url" LABELLENS_MODELS="$model" "$app_python" -m app.main
