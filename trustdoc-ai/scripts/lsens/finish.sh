#!/usr/bin/env bash
# After the LSENS GPU jobs (td-l-b1, td-l-tf, td-l-d3, td-l-bench) have finished: rebuild every derived file
# by script. CPU only, login node. Commits nothing (commit result files with explicit paths afterwards).
#   bash scripts/lsens/finish.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1

if squeue -u "$USER" -h -o "%j" | grep -q '^td-l-'; then
  echo "LSENS jobs are still queued or running:"; squeue -u "$USER" -o "%i %j %T %M"; exit 3
fi

# 0. A stage that ran out of time (exit 5) or failed is resumed, not analysed half-done.
for stage in b1 tf d3; do   # B2 was dropped (protocol-lsens.md amendment 2)
  status="runs/lsens/$stage/status.json"
  if [ ! -f "$status" ]; then echo "$stage: never ran (check sacct; resubmit: .venv/bin/python scripts/lsens/submit.py $stage)"; exit 4; fi
  state=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1])).get('state'))" "$status")
  case "$state" in
    passed) ;;
    "no candidate") echo "b2: no stronger model could run (see runs/lsens/b2/failed/); B2 is reported as not available" ;;
    *) echo "$stage: state '$state'; resume with: .venv/bin/python scripts/lsens/submit.py $stage"; exit 4 ;;
  esac
done

# 1. Per-field table (runs/, never committed), with teacher-forced log-probabilities where the argmax check passed.
.venv/bin/python scripts/lsens/export_table.py
# 2. All LSENS analyses (B1, D3, B2, S2/S3 status) and the digest.
.venv-ll/bin/python scripts/lsens/analyse.py
.venv-ll/bin/python scripts/lsens/benchmark_report.py
.venv/bin/python scripts/digest.py
# 3. The anomaly review kit is drawn once, after the teacher-forced job ended (protocol-anomaly.md: quartiles of the
#    combined score). If S2/S3 are missing the kit uses consensus only and says so in its key.
if [ ! -f runs/lsens/review/key.json ]; then
  .venv-ll/bin/python scripts/lsens/anomaly_review.py make
else
  echo "review kit already drawn: runs/lsens/review/key.json (not redrawn)"
fi
# 4. README results and charts from the saved result files.
(cd labellens && PYTHONPATH=. ../.venv-ll/bin/python scripts/readme_assets.py)
# 5. Checks: every number in the paper and README is in the digest; all tests pass.
.venv/bin/python scripts/report/check_numbers.py docs/report/paper/main.tex labellens/README.md
.venv/bin/python scripts/report/check_latex.py docs/report/paper
(cd labellens && PYTHONPATH=. ../.venv-ll/bin/python -m unittest discover -s tests)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
echo "done: fill the \\todo{RESULT} markers in docs/report/paper/main.tex from docs/results/DIGEST.md"
