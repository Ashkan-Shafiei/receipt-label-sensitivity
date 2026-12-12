#!/usr/bin/env python3
"""Submit the calibration study as one GPU job from an archived commit. Run on the login node.

The job waits for the newest queued study job (one GPU job at a time) and is refused if used plus reserved GPU
time would pass the cap. Resubmitting resumes from the files already written.
"""

import argparse
from datetime import datetime, timezone
import getpass
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts/dicl"))
from submit import SUBMIT_LIMIT, gpu_seconds_committed, header, output  # noqa: E402  (the earlier study's helpers)
from trustdoc.calib import config  # noqa: E402

SCRIPT = PROJECT / "scripts/slurm/calib/calib.sbatch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if output("git", "-C", str(PROJECT), "status", "--porcelain", "--", "src", "scripts", "configs", "tests",
              "docs/methodology").strip():
        raise SystemExit("commit src/, scripts/, configs/, tests/ and docs/methodology/ before submitting")
    queue = [line.split(maxsplit=1) for line in output(
        "squeue", "-u", getpass.getuser(), "-h", "-o", "%i %j").splitlines() if line.strip()]
    if any(name == "td-k-calib" for _, name in queue):
        raise SystemExit("the calibration job is already queued or running")
    if len(queue) + 1 > SUBMIT_LIMIT:
        raise SystemExit(f"{len(queue)} jobs queued; the account allows {SUBMIT_LIMIT}")
    resources = header(SCRIPT)
    cap, used, requested = config()["gpu_cap_seconds"], gpu_seconds_committed(), 60 * resources["minutes"]
    print(f"GPU hours used or reserved {used / 3600:.1f}, requested {requested / 3600:.1f}, cap {cap / 3600:.1f}, "
          f"left after this job {(cap - used - requested) / 3600:.1f}")
    if used + requested > cap:
        raise SystemExit("the requested wall time would exceed the authorised GPU budget")
    waiting_for = max((job for job, name in queue if name.startswith("td-")), key=int, default=None)
    subprocess.run(["sbatch", "--test-only", str(SCRIPT), "x", "x", "x"], check=True, capture_output=True, timeout=60)
    if args.dry_run:
        print(f"dry run: nothing submitted (would wait for {waiting_for})")
        return
    commit = output("git", "-C", str(PROJECT), "rev-parse", "--short=7", "HEAD").strip()
    run = PROJECT / "runs/calib" / f"submission-{commit}"
    source = run / "source"
    if not source.exists():
        (run / "logs").mkdir(mode=0o700, parents=True, exist_ok=True)
        source.mkdir()
        top = output("git", "-C", str(PROJECT), "rev-parse", "--show-toplevel").strip()
        packed = subprocess.run(["git", "-C", top, "archive", f"{commit}:{PROJECT.relative_to(top).as_posix()}"],
                                capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
            archive.extractall(source, filter="data")
        (run / "commit.txt").write_text(commit + "\n")
    command = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes",
               f"--output={run}/logs/calib-%j.out", f"--error={run}/logs/calib-%j.err"]
    if waiting_for:
        command.append(f"--dependency=afterany:{waiting_for}")
    command += [str(source / "scripts/slurm/calib/calib.sbatch"), str(source), str(PROJECT / ".venv/bin/python"),
                str(PROJECT)]
    submitted = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if submitted.returncode:
        raise SystemExit(f"sbatch rejected the job: {submitted.stderr.strip()}")
    job = submitted.stdout.strip()
    with (PROJECT / "runs/calib/jobs.jsonl").open("a") as ledger:
        ledger.write(json.dumps({"job": job, "commit": commit, "after": waiting_for, "gpu_seconds_before": used,
                                 "submitted_at": datetime.now(timezone.utc).isoformat(), **resources}) + "\n")
    print(f"{job}  td-k-calib {resources['minutes']} min, after {waiting_for or 'nothing'}; logs {run / 'logs'}")


if __name__ == "__main__":
    main()
