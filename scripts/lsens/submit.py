#!/usr/bin/env python3
"""Submit one LSENS GPU stage from an archived commit (login node). Waits for the newest queued td-* job.

Refused if src/, scripts/, configs/, tests/ or docs/methodology/ have uncommitted changes, if the stage is already
queued, if the project cap (72 h) would be passed, or if the stages together would request more than the plan's
11 h of new GPU time.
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
from submit import SUBMIT_LIMIT, gpu_seconds_committed, header, output  # noqa: E402
from trustdoc.styles import config as styles_config  # noqa: E402

PLAN_CAP_MINUTES = 11 * 60
LEDGER = PROJECT / "runs/lsens/jobs.jsonl"


def plan_minutes_requested():
    """New GPU minutes of this plan: elapsed time of finished jobs, the full limit of queued or running ones.
    A job cancelled before it started counts 0, so a resubmission is not charged twice."""
    if not LEDGER.is_file():
        return 0
    jobs = [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]
    lines = output("sacct", "-X", "-nP", "-j", ",".join(j["job"] for j in jobs),
                   "--format=JobID,State,ElapsedRaw").splitlines()
    state = {l.split("|")[0]: (l.split("|")[1], int(l.split("|")[2] or 0)) for l in lines if l.count("|") == 2}
    total = 0
    for job in jobs:
        status, elapsed = state.get(job["job"], ("PENDING", 0))
        total += job["minutes"] if status.split()[0] in ("PENDING", "RUNNING", "REQUEUED", "SUSPENDED") \
            else -(-elapsed // 60)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["b1", "tf", "d3", "b2", "bench"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    script = PROJECT / f"scripts/slurm/lsens/{args.stage}.sbatch"
    if output("git", "-C", str(PROJECT), "status", "--porcelain", "--", "src", "scripts", "configs", "tests",
              "docs/methodology").strip():
        raise SystemExit("commit src/, scripts/, configs/, tests/ and docs/methodology/ before submitting")
    queue = [line.split(maxsplit=1) for line in output(
        "squeue", "-u", getpass.getuser(), "-h", "-o", "%i %j").splitlines() if line.strip()]
    if any(name == f"td-l-{args.stage}" for _, name in queue):
        raise SystemExit(f"td-l-{args.stage} is already queued or running")
    if len(queue) + 1 > SUBMIT_LIMIT:
        raise SystemExit(f"{len(queue)} jobs queued; the account allows {SUBMIT_LIMIT}")
    resources = header(script)
    # 2026-12-11, user's instruction: no new GPU work on the A100 partition; B2 dropped (protocol-lsens amendment 2).
    if resources["partition"] == "A100":
        raise SystemExit(f"{script.name} targets the A100, which the user stopped using on 2026-12-11; ask the user")
    if args.stage == "b2":
        raise SystemExit("B2 was dropped on 2026-12-11 (protocol-lsens.md amendment 2)")
    cap, used, requested = styles_config()["gpu_cap_seconds"], gpu_seconds_committed(), 60 * resources["minutes"]
    plan = plan_minutes_requested()
    print(f"project GPU hours used or reserved {used / 3600:.1f}, requested {requested / 3600:.1f}, cap "
          f"{cap / 3600:.0f}; plan minutes requested so far {plan} of {PLAN_CAP_MINUTES}")
    if used + requested > cap:
        raise SystemExit("the requested wall time would exceed the project GPU cap")
    if plan + resources["minutes"] > PLAN_CAP_MINUTES:
        raise SystemExit("the plan's 11 h cap for new GPU time would be exceeded")
    waiting_for = max((job for job, name in queue if name.startswith("td-")), key=int, default=None)
    commit = output("git", "-C", str(PROJECT), "rev-parse", "--short=7", "HEAD").strip()
    subprocess.run(["sbatch", "--test-only", str(script), "x", "x", "x"], check=True, capture_output=True, timeout=60)
    if args.dry_run:
        print(f"dry run: nothing submitted (commit {commit}, would wait for {waiting_for})")
        return
    run = PROJECT / "runs/lsens" / f"submission-{commit}"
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
               f"--output={run}/logs/{args.stage}-%j.out", f"--error={run}/logs/{args.stage}-%j.err"]
    if waiting_for:
        command.append(f"--dependency=afterany:{waiting_for}")
    command += [str(source / f"scripts/slurm/lsens/{args.stage}.sbatch"), str(source),
                str(PROJECT / ".venv/bin/python"), str(PROJECT)]
    submitted = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if submitted.returncode:
        raise SystemExit(f"sbatch rejected the job: {submitted.stderr.strip()}")
    job = submitted.stdout.strip()
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as ledger:
        ledger.write(json.dumps({"job": job, "stage": args.stage, "commit": commit, "after": waiting_for,
                                 "gpu_seconds_before": used, "submitted_at": datetime.now(timezone.utc).isoformat(),
                                 **resources}) + "\n")
    print(f"{job}  td-l-{args.stage} {resources['minutes']} min, after {waiting_for or 'nothing'}; logs {run / 'logs'}")


if __name__ == "__main__":
    main()
