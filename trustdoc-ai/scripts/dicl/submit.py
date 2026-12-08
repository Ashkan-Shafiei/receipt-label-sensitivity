#!/usr/bin/env python3
"""Submit the whole study as one dependency chain from an archived commit. Run on the login node.

Jobs already finished are cheap to repeat: every stage resumes from its own files.
"""

import argparse
from datetime import datetime, timezone
import getpass
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from trustdoc.dicl import config

SUBMIT_LIMIT = 8
# job, dependency type, parent
GRAPH = (("prepare", None, None), ("diagnose", "afterok", "prepare"), ("train", "afterok", "diagnose"),
         ("evaluate", "afterany", "train"), ("report", "afterany", "evaluate"))


def output(*command):
    return subprocess.run(command, capture_output=True, text=True, check=True, timeout=120).stdout


def header(script):
    values = dict(re.findall(r"^#SBATCH --([a-z-]+)=(.+)$", script.read_text(), re.M))
    return {"minutes": int(values["time"]), "gpu": values.get("gres"), "cpus": int(values["cpus-per-task"]),
            "memory": values["mem"], "partition": values["partition"]}


def gpu_seconds_committed():
    """GPU seconds used by project jobs, plus the full limit of any not yet finished."""
    user = getpass.getuser()
    # A date-range query omits jobs still waiting on a dependency, so queued jobs are asked for by number.
    queued = output("squeue", "-u", user, "-h", "-o", "%i").split()
    form = "--format=JobID,JobName,State,ElapsedRaw,TimelimitRaw,AllocTRES,ReqTRES"
    lines = output("sacct", "-u", user, "-S", "2026-12-01", "-X", "-nP", form).splitlines()
    if queued:
        lines += output("sacct", "-X", "-nP", "-j", ",".join(queued), form).splitlines()
    return gpu_seconds(lines)


def gpu_seconds(lines):
    jobs = {line.split("|")[0]: line.split("|")[1:] for line in lines}
    total = 0
    for name, state, elapsed, limit, allocated, requested in jobs.values():
        if name.startswith("td-") and "gres/gpu" in allocated + requested:
            total += 60 * int(limit) if state in {"PENDING", "RUNNING"} else int(elapsed)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--from-stage", choices=[g[0] for g in GRAPH], default="prepare",
                        help="resubmit this stage and everything after it")
    parser.add_argument("--follow-up", action="store_true",
                        help="submit only the legibility test, after the queued report job")
    args = parser.parse_args()
    if output("git", "-C", str(PROJECT), "status", "--porcelain", "--", "src", "scripts", "configs", "tests",
              "docs/methodology").strip():
        raise SystemExit("commit src/, scripts/, configs/, tests/ and docs/methodology/ before submitting")
    start = [g[0] for g in GRAPH].index(args.from_stage)
    graph = [(n, k if i else None, p if i else None) for i, (n, k, p) in enumerate(GRAPH[start:])]
    queue = [line.split(maxsplit=1) for line in output(
        "squeue", "-u", getpass.getuser(), "-h", "-o", "%i %j").splitlines() if line.strip()]
    active = [job for job, name in queue if name.startswith("td-q-")]
    waiting_for = None
    if args.follow_up:
        if any(name == "td-q-legibility" for _, name in queue):
            raise SystemExit("the follow-up is already queued or running")
        waiting_for = next((job for job, name in queue if name == "td-q-report"), None)
        if active and not waiting_for:
            raise SystemExit(f"study jobs are queued without a report job to wait for: {active}")
        graph = [("legibility", None, None)]
    elif active:
        raise SystemExit(f"study jobs already queued or running: {active}")
    if len(queue) + len(graph) > SUBMIT_LIMIT:
        raise SystemExit(f"{len(queue)} jobs queued; {len(graph)} more would exceed the limit of {SUBMIT_LIMIT}")
    scripts = PROJECT / "scripts/slurm/dicl"
    resources = {name: header(scripts / f"{name}.sbatch") for name, _, _ in graph}
    cap = config()["gpu_cap_seconds"]
    used = gpu_seconds_committed()
    requested = sum(60 * r["minutes"] for r in resources.values() if r["gpu"])
    print(f"GPU seconds used {used}, requested {requested}, cap {cap}, left after reservation {cap - used - requested}")
    if used + requested > cap:
        raise SystemExit("the requested wall time would exceed the authorised GPU budget")
    commit = output("git", "-C", str(PROJECT), "rev-parse", "--short=7", "HEAD").strip()
    run = PROJECT / "runs/dicl" / f"submission-{commit}"
    source = run / "source"
    for name, _, _ in graph:
        subprocess.run(["sbatch", "--test-only", str(scripts / f"{name}.sbatch"), "x", "x", "x"], check=True,
                       capture_output=True, timeout=60)
    if args.dry_run:
        print("dry run: nothing submitted")
        return
    if not source.exists():
        (run / "logs").mkdir(mode=0o700, parents=True, exist_ok=True)
        source.mkdir()
        top = output("git", "-C", str(PROJECT), "rev-parse", "--show-toplevel").strip()
        tree = f"{commit}:{PROJECT.relative_to(top).as_posix()}"
        packed = subprocess.run(["git", "-C", top, "archive", tree], capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
            archive.extractall(source, filter="data")
        (run / "commit.txt").write_text(commit + "\n")
    jobs = {}
    try:
        for name, kind, parent in graph:
            command = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes",
                       f"--output={run}/logs/{name}-%j.out", f"--error={run}/logs/{name}-%j.err"]
            dependency = f"{kind}:{jobs[parent]['job']}" if kind else None
            if waiting_for:
                dependency = f"afterany:{waiting_for}"
            if dependency:
                command.append(f"--dependency={dependency}")
            command += [str(source / "scripts/slurm/dicl" / f"{name}.sbatch"), str(source),
                        str(PROJECT / ".venv/bin/python"), str(PROJECT)]
            submitted = subprocess.run(command, capture_output=True, text=True, timeout=60)
            if submitted.returncode:
                raise RuntimeError(f"sbatch rejected {name}: {submitted.stderr.strip()}")
            jobs[name] = {"job": submitted.stdout.strip(), "dependency": dependency, **resources[name]}
    except Exception:
        for row in jobs.values():
            subprocess.run(["scancel", row["job"]], timeout=60)
        raise
    with (PROJECT / "runs/dicl/jobs.jsonl").open("a") as ledger:
        for name, row in jobs.items():
            ledger.write(json.dumps({"name": name, "commit": commit, "gpu_seconds_before": used,
                                     "submitted_at": datetime.now(timezone.utc).isoformat(), **row}) + "\n")
    for name, row in jobs.items():
        print(f"{row['job']}  td-q-{name:10s} {row['minutes']:5d} min  {row['gpu'] or 'CPU only':16s} "
              f"{row['dependency'] or '-'}")
    print(f"logs: {run / 'logs'}")


if __name__ == "__main__":
    main()
