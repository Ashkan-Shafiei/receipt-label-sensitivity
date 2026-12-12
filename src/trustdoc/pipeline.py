"""Phase execution for batch jobs: prerequisites, bounded retries and machine-readable status.

Exit codes: 0 passed, 3 skipped by a gate, 4 correctness failure (never retried),
5 time budget reached (resume by resubmitting), 1 technical failure after retries.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

PASSED, SKIPPED, CORRECTNESS, INCOMPLETE, TECHNICAL = 0, 3, 4, 5, 1
STATES = {PASSED: "passed", SKIPPED: "skipped", CORRECTNESS: "failed_correctness",
          INCOMPLETE: "incomplete", TECHNICAL: "failed_technical"}
RETRIES = 1


class Skip(SystemExit):
    """Raised by a step when a scientific eligibility check says not to run."""

    def __init__(self, reason):
        print(f"SKIP: {reason}", flush=True)
        self.reason = reason
        super().__init__(SKIPPED)


def correctness(condition, message):
    """Fail the phase for good when an integrity check does not hold."""
    if not condition:
        print(f"CORRECTNESS FAILURE: {message}", file=sys.stderr, flush=True)
        raise SystemExit(CORRECTNESS)


def root(project):
    return Path(project) / "runs/recovery"


def status_path(project, name):
    return root(project) / "pipeline/status" / f"{name}.json"


def status(project, name):
    path = status_path(project, name)
    return json.loads(path.read_text()) if path.is_file() else None


def record(project, name, **values):
    path = status_path(project, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"phase": name, **values}, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def last_skip_reason(lines):
    return next((line[6:] for line in reversed(lines) if line.startswith("SKIP: ")), None)


def run_phase(project, name, commands, needs=(), commit=None):
    """Run the commands of one phase part and return its exit code."""
    previous = status(project, name)
    if previous and previous["state"] == "passed" and previous.get("commit") == commit:
        print(f"[{name}] already passed at this commit; not repeating", flush=True)
        return PASSED
    base = {"job_id": os.environ.get("SLURM_JOB_ID"), "commit": commit, "started": now()}
    blocked = [n for n in needs if (status(project, n) or {}).get("state") != "passed"]
    if blocked:
        reason = "prerequisite not passed: " + ", ".join(blocked)
        record(project, name, state="skipped", reason=reason, finished=now(), **base)
        print(f"[{name}] skipped: {reason}", flush=True)
        return SKIPPED
    record(project, name, state="running", **base)
    attempts = []
    for number, command in enumerate(commands, 1):
        for attempt in range(RETRIES + 1):
            print(f"[{name}] step {number}/{len(commands)} attempt {attempt + 1}: {' '.join(command[1:3])}", flush=True)
            tail = []
            with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
                for line in process.stdout:
                    sys.stdout.write(line)
                    tail = [*tail[-30:], line.rstrip()]
            sys.stdout.flush()
            code = process.returncode
            attempts.append({"step": number, "script": Path(command[2]).name, "exit": code})
            # Only unexplained technical failures are worth another attempt.
            if code in STATES and code != TECHNICAL:
                break
        if code != PASSED:
            code = code if code in STATES else TECHNICAL
            record(project, name, state=STATES[code], reason=last_skip_reason(tail) or f"step {number} exit {code}",
                   attempts=attempts, finished=now(), **base)
            print(f"[{name}] {STATES[code]}", flush=True)
            return code
    record(project, name, state="passed", attempts=attempts, finished=now(), **base)
    print(f"[{name}] passed", flush=True)
    return PASSED
