#!/usr/bin/env python3
"""VEX data step, run as a CPU-only Slurm job: hash known datasets, draw ReceiptBench calibration and test sets."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from trustdoc.vex import config, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    if data.manifest_path(args.project).is_file():
        print("manifest exists; not rebuilt")
        return
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    _, summary = data.prepare(args.project, config()["counts"], workers=workers)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
