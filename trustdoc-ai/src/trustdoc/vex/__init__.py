"""Verify and escalate (docs/methodology/protocol-vex.md, plan docs/project/vex-plan.md)."""

from pathlib import Path

from trustdoc.storage import read_json

SOURCE = Path(__file__).resolve().parents[3]


def config():
    return read_json(SOURCE / "configs/experiments/vex.json")
