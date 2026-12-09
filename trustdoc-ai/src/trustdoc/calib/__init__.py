"""Calibrating written labelling rules on a few labelled receipts (docs/methodology/protocol-calibration.md)."""

from pathlib import Path

from trustdoc.storage import read_json

SOURCE = Path(__file__).resolve().parents[3]


def config():
    """The conventions study's model settings plus this study's own values."""
    return {**read_json(SOURCE / "configs/experiments/conv.json"), **read_json(SOURCE / "configs/experiments/calib.json")}
