"""Extract-mode benchmark (GPU job): p50/p95 latency, receipts per minute, peak GPU memory and exact match on a fixed
sample, for both models. One request at a time (interactive use), after 3 warm-up requests per model.

Sample: 100 of the 1,005 selected STYLES twins whose ReceiptBench labels hold company, date and total (seed 20261210).
Exact match is against the ReceiptBench labels (alternatives included), with the paper's normalisation; address has no
ReceiptBench label and is not scored. Raw answers go to runs/lsens/bench/ (not committed: they echo receipt text);
aggregates to docs/results/labellens-benchmark.json.

Usage: python service/benchmark.py --project /path/to/trustdoc-ai
"""

import argparse
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from labellens.core.normalise import canon  # noqa: E402
from service.server import MODELS, Engines, dtype, vram_mib  # noqa: E402

SEED, SIZE, WARMUP = 20261210, 100, 3


def used_mib():
    """Device-wide memory in use (works on MIG slices, where nvidia-smi may report N/A)."""
    try:
        import torch
        free, total = torch.cuda.mem_get_info()
        return (total - free) / 2 ** 20
    except Exception:  # noqa: BLE001
        return vram_mib() or 0


class PeakMemory(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.running = 0, True

    def run(self):
        while self.running:
            self.peak = max(self.peak, used_mib())
            time.sleep(0.2)


def sample(project):
    twins = [json.loads(l) for l in (Path(project) / "runs/styles/data/twins.jsonl").read_text().splitlines()]
    pool = [t for t in twins if all(f in t["rb_fields"] for f in ("company", "date", "total"))]
    pool.sort(key=lambda t: t["rb_id"])
    order = np.random.default_rng(SEED).permutation(len(pool))[:SIZE]
    return [pool[i] for i in order]


def right(field, value, twin):
    labels = [twin["rb_fields"][field]] + ([] if field == "date" else list(twin["rb_alternatives"].get(field, [])))
    v = canon(field, value)
    return v is not None and v in {canon(field, x) for x in labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(MODELS), help="benchmark one model (one process per model)")
    parser.add_argument("--merge", action="store_true", help="combine the per-model results")
    args = parser.parse_args()
    out_dir = args.project / "runs/lsens/bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        return merge(args.project, out_dir)
    receipts = sample(args.project)
    for key in [args.model]:
        engines = Engines([key], 0.85)
        monitor = PeakMemory()
        monitor.start()
        entry = {"label": MODELS[key]["label"], "repo": MODELS[key]["repo"], "dtype": dtype()}
        try:
            began = time.perf_counter()
            engines.get(key)
            entry["load_seconds"] = time.perf_counter() - began
            images = [Image.open(t["image"]) for t in receipts]
            for image in images[:WARMUP]:
                engines.answer(key, image)
            latencies, scores, rows = [], {f: [] for f in ("company", "date", "total")}, []
            wall = time.perf_counter()
            for twin, image in zip(receipts, images):
                answer = engines.answer(key, image)
                latencies.append(answer["latency_ms"])
                for f in scores:
                    scores[f].append(right(f, answer["fields"][f], twin))
                rows.append({"id": twin["rb_id"], "latency_ms": answer["latency_ms"], "raw": answer["raw"]})
            wall = time.perf_counter() - wall
            (out_dir / f"{key}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            entry |= {"p50_ms": float(np.percentile(latencies, 50)), "p95_ms": float(np.percentile(latencies, 95)),
                      "receipts_per_minute": 60 * len(receipts) / wall,
                      "exact_match": {f: float(np.mean(v)) for f, v in scores.items()},
                      "exact_match_all_fields": float(np.mean([x for v in scores.values() for x in v]))}
        except Exception as error:  # noqa: BLE001 - a model that cannot run is reported, not hidden
            entry["error"] = repr(error)[:500]
        monitor.running = False
        monitor.join()
        entry["peak_vram_mib"] = monitor.peak
        entry["note"] = "peak GPU memory includes the share vLLM reserves (gpu_memory_utilization 0.85)"
        (out_dir / f"{key}.summary.json").write_text(json.dumps(entry, indent=1))
        print(json.dumps({key: entry}, indent=1), flush=True)


def merge(project, out_dir):
    import subprocess

    try:
        gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout.strip()
    except OSError:
        gpu = None
    result = {"sample": SIZE, "seed": SEED, "warmup": WARMUP, "gpu": gpu, "models": {}}
    for key in MODELS:
        path = out_dir / f"{key}.summary.json"
        result["models"][key] = json.loads(path.read_text()) if path.is_file() else {"error": "did not run"}
    target = Path(project) / "docs/results/labellens-benchmark.json"
    target.write_text(json.dumps(result, indent=1))
    print(f"written {target}")


if __name__ == "__main__":
    main()
