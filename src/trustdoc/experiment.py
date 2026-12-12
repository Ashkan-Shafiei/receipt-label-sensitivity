"""Reproducible development-only baseline candidates and oracle reporting."""

from dataclasses import asdict
import json
from pathlib import Path
import random
import resource
import time

from trustdoc.data.sroie import image_rgb
from trustdoc.generation import Qwen
from trustdoc.metrics import extraction, opportunity, oracle
from trustdoc.ocr import rules
from trustdoc.retrieval import BM25
from trustdoc.schema import SCHEMA_VERSION, SROIE_FIELDS, parse
from trustdoc.storage import file_hash, identity, read_json, write_json


def data_root(run, manifest):
    prior = manifest.get("prepare_run")
    return (Path(prior) if prior else run) / "stages" / "prepare"


def preselect(runtime, counts, seed):
    """Interleave group strata in a stable seeded order without looking at outcomes."""
    selection = []
    rng = random.Random(seed)
    for split, count in counts.items():
        groups = {}
        for key, row in sorted(runtime.items()):
            if row["experimental_split"] == split:
                groups.setdefault(row["group_id"], []).append(key)
        strata = list(groups.values())
        rng.shuffle(strata)
        for ids in strata:
            rng.shuffle(ids)
        ranked = [ids[i] for i in range(max(map(len, strata), default=0)) for ids in strata if len(ids) > i]
        selection += ranked if count is None else ranked[:count]
    return selection


def run_ocr(run, out, manifest, configs, engine):
    data = data_root(run, manifest)
    runtime = read_json(data / "runtime.json")
    raw_labels = read_json(data / "supervision.json")
    ocr_identity = {
        "version": engine.version, "language": "eng", "psm": 6,
        "implementation": manifest["source_files"]["src/trustdoc/ocr.py"],
        "engine_files": {name: file_hash(manifest["site"][name]) for name in ("tesseract",)
                         if manifest["site"].get(name)},
    }
    if path := manifest["site"].get("tessdata"):
        ocr_identity["traineddata"] = file_hash(Path(path) / "eng.traineddata")
    selected = preselect(runtime, {"reference": None, "gate_train": None, "development": None},
                         configs["pilot"]["seed"])
    references = {key: raw_labels[key] for key in selected if runtime[key]["experimental_split"] == "reference"}
    write_json(out / "reference-labels.json", references)
    entries = {}
    for key in selected:
        row = runtime[key]
        cache_key = identity([row["image_hash"], ocr_identity])
        path = out / "records" / f"{cache_key}.json"
        if not path.is_file():
            path_image = data / row["image_path"]
            if file_hash(path_image) != row["image_hash"]:
                raise ValueError(f"{key}: image artifact did not pass its checksum")
            image = image_rgb(path_image.read_bytes())
            started = time.monotonic()
            regions = engine.regions(image)
            elapsed = time.monotonic() - started
            write_json(path, {"regions": regions, "elapsed_seconds": elapsed, "engine": ocr_identity})
        entries[key] = {"file": str(path.relative_to(out)), "sha256": file_hash(path)}
    write_json(out / "ocr-manifest.json", entries)
    return {"files": ["ocr-manifest.json", "reference-labels.json"], "documents": len(entries),
            "research_outcome": "NOT TESTED"}


def load_ocr(root, entries, key):
    entry = entries[key]
    path = root / entry["file"]
    if file_hash(path) != entry["sha256"]:
        raise ValueError("OCR result integrity failed")
    return read_json(path)


def accepted_candidate(candidate, base):
    """Mirror augmentation validation while preserving the original raw output."""
    if not candidate["schema_valid"]:
        return {**candidate, "normalized": base["normalized"], "values": base["values"],
                "fallback_fields": list(SROIE_FIELDS)}
    invalid = [field for field in SROIE_FIELDS if not candidate["semantic_validity"][field]]
    return {
        **candidate, "normalized": {**candidate["normalized"], **{f: base["normalized"][f] for f in invalid}},
        "values": {**candidate["values"], **{f: base["values"][f] for f in invalid}},
        "fallback_fields": invalid,
    }


def candidate_cache_key(manifest, configs, row, action, ocr, examples):
    return identity({
        "snapshot": manifest["snapshot"], "dataset": configs["datasets"]["sroie"]["revision"],
        "image": row["image_hash"], "prompt": configs["prompt"], "hardware": configs["hardware"],
        "schema": SCHEMA_VERSION, "ocr": ocr, "action": action, "examples": examples,
    })


def baseline_predictions(run, out, manifest, configs, stage):
    data = data_root(run, manifest)
    runtime = read_json(data / "runtime.json")
    prior = Path(manifest["baseline_run"]) if manifest.get("baseline_run") else run
    ocr_root = prior / "stages" / "ocr"
    ocr_entries = read_json(ocr_root / "ocr-manifest.json")
    reference_labels = read_json(ocr_root / "reference-labels.json")
    references = {key: row for key, row in runtime.items() if row["experimental_split"] == "reference"}
    pilot = configs["pilot"]
    index = BM25(references, {key: load_ocr(ocr_root, ocr_entries, key)["regions"] for key in references},
                 reference_labels, pilot["duplicate_hamming_max"])
    model_start = time.monotonic()
    model = Qwen(manifest["site"]["model"], configs["hardware"])
    model_seconds = time.monotonic() - model_start
    previous_candidates, chosen_base = {}, None
    actions = ("B1", "B2", "B1S", "B1V", "B2S", "B2V")
    if stage.startswith("scale_"):
        chosen_base = read_json(prior / "stages" / "oracle" / "oracle.json")["selected_backbone"]
        counts = {"gate_train": None, "development": None}
        queries = preselect(runtime, counts, pilot["seed"])[int(stage[-1]) - 1::4]
        previous_candidates = read_json(prior / "stages" / "pilot" / "prediction-manifest.json")
        actions = (chosen_base, chosen_base + "S", chosen_base + "V")
    else:
        counts = pilot[stage]
        queries = preselect(runtime, counts, pilot["seed"])
        if any(not any(runtime[q]["experimental_split"] == split for q in queries)
               for split in counts if counts[split]):
            raise ValueError("baseline selection does not cover the specified partitions")
    if stage == "pilot":
        timings = read_json(run / "stages/throughput/resources.json")
        forecast = model_seconds + len(queries) * timings["seconds_per_document_p95"]
        if forecast * 1.15 > manifest["graph"]["pilot"]["seconds"]:
            raise RuntimeError(f"measured pilot forecast exceeds bounded job walltime ({forecast:.0f} seconds)")
    entries, measured, schema_checks = {}, [], []
    for key in queries:
        doc_path = out / "records" / f"{identity(key)}.json"
        if key in previous_candidates:
            entry = previous_candidates[key]
            old_path = prior / "stages" / "pilot" / entry["file"]
            if file_hash(old_path) != entry["sha256"]:
                raise ValueError("previous candidate checksum mismatch")
            old = read_json(old_path)
            if old["image"] != runtime[key]["image_hash"]:
                raise ValueError("previous candidate image identity changed")
            write_json(doc_path, old)
            entries[key] = {"file": str(doc_path.relative_to(out)), "sha256": file_hash(doc_path)}
            schema_checks.append(old["predictions"][chosen_base]["schema_valid"])
            continue
        started = time.monotonic()
        row = runtime[key]
        ocr_data = load_ocr(ocr_root, ocr_entries, key)
        lines = ocr_data["regions"]
        transcript = "\n".join(r["text"] for r in lines)
        retrieve_start = time.monotonic()
        ranked = index.retrieve(row, lines, pilot["retrieval"]["top_k"])
        contexts, selected = index.contexts(
            ranked, pilot["retrieval"]["max_context_tokens"],
            lambda text: len(model.processor.tokenizer.encode(text, add_special_tokens=False)),
        )
        retrieve_seconds = time.monotonic() - retrieve_start
        image_path = data / row["image_path"]
        if file_hash(image_path) != row["image_hash"]:
            raise ValueError("image artifact integrity failed")
        image = image_rgb(image_path.read_bytes())
        candidates = {"B0": asdict(parse(json.dumps(rules(lines))))}
        cache_hits = 0
        for action in actions:
            query_ocr = transcript if action.startswith("B2") else None
            examples = contexts.get(action[-1])
            cache_key = candidate_cache_key(manifest, configs, row, action, query_ocr, examples)
            cache = run / "predictions" / f"{cache_key}.json"
            if cache.is_file():
                candidate = read_json(cache)
                cache_hits += 1
            else:
                if examples == []:
                    candidate = asdict(parse(""))
                    candidate["failure"] = "NO_ELIGIBLE_REFERENCE"
                else:
                    candidate = model.extract(configs["prompt"]["system"], image, SROIE_FIELDS,
                                              ocr=query_ocr, examples=examples)
                write_json(cache, candidate)
            candidates[action] = candidate
        schema_checks.append(any(candidates[base]["schema_valid"] for base in ("B1", "B2") if base in candidates))
        elapsed = time.monotonic() - started
        if not cache_hits:
            measured.append(elapsed)
        write_json(doc_path, {
            "document_id": key, "split": row["experimental_split"], "image": row["image_hash"],
            "reference": selected, "contexts_sha256": {a: identity(v) for a, v in contexts.items()},
            "predictions": candidates, "retrieval_seconds": retrieve_seconds,
            "ocr_seconds": ocr_data["elapsed_seconds"], "elapsed_seconds": elapsed, "cache_hits": cache_hits,
        })
        entries[key] = {"file": str(doc_path.relative_to(out)), "sha256": file_hash(doc_path)}
    write_json(out / "prediction-manifest.json", entries)
    timings = sorted(measured[1:] or measured)
    p95 = timings[min(len(timings) - 1, int(0.95 * len(timings)))] if timings else None
    write_json(out / "resources.json", {
        "documents": len(entries), "fresh_document_timings": len(timings), "model_load_seconds": model_seconds,
        "seconds_per_document_p95": p95, "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })
    if not all(key in entries for key in queries) or not any(schema_checks):
        raise RuntimeError("paired generation coverage or schema smoke failed")
    if stage == "throughput" and (len(queries) < 20 or len(timings) < 19):
        raise RuntimeError("fewer than twenty selected training records or insufficient fresh throughput measurements")
    return {"files": ["prediction-manifest.json", "resources.json"],
            "documents": len(entries), "research_outcome": "NOT TESTED"}


def baseline_report(run, out, manifest, configs, full=False):
    data = data_root(run, manifest)
    runtime = read_json(data / "runtime.json")
    supervisor = read_json(data / "supervision.json")
    pilot = configs["pilot"]
    stages = ("scale_1", "scale_2", "scale_3", "scale_4") if full else ("pilot",)
    entries = {}
    for stage in stages:
        directory = run / "stages" / stage
        batch = read_json(directory / "prediction-manifest.json")
        if entries.keys() & batch.keys():
            raise ValueError("repeated query IDs across candidate shards")
        entries.update({key: (directory, item) for key, item in batch.items()})
    counts = {"gate_train": None, "development": None} if full else pilot["pilot"]
    expected = preselect(runtime, counts, pilot["seed"])
    if set(expected) != set(entries):
        raise ValueError("prediction manifest does not cover the predetermined pilot")
    data_by_split = {"gate_train": [], "development": []}
    for key in expected:
        directory, entry = entries[key]
        path = directory / entry["file"]
        if file_hash(path) != entry["sha256"]:
            raise ValueError("prediction record checksum mismatch")
        row = read_json(path)
        if row["document_id"] != key or runtime[key]["experimental_split"] != row["split"]:
            raise ValueError("prediction provenance mismatch")
        data_by_split[row["split"]].append((row["predictions"], supervisor[key]))
    dev = data_by_split["development"]
    if full:
        prior = Path(manifest["baseline_run"])
        base = read_json(prior / "stages" / "oracle" / "oracle.json")["selected_backbone"]
    else:
        base = max(("B2", "B1"), key=lambda b: extraction((p[b], t) for p, t in dev)["micro"]["em"])

    def joined(split):
        return [({
            "0": p[base], "S": accepted_candidate(p[base + "S"], p[base]),
            "V": accepted_candidate(p[base + "V"], p[base]),
        }, t) for p, t in data_by_split[split]]

    gate_dev, gate_train = joined("development"), joined("gate_train")
    groups = {"THREE_ACTION": ("S", "V"), "STRUCTURE_ONLY": ("S",), "BINARY_FULL": ("V",)}
    reports = {k: oracle(gate_dev, group, pilot["oracle_augmentation_rate"],
                         pilot["seed"], pilot["bootstrap_replicates"]) for k, group in groups.items()}
    training = oracle(gate_train, ("S", "V"), pilot["oracle_augmentation_rate"], bootstrap=0)
    branch, scientific = opportunity(
        reports, training["transitions"], pilot["oracle_min_absolute_gain"],
        pilot["oracle_min_train_event_documents"], pilot["oracle_min_dev_event_documents"],
    )
    result = {
        "scope": "full official-training development partition" if full else "official-training pilot subset",
        "selected_backbone": base,
        "oracle": reports, "train_transition_support": training["transitions"], "branch": branch,
        "baseline_metrics": {
            **{name: extraction((p[name], t) for p, t in dev if name in p) for name in ("B0", "B1", "B2")},
            **{name: extraction((p[action], t) for p, t in gate_dev) for name, action in (("B3", "V"), ("B4", "S"))},
        },
        "incremental_structural_headroom": (reports["THREE_ACTION"]["constrained_headroom"]
                                            - reports["BINARY_FULL"]["constrained_headroom"]),
        "research_outcome": scientific,
    }
    write_json(out / "oracle.json", result)
    return {"files": ["oracle.json"], "documents": len(dev), "research_outcome": scientific}
