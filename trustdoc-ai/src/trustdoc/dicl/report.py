"""Turn whatever the study produced into results, status and manuscript documents. CPU only.

Every number is computed here from raw outputs. Parts that did not run are said
not to have run.
"""

import json
import os
from pathlib import Path
import subprocess

from trustdoc.dicl import analyze, data
from trustdoc.storage import atomic_bytes, read_json, write_json

PANELS = {"development": "Development (used for gates and choices)",
          "independent": "Independent real documents (WildReceipt, CORU)",
          "templates": "Unseen invoice templates (FATURA, synthetic)",
          "synthetic": "Rendered receipts with unseen layouts (synthetic)",
          "replication": "Previously examined CORD and SROIE documents (replication only)"}
MODELS = {"frozen": "Frozen (E0–E3)", "E4": "E4 LoRA, no demonstration", "E5": "E5 LoRA, retrieved",
          "E6": "E6 counterfactual data", "E7": "E7 + invariance", "E8": "E8 + source", "E9": "E9 + anti-copy",
          "E10": "E10 all terms", "E6C": "E6C compute-matched"}


def number(value, digits=1, scale=100):
    return "–" if value is None else f"{value * scale:.{digits}f}"


def interval(result):
    if not result:
        return "not available"
    low, high = result["interval"]
    return f"{result['difference'] * 100:+.2f} points [{low * 100:+.2f}, {high * 100:+.2f}]"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]) + "\n"


def collect(project, root, config):
    documents = {r["id"]: r for r in data.load(project)}
    runs = {}
    for path in sorted((root / "raw").glob("*.jsonl")):
        name = path.stem
        if name.startswith("pilot") or name == "diagnosis":
            continue
        runs[name] = analyze.score(documents, analyze.load_raw(path))
    diagnosis = analyze.score(documents, analyze.load_raw(root / "raw/diagnosis.jsonl"))
    # The frozen model's development outputs live in the diagnosis file.
    if "frozen" in runs:
        runs["frozen"] = ({**diagnosis[0], **runs["frozen"][0]}, diagnosis[1] + runs["frozen"][1])
    elif diagnosis[0]:
        runs["frozen"] = diagnosis
    arms = {}
    for name, scored in runs.items():
        arms.setdefault(name.split("-s")[0], []).append(scored)
    return documents, runs, arms, diagnosis


def seed_mean(tables, panel, condition, key):
    values = []
    for fields, requests in tables:
        summary = analyze.summarise(fields, requests, panel, condition)
        if summary and summary[key] is not None:
            values.append(summary[key])
    if not values:
        return None, None
    return sum(values) / len(values), (min(values), max(values)) if len(values) > 1 else None


def secondary(arms, config):
    draws = config["bootstrap_draws"]
    results = {}
    if "E6" not in arms:
        return results
    for name in ("E4", "E5", "E7", "E8", "E9", "E10", "E6C", "frozen"):
        if name not in arms:
            continue
        for metric, condition in (("copied", "conflict"), ("copied", "random"), ("correct", "full"),
                                  ("correct", "none")):
            result = analyze.compare(arms[name], arms["E6"], metric, draws, lambda r: r["panel"] == "independent"
                                     and r["condition"] == condition)
            results[f"{name} vs E6: {'copy rate' if metric == 'copied' else 'exact match'}, {condition}"] = result
    return analyze.holm(results)


def accounting(config):
    try:
        output = subprocess.run(
            ["sacct", "-u", str(os.getuid()), "-S", "2026-12-01", "-X", "-nP",
             "--format=JobID,JobName,State,ElapsedRaw,AllocTRES"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    jobs = [line.split("|") for line in output.splitlines()]
    return [{"job": j, "name": n, "state": s, "seconds": int(e or 0), "gpu": "gres/gpu" in t}
            for j, n, s, e, t in jobs if n.startswith("td-")] or None


def selected_model(root, arms):
    """The application uses the most accurate reliable configuration on *development* data."""
    best = None
    for name, tables in arms.items():
        for condition in ("none", "full"):
            accuracy, _ = seed_mean(tables, "development", condition, "exact_match")
            valid, _ = seed_mean(tables, "development", condition, "valid_output")
            if accuracy is None or valid < 0.95:
                continue
            if best is None or accuracy > best["development_exact_match"]:
                adapter = root / "train" / f"{name}-s1" / "adapter"
                best = {"model": name, "demonstrations": condition == "full", "development_exact_match": accuracy,
                        "adapter": str(adapter) if name != "frozen" else None}
    if best:
        write_json(root / "selected.json", best)
    return best


def sections(project, root, config):
    documents, runs, arms, diagnosis = collect(project, root, config)
    summary = read_json(root / "data/summary.json")
    gate = read_json(root / "gate.json") if (root / "gate.json").is_file() else None
    choice = read_json(root / "lambda.json") if (root / "lambda.json").is_file() else None
    out = {"documents": documents, "runs": runs, "arms": arms, "gate": gate, "choice": choice, "summary": summary,
           "decision": analyze.decide(arms, config), "secondary": secondary(arms, config)}

    parts = ["## Data\n", table(["Dataset and split", "Documents"], summary["documents"].items()),
             "Skipped while preparing: " + (json.dumps(summary["skipped"]) if summary["skipped"] else "none") + "\n"]

    if diagnosis[0]:
        rows = []
        for condition in ("none", "full", "structure", "random", "conflict", "match", "shuffled", "irrelevant",
                          "authority"):
            s = analyze.summarise(*diagnosis, "development", condition)
            if not s:
                continue
            change = analyze.transitions(diagnosis[0], "development", condition) or {}
            rows.append([condition, s["fields"], number(s["valid_output"]), number(s["exact_match"]),
                         f"{s['copy_events']}/{s['eligible_for_copy']}", number(s["copy_rate"], 2),
                         number(change.get("prediction_change_rate"))])
        parts += ["\n## Copying diagnosis (frozen model, development)\n", table(
            ["Condition", "Fields", "Valid %", "Exact %", "Copy events", "Copy %", "Changed vs full %"], rows)]
    if gate:
        parts.append(f"\n**Problem gate:** {'passed' if gate['passed'] else 'NOT passed'} — conflict copy rate "
                     f"{number(gate['copy_rate'], 2)}% with {gate['copy_events']} events (rule: at least "
                     f"{number(gate['rule']['copy_rate'], 0)}% and {gate['rule']['copy_events']} events).\n")
    if choice:
        parts.append(f"\nLoss weight chosen on development: λ = {choice['chosen']} from "
                     f"`{json.dumps(choice['pilots'])}`.\n")

    rows = []
    for path in sorted((root / "train").glob("*/done.json")):
        done = read_json(path)
        last = {}
        log = path.parent / "loss.jsonl"
        if log.is_file() and log.read_text().strip():
            last = json.loads(log.read_text().splitlines()[-1])
        rows.append([path.parent.name, done["steps"], done["supervised_forwards"], f"{done['seconds'] / 3600:.2f}",
                     f"{done['peak_memory_bytes'] / 2**30:.1f}", f"{done['adapter_bytes'] / 2**20:.1f}",
                     done["trainable_parameters"],
                     ", ".join(f"{k} {last[k]:.3f}" for k in ("supervised", "invariance", "source", "copy")
                               if k in last)])
    parts += ["\n## Training\n", table(["Run", "Steps", "Supervised passes", "Hours", "Peak GiB", "Adapter MiB",
                                        "Trainable parameters", "Last logged losses"], rows) if rows
              else "No adapter finished training.\n"]

    for panel, title in PANELS.items():
        rows = []
        for name in MODELS:
            if name not in arms:
                continue
            for condition in ("none", "full", "structure", "random", "conflict", "authority"):
                exact, spread = seed_mean(arms[name], panel, condition, "exact_match")
                if exact is None:
                    continue
                get = lambda key: seed_mean(arms[name], panel, condition, key)[0]
                rows.append([MODELS[name], condition, len(arms[name]),
                             number(exact) + (f" ({number(spread[0])}–{number(spread[1])})" if spread else ""),
                             number(get("f1")), number(get("document_accuracy")), number(get("cer")),
                             number(get("copy_rate"), 2), number(get("valid_output"))])
        if rows:
            parts += [f"\n## {title}\n", table(
                ["Model", "Condition", "Seeds", "Exact % (seed range)", "F1 %", "Whole document %", "CER %",
                 "Copy %", "Valid %"], rows)]

    rows, source = [], []
    for name in MODELS:
        if name not in arms:
            continue
        change = analyze.transitions(arms[name][0][0], "independent", "conflict")
        if change:
            rows.append([MODELS[name], change["fields"], number(change["prediction_change_rate"]),
                         change["correct_to_incorrect"], change["incorrect_to_correct"],
                         number(change["correct_and_invariant"])])
        behaviour = [analyze.source_behaviour(fields) for fields, _ in arms[name]]
        if behaviour[0]["source_sensitivity"]:
            value = lambda key: analyze.mean(analyze.mean(b[key].values()) for b in behaviour)
            source.append([MODELS[name], len(behaviour[0]["source_sensitivity"]), number(value("source_sensitivity")),
                           number(value("joint_dual")), number(value("control_edit"))])
    if rows:
        parts += ["\n## Behaviour when demonstrations turn wrong (independent panel, first seed)\n", table(
            ["Model", "Fields", "Answer changed %", "Right→wrong", "Wrong→right", "Right under both %"], rows)]
    if source:
        parts += ["\n## Following the page (rendered receipts, edited field)\n", table(
            ["Model", "Parents", "Original and edited both right %", "All four conditions right %",
             "Control edit right %"], source)]

    rows = []
    for name in ("frozen", "E6", "E10"):
        if name not in arms:
            continue
        fields = arms[name][0][0]
        for lang in sorted({r["lang"] for r in fields.values() if r["panel"] == "independent"}):
            for dataset in ("wildreceipt", "coru"):
                for field in ("company", "date", "address", "total"):
                    chosen = [r for r in fields.values() if r["panel"] == "independent" and r["condition"] == "full"
                              and r["lang"] == lang and r["dataset"] == dataset and r["field"] == field]
                    if chosen:
                        rows.append([MODELS[name], dataset, lang, field, len(chosen),
                                     number(analyze.mean(r["correct"] for r in chosen))])
    if rows:
        parts += ["\n## By dataset, language and field (full demonstrations, first seed)\n",
                  table(["Model", "Dataset", "Language", "Field", "n", "Exact %"], rows)]

    decision = out["decision"]
    parts.append("\n## Primary hypothesis (E10 against E6)\n")
    if not decision["evaluated"]:
        parts.append(f"**Not evaluated:** {decision['reason']}.\n")
    else:
        copy, accuracy = decision["copy"], decision["accuracy"]
        parts += [
            f"Copy rate under conflicting demonstrations: E10 {number(copy['a'], 2)}% against E6 "
            f"{number(copy['b'], 2)}%, difference {interval(copy)}, {copy['observations']} field instances from "
            f"{copy['clusters']} documents.\n\n",
            f"Exact match under retrieved demonstrations: E10 {number(accuracy['a'])}% against E6 "
            f"{number(accuracy['b'])}%, difference {interval(accuracy)}.\n\n",
            table(["Criterion", "Met"], [[k, "yes" if v else "no"] for k, v in decision["criteria"].items()]),
            f"\n**The hypothesis is {'SUPPORTED' if decision['supported'] else 'NOT supported'}.** Seeds: "
            f"E10 {decision['seeds']['E10']}, E6 {decision['seeds']['E6']}.\n",
            "\nReplication by dataset: " + "; ".join(f"{k}: {interval(v)}"
                                                    for k, v in decision["replication"].items()) + ".\n"]
    if out["secondary"]:
        parts += ["\n## Secondary comparisons (independent panel, Holm-corrected)\n", table(
            ["Comparison", "Difference and 95% interval", "p (Holm)"],
            [[k, interval(v), f"{v['p_holm']:.4f}"] for k, v in out["secondary"].items() if v])]

    rows = []
    for name, (fields, requests) in runs.items():
        if requests:
            failures = sum(not r["valid"] for r in requests)
            rows.append([name, len(requests), failures, sum(r["truncated"] for r in requests),
                         f"{analyze.mean(r['seconds'] for r in requests):.2f}",
                         f"{analyze.mean(r['input_tokens'] for r in requests):.0f}",
                         f"{analyze.mean(r['output_tokens'] for r in requests):.0f}"])
    if rows:
        parts += ["\n## Output quality and cost\n", table(
            ["Run", "Requests", "Invalid", "Truncated", "Seconds each (batched)", "Input tokens", "Output tokens"],
            rows), "\nNo retry or fallback was applied to any arm; these are raw single-pass outputs.\n"]
    out["markdown"] = "".join(parts)
    return out


def claims(out):
    decision, gate, lines = out["decision"], out["gate"], []
    if gate and not gate["passed"]:
        lines.append(f"The frozen model copied conflicting demonstration values in {number(gate['copy_rate'], 2)}% of "
                     "development cases, below the pre-set threshold, so the dual-intervention losses were not "
                     "trained.")
    if decision["evaluated"] and decision["supported"]:
        lines.append("Adding the field-level terms to counterfactual data met every pre-set criterion on the "
                     "independent real documents.")
        if not decision["replicated"]:
            lines.append("The reduction did not appear in both independent datasets.")
    elif decision["evaluated"]:
        unmet = [k for k, v in decision["criteria"].items() if not v]
        lines.append("The proposed objective is **unsupported**: unmet criteria — " + "; ".join(unmet) + ".")
    else:
        lines.append("No claim about the proposed objective can be made: " + decision["reason"] + ".")
    lines.append("No new loss function is claimed. WildReceipt has no stated data licence. The counterfactual review "
                 "panel has not been checked by a person unless the panel file records a reviewer.")
    return lines


def status_document(out, root, config, smoke):
    jobs = accounting(config)
    stages = []
    for path in sorted((root / "status").glob("*.json")):
        s = read_json(path)
        stages.append([s["stage"], s["state"], s.get("job_id") or "–", s.get("commit") or "–"])
    text = ["# Qwen study: status\n\n"]
    if smoke:
        text.append("**SMOKE RUN — these numbers are meaningless and must not be quoted.**\n\n")
    text += ["## Stages\n", table(["Stage", "State", "Job", "Commit"], stages), "\n## Claims allowed\n\n"]
    text += [f"- {line}\n" for line in claims(out)]
    text.append("\n## GPU use\n\n")
    if jobs:
        used = sum(j["seconds"] for j in jobs if j["gpu"])
        text.append(f"{used / 3600:.2f} of {config['gpu_cap_seconds'] / 3600:.0f} GPU-instance hours used by all "
                    f"project jobs ({(config['gpu_cap_seconds'] - used) / 3600:.2f} left).\n\n")
        text.append(table(["Job", "Name", "State", "Hours", "GPU"], [
            [j["job"], j["name"], j["state"], f"{j['seconds'] / 3600:.2f}", "yes" if j["gpu"] else "no"]
            for j in jobs if j["name"].startswith("td-q-")]))
    else:
        text.append("**Not available:** Slurm accounting returned nothing on this node. Query it with `sacct` on the "
                    "login node.\n")
    text.append("\n## Not run\n\n- Qwen3-VL-8B (needs a new decision after the 2B result).\n"
                "- Leave-one-loss-out ablations and DocVQA retention.\n- DocILE and CUAD (outside this study).\n")
    return "".join(text)


def manuscript(out):
    decision = out["decision"]
    supported = decision.get("supported")
    title = ("Learning to Read, Not Copy: Dual-Intervention Counterfactual Fine-Tuning for Reliable Multimodal "
             "Document Extraction" if supported else
             "Do Field-Level Counterfactual Losses Add to Counterfactual Data? A Study of Demonstration Copying in "
             "Receipt Extraction")
    verdict = (" ".join(claims(out)))
    return f"""# {title}

*Draft generated from the experiment outputs. It has not been reviewed by a person.*

## 1. Abstract

Retrieved examples can help a vision-language model read a document, and can also put wrong values in front of it.
We adapt Qwen3-VL-2B with LoRA on counterfactual receipts and ask whether field-level losses that act on
demonstration values and on source values reduce copying beyond what the same data achieves with supervised loss
alone. {verdict}

## 2. Introduction

An earlier study in this repository found one retrieval benefit (+7.5 points on CORD with Qwen) that did not repeat
with a second model and was concentrated in receipts whose retrieved example showed the same total. That overlap was
noticed after the fact; it motivates, but does not demonstrate, copying.

## 3. Research problem

Reading versus copying: when a demonstration shows a value that differs from the page, which does the model report?

## 4. Related work

See `docs/methodology/literature-novelty-matrix.md`. Cross-context margin training on counterfactual pairs
(arXiv 2610.33841), image-contrast preference optimisation (V-DPO, arXiv 2411.02712), contrastive image-swap rewards
(arXiv 2607.03647) and invariant/covariant image editing (Agarwal et al., CVPR 2020) precede the ingredients used here.

## 5. Historical findings

`docs/recovery/results.md` holds the corrected earlier results, including the failed evidence selector and the
ineffective yes/no verifier.

## 6–9. Problem definition, data, method and objective

Defined in `docs/methodology/protocol-dicl.md`, written before any model of this study was run.

## 10–15. Protocol, baselines, ablations, statistics, generalisation and cost

{out["markdown"]}

## 16. Error analysis

Per-field, per-language and per-dataset tables are above. A manual reading of individual errors has not been done.

## 17. Limitations

- One model size; conclusions do not transfer to other families or larger Qwen models.
- Source interventions exist only on rendered receipts.
- Conflicting demonstrations are built with the target's labels: a stress test, not a deployment frequency.
- Training included conflicting demonstrations built the same way as the test condition; the `random` condition is the
  only check outside that construction.
- Auxiliary terms cost extra forward passes; E6C is the compute-matched control.
- FATURA and rendered receipts are synthetic. Qwen's pretraining exposure to public datasets is unknown.
- CORU question-answer labels and WildReceipt labels were not re-verified by hand.

## 18. Ethics and data

No confidential documents. WildReceipt is used locally without redistribution because no data licence is stated.
Datasets, images and adapters are not committed.

## 19. Conclusion

{verdict}

## 20. Reproducibility

`docs/experiments/reproduce-dicl.md`.
"""


def figures(out, source, project, destination):
    plots = project / ".cache/plot-packages"
    try:
        import sys

        sys.path.append(str(plots))
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot
    except ImportError:
        return []
    made = []
    arms = out["arms"]
    names = [n for n in MODELS if n in arms]
    for filename, panel, condition, key, label in (
            ("dicl-copy-rate.png", "independent", "conflict", "copy_rate", "Copy rate, conflicting demonstrations (%)"),
            ("dicl-accuracy.png", "independent", "full", "exact_match", "Exact match, retrieved demonstrations (%)")):
        values = [(n, seed_mean(arms[n], panel, condition, key)[0]) for n in names]
        values = [(n, v * 100) for n, v in values if v is not None]
        if not values:
            continue
        figure, axis = pyplot.subplots(figsize=(8, 4))
        axis.bar([n for n, _ in values], [v for _, v in values], color="#4472a8")
        axis.set_ylabel(label)
        figure.tight_layout()
        figure.savefig(destination / filename, dpi=130)
        pyplot.close(figure)
        made.append(filename)
    logs = sorted((data.run_root(project) / "train").glob("E*-s1/loss.jsonl"))
    if logs:
        figure, axis = pyplot.subplots(figsize=(8, 4))
        for path in logs:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            axis.plot([r["step"] for r in rows], [r["supervised"] for r in rows], label=path.parent.name)
        axis.set_xlabel("Optimiser step")
        axis.set_ylabel("Supervised loss")
        axis.set_yscale("log")
        axis.legend()
        figure.tight_layout()
        figure.savefig(destination / "dicl-loss.png", dpi=130)
        pyplot.close(figure)
        made.append("dicl-loss.png")
    return made


def commit(project, paths):
    """Commit only generated documents, only on the study branch. Never push."""
    def git(*arguments):
        return subprocess.run(["git", "-C", str(project), *arguments], capture_output=True, text=True, timeout=120)

    if git("branch", "--show-current").stdout.strip() != "research/qwen-dicl":
        print("not on research/qwen-dicl: documents written but not committed")
        return
    if git("diff", "--cached", "--name-only").stdout.strip():
        print("something else is already staged: documents written but not committed")
        return
    git("add", "--", *[str(p) for p in paths])
    if git("diff", "--cached", "--quiet").returncode:
        result = git("commit", "-m", "Add generated Qwen study results")
        print(result.stdout.strip().splitlines()[0] if result.stdout else result.stderr)


def write(project, source, root, config, smoke=False):
    project, source = Path(project), Path(source)
    out = sections(project, root, config)
    # A smoke run writes beside its own data, never into the documents.
    docs = root / "report" if smoke else project / "docs"
    results = docs / "results"
    experiments = docs / "experiments"
    results.mkdir(parents=True, exist_ok=True)
    experiments.mkdir(parents=True, exist_ok=True)
    atomic_bytes(results / "dicl-results.md", ("# Qwen study: results\n\n" + out["markdown"]).encode())
    atomic_bytes(results / "dicl-status.md", status_document(out, root, config, smoke).encode())
    atomic_bytes(experiments / "dicl-manuscript.md", manuscript(out).encode())
    made = figures(out, source, project, results)
    chosen = selected_model(root, out["arms"])
    write_json(root / "decision.json", {"decision": out["decision"], "secondary": out["secondary"]})
    print(f"report written; figures {made}; application model {chosen and chosen['model']}")
    if not smoke:
        commit(project, [results / "dicl-results.md", results / "dicl-status.md",
                         experiments / "dicl-manuscript.md", *[results / name for name in made]])
