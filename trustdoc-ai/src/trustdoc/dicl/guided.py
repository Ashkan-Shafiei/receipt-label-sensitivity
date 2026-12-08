"""Second follow-up (docs/methodology/protocol-guided.md): written field rules, higher resolution, arithmetic check.

Frozen model, no demonstrations, exploratory.
"""

from collections import defaultdict
import json
import time

from trustdoc.dicl import analyze, arithmetic, data, evaluate, lenient
from trustdoc.dicl.demos import PLAIN_SYSTEM, request
from trustdoc.dicl.fields import SCHEMA, canon
from trustdoc.response import read_response
from trustdoc.storage import atomic_bytes

PROMPTS = ("current", "rules")
PIXELS = {"standard": 524_288, "high": 1_200_000}
BASELINE = ("current", "standard")
ROLES = ("choosing", "regression", "inspected")
MAX_NEW_TOKENS = 256
REGRESSION_MARGIN = 0.01

RULES = {
    "company": "the trading name of the business, as printed most prominently at the top (logo or first line). "
               "Leave out a separate legal-company line, slogans, branch or location names and the address.",
    "date": "the transaction or invoice date, as printed (not a due date or delivery date)",
    "address": "the business's own address: every printed line of street, area, city and postcode, joined into "
               "one line. Leave out the business name, phone, fax, e-mail and website.",
    "total": "the final amount payable after discounts, tax and service charges. Not the subtotal, the tax, the "
             "amount tendered, the change or a balance.",
}
EXTRA = {
    "subtotal": "the amount printed as subtotal, if any",
    "tax": "the tax or VAT amount printed, if any",
    "cash": "the amount tendered (cash or card), if printed",
    "change": "the change returned, if printed",
}


def role(row):
    if row["dataset"] in ("wildreceipt", "coru"):
        return {"pool": "choosing", "evaluation": "inspected"}.get(row["split"])
    if row["dataset"] in ("cord", "sroie") and row["split"] == "development":
        return "regression"
    return None


def keys(dataset, prompt):
    return tuple(SCHEMA[dataset]) + (tuple(EXTRA) if prompt == "rules" else ())


def rules_request(schema):
    names = list(schema) + list(EXTRA)
    listing = "\n".join(f"- {name}: {RULES.get(name) or EXTRA[name]}" for name in names)
    text = ("Read the document in the image and report these items:\n" + listing
            + "\nCopy every value exactly as printed, with the same spelling, capitalisation and digits. "
            "Answer with one JSON object whose keys are exactly " + ", ".join(names)
            + ". Write each value as a quoted string, or null if the image does not show it. "
            "Do not add other keys or any explanation.")
    return [{"role": "system", "content": [{"type": "text", "text": PLAIN_SYSTEM}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]


def message(row, prompt):
    schema = SCHEMA[row["dataset"]]
    return request(schema, []) if prompt == "current" else rules_request(schema)


def plan(rows, limit=None):
    """Tasks in run order: choosing set first, so a cut-short run still allows the choice."""
    tasks, taken = [], defaultdict(int)
    for name in ROLES:
        for row in rows:
            if role(row) != name:
                continue
            taken[name, row["dataset"]] += 1
            if limit and taken[name, row["dataset"]] > limit:
                continue
            tasks += [{"id": f"{row['id']}|{prompt}|{level}", "row": row, "prompt": prompt, "pixels": level}
                      for level in PIXELS for prompt in PROMPTS]
    return tasks


def generate(config, tasks, path, deadline=None):
    finished = evaluate.done(path)
    pending = [t for t in tasks if t["id"] not in finished]
    print(f"guided: {len(tasks)} requests, {len(tasks) - len(pending)} cached", flush=True)
    if not pending:
        return True
    from trustdoc.dicl.model import Qwen

    qwen = Qwen({**config, "max_new_tokens": MAX_NEW_TOKENS})
    size, done = config["batch"], 0
    with path.open("a", encoding="utf-8") as sink:
        for name in ROLES:
            for level, pixels in PIXELS.items():
                qwen.config["max_pixels"] = pixels
                todo = [t for t in pending if role(t["row"]) == name and t["pixels"] == level]
                for start in range(0, len(todo), size):
                    if deadline and time.monotonic() > deadline:
                        return False
                    batch = todo[start:start + size]
                    messages = []
                    for task in batch:
                        chat = message(task["row"], task["prompt"])
                        chat[1]["content"][0]["image"] = data.load_image(task["row"]["image"])
                        messages.append(chat)
                    began = time.monotonic()
                    results = qwen.generate(messages)
                    seconds = (time.monotonic() - began) / len(batch)
                    for task, result in zip(batch, results, strict=True):
                        sink.write(json.dumps({"id": task["id"], "seconds": round(seconds, 4), **result},
                                                       ensure_ascii=False) + "\n")
                    sink.flush()
                    done += len(batch)
                    if (start // size) % 50 == 0:
                        print(f"  {name} {level}: {done}/{len(pending)} ({seconds:.2f} s per request)", flush=True)
    return True


def score(rows, raw):
    """One record per (request, labelled field)."""
    by_id = {r["id"]: r for r in rows}
    result = []
    for key, output in raw.items():
        name, prompt, level = key.split("|")
        row = by_id[name]
        dataset = row["dataset"]
        names = keys(dataset, prompt)
        response = read_response(output["raw"], names, truncated=output["truncated"],
                                 normalizer=lambda f, v: (canon("total" if f in EXTRA else f, v, dataset), True))
        check = arithmetic.check({f: response.normalized.get(f) for f in ("total", *EXTRA)}) \
            if prompt == "rules" and "total" in names else None
        for field in SCHEMA[dataset]:
            if field not in row["fields"]:
                continue
            truth, prediction = canon(field, row["fields"][field], dataset), response.normalized[field]
            result.append({"doc": name, "role": role(row), "dataset": dataset, "field": field, "prompt": prompt,
                           "pixels": level, "prediction": prediction, "correct": float(prediction == truth),
                           "secondary": lenient.score(field, prediction, truth), "valid": float(response.valid),
                           "truncated": float(output["truncated"]), "seconds": output.get("seconds"),
                           "check": check if field == "total" else None})
    return result


def cells(records, chosen_role):
    table = defaultdict(dict)
    for r in records:
        if r["role"] == chosen_role:
            table[r["prompt"], r["pixels"]][r["doc"], r["field"]] = r
    return table


def paired(table, cell, draws):
    keys_ = sorted(table.get(cell, {}).keys() & table.get(BASELINE, {}).keys())
    pairs = defaultdict(list)
    for key in keys_:
        pairs[key[0]].append((table[cell][key]["correct"], table[BASELINE][key]["correct"]))
    return analyze.bootstrap(pairs, draws)


def choose(records, draws):
    """Rule 1 of the protocol."""
    choosing, regression = cells(records, "choosing"), cells(records, "regression")
    common = set.intersection(*(set(choosing.get((p, l), {})) for p in PROMPTS for l in PIXELS))
    if not common:
        return {"adopted": BASELINE, "reason": "the choosing set is incomplete"}
    mean = {cell: analyze.mean(choosing[cell][k]["correct"] for k in common) for cell in choosing}
    candidate = max(sorted(mean), key=lambda cell: (mean[cell], cell == BASELINE))
    if candidate == BASELINE:
        return {"adopted": BASELINE, "candidate": candidate, "reason": "no cell beat the main study's setting"}
    difference = paired({c: {k: v for k, v in choosing[c].items() if k in common} for c in choosing},
                        candidate, draws)
    keys_ = regression.get(candidate, {}).keys() & regression.get(BASELINE, {}).keys()
    drop = (analyze.mean(regression[BASELINE][k]["correct"] for k in keys_)
            - analyze.mean(regression[candidate][k]["correct"] for k in keys_)) if keys_ else None
    better = difference["interval"][0] > 0
    safe = drop is not None and drop <= REGRESSION_MARGIN
    reason = ("better on the choosing set and no regression" if better and safe else
              "interval on the choosing set includes zero" if not better else
              "regression set missing" if drop is None else
              f"regression set drops {100 * drop:.1f} points")
    return {"adopted": candidate if better and safe else BASELINE, "candidate": candidate,
            "difference": difference, "regression_drop": drop, "reason": reason}


def name(cell):
    return f"{cell[0]} / {cell[1]}"


def markdown(records, decision, agreement, draws):
    percent = lambda v: "–" if v is None else f"{100 * v:.1f}"
    lines = ["# Follow-up 2: written field rules, higher resolution and an arithmetic check\n",
             "Exploratory, frozen model, no examples ([rules, fixed before it ran]"
             "(../methodology/protocol-guided.md)). Exact match is the primary score; the secondary score gives "
             "company and address partial credit.\n"]
    for chosen_role, title in (("choosing", "Choosing set: WildReceipt and CORU pools, never scored before"),
                               ("regression", "Regression set: CORD and SROIE development"),
                               ("inspected", "Inspected set: WildReceipt and CORU evaluation (not independent)")):
        table = cells(records, chosen_role)
        if not table:
            continue
        fields = sorted({k[1] for cell in table.values() for k in cell})
        lines += [f"## {title}\n", "| Request / image budget | Fields | Exact | Secondary | "
                  + " | ".join(fields) + " | Valid | Truncated | Seconds per request |",
                  "|---|---|---|---|" + "---|" * len(fields) + "---|---|---|"]
        for cell in [(p, l) for p in PROMPTS for l in PIXELS if (p, l) in table]:
            rows = list(table[cell].values())
            by_field = [percent(analyze.mean(r["correct"] for r in rows if r["field"] == f)) for f in fields]
            lines.append(f"| {name(cell)} | {len(rows)} | {percent(analyze.mean(r['correct'] for r in rows))} | "
                         f"{percent(analyze.mean(r['secondary'] for r in rows))} | " + " | ".join(by_field)
                         + f" | {percent(analyze.mean(r['valid'] for r in rows))} | "
                         f"{percent(analyze.mean(r['truncated'] for r in rows))} | "
                         f"{analyze.mean(r['seconds'] for r in rows):.2f} |")
        lines.append("")
    lines += ["## Decision (rule 1)\n", f"Candidate: {name(decision.get('candidate', BASELINE))}. "
              f"Adopted: **{name(decision['adopted'])}**. Reason: {decision['reason']}."]
    if decision.get("difference"):
        low, high = decision["difference"]["interval"]
        lines.append(f"Choosing set difference {percent(decision['difference']['difference'])} points, 95% "
                     f"[{percent(low)}, {percent(high)}].")
    inspected = cells(records, "inspected")
    if decision["adopted"] != BASELINE and inspected.get(decision["adopted"]):
        result = paired(inspected, decision["adopted"], draws)
        low, high = result["interval"]
        lines.append(f"\nInspected set, adopted against the main study's setting: {percent(result['b'])} → "
                     f"{percent(result['a'])} exact, difference {percent(result['difference'])} points, 95% "
                     f"[{percent(low)}, {percent(high)}]. This set was inspected before; treat it as an indication.")
    lines += ["\n## Arithmetic check of the total (rule 4, `rules` request only)\n",
              "| Set | Image budget | Totals | Checkable % | Flagged % | Wrong among flagged % | "
              "Wrong totals flagged % | Right when consistent % | Right overall % |", "|---|---|---|---|---|---|---|---|---|"]
    for chosen_role in ROLES:
        for level in PIXELS:
            chosen = [r for r in records if r["role"] == chosen_role and r["pixels"] == level and r["check"]]
            if chosen:
                s = arithmetic.summary(chosen)
                lines.append(f"| {chosen_role} | {level} | {s['totals']} | " + " | ".join(
                    "–" if s[k] is None else f"{s[k]:.1f}" for k in ("checkable", "flagged", "wrong_among_flagged",
                    "wrong_flagged", "right_when_consistent", "right_overall")) + " |")
    if agreement:
        lines.append(f"\nReproducibility (rule 5): the main study's setting gave the same normalised answer as the "
                     f"main study's frozen run in {100 * agreement[0]:.1f}% of {agreement[1]} inspected fields.")
    lines.append("\nNo multiplicity correction. Labels are not audited; see `runs/dicl/review/label-audit.csv`.\n")
    return "\n".join(lines)


def agreement(records, main_raw, documents):
    """Share of inspected fields where the baseline cell repeats the main study's frozen answer without examples."""
    fields, _ = analyze.score(documents, main_raw)
    same = [float(r["prediction"] == fields[r["doc"], "none", r["field"]]["prediction"]) for r in records
            if r["role"] == "inspected" and (r["prompt"], r["pixels"]) == BASELINE
            and (r["doc"], "none", r["field"]) in fields]
    return (analyze.mean(same), len(same)) if same else None


def report(project, config, rows, out, destination, commit=True):
    documents = {r["id"]: r for r in rows}
    records = score(rows, analyze.load_raw(out / "raw.jsonl"))
    decision = choose(records, config["bootstrap_draws"])
    root = data.run_root(project)
    main = root / "raw/frozen.jsonl"
    same = agreement(records, analyze.load_raw(main), documents) if main.is_file() else None
    results = destination / "results"
    written = [results / "dicl-guided.md", results / "dicl-secondary-score.md"]
    atomic_bytes(written[0], markdown(records, decision, same, config["bootstrap_draws"]).encode())
    atomic_bytes(written[1], lenient.rescore(root / "raw", documents).encode())
    print(f"adopted {name(decision['adopted'])}: {decision['reason']}")
    if commit:
        from trustdoc.dicl.report import commit as commit_documents

        commit_documents(project, written)
    return decision
