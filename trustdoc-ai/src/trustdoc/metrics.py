"""Receipt extraction metrics and document-clustered development oracle."""

from collections import Counter
from math import floor
from random import Random

from trustdoc.schema import SROIE_FIELDS, normalize


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def distance(left, right):
    prior = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(prior[j] + 1, current[-1] + 1, prior[j - 1] + (a != b)))
        prior = current
    return prior[-1]


def bounded_error(prediction, truth):
    prediction = prediction or ""
    truth = truth or ""
    return distance(prediction, truth) / max(1, len(prediction), len(truth))


def extraction(items):
    fields = {field: Counter() for field in SROIE_FIELDS}
    schema = Counter()
    for prediction, labels in items:
        schema.update(["documents", prediction["status"]])
        schema["raw_schema_pass"] += prediction["raw_schema_valid"]
        schema["schema_pass"] += prediction["schema_valid"]
        for f, target in labels.items():
            counts = fields[f]
            if target is None:
                counts["unknown"] += 1
                continue
            got, raw = prediction["normalized"][f], prediction["values"][f]
            truth = normalize(f, target)[0]
            correct = got is not None and got == truth
            counts["annotated"] += 1
            counts["em"] += correct
            counts["raw_em"] += raw == target
            counts["tp"] += correct
            counts["fp"] += got is not None and not correct
            counts["fn"] += not correct
            counts["missing"] += got is None
            counts["char_errors"] += distance(got or "", truth)
            counts["chars"] += len(truth)
            counts["word_errors"] += distance((got or "").split(), truth.split())
            counts["words"] += len(truth.split())
            counts["bounded_error"] += bounded_error(got, truth)
    total = sum(fields.values(), Counter())

    def summarize(c):
        return {
            "counts": {key: c[key] for key in ("annotated", "unknown", "tp", "fp", "fn", "missing")},
            "em": ratio(c["em"], c["annotated"]), "raw_em": ratio(c["raw_em"], c["annotated"]),
            "precision": ratio(c["tp"], c["tp"] + c["fp"]), "recall": ratio(c["tp"], c["tp"] + c["fn"]),
            "f1": ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]),
            "cer": ratio(c["char_errors"], c["chars"]), "wer": ratio(c["word_errors"], c["words"]),
            "mean_bounded_error": ratio(c["bounded_error"], c["annotated"]),
        }

    per_field = {field: summarize(c) for field, c in fields.items()}
    macro = {}
    for measure in ("em", "precision", "recall", "f1"):
        values = [row[measure] for row in per_field.values() if row[measure] is not None]
        macro[measure] = ratio(sum(values), len(values))
    return {"micro": summarize(total), "macro": macro, "per_field": per_field, "schema": dict(schema)}


def oracle(documents, actions, rate, seed=42, bootstrap=2000):
    """Compare realizable document calls with an unconstrained field oracle."""
    if not documents or not actions or "0" in actions or not 0 <= rate <= 1:
        raise ValueError("oracle requires development documents, augmented actions and a valid budget")
    all_fields = []
    transitions = {action: Counter() for action in actions}
    support = {action: Counter() for action in actions}
    by_field = {action: {field: Counter() for field in SROIE_FIELDS} for action in actions}
    constant_correct = Counter()
    total_fields = 0
    bounded_unconstrained = 0.0
    for candidates, labels in documents:
        fields = []
        for field in SROIE_FIELDS:
            if labels[field] is None:
                continue
            truth = normalize(field, labels[field])[0]
            values = {a: candidates[a]["normalized"][field] for a in ("0", *actions)}
            correct = {a: int(value is not None and value == truth) for a, value in values.items()}
            errors = {a: bounded_error(value, truth) for a, value in values.items()}
            bounded_unconstrained += min(errors.values())
            constant_correct.update(correct)
            total_fields += 1
            fields.append(correct)
        if not fields:
            raise ValueError("oracle input has a document without known annotations")
        for action in actions:
            doc_events = set()
            for field in SROIE_FIELDS:
                if labels[field] is None:
                    continue
                truth = normalize(field, labels[field])[0]
                event = "".join(str(int(candidates[a]["normalized"][field] == truth)) for a in ("0", action))
                transitions[action][event] += 1
                by_field[action][field][event] += 1
                doc_events.add(event)
            support[action].update(doc_events)
        gains = [sum(field[action] > field["0"] for field in fields) for action in actions]
        all_fields.append((len(fields), sum(f["0"] for f in fields), max(gains),
                           sum(any(f[a] > f["0"] for a in actions) for f in fields)))

    def headroom(rows):
        budget = floor(len(rows) * rate)
        return sum(sorted((row[2] for row in rows), reverse=True)[:budget]) / sum(row[0] for row in rows)

    rng = Random(seed)
    sampled = sorted(headroom(rng.choices(all_fields, k=len(all_fields))) for _ in range(bootstrap))
    intervals = [sampled[floor((bootstrap - 1) * q)] for q in (0.025, 0.975)] if sampled else None
    constants = {a: constant_correct[a] / total_fields for a in ("0", *actions)}
    return {
        "documents": len(documents), "annotated_fields": total_fields, "augmentation_rate_budget": rate,
        "max_calls": floor(len(documents) * rate), "constant_em": constants,
        "constrained_headroom": headroom(all_fields), "constrained_headroom_ci95": intervals,
        "constrained_em": constants["0"] + headroom(all_fields),
        "best_constant_em": max(constants.values()),
        "unconstrained_em": constants["0"] + sum(row[3] for row in all_fields) / total_fields,
        "unconstrained_bounded_edit": bounded_unconstrained / total_fields,
        "transitions": {a: {
            "fields": {k: transitions[a][k] for k in ("00", "01", "10", "11")},
            "documents": {k: support[a][k] for k in ("00", "01", "10", "11")},
            "per_field": {f: dict(c) for f, c in by_field[a].items()},
            "corruption_rate": ratio(transitions[a]["10"], transitions[a]["10"] + transitions[a]["11"]),
            "correction_rate": ratio(transitions[a]["01"], transitions[a]["01"] + transitions[a]["00"]),
        } for a in actions},
    }


def opportunity(dev, train, minimum_gain, min_train_documents, min_dev_documents):
    for action_set, branch in ((("S", "V"), "THREE_ACTION"), (("S",), "STRUCTURE_ONLY")):
        report = dev[branch]
        if report["constrained_headroom"] < minimum_gain:
            continue
        if all(train[a]["documents"][event] >= min_train_documents
               and report["transitions"][a]["documents"][event] >= min_dev_documents
               for a in action_set for event in ("01", "10")):
            return branch, "SUPPORTED"
    return "BASELINE_ONLY", "NOT SUPPORTED"
