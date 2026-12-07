"""Deterministic grouping inside the official training split."""

from collections import defaultdict
from random import Random


def near_duplicate(left, right, threshold):
    if left["image_hash"] == right["image_hash"]:
        return True
    hashes = left.get("perceptual_hash"), right.get("perceptual_hash")
    return all(hashes) and (int(hashes[0], 16) ^ int(hashes[1], 16)).bit_count() <= threshold


def partition(rows, merchants, targets, seed, threshold):
    keys = sorted(rows)
    parents = {key: key for key in keys}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    groups = defaultdict(list)
    for index, key in enumerate(keys):
        for other in keys[:index]:
            same_merchant = merchants[key] and merchants[key] == merchants[other]
            if same_merchant or near_duplicate(rows[key], rows[other], threshold):
                left, right = sorted((root(key), root(other)))
                parents[right] = left
    for key in keys:
        groups[root(key)].append(key)
    order = list(groups)
    Random(seed).shuffle(order)
    order.sort(key=lambda group: -len(groups[group]))
    counts = dict.fromkeys(targets, 0)
    included = sum(row["inclusion_status"] == "included" for row in rows.values())
    target_total = sum(targets.values())
    assigned = {}
    for group in order:
        eligible = [key for key in groups[group] if rows[key]["inclusion_status"] == "included"]
        split = max(targets, key=lambda name: targets[name] * included / target_total - counts[name])
        counts[split] += len(eligible)
        for key in groups[group]:
            assigned[key] = {
                **rows[key], "group_id": group,
                "experimental_split": split if key in eligible else "excluded",
            }
    if any(count == 0 for count in counts.values()):
        raise ValueError(f"group constraints produced empty split: {counts}")
    return assigned
