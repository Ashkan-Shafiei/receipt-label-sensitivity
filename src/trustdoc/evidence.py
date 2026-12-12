"""Paired retrieval interventions and runtime-only visual controls."""

import copy
import re
import unicodedata

from PIL import Image, ImageDraw, ImageStat
import torch

from trustdoc.schema import normalize

ANCHORS = {
    "total": re.compile(r"\b(?:grand total|total|amount due)\b", re.I),
    "date": re.compile(r"\bdate\b", re.I),
    "address": re.compile(r"\b(?:road|street|jalan|avenue|lot)\b", re.I),
    "company": re.compile(r"\b(?:ltd|sdn|bhd|market|store)\b", re.I),
}


def answer_log_likelihood(logits, token_ids, answer_mask):
    """Teacher-forced average of log probabilities at shifted answer positions."""
    if logits.ndim != 3 or token_ids.shape != logits.shape[:2] or answer_mask.shape != token_ids.shape:
        raise ValueError("expected logits [B,T,V], token IDs and mask [B,T]")
    if answer_mask.dtype != torch.bool or answer_mask[:, 0].any() or not answer_mask.any(dim=-1).all():
        raise ValueError("each masked answer needs at least one preceding token")
    rows = []
    for row_logits, row_tokens, mask in zip(logits, token_ids, answer_mask, strict=True):
        chosen = row_logits[:-1][mask[1:]]
        targets = row_tokens[1:][mask[1:]]
        rows.append(gather_log_probability(chosen, targets).mean())
    return torch.stack(rows)


def gather_log_probability(logits, tokens):
    if logits.ndim != 2 or tokens.shape != logits.shape[:1] or tokens.numel() == 0:
        raise ValueError("token scores need one nonempty row of vocabulary logits per target token")
    values = logits.float()
    return values.gather(-1, tokens[:, None]).squeeze(-1) - values.logsumexp(dim=-1)


def shape(value):
    return "".join("0" if c.isdigit() else "A" if c.isalpha() else c for c in value)


def alter_reference(full, field, donor_values):
    """Change one reference field in place across its field slot and literal OCR copies."""
    if not full or not full[0]["fields"].get(field):
        return None
    old = full[0]["fields"][field]
    original, valid = normalize(field, old)
    if not valid:
        return None
    new = next((value for value in donor_values if value and shape(value) == shape(old)
                and (normalized := normalize(field, value))[1] and normalized[0] != original), None)
    if new is None:
        return None
    modified = copy.deepcopy(full)
    modified[0]["fields"][field] = new
    exact = re.compile(r"(?<!\w)" + re.escape(old) + r"(?!\w)", re.I)
    modified[0]["lines"] = [exact.sub(lambda _: new, line) for line in modified[0]["lines"]]
    return modified, {"field": field, "old": old, "new": new}


def _literal(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def matched_regions(field, baseline_value, regions, image_size):
    """Choose one target and one equal-area occlusion using only runtime OCR."""
    if field not in ANCHORS:
        raise ValueError("unknown field type")
    literal = _literal(baseline_value or "")
    ranked = []
    for region in regions:
        supports = bool(literal and literal in _literal(region["text"]))
        anchors = bool(ANCHORS[field].search(region["text"]))
        if supports or anchors:
            ranked.append((2 * supports + anchors, region))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]["order"]))
    if not ranked:
        return None, "MISSING_REGION"
    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        return None, "AMBIGUOUS_REGION"
    left, top, right, bottom = ranked[0][1]["box"]
    width, height = image_size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return None, "INVALID_REGION"
    target = left, top, right, bottom
    region_height = bottom - top
    forbidden = [item["box"] for _, item in ranked if item["box"][0] < right and item["box"][2] > left]
    candidates = sorted(range(0, height - region_height + 1, max(1, region_height)),
                        key=lambda candidate: (-abs(candidate - top), candidate))
    for y in candidates:
        if all(y + region_height <= box[1] or y >= box[3] for box in forbidden):
            return (target, (left, y, right, y + region_height)), "OK"
    return None, "NO_CONTROL_REGION"


def visual_variants(image, regions):
    """Mask equal-sized boxes with the same fill on the same RGB image."""
    original = image.convert("RGB")
    fill = tuple(round(v) for v in ImageStat.Stat(original.resize((32, 32))).median)
    result = {"original": original, "neutral": Image.new("RGB", original.size, fill)}
    if regions is not None:
        target, control = regions
        result["crop"] = original.crop(target)
        for key, box in (("target_masked", target), ("control_masked", control)):
            variant = original.copy()
            x0, y0, x1, y1 = box
            ImageDraw.Draw(variant).rectangle((x0, y0, x1 - 1, y1 - 1), fill=fill)
            result[key] = variant
    return result
