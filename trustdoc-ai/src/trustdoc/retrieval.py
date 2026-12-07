"""Reference-only BM25 and matched full/structure receipt representations."""

from collections import Counter
import json
import math
import re

from trustdoc.data.splits import near_duplicate

PLACEHOLDERS = {"company": "COMPANY_NAME", "date": "DOCUMENT_DATE", "address": "ADDRESS", "total": "AMOUNT"}


def terms(text):
    return re.findall(r"[^\W_]+(?:[.,-]\d+)*", text.casefold())


class BM25:
    def __init__(self, documents, ocr, labels, duplicate_threshold):
        if not documents or any(d["experimental_split"] != "reference" for d in documents.values()):
            raise ValueError("the index requires only designated reference documents")
        if set(documents) != set(labels) or set(documents) != set(ocr):
            raise ValueError("reference document, OCR, and label IDs must agree")
        self.docs, self.ocr, self.labels = documents, ocr, labels
        self.threshold = duplicate_threshold
        self.counts = {key: Counter(terms(" ".join(r["text"] for r in ocr[key]))) for key in documents}
        self.lengths = {key: sum(count.values()) for key, count in self.counts.items()}
        self.mean_length = max(1, sum(self.lengths.values()) / len(documents))
        freq = Counter(term for counts in self.counts.values() for term in counts)
        self.idf = {term: math.log1p((len(documents) - n + 0.5) / (n + 0.5)) for term, n in freq.items()}

    def retrieve(self, query, regions, top_k):
        if query["experimental_split"] == "reference":
            raise ValueError("reference documents cannot serve as development queries")
        query_terms = set(terms(" ".join(item["text"] for item in regions)))
        ranked = []
        for key, document in self.docs.items():
            if (document["document_id"] == query["document_id"]
                    or near_duplicate(document, query, self.threshold)):
                continue
            counts = self.counts[key]
            scale = 1.5 * (0.25 + 0.75 * self.lengths[key] / self.mean_length)
            score = sum(self.idf[term] * counts[term] * 2.5 / (counts[term] + scale)
                        for term in sorted(query_terms & counts.keys()))
            ranked.append((key, score))
        return sorted(ranked, key=lambda item: (-item[1], item[0]))[:top_k]

    def contexts(self, ranked, token_limit, count_tokens):
        """Return S/V on exactly the same reference IDs, in the same order."""
        structure, full, selected = [], [], []
        for key, score in ranked:
            regions = self.ocr[key]
            common = {
                "reference_rank": len(selected) + 1,
                "layout": [
                    {"order": order, "box": [round(x, 2) for x in region["normalized_box"]]}
                    for order, region in enumerate(regions[:8])
                ],
            }
            s = {**common, "fields": {
                field: PLACEHOLDERS[field] if value else None for field, value in self.labels[key].items()
            }, "lines": ["TEXT_LINE"] * len(common["layout"])}
            v = {**common, "fields": self.labels[key],
                 "lines": [region["text"][:256] for region in regions[:8]]}
            while s["lines"] and max(
                count_tokens(json.dumps([*structure, s], ensure_ascii=False)),
                count_tokens(json.dumps([*full, v], ensure_ascii=False)),
            ) > token_limit:
                s["lines"].pop()
                v["lines"].pop()
                common["layout"].pop()
            if max(count_tokens(json.dumps([*structure, s], ensure_ascii=False)),
                   count_tokens(json.dumps([*full, v], ensure_ascii=False))) > token_limit:
                break
            structure.append(s)
            full.append(v)
            selected.append({"document_id": key, "bm25": score})
        return {"S": structure, "V": full}, selected
