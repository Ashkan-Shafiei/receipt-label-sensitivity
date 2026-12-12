#!/usr/bin/env python3
"""Check that every number in a text file (paper, README) appears in docs/results/DIGEST.md.

Numbers that are protocol constants (image size, thresholds, sample sizes fixed in a protocol) are listed in
CONSTANTS and need not be in the digest. Prints every number that is neither; exit 1 if any.
Usage: python scripts/paper/check_numbers.py paper/main.tex [more files]
"""

from pathlib import Path
import re
import sys

PROJECT = Path(__file__).resolve().parents[2]
# Fixed in the protocols (protocol-styles.md, protocol-lsens.md, protocol-anomaly.md) or in the plan, not results.
CONSTANTS = {
    "524288", "256", "6", "0.95", "2.0", "99", "99.833", "10000", "10", "3", "4", "5", "50", "200", "100", "70", "95",
    "97.5", "0.1", "1990", "600", "300", "105", "529", "1", "0", "2", "1.0", "118", "120", "115", "400", "2026", "2025",
    "2e20fb6c", "353", "7860", "8000", "14", "8", "7", "9", "12", "11", "30", "2019", "2021", "2023", "2024", "20",
}
# Differences of two digest values, each stated as such in the text (38.6 = 100 - 61.4; 4.5 = 89.0 - 84.5).
DERIVED = {"38.6", "4.5"}
# Numbers quoted from cited papers (related work), not results of this project.
LITERATURE = {"3.4", "3.5", "4.5", "10656", "2000", "75"}
NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w])")


def numbers(text):
    text = re.sub(r"(?<!\\)%.*", "", text)              # LaTeX comments (not \%)
    text = re.sub(r"\d{4}-\d{2}-\d{2}", "", text)         # dates
    # software versions ("vLLM 0.11.0", "torch 2.8.0", "CUDA 12.8") are not results
    text = re.sub(r"(?i)\b(vllm|torch|cuda|transformers|bitsandbytes|python|gradio|numpy)\s+v?\d+(?:\.\d+)+", "", text)
    text = re.sub(r"[\d.]+\\(?:textwidth|columnwidth)", "", text)
    text = re.sub(r"\\(cite|ref|label|includegraphics|texttt)\{[^}]*\}", "", text)  # commit hashes are in \texttt
    text = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", text)
    text = re.sub(r"\\renewcommand\{\\(?:arraystretch|topfraction|bottomfraction|textfraction|floatpagefraction|dbltopfraction|dblfloatpagefraction)\}\{[^}]*\}", "", text)  # layout constants
    text = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", "", text)
    text = re.sub(r"\\definecolor\{[^}]*\}\{[^}]*\}\{[^}]*\}", "", text)
    text = re.sub(r"\\(?:,|\s)", "", text.replace("\\,", ""))
    text = re.sub(r"(\d)\\?,(\d{3})", r"\1\2", text)     # 1\,005 and 1,005 -> 1005
    for m in NUMBER.finditer(text):
        yield m.group(0).replace(",", "").lstrip("-")


def digest_numbers():
    text = (PROJECT / "docs/results/DIGEST.md").read_text()
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)
    return {m.group(0).replace(",", "").lstrip("-") for m in NUMBER.finditer(text)}


def main(paths):
    known = digest_numbers() | CONSTANTS | LITERATURE | DERIVED
    missing = {}
    for path in paths:
        for n in numbers(Path(path).read_text()):
            if n not in known and n.rstrip("0").rstrip(".") not in known:
                missing.setdefault(path, set()).add(n)
    for path, values in missing.items():
        print(f"{path}: not in the digest or the protocol constants: {sorted(values, key=float)}")
    if not missing:
        print("every number is in the digest or is a protocol constant")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
